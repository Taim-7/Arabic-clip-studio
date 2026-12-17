"""FFmpeg media operations and readable Arabic subtitle generation."""
import json
import html
import hashlib
import math
import logging
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from common import (MAX_CLIP_SECONDS, tool, finite, export_settings, configure_cuda, disable_audio_telemetry,
                    invalidate_source_reviews, source_file)
from timing import reliable_word_times, pause_edge_evidence
from recording_identity import source_stamp, file_identity, assert_source_unchanged


AUDIO_INSPECTION_CHECKS = frozenset({'speech_detector_unavailable','speech_detector_failed','speech_inspection_failed',
    'unsupported_channels','audio_decode_failed','invalid_audio_samples','audio_timeout','no_edge_audio_activity',
    'alignment_model_unavailable','alignment_low_confidence','alignment_text_unsupported',
    'alignment_window_limit','alignment_failed'})


class AudioEdgeError(ValueError):
    def __init__(self, reason, message, checks=(), verified_edges=None):
        super().__init__(message)
        self.reason = reason
        self.checks = tuple(dict.fromkeys(check for check in checks if check in AUDIO_INSPECTION_CHECKS))
        self.verified_edges = verified_edges or {}


class SpeechInspectionError(RuntimeError):
    def __init__(self, check, message):
        super().__init__(message)
        self.check = check


def probe(path):
    before = file_identity(path)
    proc = subprocess.run([tool('ffprobe'), '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(path)],
                          capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45)
    if proc.returncode:
        raise ValueError('Cannot read recording: ' + proc.stderr[-600:])
    info = json.loads(proc.stdout)
    streams = info.get('streams', [])
    video = next((s for s in streams if s['codec_type'] == 'video' and not s.get('disposition', {}).get('attached_pic')), None)
    audio = next((s for s in streams if s['codec_type'] == 'audio'), None)
    if not audio:
        raise ValueError('This recording has no audio track.')
    duration = finite(info.get('format', {}).get('duration', audio.get('duration')), 'Recording duration', .1, 86400)
    width, height = (video.get('width', 0), video.get('height', 0)) if video else (0, 0)
    rotation = next((s.get('rotation', 0) for s in (video or {}).get('side_data_list', []) if 'rotation' in s), 0)
    sar = 1.0
    try:
        numerator, denominator = (video or {}).get('sample_aspect_ratio', '1:1').split(':')
        ratio = float(numerator)/float(denominator)
        if math.isfinite(ratio) and ratio > 0:
            sar = ratio
    except (ValueError, ZeroDivisionError):
        pass
    if abs(int(rotation)) % 180 == 90:
        width, height = height, width
        sar = 1/sar
    try:
        origin = float(info.get('format', {}).get('start_time', 0))
        if not math.isfinite(origin):
            origin = 0
    except (TypeError, ValueError):
        origin = 0
    try:
        audio_offset = float(audio.get('start_time', origin))-origin
    except (TypeError, ValueError):
        audio_offset = 0
    if not math.isfinite(audio_offset):
        audio_offset = 0
    frame_rate = 0.0
    for name in ('avg_frame_rate','r_frame_rate'):
        try:
            numerator,denominator = str((video or {}).get(name,'0/1')).split('/')
            rate = float(numerator)/float(denominator)
            if math.isfinite(rate) and rate > 0:
                frame_rate = rate
                break
        except (TypeError, ValueError, ZeroDivisionError):
            continue
    after = file_identity(path)
    if before != after:
        raise ValueError('The recording changed while it was being inspected. Try again after the edit finishes.')
    return {'duration': duration, 'video': bool(video), 'width': width, 'height': height,
            'display_aspect': width*sar/height if height else 0,
            'audio_index': audio['index'], 'video_index': video['index'] if video else None,
            'video_codec': video.get('codec_name') if video else None, 'video_fps': frame_rate,
            'audio_codec': audio.get('codec_name'), 'audio_channels': audio.get('channels', 1),
            **after,
            'audio_offset': round(max(0, audio_offset), 6), 'timeline_origin': origin}


def selection_source(project):
    """Reject unusable recordings before spending time on passage discovery."""
    source = source_file(project.get('source', ''))
    meta = probe(source)
    assert_source_unchanged(project,meta)
    tool('ffmpeg')
    expected = finite((project.get('meta') or {}).get('duration'), 'Saved recording duration', .1, 86400)
    if (abs(meta['duration']-expected) > .5 or
            any(s['end'] > meta['duration']+.1 for s in project.get('segments', [])) or
            any(c['end'] > meta['duration']+.002 for c in project.get('clips', []))):
        raise ValueError('The recording no longer matches the saved transcript or cuts. '
                         'Restore the original recording or create a new project.')
    return meta


@contextmanager
def timeline_audio(source, duration, progress=None):
    """Keep audio sample positions on the same clock as the recording/player."""
    meta = probe(source)
    with tempfile.TemporaryDirectory(prefix='arabic-audio-') as directory:
        audio = Path(directory)/'timeline.wav'
        # Explicitly subtract the container origin: -start_at_zero can use the
        # selected audio track's start instead when video is disabled (e.g. TS).
        origin = meta['timeline_origin']
        stereo = meta.get('audio_channels') == 2
        decoded = Path(directory)/'stereo.pcm' if stereo else audio
        conversion_progress=(lambda pct:progress(pct*.9)) if stereo and progress else progress
        arguments=['-copyts', '-i', str(Path(source).resolve()), '-map', f"0:{meta['audio_index']}", '-vn',
                    '-af', f'asetpts=PTS-({origin})/TB,aresample=16000:async=1:first_pts=0',
                    '-ac', '2' if stereo else '1', '-ar', '16000', '-t', str(duration), '-c:a', 'pcm_s16le']
        if stereo:arguments+=['-f','s16le']
        run_ffmpeg(arguments+[str(decoded)], Path(directory), duration, conversion_progress)
        if stereo:
            from mono_audio import prepare_stereo
            prepared=prepare_stereo(decoded,audio,(lambda pct:progress(90+pct*.1)) if progress else None)
            if prepared['repaired_samples']:
                logging.getLogger('studio').info('Preserved %.3fs affected by stereo cancellation during transcription preparation.',
                    prepared['repaired_samples']/prepared['sample_rate'])
        yield audio


def quiet_intervals(source, start, end, meta):
    """Read a short audio window on the recording's clock, without GPU memory."""
    proc = subprocess.run([tool('ffmpeg'), '-hide_banner', '-nostdin', '-nostats', '-copyts',
        '-ss', str(start), '-i', str(Path(source).resolve()), '-map', f"0:{meta['audio_index']}",
        '-vn', '-t', str(end-start), '-af',
        f"asetpts=PTS-({meta.get('timeline_origin', 0)+start})/TB,"
        'aresample=16000:async=1:first_pts=0,silencedetect=noise=-42dB:d=0.06', '-f', 'null', '-'],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=20)
    if proc.returncode:
        raise RuntimeError('Could not inspect the audio at the cut: '+proc.stderr[-400:])
    intervals, opening = [], None
    for kind, raw in re.findall(r'silence_(start|end):\s*([-+\d.eE]+)', proc.stderr):
        value = float(raw)+start
        if not math.isfinite(value):
            continue
        value = max(start, min(end, value))
        if kind == 'start':
            opening = value
        elif opening is not None:
            if value > opening:
                intervals.append((opening, value))
            opening = None
    if opening is not None and end > opening:
        intervals.append((opening, end))
    return intervals


def speech_pauses(source, start, end, meta, evidence_start, evidence_end, compact=False):
    """Find non-speech joins when ordinary room noise prevents silence detection.

    The bundled Silero model runs on CPU. Inspect every channel separately:
    downmixing opposite-phase speech must not make a voiced edge look quiet.
    Require detected voice inside the selected passage, not only its neighbour.
    """
    try:
        # The package imports CTranslate2 even for its CPU speech detector.
        # A selection worker needs the same DLL search path as transcription.
        configure_cuda()
        disable_audio_telemetry()
        import numpy as np
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except (ImportError,OSError) as exc:
        raise SpeechInspectionError('speech_detector_unavailable',str(exc)[:250]) from exc
    channels = meta.get('audio_channels')
    if channels is None:
        channels = probe(source)['audio_channels']
    if type(channels) is not int or not 1 <= channels <= 8:
        raise SpeechInspectionError('unsupported_channels','Speech pause inspection needs a supported audio channel count.')
    proc = subprocess.run([tool('ffmpeg'), '-hide_banner', '-nostdin', '-loglevel', 'error', '-copyts',
        '-ss', str(start), '-i', str(Path(source).resolve()), '-map', f"0:{meta['audio_index']}",
        '-vn', '-t', str(end-start), '-af',
        f"asetpts=PTS-({meta.get('timeline_origin', 0)+start})/TB,aresample=16000:async=1:first_pts=0",
        '-ac', str(channels), '-ar', '16000', '-f', 'f32le', 'pipe:1'], capture_output=True, timeout=20)
    if proc.returncode:
        raise SpeechInspectionError('audio_decode_failed','Could not inspect speech at the cut: '+proc.stderr.decode('utf-8',errors='replace')[-300:])
    if not proc.stdout or len(proc.stdout) % (4*channels):
        raise SpeechInspectionError('invalid_audio_samples','Speech pause inspection returned incomplete samples.')
    audio = np.frombuffer(proc.stdout,dtype='<f4').reshape(-1,channels)
    if len(audio) > math.ceil((end-start)*16000)+512 or not np.isfinite(audio).all():
        raise SpeechInspectionError('invalid_audio_samples','Speech pause inspection returned invalid sample timing or values.')
    options = VadOptions(threshold=.2,neg_threshold=.05,min_speech_duration_ms=0,
                         min_silence_duration_ms=60 if compact else 100,speech_pad_ms=20 if compact else 50)
    spans = []
    try:
        for channel in range(channels):
            chunks = get_speech_timestamps(np.ascontiguousarray(audio[:,channel]),options,sampling_rate=16000)
            previous = -1
            for chunk in chunks:
                a,b = chunk['start'],chunk['end']
                if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(audio) or a < previous:
                    raise ValueError('The speech detector returned invalid intervals.')
                previous = b
                spans.append((start+a/16000,start+b/16000))
    except Exception as exc:
        raise SpeechInspectionError('speech_detector_failed','Speech activity inspection failed: '+str(exc)[:200]) from exc
    merged = []
    for a,b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0],max(merged[-1][1],b))
        else:
            merged.append((a,b))
    if not any(min(b,evidence_end)-max(a,evidence_start) >= .08 for a,b in merged):
        return []
    gaps,cursor = [],start
    for a,b in merged:
        if a-cursor >= .06:
            gaps.append((cursor,a))
        cursor = max(cursor,b)
    decoded_end = min(end,start+len(audio)/16000)
    if decoded_end-cursor >= .06:
        gaps.append((cursor,decoded_end))
    return gaps


def refine_audio_edges(source, units, clip, max_length, meta=None, *, ending_pause=False, settled_ending=False):
    """Require quiet joins while retaining selected words and excluding neighbours."""
    meta = meta or probe(source)
    duration = meta['duration']
    last_millisecond = math.floor(duration*1000)
    first, last = clip['unit_start'], clip['unit_end']
    start, end = units[first]['start'], units[last]['end']
    previous = units[first-1]['end'] if first else 0
    following = units[last+1]['start'] if last+1 < len(units) else duration
    methods = {'opening':'quiet','ending':'quiet'}
    failures = {'opening':[],'ending':[]}
    unavailable = False

    def measured_gaps(a,b,evidence_start,evidence_end,edge):
        gaps = quiet_intervals(source,a,b,meta)
        # A pause extending through the entire selected side of the window
        # may be missing or mistimed speech. Ask the speech checks to verify it.
        if any(start <= evidence_start+.002 and end >= evidence_end-.002 for start,end in gaps):
            failures[edge].append('no_edge_audio_activity')
            return []
        return gaps

    def voice_gaps(a,b,evidence_start,evidence_end,edge,compact=False):
        nonlocal unavailable
        if unavailable:
            failures[edge].append('speech_detector_unavailable')
            return []
        try:
            if compact:
                return speech_pauses(source,a,b,meta,evidence_start,evidence_end,compact=True)
            return speech_pauses(source,a,b,meta,evidence_start,evidence_end)
        except (ImportError,OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
            check = getattr(exc,'check','speech_detector_unavailable' if isinstance(exc,ImportError) else
                            'audio_timeout' if isinstance(exc,subprocess.TimeoutExpired) else 'speech_inspection_failed')
            failures[edge].append(check)
            unavailable = check=='speech_detector_unavailable'
            logging.getLogger('studio').warning('Speech pause inspection could not finish: %s',str(exc)[:250])
            return []
    def opening_join(intervals,reach=.75):
        candidates = []
        for a,b in intervals:
            low,high = max(previous,a+.015,start-reach),min(start,b-.025)
            if low <= high and b >= start-reach+.1:
                candidates.append((max(low,min(high,b-.08)),high))
        return max(candidates) if candidates else None
    def closing_join(intervals,reach=.75,quiet=False):
        candidates = []
        for a,b in intervals:
            # A shared cue clock is safe only inside a verified pause.
            neighbour = following if a+.025 <= following <= b-.025 else following-.04
            low,high = max(end,a+.025),min(neighbour,b-.025,end+reach)
            if low <= high:
                # Give a completed sentence room to settle if the measured
                # quiet interval has enough space before the next word.
                cut = max(low,min(high,a+.08))
                if quiet and (settled_ending or ending_pause):
                    padding_limit = min(high,following-.04) if settled_ending else high
                    for padding in ((.65,.32) if settled_ending else (.32,)):
                        preferred = max(low,a+padding)
                        padded_length = ((math.ceil(preferred*1000)-math.floor(opening[0]*1000))/1000
                                         if opening is not None else 0)
                        if preferred <= padding_limit and padded_length <= max_length:
                            cut = preferred
                            break
                candidates.append((cut,low))
        return min(candidates) if candidates else None
    opening = (0,0) if first == 0 and start <= .025 else None
    if opening is None:
        a,b = max(0,start-.9),min(duration,start+.3)
        opening = opening_join(measured_gaps(a,b,start,min(end,b),'opening'))
        if opening is None:
            opening = opening_join(voice_gaps(max(0,start-.9),min(duration,start+.8),start,min(end,start+.8),'opening'))
            if opening is not None:
                methods['opening'] = 'speech_pause'
        if opening is None:
            a,b = max(0,previous-.15,start-2.7),min(duration,start+.8)
            opening = opening_join(measured_gaps(a,b,start,min(end,b),'opening'),2.5)
            if opening is not None:
                methods['opening'] = 'quiet_extended'
            else:
                opening = opening_join(voice_gaps(a,b,start,min(end,start+.8),'opening',compact=True),2.5)
                if opening is not None:
                    methods['opening'] = 'speech_pause_extended'
    closing = None
    if last == len(units)-1 and duration-end <= .025:
        trailing = measured_gaps(max(0,duration-.9),duration,max(start,duration-.8),duration,'ending')
        if any(b >= duration-.002 and b-a >= .06 for a, b in trailing):
            closing = (duration,duration)
        if closing is None:
            gaps = voice_gaps(max(0,duration-.9),duration,max(start,duration-.8),duration,'ending')
            if any(b >= duration-.002 and b-a >= .06 for a,b in gaps):
                closing = (duration,duration)
                methods['ending'] = 'speech_pause'
    else:
        a,b = max(0,end-.3),min(duration,end+.9)
        closing = closing_join(measured_gaps(a,b,max(start,a),end,'ending'),quiet=True)
        if closing is None:
            closing = closing_join(voice_gaps(max(0,end-.8),min(duration,end+.9),max(start,end-.8),end,'ending'))
            if closing is not None:
                methods['ending'] = 'speech_pause'
        if closing is None:
            a,b = max(0,end-.8),min(duration,following+.35,end+2.7)
            closing = closing_join(measured_gaps(a,b,max(start,a),end,'ending'),2.5,quiet=True)
            if closing is not None:
                methods['ending'] = 'quiet_extended'
            else:
                closing = closing_join(voice_gaps(a,b,max(start,end-.8),end,'ending',compact=True),2.5)
                if closing is not None:
                    methods['ending'] = 'speech_pause_extended'
    if opening is None or closing is None:
        edge = 'both' if opening is None and closing is None else 'opening' if opening is None else 'ending'
        label = 'the opening and ending' if edge == 'both' else 'the '+edge
        checks = [check for name in ('opening','ending') if
                  (opening is None if name=='opening' else closing is None) for check in failures[name]]
        verified = {}
        for name,cut,index,is_opening in (('opening',opening,first,True),('ending',closing,last,False)):
            if cut is not None:
                cut = (math.floor(cut[0]*1000) if is_opening else min(last_millisecond,math.ceil(cut[0]*1000)))/1000
                try:
                    verified[name] = pause_edge_evidence(units,index,cut,is_opening,methods[name])
                except (ValueError,TypeError,KeyError):
                    # Time-only callers can still inspect pauses, but cannot
                    # supply reusable evidence tied to source text.
                    pass
        raise AudioEdgeError(edge, 'No safe quiet or speech-free join was found at '+label+'. Listen to and trim this passage manually.',
                             checks,verified)
    opening_ms = math.floor(opening[0]*1000)
    closing_ms = min(last_millisecond,math.ceil(closing[0]*1000))
    maximum_ms = round(max_length*1000)
    if maximum_ms/1000 > max_length:
        maximum_ms -= 1
    if closing_ms-opening_ms > maximum_ms:
        # Shorten padding only within the two measured speech-free joins.
        opening_ms = min(math.floor(opening[1]*1000),closing_ms-maximum_ms)
        earliest_end = min(last_millisecond,math.ceil(closing[1]*1000))
        closing_ms = max(earliest_end,min(closing_ms,opening_ms+maximum_ms))
    if not 200 <= closing_ms-opening_ms <= maximum_ms:
        raise AudioEdgeError('length', 'The complete passage with safe audio edges exceeds the selected length limit.')
    return {**clip, 'start': opening_ms/1000, 'end': closing_ms/1000,
            'audio_edges_checked': True,'audio_edge_methods':methods}


def align_legacy_timeline(project):
    """Repair a known initial track delay once; keep manually chosen cut times."""
    if project.get('audio_timeline_version') == 1 or project.get('imported') or not project.get('segments'):
        return []
    source = project.get('source')
    if not source or not Path(source).is_file():
        return []
    meta = probe(source)
    offset = meta['audio_offset']
    project['meta'] = meta
    if offset <= .05:
        return []
    if max(s['end'] for s in project['segments'])+offset > meta['duration']+.1:
        return ['Saved speech times cannot be shifted safely to this recording. Re-transcribe it to refresh timing.']
    for segment in project['segments']:
        for row in [segment, *segment.get('words', [])]:
            row['start'] = round(min(meta['duration'], row['start']+offset), 6)
            row['end'] = round(min(meta['duration'], row['end']+offset), 6)
    project['audio_timeline_version'] = 1
    project['audio_timeline_method'] = 'legacy_initial_delay'
    invalidate_source_reviews(project)
    return [f'Saved transcript times were shifted by {offset:.2f}s to match the audio track. '
            'New suggestions use the corrected times. Existing checked, edited and exported cuts keep their times; review their openings and endings.']


def format_time(seconds, ass=False):
    precision = 100 if ass else 1000
    value = max(0, round(seconds * precision))
    hours, rem = divmod(value, 3600 * precision)
    minutes, rem = divmod(rem, 60 * precision)
    secs, sub = divmod(rem, precision)
    return f'{hours}:{minutes:02}:{secs:02}.{sub:02}' if ass else f'{hours:02}:{minutes:02}:{secs:02},{sub:03}'


def escape_ass(text):
    return text.replace('\\', '＼').replace('{', '｛').replace('}', '｝').replace('\r', '').replace('\n', r'\N')


def cue_chunks(words, limit=34):
    group = []
    for word in words:
        if group and (len(' '.join(w['text'] for w in group + [word])) > limit or
                      word['end'] - group[0]['start'] > 3.6 or word['start'] - group[-1]['end'] > .7):
            yield group
            group = []
        group.append(word)
    if group:
        yield group


def subtitle_events(segments, start, end, *, legacy=False):
    events = []
    for seg in segments:
        if seg['end'] <= start or seg['start'] >= end or not seg['text'].strip():
            continue
        words = seg.get('words', [])
        reliable = reliable_word_times(words) and (legacy or seg['text'] == seg.get('original_text', seg['text']))
        if not reliable or re.sub(r'\s+', '', seg['text']) != re.sub(r'\s+', '', ''.join(w['text'].strip() for w in words)):
            if not legacy:
                events.append((max(start, seg['start'])-start, min(end, seg['end'])-start, seg['text'].strip()))
                continue
            # Reconstruct a pre-3.06 export fingerprint for the history display.
            parts = seg['text'].split()
            weights = sum(max(1, len(p)) for p in parts)
            cursor = seg['start']
            words = []
            for part in parts:
                finish = cursor + (seg['end']-seg['start']) * max(1, len(part))/weights
                words.append({'start': cursor, 'end': finish, 'text': part})
                cursor = finish
        words = [w for w in words if w['end'] > start and w['start'] < end and w['text'].strip()]
        for group in cue_chunks(words):
            a, b = max(start, group[0]['start'])-start, min(end, group[-1]['end'])-start
            if b > a:
                events.append((a, b, ' '.join(w['text'].strip() for w in group)))
    # Tiny ASR overlaps should not put two caption lines on top of each other.
    ordered = []
    for a, b, text in sorted(events, key=lambda event: (event[0], event[1])):
        if ordered and a < ordered[-1][1]:
            previous = ordered[-1]
            if a > previous[0]:
                ordered[-1] = (previous[0], a, previous[2])
            else:
                ordered[-1] = (previous[0], max(previous[1], b), previous[2]+' '+text)
                continue
        if b > a:
            ordered.append((a, b, text))
    return ordered


def clip_subtitle_events(segments, clip, *, legacy=False):
    from timing import valid_caption_timing
    if valid_caption_timing(clip, segments):
        timing = clip['caption_timing']
        if timing['version'] == 2:
            segments = timing['cues']
        else:
            words = timing['words']
            segments = [{'start': words[0]['start'], 'end': words[-1]['end'],
                         'text': ' '.join(w['text'] for w in words), 'words': words}]
    return subtitle_events(segments, clip['start'], clip['end'], legacy=legacy)


def caption_source_matches(segments, clip):
    text = ' '.join(event[2] for event in clip_subtitle_events(segments, clip))
    return text.split() == clip['selection_text'].split()


def export_fingerprint(project, clip, *, legacy=False):
    events = [[round(float(a), 3), round(float(b), 3), text] for a, b, text in
              clip_subtitle_events(project.get('segments', []), clip, legacy=legacy)]
    value = [int(project.get('media_revision', 0)), round(float(clip['start']), 3),
             round(float(clip['end']), 3), events]
    encoded = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def export_status(project, record):
    clip = next((c for c in project.get('clips', []) if c['id'] == record.get('clip_id')), None)
    if clip is None:
        return 'removed'
    if any(clip[field] != record.get(field) for field in ('start', 'end')):
        return 'changed'
    if not record.get('content_digest'):
        return 'legacy'
    digest = record['content_digest']
    return 'current' if (export_fingerprint(project, clip) == digest or
                         export_fingerprint(project, clip, legacy=True) == digest) else 'changed'


def srt_text(events):
    return '\ufeff' + ''.join(f'{index}\n{format_time(a)} --> {format_time(b)}\n{text}\n\n'
                               for index, (a, b, text) in enumerate(events, 1))


def write_srt(path, events):
    Path(path).write_text(srt_text(events), encoding='utf-8')


def _subtitle_text(text):
    # Strip recognised presentation tags before decoding entities. Escaped
    # angle brackets and literal words are source text, not markup to erase.
    text=re.sub(r'<br\s*/?\s*>','\n',text,flags=re.IGNORECASE)
    text=re.sub(r'</?(?:b|i|u|s)\s*>|</?font(?:\s+[^>]*)?>','',text,flags=re.IGNORECASE)
    text=re.sub(r'&(?:#[0-9]+|#[xX][0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]+);',
                lambda match:html.unescape(match.group()),text)
    return text.strip()


def parse_srt(text, duration):
    pattern = re.compile(r'(\d{1,3}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{3})')
    segments = []
    for block in re.split(r'\n\s*\n', text.lstrip('\ufeff').replace('\r\n', '\n').strip()):
        match = pattern.search(block)
        if not match:
            raise ValueError('An SRT entry has no valid timestamp.')
        values = [int(x) for x in match.groups()]
        if any(v >= 60 for v in (values[1], values[2], values[5], values[6])):
            raise ValueError('An SRT timestamp has invalid minutes or seconds.')
        a = values[0]*3600 + values[1]*60 + values[2] + values[3]/1000
        b = values[4]*3600 + values[5]*60 + values[6] + values[7]/1000
        # Optional cue placement settings belong to the timestamp line, not the speech.
        remainder = block[match.end():].split('\n', 1)
        caption = _subtitle_text(remainder[1] if len(remainder) == 2 else '')
        if not 0 <= a < b <= duration + .1:
            raise ValueError('An SRT entry lies outside the recording.')
        if segments and a < segments[-1]['end'] - .05:
            raise ValueError('SRT entries overlap or are out of order. Correct their times before importing.')
        a = max(a, segments[-1]['end']) if segments else a
        b = min(b, duration)
        if a >= b:
            raise ValueError('An SRT entry has no time inside the recording.')
        if caption:
            segments.append({'start': a, 'end': b, 'text': caption,
                             'original_text': caption, 'words': [], 'review': False})
    if not segments:
        raise ValueError('The SRT file contains no subtitles.')
    return segments


def ass_colour(colour, opacity=100):
    alpha = round(255*(1-opacity/100))
    return f'&H{alpha:02X}{colour[5:7]}{colour[3:5]}{colour[1:3]}'


def write_ass(path, events, width=1080, height=1920, size=56, margin=210, style=None):
    opts = export_settings({**(style or {}), 'font_size': size, 'margin': margin})
    scale = height / 1920 if height > width else height / 1080
    fontsize = round(size*scale, 3)
    bottom = max(0, round(margin*scale))
    edge = max(25, round(width*.05))
    primary = ass_colour(opts['text_colour'])
    background = ass_colour(opts['background_colour'], opts['background_opacity'])
    outline = background if opts['caption_box'] else ass_colour(opts['outline_colour'])
    bold, border = (-1 if opts['bold'] else 0), (3 if opts['caption_box'] else 1)
    outline_width, shadow = opts['outline_width']*scale, opts['shadow']*scale
    # libass handles Arabic shaping and bidi; do not reverse Arabic characters.
    header = f'''[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Arabic,{opts['font']},{fontsize:g},{primary},&H0000FFFF,{outline},{background},{bold},0,0,0,100,100,0,0,{border},{outline_width:g},{shadow:g},{opts['caption_position']},{edge},{edge},{bottom},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
    with Path(path).open('w', encoding='utf-8-sig') as out:
        out.write(header)
        for a, b, text in events:
            out.write(f'Dialogue: 0,{format_time(a, True)},{format_time(b, True)},Arabic,,0,0,0,,{escape_ass(text)}\n')


def run_ffmpeg(arguments, cwd, duration, progress=None):
    with tempfile.TemporaryFile(mode='w+t', encoding='utf-8') as errors:
        proc = subprocess.Popen([tool('ffmpeg'), '-hide_banner', '-nostdin', '-loglevel', 'error', '-y',
                                 '-progress', 'pipe:1', '-nostats', *arguments], cwd=cwd,
                                stdout=subprocess.PIPE, stderr=errors, text=True, encoding='utf-8', errors='replace')
        try:
            for line in proc.stdout:
                if progress and line.startswith('out_time_us='):
                    try:
                        progress(min(99, int(float(line.split('=', 1)[1]) / 1e6 / duration * 100)))
                    except ValueError:
                        pass
            result = proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            proc.stdout.close()
        if result:
            errors.seek(0)
            raise RuntimeError(errors.read()[-2500:] or 'FFmpeg stopped without producing a clip.')


def render(source, output, clip, segments, options=None, progress=None, message=None, publish=None):
    opts = export_settings(options)
    source, output = Path(source).resolve(), Path(output).resolve()
    meta = probe(source)
    start = finite(clip['start'], 'Clip start', 0, meta['duration'])
    end = finite(clip['end'], 'Clip end', start, meta['duration'])
    if not .2 <= round(end-start, 3) <= MAX_CLIP_SECONDS:
        raise ValueError('A clip should last between 0.2 seconds and 15 minutes.')
    output.parent.mkdir(parents=True, exist_ok=True)
    events = clip_subtitle_events(segments, clip)
    h = opts['height']
    w = h*9//16
    if opts['mode'] == 'original' and meta['video']:
        h = max(2, meta['height']//2*2)
        w = max(2, round(h*meta['display_aspect']/2)*2)
    encoder_used = 'CPU'
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='render-') as directory:
        scratch = Path(directory)
        write_ass(scratch/'captions.ass', events, w, h, opts['font_size'], opts['margin'], opts)
        write_srt(scratch/'captions.srt', events)
        inputs = ['-ss', str(start), '-i', str(source)]
        if not meta['video']:
            inputs += ['-f', 'lavfi', '-i', f'color=c=0x172033:s={w}x{h}:r=25']
        filters = []
        if meta['video']:
            ratio = meta['display_aspect']
            if opts['mode'] == 'crop':
                scaled_w, scaled_h = (max(w, math.ceil(h*ratio/2)*2), h) if ratio >= w/h else (w, max(h, math.ceil(w/ratio/2)*2))
                filters.append(f"scale={scaled_w}:{scaled_h},setsar=1,crop={w}:{h}:x=(iw-ow)*{opts['crop_x']/100}:y=(ih-oh)/2")
            elif opts['mode'] == 'fit':
                scaled_w, scaled_h = (w, max(2, math.floor(w/ratio/2)*2)) if ratio >= w/h else (max(2, math.floor(h*ratio/2)*2), h)
                filters.append(f'scale={scaled_w}:{scaled_h},setsar=1,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x172033')
            else:
                filters.append(f'scale={w}:{h}')
        filters.append('setsar=1')
        if 0 < meta.get('video_fps',0) < 12:
            filters.append('fps=fps=25:start_time=0')
        if opts['captions']:
            filters.append('ass=captions.ass')
        common = inputs + ['-t', str(end-start), '-map', f"0:{meta['audio_index']}", '-map',
                           f"0:{meta['video_index']}" if meta['video'] else '1:v:0',
                           '-vf', ','.join(filters), '-c:a', 'aac', '-b:a', '160k', '-pix_fmt', 'yuv420p',
                           '-movflags', '+faststart']
        encoded = scratch/'render.mp4'
        if opts['encoder'] != 'cpu':
            try:
                run_ffmpeg(common + ['-c:v', 'h264_nvenc', '-preset', 'p5', '-cq', '21', '-b:v', '0', str(encoded)], scratch, end-start, progress)
                encoder_used = 'NVIDIA NVENC'
            except RuntimeError as exc:
                if opts['encoder'] == 'nvenc':
                    raise
                if message:
                    message('NVIDIA encoding was unavailable; using CPU. ' + str(exc).splitlines()[-1][:160])
                encoded.unlink(missing_ok=True)
        if encoder_used == 'CPU':
            run_ffmpeg(common + ['-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-threads', '6', str(encoded)], scratch, end-start, progress)
        check = probe(encoded)
        if abs(check['duration'] - (end-start)) > .5:
            raise RuntimeError('Rendered duration differs from the selected interval.')
        if meta.get('source_stamp') and source_stamp(source)!=meta['source_stamp']:
            raise ValueError('The recording changed during export. The previous export files were kept.')
        result={'encoder': encoder_used, 'duration': end-start, 'bytes': encoded.stat().st_size}
        from file_bundle import publish_files
        publish_files([(encoded,output),(scratch/'captions.ass',output.with_suffix('.ass')),
                       (scratch/'captions.srt',output.with_suffix('.srt'))],
                      (lambda:publish(dict(result))) if publish is not None else None)
    return result


def make_preview(source, output, progress=None):
    meta = probe(source)
    args = ['-i', str(Path(source).resolve())]
    if meta['video']:
        ratio = meta['display_aspect']
        height = min(720, meta['height'], 1280/ratio)
        h = max(2, int(height)//2*2)
        w = max(2, round(h*ratio/2)*2)
        video = f"0:{meta['video_index']}"
        filters = f'scale={w}:{h},setsar=1'
    else:
        args += ['-f', 'lavfi', '-i', 'color=c=0x172033:s=720x1280:r=12']
        video, filters = '1:v:0', 'setsar=1'
    args += ['-t', str(meta['duration']), '-map', f"0:{meta['audio_index']}", '-map', video,
             '-vf', filters, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '25', '-threads', '6',
             '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', str(Path(output).resolve())]
    run_ffmpeg(args, Path(output).parent, meta['duration'], progress)
