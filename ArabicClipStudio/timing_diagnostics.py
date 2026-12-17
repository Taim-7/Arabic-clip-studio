"""Download bounded failed-edge samples; never alter or approve project cuts."""
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
import zipfile

from alignment_observations import public_observation
from common import APP_VERSION, source_file, tool
from media import probe

MAX_PASSAGES = 4
WINDOW_SECONDS = 10
MAX_BYTES = 64 * 1024**2


def clock(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1e8


def sample_plan(project, duration):
    """Only recorded unverified edges, at their actual saved clocks."""
    report = project.get('selection_report') or {}
    failures = report.get('audio_failures', [])
    if not isinstance(failures, list) or not clock(duration) or duration < .2:
        raise ValueError('No valid failed audio joins are available.')
    result = []
    selected = 0
    for position, row in enumerate(failures[:64]):
        if not isinstance(row, dict) or not clock(row.get('start')) or not clock(row.get('end')):
            continue
        if not 0 <= row['start'] < row['end'] <= duration+.002:
            continue
        edges = {'opening': ('opening',), 'ending': ('ending',), 'both': ('opening', 'ending')}.get(row.get('reason'))
        if not edges:
            continue
        alignment = row.get('alignment') if isinstance(row.get('alignment'), dict) else {}
        for edge in edges:
            point = row['start' if edge == 'opening' else 'end']
            start, end = max(0, point-WINDOW_SECONDS), min(duration, point+WINDOW_SECONDS)
            item = {'failure_index': position, 'edge': edge, 'cut_clock': point,
                    'sample_start': start, 'sample_end': end,
                    'checked_by_alignment': alignment.get('edge') == edge,
                    'file': f'passage-{selected+1:02d}-{edge}.wav'}
            if item['checked_by_alignment']:
                from selection import ALIGNMENT_FAILURE_LABELS
                if alignment.get('detail') in ALIGNMENT_FAILURE_LABELS:
                    item['alignment_check'] = alignment['detail']
                observation = public_observation(alignment.get('observation'))
                if observation:
                    item['observation'] = observation
            speech = row.get('speech') if isinstance(row.get('speech'), dict) else {}
            if speech.get('edge') == edge:
                from speech_observations import public_observation as public_speech_observation
                observation = public_speech_observation(speech.get('observation'))
                if observation:
                    item['speech_observation'] = observation
            result.append(item)
        selected += 1
        if selected == MAX_PASSAGES:
            break
    if not result:
        raise ValueError('No failed opening or ending joins are available. Run Find clips first.')
    return result


def nearby_transcript(segments, start, end):
    rows = []
    for row in segments:
        if not isinstance(row, dict) or not clock(row.get('start')) or not clock(row.get('end')):
            continue
        if row['end'] <= start or row['start'] >= end or not isinstance(row.get('text'), str):
            continue
        item = {name: row[name] for name in ('start', 'end', 'text')}
        words = row.get('words')
        if isinstance(words, list):
            item['words'] = [{name: word[name] for name in ('start', 'end', 'text')}
                for word in words if isinstance(word, dict) and clock(word.get('start')) and
                clock(word.get('end')) and word['start'] < word['end'] and
                word['end'] > start and word['start'] < end and isinstance(word.get('text'), str)]
            original = row.get('original_text')
            if isinstance(original, str) and original != row['text']:
                item['recognised_text'] = original
        rows.append(item)
    if len(json.dumps(rows, ensure_ascii=False).encode()) > 2*1024**2:
        raise ValueError('The nearby transcript is too large for a timing sample. Its text was not shortened.')
    return rows


def create_bundle(project):
    """Return a local ZIP of at most eight 20-second windows, preserving channels."""
    source = source_file(project.get('source', ''))
    meta = probe(source)
    channels = meta.get('audio_channels', 1)
    if type(channels) is not int or not 1 <= channels <= 8:
        raise ValueError('The recording has an unsupported audio channel count.')
    samples = sample_plan(project, meta['duration'])
    from alignment_trace import TraceCollector
    collector = TraceCollector(project, source, meta)
    output = io.BytesIO()
    with tempfile.TemporaryDirectory(prefix='acs-timing-samples-') as directory:
        total = 0
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
            for sample in samples:
                a, b = sample['sample_start'], sample['sample_end']
                destination = Path(directory)/sample['file']
                command = [tool('ffmpeg'), '-v', 'error', '-nostdin', '-y', '-copyts', '-ss', str(a),
                    '-i', str(source), '-map', f"0:{meta['audio_index']}", '-vn', '-t', str(b-a),
                    '-af', f"asetpts=PTS-({meta.get('timeline_origin', 0)+a})/TB,aresample=16000:async=1:first_pts=0",
                    '-ar', '16000', '-ac', str(channels), '-c:a', 'pcm_s16le', str(destination)]
                try:
                    subprocess.run(command, capture_output=True, check=True, timeout=30)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
                    raise ValueError('Could not extract a timing sample. The project was kept.') from exc
                if not destination.is_file() or destination.stat().st_size <= 44:
                    raise ValueError('A timing sample contained no readable audio. The project was kept.')
                total += destination.stat().st_size
                if total > MAX_BYTES:
                    raise ValueError('Timing samples exceeded the download limit. The project was kept.')
                archive.write(destination, sample['file'])
                sample['transcript'] = nearby_transcript(project.get('segments', []), a, b)
                sample['model_trace'], trace_files = collector.collect(sample)
                trace_size = sum(len(payload) for filename,payload in trace_files)
                if total+trace_size > MAX_BYTES:
                    sample['model_trace'] = {'status': 'trace_size_limit'}
                else:
                    for filename,payload in trace_files:
                        total += len(payload)
                        archive.writestr(filename, payload)
            report = project.get('selection_report') or {}
            manifest = {'app_version': APP_VERSION, 'audio_channels': channels, 'sample_rate': 16000,
                        'clock_units': 'seconds from the recording start', 'samples': samples}
            if isinstance(report.get('app_version'), str):
                import re
                if re.fullmatch(r'\d+\.\d+', report['app_version']):
                    manifest['selection_app_version'] = report['app_version']
            archive.writestr('timing-details.json', json.dumps(manifest, ensure_ascii=False, indent=2))
            archive.writestr('README.txt',
                'These files contain short samples of your recording and nearby transcript. Review them before sharing.\n'
                'At most the first four failed passages are included, with up to eight 20-second windows.\n'
                'cut_clock is the proposed join in the original recording; subtract sample_start to locate it in the WAV.\n'
                'All recording channels are retained. No words or times were inferred from listening.\n'
                'Nearby cues can extend beyond a WAV window; words are original saved recognition clocks where available.\n'
                'When the checked model and saved source map are available, model_trace includes its unconstrained reading and replayable frame scores.\n'
                'Trace context can cover up to 45 seconds; its reading can be wrong. It grants no approval and changes no saved clock.\n'
                'No model is downloaded for diagnostics. Missing or changed source maps are reported and WAV samples remain available.\n'
                'Offline replay: from the app folder run python alignment_trace.py ArabicClipStudio_TimingSamples.zip.\n'
                'checked_by_alignment=false means that edge was not reached by the aligner; it is still unverified.\n'
                'This download changes no transcript, cut, approval, saved clip or export.\n')
    return output.getvalue()
