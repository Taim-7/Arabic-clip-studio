"""Independent rereading of failed audio edges using the cached Whisper model.

The CTC aligner can misread colloquial Arabic even when Whisper's transcript
is correct. This separate path reads two short windows without a source-text
prompt, matches the selected phrase, and measures a quiet join in the actual
audio. A model score or two similar timestamps alone cannot approve a cut.
"""
import hashlib
import math
import os
from numbers import Real
from pathlib import Path
import subprocess
import unicodedata

from common import DATA, tool

REVISION = 'independent-whisper-edges-v1'
MIXED_REVISION = 'independent-whisper-edges-v2'
CURRENT_REVISION = 'independent-whisper-edges-v3'
SPEECH_PAUSE_REVISION = 'independent-whisper-edges-v4'
WORD_JOIN_REVISION = 'independent-whisper-word-joins-v1'
CURRENT_WORD_JOIN_REVISION = 'independent-whisper-word-joins-v2'
CORROBORATED_WORD_JOIN_REVISION = 'independent-whisper-word-joins-v3'
BOUNDED_WORD_JOIN_REVISION = 'independent-whisper-word-joins-v4'
CONFIRMED_WORD_JOIN_REVISION = 'independent-whisper-word-joins-v5'
COMPACT_PHRASE_POLICY = 'nearest_sufficient_v1'
FAILURE_LABELS = {
    'model_unavailable': 'cached speech model unavailable',
    'invalid_numbers': 'invalid speech-model numbers',
    'decode': 'audio decoding failed', 'samples': 'invalid audio samples',
    'window': 'unsupported reading window', 'silence': 'no audible edge speech',
    'word_times': 'overlapping word times', 'phrase': 'edge phrase did not match',
    'neighbour': 'readings disagreed about the neighbouring word',
    'clock': 'readings disagreed about the boundary clock',
    'gap': 'word times left no room for a quiet join',
    'quiet': 'no measured quiet join', 'short_phrase': 'too little edge speech',
    'proof': 'incomplete speech proof', 'source': 'speech proof did not cover the source',
    'length': 'length after speech adjustment', 'timeout': 'speech check timed out',
    'reading_failed': 'speech reading failed',
    'cut_context': 'too little complete speech around a quiet cut',
    'cut_phrase': 'speech did not survive the quiet cut',
    'cut_ambiguous': 'more than one quiet cut matched',
    'confidence': 'matching edge words need a stronger reading',
    'word_join_clock': 'continuous-speech word clocks disagreed',
    'word_join_neighbour': 'continuous-speech outside words were inconsistent or weak',
    'word_join_confidence': 'continuous-speech words need stronger independent readings',
    'word_join_cropped_phrase': 'complete words did not survive the continuous-speech cut',
    'word_join_measurement': 'no waveform candidate fit the continuous-speech word clocks',
    'word_join_proof': 'incomplete continuous-speech proof',
}
_FAILURE_MESSAGES = {
    'The cached speech model is unavailable for an independent edge reading.': 'model_unavailable',
    'Invalid independent word scores.': 'invalid_numbers',
    'Invalid speech-reading window.': 'window',
    'The speech-reading audio could not be decoded.': 'decode',
    'Invalid speech-reading samples.': 'samples',
    'No audible speech at this edge.': 'silence',
    'The independent reading has overlapping word times.': 'word_times',
    'The independent reading did not reproduce the selected edge phrase.': 'phrase',
    'The independent readings disagree about the neighbouring word.': 'neighbour',
    'The independent readings disagree about the boundary clock.': 'clock',
    'The complete boundary words lack a measurable quiet join.': 'gap',
    'No measured quiet join agrees with both speech readings.': 'quiet',
    'The selected edge has too little speech for an independent reading.': 'short_phrase',
    'The independent edge proof is incomplete.': 'proof',
    'Independent audio checks do not cover the selected source.': 'source',
    'The independently checked passage exceeds its length limits.': 'length',
    'The quiet cut lacks complete speech on both sides.': 'cut_context',
    'The independent readings disagree about the neighbouring phrase.': 'neighbour',
    'The speech on both sides did not survive the quiet cut.': 'cut_phrase',
    'More than one quiet cut reproduced the edge speech.': 'cut_ambiguous',
    'The edge words matched but their confidence was insufficient.': 'confidence',
}


def failure_details(error):
    """Expose known reason codes, never exception text or private paths."""
    result = {'check': _FAILURE_MESSAGES.get(str(error),
        'timeout' if isinstance(error, subprocess.TimeoutExpired) else 'reading_failed')}
    if getattr(error, 'edge', None) in ('opening', 'ending'):
        result['edge'] = error.edge
    verified = [e for e in getattr(error, 'verified_edge_names', ()) if e in ('opening', 'ending')]
    if verified:
        result['verified_edges'] = list(dict.fromkeys(verified))
    from speech_observations import public_observation
    observation = public_observation(getattr(error, 'speech_observation', None))
    if observation:
        result['observation'] = observation
        join_check=observation.get('word_join_check')
        if (result['check'] in ('quiet','gap','neighbour','clock') and
                observation.get('word_join_status')=='rejected' and 'word_join_'+str(join_check) in FAILURE_LABELS):
            result['pause_check']=result['check']
            result['check']='word_join_'+join_check
    return result


def model_number(value):
    """Convert real library scalars before strict saved-proof validation."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError('Invalid independent word scores.')
    try:
        value = float(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError('Invalid independent word scores.') from exc
    if not math.isfinite(value):
        raise ValueError('Invalid independent word scores.')
    return value


def canonical(text):
    # Orthographic variants only; preserve the stored transcript verbatim.
    text = unicodedata.normalize('NFKC', text).translate(str.maketrans('أإآٱى', 'ااااي'))
    return ''.join(c for c in text if c.isalnum() and not unicodedata.combining(c)).casefold()


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def phrase(units, clip, opening, compact=False):
    rows = [(i, n, w) for i in range(clip['unit_start'], clip['unit_end']+1)
            for n, w in enumerate(units[i]['text'].split()) if canonical(w)]
    chosen = rows[:4] if opening else rows[-4:]
    if compact:
        nearest = rows[:3] if opening else rows[-3:]
        if len(nearest) == 3 and sum(len(canonical(w)) for _, _, w in nearest) >= 10:
            chosen = nearest
    if len(chosen) < 3 or sum(len(canonical(w)) for _, _, w in chosen) < 10:
        raise ValueError('The selected edge has too little speech for an independent reading.')
    return [{'unit': i, 'word': n, 'text': w} for i, n, w in chosen]


def locate_details(words, expected, opening, clock):
    from isolated_speech import matches
    found = []
    confidence_failed = False
    for start, stop in matches(words, expected):
        selected = words[start:stop]
        boundary = selected[0] if opening else selected[-1]
        neighbour = start-1 if opening else stop
        if not 0 <= neighbour < len(words):
            continue
        if abs(boundary['start' if opening else 'end']-clock) > 3:
            continue
        checked = selected+[words[neighbour]]
        if any(w['probability'] < .75 or w['avg_logprob'] < -.6 or
               not 0 <= w['no_speech_prob'] <= 1 for w in checked):
            confidence_failed = True
            continue
        if sum(w['probability'] for w in selected)/len(selected) < .88:
            confidence_failed = True
            continue
        outside = words[max(0, start-4):start] if opening else words[stop:stop+4]
        found.append({'phrase': selected, 'neighbour': words[neighbour], 'outside': outside})
    # A repeated phrase is ambiguous even when one occurrence is closer.
    return (found[0], None) if len(found) == 1 else (None, 'confidence' if confidence_failed and not found else 'phrase')


def locate(words, expected, opening, clock):
    return locate_details(words, expected, opening, clock)[0]


class Reader:
    def __init__(self, model='large-v3', progress=None, language='auto', bounded_word_joins=True,
                 compact_phrases=False, context_consensus=False,corroborated_context=False):
        if language not in {'auto', 'ar', 'en'}:
            raise ValueError('Unsupported speech-reading language.')
        self.model_name, self.progress = model, progress
        self.language = language
        self.model, self.unavailable, self.cache = None, None, {}
        self.attempts = self.recovered = 0
        self.observation = None
        self.pause_unavailable = None
        self.bounded_word_joins = bounded_word_joins
        self.compact_phrases = compact_phrases
        self.context_consensus = context_consensus
        self.corroborated_context=corroborated_context

    def observe(self, kind, start, end, words):
        if self.observation is None:
            return
        from speech_observations import MAX_READINGS
        if len(self.observation['readings']) >= MAX_READINGS:
            self.observation['readings_limited']=True
            return
        clock = self.observation['source_clock']
        rows = ([w for w in words if w['end'] >= clock-4 and w['start'] <= clock+4]
                if kind == 'context' else words[-12:] if kind == 'left' else words[:12])
        limited=len(rows)>32
        if limited:
            centre=min(range(len(rows)),key=lambda i:abs((rows[i]['start']+rows[i]['end'])/2-clock))
            first=max(0,min(centre-16,len(rows)-32))
            rows=rows[first:first+32]
        item={'kind':kind,'window_start':start,'window_end':end,'words':rows}
        if limited:item['words_limited']=True
        self.observation['readings'].append(item)

    def read(self, source, start, end, meta):
        import numpy as np
        if self.unavailable:
            raise ValueError(self.unavailable)
        if self.model is None:
            try:
                from faster_whisper import WhisperModel
                # Reuse the transcription download; this repair never starts
                # a new multi-gigabyte model download or competes for GPU RAM.
                self.model = WhisperModel(self.model_name, device='cpu', compute_type='int8',
                    cpu_threads=min(8, os.cpu_count() or 4), num_workers=1,
                    download_root=str(DATA/'models'), local_files_only=True)
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                self.unavailable = 'The cached speech model is unavailable for an independent edge reading.'
                raise ValueError(self.unavailable) from exc
        identity = (str(source), round(start, 3), round(end, 3))
        if identity in self.cache:
            return self.cache[identity]
        channels = meta.get('audio_channels', 1)
        if (type(channels) is not int or not 1 <= channels <= 8 or not .2 < end-start <= 30 or
                type(meta.get('audio_index')) is not int):
            raise ValueError('Invalid speech-reading window.')
        if self.progress:
            self.progress('Rechecking a failed join with two short independent speech readings on CPU', 97)
        proc = subprocess.run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-copyts', '-ss', str(start),
            '-i', str(Path(source).resolve()), '-map', f"0:{meta['audio_index']}", '-vn', '-t', str(end-start),
            '-af', f"asetpts=PTS-({meta.get('timeline_origin', 0)+start})/TB,aresample=16000:async=1:first_pts=0",
            '-ar', '16000', '-ac', str(channels), '-f', 'f32le', 'pipe:1'],
            capture_output=True, timeout=30)
        if proc.returncode or not proc.stdout or len(proc.stdout) % (4*channels):
            raise ValueError('The speech-reading audio could not be decoded.')
        samples = np.frombuffer(proc.stdout, dtype='<f4').reshape(-1, channels)
        if not len(samples) or len(samples) > math.ceil((end-start)*16000)+512 or not np.isfinite(samples).all():
            raise ValueError('Invalid speech-reading samples.')
        # Keep a real channel; mixing opposite-phase stereo can erase speech.
        powers = (samples*samples).mean(axis=0)
        channel = int(powers.argmax())
        if float(powers[channel]) < 1e-9:
            raise ValueError('No audible speech at this edge.')
        stream, _ = self.model.transcribe(np.ascontiguousarray(samples[:, channel]),
            language=None if self.language == 'auto' else self.language,
            multilingual=self.language == 'auto',
            task='transcribe', beam_size=5, temperature=0, word_timestamps=True,
            condition_on_previous_text=False, vad_filter=False, initial_prompt=None)
        words = []
        for segment in stream:
            for word in segment.words or []:
                text = word.word.strip()
                # Do not invent positions by splitting a multiword token.
                if not canonical(text) or len(text.split()) != 1:
                    words.append({'text': '', 'start': start, 'end': start,
                                  'probability': 0, 'avg_logprob': -10, 'no_speech_prob': 1})
                    continue
                row = {'text': text, 'start': start+model_number(word.start), 'end': start+model_number(word.end),
                       'probability': model_number(word.probability), 'avg_logprob': model_number(segment.avg_logprob),
                       'no_speech_prob': model_number(segment.no_speech_prob)}
                if not start <= row['start'] < row['end'] <= end+.002:
                    # Retain a barrier, so omitting an unusable word cannot
                    # create a false consecutive match elsewhere in the window.
                    words.append({'text': '', 'start': start, 'end': start,
                                  'probability': 0, 'avg_logprob': -10, 'no_speech_prob': 1})
                    continue
                words.append(row)
        usable = [w for w in words if w['text']]
        if any(b['start'] < a['end']-.002 for a, b in zip(usable, usable[1:])):
            raise ValueError('The independent reading has overlapping word times.')
        if len(self.cache) < 160:
            self.cache[identity] = words
        return words

    def edge(self, source, units, clip, opening, meta):
        from acoustic_boundaries import source_key
        index = clip['unit_start' if opening else 'unit_end']
        clock = units[index]['start' if opening else 'end']
        expected = phrase(units, clip, opening, compact=self.compact_phrases)
        self.observation = {'version': 1, 'opening': opening, 'source_clock': clock,
                            'expected': [w['text'] for w in expected], 'readings': []}
        if self.compact_phrases:
            self.observation['phrase_policy'] = COMPACT_PHRASE_POLICY
        readings = []
        weak_reading = False
        single_disagreement = False
        for before, after in ((12, 14), (9, 11), (6, 8)):
            if len(readings) == 2:
                break
            if before == 6 and not (weak_reading or single_disagreement):
                break
            if before == 6 and single_disagreement and self.progress:
                self.progress('Resolving one inconsistent speech reading with the final short window', 97)
            start, end = max(0, clock-before), min(meta['duration'], clock+after)
            words = self.read(source, start, end, meta)
            self.observe('context', start, end, words)
            located, reason = locate_details(words, expected, opening, clock)
            if located is None:
                if reason == 'confidence':
                    weak_reading = True
                    continue
                if len(readings) == 1 and before == 9:
                    # One exact first reading and one conflicting second
                    # reading get one pre-defined tie-break, not an open-ended
                    # search for an agreeable result. Two exact readings are
                    # still required and their clocks must agree afterwards.
                    single_disagreement = True
                    self.observation['context_retry'] = 'single_disagreement'
                    continue
                raise ValueError('The independent reading did not reproduce the selected edge phrase.')
            readings.append({'window_start': start, 'window_end': end, **located})
        if len(readings) != 2:
            raise ValueError('The edge words matched but their confidence was insufficient.')
        evidence = {'version': 3, 'opening': opening, 'source_clock': clock,
            'source_sha256': source_key(units, index), 'expected': expected, 'readings': readings}
        if self.compact_phrases:
            evidence['phrase_policy'] = COMPACT_PHRASE_POLICY
        try:
            return self.quiet_edge(source, dict(evidence), meta)
        except ValueError as original:
            from word_joins import inspect, failure_code
            try:
                candidate = inspect(self, source, evidence, meta)
                if not valid_edge(candidate):
                    raise ValueError('The continuous-speech join proof is incomplete.')
                if self.observation is not None:
                    self.observation['word_join_status'] = 'verified'
                return candidate
            except ValueError as error:
                if (self.context_consensus and not hasattr(error, 'word_join_measurement') and
                        failure_code(error) in ('confidence', 'neighbour', 'clock')):
                    replacement = self.retry_join_context(source, evidence, meta, failure_code(error))
                    if replacement is not None:
                        evidence = replacement
                        try:
                            candidate = inspect(self, source, evidence, meta)
                            if not valid_edge(candidate):
                                raise ValueError('The continuous-speech join proof is incomplete.')
                            self.observation['word_join_status'] = 'verified'
                            return candidate
                        except ValueError as retry_error:
                            error = retry_error
                if (self.bounded_word_joins and hasattr(error,'word_join_measurement') and
                        failure_code(error) in ('cropped_phrase','confidence','clock')):
                    from join_search import inspect as search
                    try:
                        candidate=search(self,source,evidence,meta,previous=error)
                        if not valid_edge(candidate):
                            raise ValueError('The continuous-speech join proof is incomplete.')
                        if self.observation is not None:
                            self.observation['word_join_status']='verified'
                        return candidate
                    except ValueError as retry_error:
                        error=retry_error
                if self.observation is not None:
                    self.observation.update(word_join_status='rejected', word_join_check=failure_code(error))
                if (self.corroborated_context and failure_code(error)=='confidence' and
                        not hasattr(error,'word_join_measurement') and
                        not any(r.get('kind')!='context' for r in self.observation['readings'])):
                    from corroborated_join import inspect as confirm
                    try:
                        candidate=confirm(self,source,evidence,meta)
                        if not valid_edge(candidate):raise ValueError('The continuous-speech join proof is incomplete.')
                        self.observation['word_join_status']='verified'
                        return candidate
                    except ValueError as confirmed_error:
                        self.observation.update(word_join_status='rejected',word_join_check=failure_code(confirmed_error))
                raise original from error

    def retry_join_context(self, source, evidence, meta, reason):
        """One unused fixed window may replace a failed pair, never a cut.

        Both replacement readings pass the ordinary word-join checks before
        waveform measurement. Failed crops cannot trigger a fourth context.
        """
        from join_search import prepared
        clock = evidence['source_clock']
        start, end = max(0, clock-6), min(meta['duration'], clock+8)
        contexts = [r for r in self.observation['readings'] if r['kind'] == 'context']
        if len(contexts) >= 3 or any(abs(r['window_start']-start) < .001 and
                abs(r['window_end']-end) < .001 for r in contexts):
            return None
        self.observation['context_retry'] = 'join_'+reason
        if self.progress:
            self.progress('Checking the final short window for two consistent speech readings', 97)
        words = self.read(source, start, end, meta)
        self.observe('context', start, end, words)
        found, _ = locate_details(words, evidence['expected'], evidence['opening'], clock)
        if found is None:
            return None
        final = {'window_start': start, 'window_end': end, **found}
        candidates = []
        for index, earlier in enumerate(evidence['readings']):
            candidate = {**evidence, 'readings': [earlier, final]}
            try:
                prepared(candidate)
            except ValueError:
                continue
            score = min(w['probability'] for r in candidate['readings'] for w in r['phrase'])
            candidates.append((score, index, candidate))
        if not candidates:
            return None
        _, index, candidate = max(candidates, key=lambda row: (row[0], -row[1]))
        earlier = evidence['readings'][index]
        self.observation['context_pair'] = [next(i for i,r in enumerate(contexts)
            if all(r[k] == earlier[k] for k in ('window_start','window_end'))), len(contexts)]
        return candidate

    def quiet_edge(self, source, evidence, meta):
        from media import quiet_intervals
        readings, opening = evidence['readings'], evidence['opening']
        boundaries = [r['phrase'][0 if opening else -1] for r in readings]
        neighbours = [r['neighbour'] for r in readings]
        if canonical(neighbours[0]['text']) != canonical(neighbours[1]['text']):
            raise ValueError('The independent readings disagree about the neighbouring word.')
        if any(abs(a[k]-b[k]) > .16 for a, b in ((boundaries[0], boundaries[1]),
                (neighbours[0], neighbours[1])) for k in ('start', 'end')):
            raise ValueError('The independent readings disagree about the boundary clock.')
        low = max(w['end'] for w in neighbours) if opening else max(w['end'] for w in boundaries)
        high = min(w['start'] for w in boundaries) if opening else min(w['start'] for w in neighbours)
        low, high = low+.02, high-.02
        gaps = ([(max(low, a), min(high, b)) for a, b in quiet_intervals(source, low, high, meta)]
                if .08 <= high-low <= 2 else [])
        gaps = [(a, b) for a, b in gaps if b-a >= .08]
        if not gaps:
            from isolated_speech import inspect
            try:
                evidence = inspect(self, source, evidence, meta)
            except ValueError as error:
                if str(error) not in ('No measured quiet join agrees with both speech readings.',
                        'The complete boundary words lack a measurable quiet join.'):
                    raise
                evidence = self.speech_pause_edge(source,evidence,meta,low,high,error)
            if not valid_edge(evidence):
                raise ValueError('The independent edge proof is incomplete.')
            return evidence
        a, b = max(gaps, key=lambda gap: gap[1]-gap[0])
        cut = round((a+b)/2, 3)
        evidence.update(quiet_start=a, quiet_end=b, cut=cut)
        if not valid_edge(evidence):
            raise ValueError('The independent edge proof is incomplete.')
        return evidence

    def speech_pause_edge(self,source,evidence,meta,low,high,original_error):
        """Background sound needs separate, all-channel pause evidence."""
        import logging
        import speech_gaps
        if self.pause_unavailable:raise original_error
        try:
            pause=speech_gaps.measure(source,evidence['source_clock'],meta)
        except (ImportError,OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
            if self.observation is not None:self.observation['pause_status']='detector_failed'
            if isinstance(exc,(ImportError,OSError)):self.pause_unavailable=str(exc)
            logging.getLogger('studio').warning('Corroborated speech-pause inspection failed: %s',str(exc)[:250])
            raise original_error from exc
        candidate={**evidence,'version':4,'pause_evidence':pause}
        found=speech_gaps.candidates(pause,evidence['readings'],evidence['opening'],low,high)
        if self.observation is not None:
            self.observation['pause_detector']=speech_gaps.DETECTOR
            self.observation['pause_status']='gap' if found else 'no_gap'
            self.observation['pause_candidates']=found[:3]
        if found:
            a,b=found[0]
            candidate.update(join_method='speech_pause',quiet_start=a,quiet_end=b,cut=round((a+b)/2,3))
            if not valid_edge(candidate):raise original_error
            return candidate
        # Coarse word clocks can own the pause. Both newly cropped sides
        # must reproduce their whole phrases before that cut can pass.
        from isolated_speech import inspect
        return inspect(self,source,candidate,meta,pause_evidence=pause)

    def repair(self, source, units, clip, maximum, meta, segments, verified_edges=None):
        self.attempts += 1
        from timing import valid_pause_evidence
        from verified_audio import valid_ctc_evidence
        saved = {name: dict(proof) for name, proof in (verified_edges or {}).items()
                 if name in ('opening', 'ending') and (valid_pause_evidence(
                     proof, units, clip['unit_start' if name == 'opening' else 'unit_end'], name == 'opening') or
                     valid_ctc_evidence(proof, units,
                         clip['unit_start' if name == 'opening' else 'unit_end'], name == 'opening'))}
        if len(saved) != 1:
            saved = {}
        edges = {}
        for name, opening in (('opening', True), ('ending', False)):
            self.observation = None
            try:
                edges[name] = saved[name] if name in saved else self.edge(source, units, clip, opening, meta)
            except (ImportError, OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                exc.edge = name
                exc.verified_edge_names = tuple(dict.fromkeys((*saved, *edges)))
                from speech_observations import public_observation
                exc.speech_observation = public_observation(self.observation)
                raise
        start, end = edges['opening']['cut'], edges['ending']['cut']
        if not .2 <= round(end-start,3) <= maximum:
            raise ValueError('The independently checked passage exceeds its length limits.')
        first = edge_clock(edges['opening'], True)
        last = edge_clock(edges['ending'], False)
        noisy=any(edge.get('version')==4 for edge in edges.values())
        word_join=any(edge.get('version') in (5,6,7,8,9) for edge in edges.values())
        current_word_join=any(edge.get('version')==6 for edge in edges.values())
        corroborated_word_join=any(edge.get('version')==7 for edge in edges.values())
        bounded_word_join=any(edge.get('version')==8 for edge in edges.values())
        confirmed_word_join=any(edge.get('version')==9 for edge in edges.values())
        proof = {'version': 13 if confirmed_word_join else 12 if bounded_word_join else 11 if corroborated_word_join else 10 if current_word_join else 9 if word_join else 8 if noisy else 7,
            'model_revision': CONFIRMED_WORD_JOIN_REVISION if confirmed_word_join else BOUNDED_WORD_JOIN_REVISION if bounded_word_join else CORROBORATED_WORD_JOIN_REVISION if corroborated_word_join else CURRENT_WORD_JOIN_REVISION if current_word_join else WORD_JOIN_REVISION if word_join else SPEECH_PAUSE_REVISION if noisy else CURRENT_REVISION,
            'speech_model': self.model_name,
            'unit_start': clip['unit_start'], 'unit_end': clip['unit_end'],
            'text_sha256': hashlib.sha256(clip['selection_text'].encode()).hexdigest(),
            'start': start, 'end': end, 'first_word_start': first, 'last_word_end': last, 'edges': edges}
        repaired = {**clip, 'start': start, 'end': end, 'audio_alignment': proof,
                    'audio_edges_checked': True, 'timing_review': False,
                    'audio_edge_methods': {name: edge.get('method', 'independent_whisper_word_join'
                        if edge.get('version') in (5,6,7,8,9) else 'independent_whisper_speech_pause'
                        if edge.get('version')==4 else 'independent_whisper_cut'
                        if edge.get('join_method') == 'isolated_speech' else 'independent_whisper_pause')
                        for name, edge in edges.items()}}
        from timing import aligned_caption_timing, aligned_source_coverage
        if not aligned_source_coverage(repaired, units):
            raise ValueError('Independent audio checks do not cover the selected source.')
        repaired['caption_timing'] = aligned_caption_timing(repaired, units, segments, [])
        self.recovered += 1
        return repaired


def edge_clock(edge, opening):
    if 'method' in edge:
        from verified_audio import METHODS
        if edge['method'] in METHODS:
            return edge['word_start' if opening else 'word_end']
        return edge['source_clock']
    if edge.get('join_method') in ('isolated_speech','isolated_speech_pause','cropped_word_join'):
        return edge['cut_readings'][1]['phrase'][0]['start'] if opening else edge['cut_readings'][0]['phrase'][-1]['end']
    return max(r['phrase'][0]['start'] for r in edge['readings']) if opening else min(
        r['phrase'][-1]['end'] for r in edge['readings'])


def valid_edge(e):
    if not isinstance(e, dict) or type(e.get('opening')) is not bool:
        return False
    if 'phrase_policy' in e and e['phrase_policy'] != COMPACT_PHRASE_POLICY:
        return False
    if e.get('version')==8:
        from join_search import valid
        return valid(e)
    if e.get('version') in (5,6,7,9):
        from word_joins import valid
        return valid(e)
    if any(not number(e.get(k)) for k in ('source_clock', 'quiet_start', 'quiet_end', 'cut')):
        return False
    digest = e.get('source_sha256')
    if (e['source_clock'] < 0 or not isinstance(digest, str) or len(digest) != 64 or
            any(c not in '0123456789abcdef' for c in digest)):
        return False
    if not e['quiet_start']+.02 <= e['cut'] <= e['quiet_end']-.02 or e['quiet_end']-e['quiet_start'] < .08:
        return False
    expected, readings = e.get('expected'), e.get('readings')
    if not isinstance(expected, list) or not 3 <= len(expected) <= 4 or not isinstance(readings, list) or len(readings) != 2:
        return False
    for w in expected:
        if (not isinstance(w, dict) or type(w.get('unit')) is not int or type(w.get('word')) is not int or
                min(w['unit'], w['word']) < 0 or not isinstance(w.get('text'), str) or not canonical(w['text'])):
            return False
    if sum(len(canonical(w['text'])) for w in expected) < 10:
        return False
    modern = e.get('version') in (2, 3, 4)
    current = e.get('version') in (3, 4)
    noisy=e.get('version')==4
    isolated = modern and e.get('join_method') in ('isolated_speech','isolated_speech_pause')
    if (e.get('version', 1) not in (1, 2, 3, 4) or
            noisy and e.get('join_method') not in ('speech_pause','isolated_speech_pause') or
            not noisy and ('pause_evidence' in e or e.get('join_method')=='isolated_speech_pause') or
            'join_method' in e and not isolated and not noisy):
        return False
    boundaries, neighbours = [], []
    for r in readings:
        if not isinstance(r, dict) or any(not number(r.get(k)) for k in ('window_start', 'window_end')):
            return False
        selected, neighbour = r.get('phrase'), r.get('neighbour')
        if (not isinstance(selected, list) or not 1 <= len(selected) <= 12 or
                not modern and len(selected) != len(expected) or not isinstance(neighbour, dict)):
            return False
        for w in selected+[neighbour]:
            if (not isinstance(w, dict) or not isinstance(w.get('text'), str) or not canonical(w['text']) or
                    any(not number(w.get(k)) for k in ('start', 'end', 'probability', 'avg_logprob', 'no_speech_prob')) or
                    not 0 <= r['window_start'] <= w['start'] < w['end'] <= r['window_end']+.002 or
                    not .75 <= w['probability'] <= 1 or not -.6 <= w['avg_logprob'] <= 0 or
                    not 0 <= w['no_speech_prob'] <= (1 if current else .3)):
                return False
        from isolated_speech import text
        match = (text(selected) == text(expected) if modern else
                 [canonical(w['text']) for w in selected] == [canonical(w['text']) for w in expected])
        if (not .2 < r['window_end']-r['window_start'] <= 30 or not match or
                any(b['start'] < a['end']-.002 for a, b in zip(selected, selected[1:])) or
                sum(w['probability'] for w in selected)/len(selected) < .88):
            return False
        chosen = selected[0 if e['opening'] else -1]
        if abs(chosen['start' if e['opening'] else 'end']-e['source_clock']) > 3:
            return False
        low = neighbour['end'] if e['opening'] else chosen['end']
        high = chosen['start'] if e['opening'] else neighbour['start']
        if not isolated and (not low+.019 <= e['quiet_start'] < e['quiet_end'] <= high-.019 or high-low > 2.041):
            return False
        boundaries.append(chosen); neighbours.append(neighbour)
    if isolated:
        from isolated_speech import valid
        if not valid(e):
            return False
    if noisy:
        from speech_gaps import valid
        if not valid(e):return False
    return (max(abs(readings[0][k]-readings[1][k]) for k in ('window_start', 'window_end')) >= 1 and
            canonical(neighbours[0]['text']) == canonical(neighbours[1]['text']) and
            all(abs(a[k]-b[k]) <= .16 for a, b in ((boundaries[0], boundaries[1]),
                (neighbours[0], neighbours[1])) for k in ('start', 'end')))


def valid_proof(clip, units=None):
    p = clip.get('audio_alignment')
    if (not isinstance(p, dict) or p.get('version') not in (5, 6, 7, 8, 9, 10, 11, 12, 13) or
            p.get('model_revision') != {5: REVISION, 6: MIXED_REVISION, 7: CURRENT_REVISION,
                                      8: SPEECH_PAUSE_REVISION, 9: WORD_JOIN_REVISION,
                                      10: CURRENT_WORD_JOIN_REVISION, 11: CORROBORATED_WORD_JOIN_REVISION,
                                      12: BOUNDED_WORD_JOIN_REVISION,13:CONFIRMED_WORD_JOIN_REVISION}[p['version']] or
            not clip.get('audio_edges_checked') or not isinstance(p.get('speech_model'), str) or
            not isinstance(p.get('edges'), dict) or set(p['edges']) != {'opening', 'ending'}):
        return False
    if (not isinstance(clip.get('selection_text'), str) or
            p.get('text_sha256') != hashlib.sha256(clip['selection_text'].encode()).hexdigest()):
        return False
    if any(not number(p.get(k)) or not number(clip.get(k)) or abs(p[k]-clip[k]) >= .001 for k in ('start', 'end')):
        return False
    if (any(not number(p.get(k)) for k in ('first_word_start', 'last_word_end')) or
            not 0 <= p['start'] <= p['first_word_start'] < p['last_word_end'] <= p['end']):
        return False
    for name, opening in (('opening', True), ('ending', False)):
        e = p['edges'][name]
        if not isinstance(e, dict):
            return False
        if p['version'] in (6, 7, 8, 9, 10, 11, 12, 13) and e.get('method'):
            if not isinstance(e['method'], str):
                return False
            from verified_audio import METHODS, valid_ctc_evidence
            from timing import PAUSE_METHODS
            index = clip.get('unit_start' if opening else 'unit_end')
            if e['method'] in METHODS:
                if not valid_ctc_evidence(e) or e['opening'] != opening or e['unit'] != index:
                    return False
            elif (e['method'] not in PAUSE_METHODS or e.get('unit') != index or
                    any(not number(e.get(k)) for k in ('source_clock', 'cut')) or
                    not isinstance(e.get('source_sha256'), str) or len(e['source_sha256']) != 64 or
                    any(c not in '0123456789abcdef' for c in e['source_sha256'])):
                return False
            neighbour = e.get('neighbour_clock')
            if e['method'] in PAUSE_METHODS and (neighbour is not None and (not number(neighbour) or neighbour < 0) or
                    opening and (neighbour is None or not neighbour-.002 <= e['cut'] <= e['source_clock']+.002) or
                    not opening and (e['cut'] < e['source_clock']-.002 or
                                     neighbour is not None and e['cut'] > neighbour+.002)):
                return False
        elif (not valid_edge(e) or e['opening'] != opening or
              p['version'] == 5 and e.get('version', 1) != 1 or
              p['version'] == 6 and e.get('version', 1) > 2 or
              p['version'] == 7 and e.get('version') != 3 or
              p['version'] == 8 and e.get('version') not in (3,4) or
              p['version'] == 9 and e.get('version') not in (3,4,5) or
              p['version'] == 10 and e.get('version') not in (3,4,5,6) or
              p['version'] == 11 and e.get('version') not in (3,4,5,6,7) or
              p['version'] == 12 and e.get('version') not in (3,4,5,6,7,8) or
              p['version'] == 13 and e.get('version') not in (3,4,5,6,7,8,9)):
            return False
        if e['cut'] != p['start' if opening else 'end']:
            return False
        boundary = edge_clock(e, opening)
        if abs(p['first_word_start' if opening else 'last_word_end']-boundary) > .002:
            return False
    if all(e.get('method') for e in p['edges'].values()):
        return False
    if p['version']==8 and not any(e.get('version')==4 for e in p['edges'].values()):return False
    if p['version']==9 and not any(e.get('version')==5 for e in p['edges'].values()):return False
    if p['version']==10 and not any(e.get('version')==6 for e in p['edges'].values()):return False
    if p['version']==11 and not any(e.get('version')==7 for e in p['edges'].values()):return False
    if p['version']==12 and not any(e.get('version')==8 for e in p['edges'].values()):return False
    if p['version']==13 and not any(e.get('version')==9 for e in p['edges'].values()):return False
    if units is not None:
        from acoustic_boundaries import source_key
        first, last = clip.get('unit_start'), clip.get('unit_end')
        if (type(first) is not int or type(last) is not int or not 0 <= first <= last < len(units) or
                first != p.get('unit_start') or last != p.get('unit_end') or
                p.get('text_sha256') != hashlib.sha256(' '.join(u['text'] for u in units[first:last+1]).encode()).hexdigest()):
            return False
        for name, opening, index in (('opening', True, first), ('ending', False, last)):
            e = p['edges'][name]
            if e.get('method'):
                from timing import valid_pause_evidence
                from verified_audio import valid_ctc_evidence
                if not (valid_pause_evidence(e, units, index, opening) or valid_ctc_evidence(e, units, index, opening)):
                    return False
                continue
            try:
                expected = phrase(units, clip, opening,
                                  compact=e.get('phrase_policy') == COMPACT_PHRASE_POLICY)
            except (ValueError, KeyError, TypeError, IndexError):
                return False
            if (e.get('source_sha256') != source_key(units, index) or
                    e['source_clock'] != units[index]['start' if opening else 'end'] or
                    e['expected'] != expected):
                return False
    return True
