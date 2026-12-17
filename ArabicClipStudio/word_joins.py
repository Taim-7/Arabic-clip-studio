"""Verify a word join in continuous speech without calling it silence.

Two unprompted context readings constrain one measured waveform candidate.
Fresh readings of both cropped sides then have to retain the complete words.
The waveform minimum proposes a cut; it never grants speech approval.
"""
import math
from pathlib import Path
import subprocess


MESSAGES = {
    'clock': 'The continuous-speech readings disagree about the word clocks.',
    'neighbour': 'The continuous-speech readings disagree about the outside phrase.',
    'confidence': 'The continuous-speech words need stronger independent readings.',
    'cropped_phrase': 'The complete words did not survive the continuous-speech cut.',
    'measurement': 'No measured waveform candidate fits the independent word clocks.',
    'proof': 'The continuous-speech join proof is incomplete.',
}


def failure_code(error):
    return next((code for code, message in MESSAGES.items() if str(error) == message), 'proof')


def fail(code):
    raise ValueError(MESSAGES[code])


def good(rows, start, end, selected=True, cropped=False, provisional_outside=False, provisional_selected=False):
    from isolated_speech import good_words
    provisional=provisional_outside and not selected and not cropped
    selected_proposal=provisional_selected and selected and not cropped
    return (good_words(rows, start, end, current=True) and
            min(w['probability'] for w in rows) >= (.75 if provisional or selected_proposal else .85 if cropped else .9 if selected else .85) and
            sum(w['probability'] for w in rows)/len(rows) >= (.88 if provisional or selected_proposal else .92 if cropped and selected else .94 if selected else .9) and
            all(w['avg_logprob'] >= -.35 for w in rows))


def prepare(evidence):
    """Return the two stable phrases and a bounded 50ms search envelope."""
    from isolated_speech import text
    from speech_edges import canonical, number, COMPACT_PHRASE_POLICY
    if (not isinstance(evidence, dict) or type(evidence.get('opening')) is not bool or
            not number(evidence.get('source_clock')) or evidence['source_clock'] < 0):
        fail('proof')
    expected, readings = evidence.get('expected'), evidence.get('readings')
    if 'phrase_policy' in evidence and evidence['phrase_policy'] != COMPACT_PHRASE_POLICY:
        fail('proof')
    if (not isinstance(expected, list) or not 3 <= len(expected) <= 4 or
            not isinstance(readings, list) or len(readings) != 2):
        fail('proof')
    for word in expected:
        if (not isinstance(word, dict) or type(word.get('unit')) is not int or
                type(word.get('word')) is not int or min(word['unit'], word['word']) < 0 or
                not isinstance(word.get('text'), str) or not canonical(word['text'])):
            fail('proof')
    if len(text(expected)) < 10:
        fail('proof')
    opening = evidence['opening']
    current = evidence.get('version') in (6,7,9)
    corroborated = evidence.get('version') in (7,9)
    provisional_selected=evidence.get('version')==9
    for reading in readings:
        if (not isinstance(reading, dict) or
                any(not number(reading.get(k)) for k in ('window_start', 'window_end')) or
                not 0 <= reading['window_start'] < reading['window_end'] or
                not .2 < reading['window_end']-reading['window_start'] <= 30):
            fail('proof')
        selected = reading.get('phrase')
        if not good(selected, reading['window_start'], reading['window_end'],provisional_selected=provisional_selected):
            fail('confidence')
        if len(selected) < 2 or text(selected) != text(expected):
            fail('cropped_phrase')
        outside = reading.get('outside')
        if (not isinstance(outside, list) or len(outside) < 2 or
                outside[-1 if opening else 0] != reading.get('neighbour')):
            fail('neighbour')
    if max(abs(readings[0][k]-readings[1][k]) for k in ('window_start', 'window_end')) < 1:
        fail('proof')
    # Distant context words can vary; the adjacent whole phrase cannot.
    neighbours = None
    for count in (4, 3, 2):
        pairs = [r['outside'][-count:] if opening else r['outside'][:count] for r in readings]
        if (all(len(p) == count for p in pairs) and text(pairs[0]) == text(pairs[1]) and
                len(text(pairs[0])) >= 5 and all(good(p, r['window_start'], r['window_end'], False,
                                                   provisional_outside=corroborated)
                                               for p, r in zip(pairs, readings))):
            neighbours = pairs
            break
    if neighbours is None:
        fail('neighbour')
    selected = [r['phrase'] for r in readings]
    if current:
        # Only the clock at the proposed cut constrains the cut. Internal
        # word divisions may shift with ASR tokenisation and window offsets.
        for i, field, tolerance in ((0 if opening else -1, 'start' if opening else 'end', .040001),
                                     (-1 if opening else 0, 'end' if opening else 'start', .120001)):
            if abs(selected[0][i][field]-selected[1][i][field]) > tolerance:
                fail('clock')
    else:
        for a, b in zip(selected[0][::len(selected[0])-1], selected[1][::len(selected[1])-1]):
            if any(abs(a[k]-b[k]) > .040001 for k in ('start', 'end')):
                fail('clock')
    # Only the outside word's edge at the cut may own up to 120ms of ASR padding.
    for i in (0, -1):
        for field in ('start', 'end'):
            near = i == (-1 if opening else 0) and field == ('end' if opening else 'start')
            if current and not near and (i, field) != ((0, 'start') if opening else (-1, 'end')):
                continue
            if abs(neighbours[0][i][field]-neighbours[1][i][field]) > (.120001 if near else .080001 if current else .040001):
                fail('clock')
    boundaries = [r['phrase'][0 if opening else -1] for r in readings]
    if any(abs(w['start' if opening else 'end']-evidence['source_clock']) > .3 for w in boundaries):
        fail('clock')
    left = [p[-1] for p in neighbours] if opening else [p[-1] for p in selected]
    right = [p[0] for p in selected] if opening else [p[0] for p in neighbours]
    last_left, first_right = max(w['end'] for w in left), min(w['start'] for w in right)
    if not -.020001 <= first_right-last_left <= .2:
        fail('clock')
    centre = (last_left+first_right)/2
    low, high = max(0, last_left-.02, centre-.025), min(first_right+.02, centre+.025)
    if not .001 <= high-low <= .050001:
        fail('measurement')
    return {'low': low, 'high': high, 'left': neighbours[0] if opening else selected[0],
            'right': selected[0] if opening else neighbours[0]}


def measure(source, low, high, meta):
    """Measure all real channels, retaining a compact auditable RMS scan."""
    import numpy as np
    from common import tool
    from speech_edges import number
    channels = meta.get('audio_channels', 1)
    if (type(channels) is not int or not 1 <= channels <= 8 or
            type(meta.get('audio_index')) is not int or meta['audio_index'] < 0 or
            not number(meta.get('duration')) or not number(meta.get('timeline_origin', 0)) or
            not number(low) or not number(high) or
            not 0 <= low < high <= meta['duration'] or high-low > .050001):
        fail('measurement')
    start, end = max(0, low-.12), min(meta['duration'], high+.12)
    proc = subprocess.run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-copyts', '-ss', str(start),
        '-i', str(Path(source).resolve()), '-map', f"0:{meta['audio_index']}", '-vn', '-t', str(end-start),
        '-af', f"asetpts=PTS-({meta.get('timeline_origin', 0)+start})/TB,aresample=16000:async=1:first_pts=0",
        '-ar', '16000', '-ac', str(channels), '-f', 'f32le', 'pipe:1'], capture_output=True, timeout=30)
    if proc.returncode or not proc.stdout or len(proc.stdout) % (4*channels):
        fail('measurement')
    samples = np.frombuffer(proc.stdout, dtype='<f4').reshape(-1, channels)
    if (not len(samples) or len(samples) > math.ceil((end-start)*16000)+512 or
            not np.isfinite(samples).all() or float(np.max(np.abs(samples))) < 1e-6):
        fail('measurement')
    scan_start = math.ceil(low*1000-1e-7)/1000
    count = math.floor((high-scan_start)*1000+1e-7)+1
    values = []
    for i in range(count):
        cut = scan_start+i*.001
        first, last = round((cut-start)*16000)-40, round((cut-start)*16000)+40
        if first < 0 or last > len(samples):
            fail('measurement')
        # Opposite-phase stereo is never mixed into apparent silence.
        values.append(float(np.sqrt(np.max(np.mean(samples[first:last].astype('float64')**2, axis=0)))))
    if not values or not all(math.isfinite(v) for v in values):
        fail('measurement')
    centre = (low+high)/2
    chosen = min(range(count), key=lambda i: (values[i], abs(scan_start+i*.001-centre)))
    return {'version': 1, 'sample_rate': 16000, 'audio_channels': channels,
            'allowed_start': low, 'allowed_end': high, 'scan_start': scan_start, 'step': .001,
            'rms': values, 'selected_index': chosen, 'cut': round(scan_start+chosen*.001, 3)}


def inspect(reader, source, evidence, meta):
    from isolated_speech import matches
    evidence = {**evidence, 'version': 6}
    try:
        span = prepare(evidence)
    except ValueError as error:
        if failure_code(error)!='neighbour':raise
        # A weaker outside context word can propose a cut, never approve it.
        # Both fresh cropped readings below still need exact whole phrases,
        # the stronger cropped scores, matching clocks and measured audio.
        evidence={**evidence,'version':7}
        if reader.observation is not None:
            reader.observation['word_join_candidate_version']=7
        span=prepare(evidence)
    measurement = measure(source, span['low'], span['high'], meta)
    try:
        return _cropped_candidate(reader,source,evidence,meta,span,measurement)
    except ValueError as error:
        error.word_join_measurement=measurement
        raise


def _cropped_candidate(reader,source,evidence,meta,span,measurement):
    from isolated_speech import matches
    cut = measurement['cut']
    if reader.progress:
        reader.progress('Verifying the complete words on both sides of the cut', 97)
    trials = []
    for side, start, end in (('left', max(0, cut-10), cut), ('right', cut, min(meta['duration'], cut+10))):
        words = reader.read(source, start, end, meta)
        reader.observe(side, start, end, words)
        found = [(a, b) for a, b in matches(words, span[side]) if
                 (b == len(words) if side == 'left' else a == 0)]
        if len(found) != 1:
            fail('cropped_phrase')
        a, b = found[0]
        trials.append({'side': side, 'window_start': start, 'window_end': end, 'phrase': words[a:b]})
    candidate = {k: v for k, v in evidence.items() if k not in ('quiet_start', 'quiet_end', 'pause_evidence')}
    candidate.update(version=evidence['version'], join_method='cropped_word_join', cut=cut,
                     waveform=measurement, cut_readings=trials)
    reason = check(candidate)
    if reason:
        fail(reason)
    return candidate


def check(e, allowed_indices=None):
    """Return a bounded failed check, retaining the strict legacy contract."""
    from isolated_speech import text
    from speech_edges import number
    if (not isinstance(e, dict) or e.get('version') not in (5, 6, 7, 9) or e.get('join_method') != 'cropped_word_join' or
            any(k in e for k in ('quiet_start', 'quiet_end', 'pause_evidence')) or not number(e.get('cut'))):
        return 'proof'
    current = e['version'] in (6,7,9)
    confirmed=e['version']==9
    if confirmed:
        from corroborated_join import POLICY
        if e.get('context_proposal_policy')!=POLICY:return 'proof'
    elif 'context_proposal_policy' in e or 'confirmation' in e:return 'proof'
    digest = e.get('source_sha256')
    if (not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)):
        return 'proof'
    try:
        span = prepare(e)
        m = e.get('waveform')
        if (not isinstance(m, dict) or m.get('version') != 1 or m.get('sample_rate') != 16000 or
                type(m.get('audio_channels')) is not int or not 1 <= m['audio_channels'] <= 8 or
                any(not number(m.get(k)) for k in ('allowed_start', 'allowed_end', 'scan_start', 'step', 'cut')) or
                m['step'] != .001 or abs(m['allowed_start']-span['low']) > 1e-7 or
                abs(m['allowed_end']-span['high']) > 1e-7 or m['cut'] != e['cut'] or
                abs(m['scan_start']-math.ceil(span['low']*1000-1e-7)/1000) > 1e-7):
            return 'measurement'
        rms, index = m.get('rms'), m.get('selected_index')
        count = math.floor((span['high']-m['scan_start'])*1000+1e-7)+1
        if (not isinstance(rms, list) or len(rms) != count or not 1 <= len(rms) <= 51 or
                any(not number(v) or v < 0 for v in rms) or type(index) is not int or
                not 0 <= index < len(rms) or not span['low']-1e-7 <= e['cut'] <= span['high']+1e-7 or
                abs(e['cut']-(m['scan_start']+index*.001)) > 1e-7):
            return 'measurement'
        centre = (span['low']+span['high'])/2
        if (index not in allowed_indices if allowed_indices is not None else
                index != min(range(len(rms)), key=lambda i: (rms[i], abs(m['scan_start']+i*.001-centre)))):
            return 'measurement'
        trials = e.get('cut_readings')
        if not isinstance(trials, list) or len(trials) != 2:
            return 'proof'
        for i, side in enumerate(('left', 'right')):
            trial, selected_side = trials[i], (side == 'right') == e['opening']
            if (not isinstance(trial, dict) or trial.get('side') != side or
                    any(not number(trial.get(k)) for k in ('window_start', 'window_end')) or
                    not 0 <= trial['window_start'] < trial['window_end'] or
                    not .2 < trial['window_end']-trial['window_start'] <= 10.001 or
                    abs(trial['window_end' if side == 'left' else 'window_start']-e['cut']) > 1e-7):
                return 'proof'
            if not good(trial.get('phrase'), trial['window_start'], trial['window_end'], selected_side,
                        cropped=current and not (confirmed and selected_side)):
                return 'confidence'
            if len(trial['phrase']) < 2 or text(trial['phrase']) != text(span[side]):
                return 'cropped_phrase'
            chosen = trial['phrase']
            for reading in e['readings']:
                # Match the same whole adjacent phrase even when a farther
                # outside word differed between the context reads.
                expected = reading['phrase'] if selected_side else (
                    reading['outside'][-len(span[side]):] if e['opening'] else reading['outside'][:len(span[side])])
                if text(expected) != text(chosen):
                    return 'cropped_phrase'
                if current:
                    # Compare the outer phrase anchors, not divisions inside
                    # a complete word or between its ASR tokens. The two full
                    # context reads remain subject to the tight cut clock.
                    for j, field, tolerance in ((0 if side == 'left' else -1,
                                                 'start' if side == 'left' else 'end', .080001),
                                                (-1 if side == 'left' else 0,
                                                 'end' if side == 'left' else 'start', .120001)):
                        if abs(chosen[j][field]-expected[j][field]) > tolerance:
                            return 'clock'
                    continue
                for j in (0, -1):
                    for field in ('start', 'end'):
                        near = j == (-1 if side == 'left' else 0) and field == ('end' if side == 'left' else 'start')
                        tolerance = .120001 if near and not selected_side else .040001
                        if abs(chosen[j][field]-expected[j][field]) > tolerance:
                            return 'clock'
        if confirmed:
            from corroborated_join import valid_confirmation
            if not valid_confirmation(e,span):return 'confidence'
        return None
    except ValueError as error:
        return failure_code(error)
    except (KeyError, TypeError, IndexError, OverflowError):
        return 'proof'


def valid(e):
    return check(e) is None
