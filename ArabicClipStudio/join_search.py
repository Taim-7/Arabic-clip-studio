"""At most three measured cuts; every passing cut needs both exact crops.

The search stays inside the original 50ms envelope. It neither relaxes word
scores nor changes source text. Failed alternatives never count as proof.
"""
import copy

import word_joins

RETRY_CHECKS = frozenset({'cropped_phrase', 'confidence', 'clock'})


def proposal_indices(measurement):
    """Choose separated waveform valleys before reading any proposed cut."""
    from speech_edges import number
    values = measurement.get('rms')
    if (not isinstance(values, list) or not 1 <= len(values) <= 51 or
            any(not number(v) or v < 0 for v in values) or
            any(not number(measurement.get(k)) for k in ('allowed_start', 'allowed_end', 'scan_start', 'step')) or
            measurement['step'] != .001):
        word_joins.fail('measurement')
    centre = (measurement['allowed_start']+measurement['allowed_end'])/2
    clock = lambda i: measurement['scan_start']+i*.001
    best = min(range(len(values)), key=lambda i: (values[i], abs(clock(i)-centre)))
    result = [best]
    # The middle third checks whether a low-energy point near one side
    # clipped a phoneme. A third separated valley is the final alternative.
    middle = [i for i in range(len(values)) if
              abs(clock(i)-centre) <= (measurement['allowed_end']-measurement['allowed_start'])/6 and
              abs(i-best) >= 8]
    if middle:
        result.append(min(middle, key=lambda i: (values[i], abs(clock(i)-centre))))
    remaining = [i for i in range(len(values)) if all(abs(i-prior) >= 8 for prior in result)]
    if remaining:
        result.append(min(remaining, key=lambda i: (values[i], -min(abs(i-prior) for prior in result), abs(clock(i)-centre))))
    return result


def prepared(evidence):
    base = {**evidence, 'version': 6}
    try:
        span = word_joins.prepare(base)
    except ValueError as error:
        if word_joins.failure_code(error) != 'neighbour':
            raise
        base['version'] = 7
        span = word_joins.prepare(base)
    return base, span


def inspect(reader, source, evidence, meta, previous=None):
    from isolated_speech import matches
    base, span = prepared(evidence)
    measured = (copy.deepcopy(previous.word_join_measurement) if previous is not None and
                hasattr(previous,'word_join_measurement') else
                word_joins.measure(source, span['low'], span['high'], meta))
    plan = proposal_indices(measured)
    if len(plan) < 2:
        word_joins.fail('measurement')
    attempts = []
    if previous is not None:
        check=word_joins.failure_code(previous)
        if (check not in RETRY_CHECKS or measured.get('selected_index')!=plan[0] or
                measured.get('cut')!=round(measured['scan_start']+plan[0]*.001,3)):
            word_joins.fail('proof')
        attempts.append({'cut':measured['cut'],'check':check})
    if reader.observation is not None:
        reader.observation['word_join_candidate_version'] = 8
        reader.observation['word_join_search'] = attempts
    for index in plan[len(attempts):]:
        cut = round(measured['scan_start']+index*.001, 3)
        waveform = {**measured, 'selected_index': index, 'cut': cut}
        trials = []
        reason = None
        for side, start, end in (('left', max(0, cut-10), cut),
                                 ('right', cut, min(meta['duration'], cut+10))):
            words = reader.read(source, start, end, meta)
            reader.observe(side, start, end, words)
            found = [(a, b) for a, b in matches(words, span[side]) if
                     b == len(words)] if side == 'left' else [
                         (a, b) for a, b in matches(words, span[side]) if a == 0]
            if len(found) != 1:
                reason = 'cropped_phrase'
                break
            a, b = found[0]
            trials.append({'side': side, 'window_start': start, 'window_end': end, 'phrase': words[a:b]})
        candidate = {k: copy.deepcopy(v) for k, v in base.items()
                     if k not in ('quiet_start', 'quiet_end', 'pause_evidence')}
        candidate.update(join_method='cropped_word_join', cut=cut, waveform=waveform, cut_readings=trials)
        if reason is None:
            reason = word_joins.check(candidate, allowed_indices=plan)
        attempts.append({'cut': cut, 'check': reason or 'verified'})
        if reason is None:
            if index == plan[0]:
                # The ordinary global minimum still uses its original proof.
                return candidate
            return {**candidate, 'version': 8, 'base_version': base['version'],
                    'attempts': copy.deepcopy(attempts)}
        if reason not in RETRY_CHECKS:
            word_joins.fail(reason)
    word_joins.fail(attempts[-1]['check'])


def valid(evidence):
    try:
        if (not isinstance(evidence, dict) or evidence.get('version') != 8 or
                type(evidence.get('base_version')) is not int or evidence['base_version'] not in (6, 7)):
            return False
        measurement = evidence.get('waveform')
        if not isinstance(measurement, dict):
            return False
        plan = proposal_indices(measurement)
        attempts = evidence.get('attempts')
        if not isinstance(attempts, list) or not 2 <= len(attempts) <= len(plan) <= 3:
            return False
        from speech_edges import number
        for i, attempt in enumerate(attempts):
            if (not isinstance(attempt, dict) or set(attempt) != {'cut', 'check'} or
                    not number(attempt.get('cut')) or
                    attempt['cut'] != round(measurement['scan_start']+plan[i]*.001, 3) or
                    (attempt.get('check') != 'verified' if i == len(attempts)-1
                     else attempt.get('check') not in RETRY_CHECKS)):
                return False
        if measurement.get('selected_index') != plan[len(attempts)-1] or evidence.get('cut') != attempts[-1]['cut']:
            return False
        base = {k: v for k, v in evidence.items() if k not in ('base_version', 'attempts')}
        base['version'] = evidence['base_version']
        return word_joins.check(base, allowed_indices=plan) is None
    except (ValueError, KeyError, TypeError, IndexError, OverflowError):
        return False
