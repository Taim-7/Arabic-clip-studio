"""Check a real quiet cut when ASR assigns the pause to a neighbouring word.

Touching recogniser timestamps do not prove uninterrupted speech. A candidate
must have measured silence and fresh, unprompted readings of both cropped
sides. Exact whole-word character sequences must survive on both sides; no
edit distance, partial-token matching or invented word position is used.
"""
def text(rows):
    from speech_edges import canonical
    return ''.join(canonical(w.get('text', '')) for w in rows)


def matches(words, expected):
    """Find exact sequences, allowing whitespace to differ inside the phrase."""
    from speech_edges import canonical
    wanted = text(expected)
    if not wanted:
        return []
    found = []
    for first in range(len(words)):
        current = ''
        for last in range(first, min(len(words), first+12)):
            token = canonical(words[last].get('text', ''))
            if not token:
                break
            current += token
            if not wanted.startswith(current):
                break
            if current == wanted:
                found.append((first, last+1))
                break
    return found


def good_words(rows, start, end, corroborated=False, current=False):
    from speech_edges import canonical, number
    return (isinstance(rows, list) and 1 <= len(rows) <= 12 and
        all(isinstance(w, dict) and isinstance(w.get('text'), str) and canonical(w['text']) and
            all(number(w.get(k)) for k in ('start', 'end', 'probability', 'avg_logprob', 'no_speech_prob')) and
            start <= w['start'] < w['end'] <= end+.002 and (.65 if corroborated else .75) <= w['probability'] <= 1 and
            -.6 <= w['avg_logprob'] <= 0 and 0 <= w['no_speech_prob'] <= (1 if current else .3) for w in rows) and
        all(b['start'] >= a['end']-.002 for a, b in zip(rows, rows[1:])) and
        sum(w['probability'] for w in rows)/len(rows) >= (.8 if corroborated else .88))


def sides(reading, opening):
    return ((reading.get('outside', []), reading['phrase']) if opening else
            (reading['phrase'], reading.get('outside', [])))


def search_span(readings, opening):
    """Limit the search to the two adjacent words, within 400ms of their edge."""
    left = [r['neighbour'] if opening else r['phrase'][-1] for r in readings]
    right = [r['phrase'][0] if opening else r['neighbour'] for r in readings]
    low = max(max(w['start']+.08, w['end']-.4) for w in left)
    high = min(min(w['end']-.08, w['start']+.4) for w in right)
    return low, high


def inspect(reader, source, evidence, meta, pause_evidence=None):
    from media import quiet_intervals
    readings, opening = evidence['readings'], evidence['opening']
    current = evidence.get('version') in (3,4)
    for r in readings:
        left, right = sides(r, opening)
        if (len(r.get('outside', [])) < 3 or len(text(left)) < 10 or len(text(right)) < 10 or
                not good_words(left, r['window_start'], r['window_end'], current and opening, current) or
                not good_words(right, r['window_start'], r['window_end'], current and not opening, current)):
            raise ValueError('The quiet cut lacks complete speech on both sides.')
    if any(text(sides(readings[0], opening)[i]) != text(sides(readings[1], opening)[i]) for i in (0, 1)):
        raise ValueError('The independent readings disagree about the neighbouring phrase.')
    low, high = search_span(readings, opening)
    if not .12 <= high-low <= 2:
        raise ValueError('The complete boundary words lack a measurable quiet join.')
    if pause_evidence is not None:
        from speech_gaps import candidates
        gaps=candidates(pause_evidence,readings,opening,low,high)
    else:
        gaps = [(max(low, a), min(high, b)) for a, b in quiet_intervals(
            source, max(0, low-.1), min(meta['duration'], high+.1), meta)]
    gaps = [(a, b) for a, b in gaps if b-a >= .12]
    if reader.observation is not None:
        if pause_evidence is not None:
            reader.observation['pause_candidates']=gaps[:3]
            reader.observation['pause_status']='gap' if gaps else 'no_gap'
        else:
            reader.observation['quiet_candidates'] = gaps[:3]
    if not gaps:
        raise ValueError('No measured quiet join agrees with both speech readings.')
    # Do not select a convenient result from an unbounded set of alternatives.
    if len(gaps) > 3:
        raise ValueError('More than one quiet cut reproduced the edge speech.')
    passed = []
    for a, b in gaps:
        cut = round((a+b)/2, 3)
        trials = []
        for side, start, end in (('left', max(0, cut-10), cut),
                                 ('right', cut, min(meta['duration'], cut+10))):
            words = reader.read(source, start, end, meta)
            reader.observe(side, start, end, words)
            expected = sides(readings[0], opening)[0 if side == 'left' else 1]
            spans = [(x, y) for x, y in matches(words, expected) if
                     y == len(words)] if side == 'left' else [
                         (x, y) for x, y in matches(words, expected) if x == 0]
            if len(spans) != 1:
                break
            x, y = spans[0]
            trials.append({'side': side, 'window_start': start, 'window_end': end,
                           'phrase': words[x:y]})
        candidate = {**evidence, 'quiet_start': a, 'quiet_end': b, 'cut': cut,
                     'cut_readings': trials, 'join_method': 'isolated_speech_pause'
                        if pause_evidence is not None else 'isolated_speech'}
        if valid(candidate):
            passed.append(candidate)
    if len(passed) != 1:
        raise ValueError('More than one quiet cut reproduced the edge speech.' if passed else
                         'The speech on both sides did not survive the quiet cut.')
    return passed[0]


def valid(e):
    """Additional evidence for a cut inside a coarse ASR timestamp span."""
    from speech_edges import number
    if (not isinstance(e, dict) or e.get('version') not in (2,3,4) or
            e.get('join_method') not in ('isolated_speech','isolated_speech_pause') or
            (e.get('version')==4)!=(e.get('join_method')=='isolated_speech_pause')):
        return False
    readings, trials = e.get('readings'), e.get('cut_readings')
    if (not isinstance(readings, list) or len(readings) != 2 or
            not isinstance(trials, list) or len(trials) != 2 or
            any(not number(e.get(k)) for k in ('quiet_start', 'quiet_end', 'cut')) or
            not .12-.000001 <= e['quiet_end']-e['quiet_start'] <= 2 or
            not e['quiet_start']+.02 <= e['cut'] <= e['quiet_end']-.02):
        return False
    try:
        low, high = search_span(readings, e['opening'])
        if not low-.000001 <= e['quiet_start'] < e['quiet_end'] <= high+.000001:
            return False
        for r in readings:
            left, right = sides(r, e['opening'])
            if (len(r.get('outside', [])) < 3 or len(text(left)) < 10 or len(text(right)) < 10 or
                    not good_words(left, r['window_start'], r['window_end'], e['version'] in (3,4) and e['opening'], e['version'] in (3,4)) or
                    not good_words(right, r['window_start'], r['window_end'], e['version'] in (3,4) and not e['opening'], e['version'] in (3,4)) or
                    r['outside'][-1 if e['opening'] else 0] != r['neighbour']):
                return False
        for i, (side, trial) in enumerate(zip(('left', 'right'), trials)):
            if (not isinstance(trial, dict) or trial.get('side') != side or
                    any(not number(trial.get(k)) for k in ('window_start', 'window_end')) or
                    not .2 < trial['window_end']-trial['window_start'] <= 10.001 or
                    abs(trial['window_end' if side == 'left' else 'window_start']-e['cut']) > .001 or
                    not good_words(trial.get('phrase'), trial['window_start'], trial['window_end'], e['version'] in (3,4), e['version'] in (3,4))):
                return False
            chosen = trial['phrase']
            for r in readings:
                expected = sides(r, e['opening'])[i]
                if text(chosen) != text(expected):
                    return False
                # The phrase end away from the cut remains a stable anchor.
                if side == 'left':
                    if (abs(chosen[0]['start']-expected[0]['start']) > .2 or
                            abs(chosen[-1]['end']-expected[-1]['end']) > .45 or
                            chosen[-1]['start'] > e['quiet_start']-.05):
                        return False
                elif (abs(chosen[-1]['end']-expected[-1]['end']) > .2 or
                      abs(chosen[0]['start']-expected[0]['start']) > .45 or
                      chosen[0]['end'] < e['quiet_end']+.05):
                    return False
        return True
    except (KeyError, TypeError, IndexError, ValueError):
        return False
