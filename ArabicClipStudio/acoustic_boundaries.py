"""Independent CTC word boundaries and agreement between two context windows.

This path verifies the selected word and an observed word divider. It does not
require a spelling-perfect subtitle for speech OUTSIDE the selected passage.
It never replaces the meaning review or accepts a forced path on its own.
"""
import hashlib
import json
import math

MAX_DIVIDER_GAP = 1.0


def independent_words(probabilities, words, spans, vocab, step=.02):
    """Locate exact whole words in a reading made without the source target."""
    events, previous = [], None
    for frame, label in enumerate(probabilities.argmax(axis=1)):
        label = int(label)
        if label == previous and label and events:
            events[-1]['end'] = frame+1
            events[-1]['score'] = max(events[-1]['score'], float(probabilities[frame, label]))
        elif label:
            events.append({'label': label, 'start': frame, 'end': frame+1,
                           'score': float(probabilities[frame, label])})
        previous = label
    chunks, letters = [], []
    for event in events:
        if event['label'] == vocab['|']:
            if letters:
                chunks.append({'letters': letters, 'after': []})
                letters = []
            if chunks:
                chunks[-1]['after'].append(event)
        else:
            letters.append(event)
    if letters:
        chunks.append({'letters': letters, 'after': []})

    def boundary(left, right):
        separators = left['after']
        if not separators:
            return None
        peak = max(separators, key=lambda e: e['score'])
        # The independent separator's highest-probability emission, not a
        # guessed midpoint of recogniser times, supplies the candidate clock.
        frames = range(peak['start'], peak['end'])
        frame = max(frames, key=lambda f: float(probabilities[f, vocab['|']]))
        return {'cut': (frame+.5)*step, 'confidence': float(probabilities[frame, vocab['|']]),
                'low': left['letters'][-1]['end']*step,
                'high': right['letters'][0]['start']*step}

    result = []
    for word, (start, end) in zip(words, spans):
        wanted = [vocab[c] for c in word]
        matches = []
        for number, chunk in enumerate(chunks):
            row = chunk['letters']
            if ([e['label'] for e in row] != wanted or
                    abs(row[0]['start']*step-start) > .041 or
                    abs(row[-1]['end']*step-end) > .041):
                continue
            scores = [e['score'] for e in row]
            matches.append({'start': row[0]['start']*step, 'end': row[-1]['end']*step,
                'score': math.exp(sum(math.log(max(s, 1e-30)) for s in scores)/len(scores)),
                'minimum_letter': min(scores),
                'opening': boundary(chunks[number-1], chunk) if number else None,
                'ending': boundary(chunk, chunks[number+1]) if number+1 < len(chunks) else None})
        result.append(matches[0] if len(matches) == 1 else None)
    return result


def source_key(units, index):
    rows = [[i, u['start'], u['end'], u['text'], u.get('_word_times', [])]
            for i, u in enumerate(units[max(0, index-8):index+9], max(0, index-8))]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def proposal(result, group, selected, opening, window_start, window_end, source_clock):
    readings = result.get('independent_words')
    if not isinstance(readings, list) or len(readings) != len(group) or not readings[selected]:
        return None
    word = readings[selected]
    divider = word.get('opening' if opening else 'ending')
    edge = word['start' if opening else 'end']
    if (result['matches'][selected] != 1 or result['scores'][selected] < .8 or
            min(result['character_scores'][selected]) < .5 or word['score'] < .8 or
            word['minimum_letter'] < .5 or abs(edge-source_clock) > 1 or not divider or
            divider['confidence'] < .6 or not .06-.001 <= divider['high']-divider['low'] <= MAX_DIVIDER_GAP or
            not divider['low']+.019 <= divider['cut'] <= divider['high']-.019):
        return None
    anchors = []
    for i in range(max(0, selected-3), min(len(group), selected+4)):
        if i == selected or not readings[i] or result['matches'][i] != 1:
            continue
        found = readings[i]
        if found['score'] < .6 or found['minimum_letter'] < .2:
            continue
        anchors.append({'unit': group[i]['unit'], 'word': group[i]['position'],
            'role': 'left' if i < selected else 'right',
            'text_sha256': hashlib.sha256(group[i]['text'].encode()).hexdigest(),
            'start': found['start'], 'end': found['end'], 'score': found['score'], 'match': 1.})
    if {a['role'] for a in anchors} != {'left', 'right'}:
        return None
    return {'window_start': window_start, 'window_end': window_end,
            'word_start': word['start'], 'word_end': word['end'], 'word_confidence': word['score'],
            'minimum_letter': word['minimum_letter'], 'word_match': 1.,
            'cut': divider['cut'], 'divider_confidence': divider['confidence'],
            'gap_low': divider['low'], 'gap_high': divider['high'], 'anchors': anchors}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def valid_consensus(evidence):
    """Validate the stronger evidence required by this separate repair path."""
    if not isinstance(evidence, dict) or evidence.get('version') != 1:
        return False
    if type(evidence.get('opening')) is not bool or not _number(evidence.get('source_clock')):
        return False
    readings = evidence.get('readings')
    if not isinstance(readings, list) or len(readings) != 2:
        return False
    chosen = evidence.get('anchors')
    if (not isinstance(chosen, list) or len(chosen) != 2 or
            {a.get('role') for a in chosen if isinstance(a, dict)} != {'left', 'right'}):
        return False
    names = ('window_start', 'window_end', 'word_start', 'word_end', 'word_confidence',
             'minimum_letter', 'word_match', 'cut', 'divider_confidence', 'gap_low', 'gap_high')
    for row in readings:
        if not isinstance(row, dict) or any(not _number(row.get(k)) for k in names):
            return False
        if (not 0 <= row['window_start'] < row['word_start'] < row['word_end'] < row['window_end'] or
                row['window_end']-row['window_start'] > 45 or
                not .8 <= row['word_confidence'] <= 1 or not .5 <= row['minimum_letter'] <= 1 or
                row['word_match'] != 1 or not .6 <= row['divider_confidence'] <= 1 or
                not .06-.001 <= row['gap_high']-row['gap_low'] <= MAX_DIVIDER_GAP or
                not row['gap_low']+.019 <= row['cut'] <= row['gap_high']-.019):
            return False
        if (evidence['opening'] and abs(row['gap_high']-row['word_start']) > .002 or
                not evidence['opening'] and abs(row['gap_low']-row['word_end']) > .002 or
                abs(row['word_start' if evidence['opening'] else 'word_end']-evidence['source_clock']) > 1):
            return False
        anchors = row.get('anchors')
        if not isinstance(anchors, list) or not 2 <= len(anchors) <= 6:
            return False
        for anchor in chosen:
            found = [a for a in anchors if isinstance(a, dict) and all(a.get(k) == anchor.get(k)
                     for k in ('unit', 'word', 'role', 'text_sha256'))]
            if len(found) != 1:
                return False
            a = found[0]
            if (type(a.get('unit')) is not int or type(a.get('word')) is not int or
                    not isinstance(a.get('text_sha256'), str) or len(a['text_sha256']) != 64 or
                    any(not _number(a.get(k)) for k in ('start', 'end', 'score', 'match')) or
                    not row['window_start'] <= a['start'] < a['end'] <= row['window_end'] or
                    not .6 <= a['score'] <= 1 or a['match'] != 1 or
                    a['role'] == 'left' and a['end'] > row['word_start'] or
                    a['role'] == 'right' and a['start'] < row['word_end']):
                return False
    left, right = readings
    if (max(abs(left[k]-right[k]) for k in ('window_start', 'window_end')) < 1 or
            any(abs(left[k]-right[k]) > .041 for k in ('word_start', 'word_end', 'cut'))):
        return False
    for anchor in chosen:
        pair = [next(a for a in row['anchors'] if all(a.get(k) == anchor.get(k)
                for k in ('unit', 'word', 'role', 'text_sha256'))) for row in readings]
        if any(abs(pair[0][k]-pair[1][k]) > .081 for k in ('start', 'end')):
            return False
    return True


def agree(readings, units, index, opening):
    if len(readings) != 2:
        return None
    common = [a for a in readings[0]['anchors'] if any(all(a[k] == b[k] for k in
              ('unit', 'word', 'role', 'text_sha256')) for b in readings[1]['anchors'])]
    if {a['role'] for a in common} != {'left', 'right'}:
        return None
    anchors = [max((a for a in common if a['role'] == role), key=lambda a: a['score'])
               for role in ('left', 'right')]
    evidence = {'version': 1, 'opening': opening,
                'source_clock': units[index]['start' if opening else 'end'],
                'source_sha256': source_key(units, index), 'readings': readings,
                'anchors': [{k: a[k] for k in ('unit', 'word', 'role', 'text_sha256')} for a in anchors]}
    if not valid_consensus(evidence):
        return None
    row = readings[-1]
    cut = round(sum(r['cut'] for r in readings)/2, 3)
    if not all(r['gap_low']+.019 <= cut <= r['gap_high']-.019 for r in readings):
        return None
    confidence = min([r['word_confidence'] for r in readings]+[r['divider_confidence'] for r in readings]+[
        a['score'] for r in readings for a in r['anchors'] if any(a['unit'] == b['unit'] and a['word'] == b['word']
                                                             for b in anchors)])
    return {'cut': cut, 'word_start': row['word_start'], 'word_end': row['word_end'],
            'confidence': confidence, 'match': 1., 'consensus': evidence}
