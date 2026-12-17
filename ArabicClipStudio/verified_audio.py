"""Retain a completed CTC edge when the other edge needs a different reader."""
import math

METHODS = frozenset({'arabic_alignment', 'arabic_alignment_consensus', 'arabic_alignment_quiet'})


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def ctc_evidence(result, units, index, opening):
    from acoustic_boundaries import source_key
    from timing import ALIGNMENT_REVISION
    evidence = {'method': 'arabic_alignment_quiet' if 'quiet_gap' in result else
                'arabic_alignment_consensus' if 'consensus' in result else 'arabic_alignment',
        'model_revision': ALIGNMENT_REVISION, 'unit': index, 'opening': opening,
        'source_clock': units[index]['start' if opening else 'end'], 'source_sha256': source_key(units, index),
        **{k: result[k] for k in ('cut', 'word_start', 'word_end', 'confidence', 'match')},
        **{k: result[k] for k in ('quiet_gap', 'consensus') if k in result}}
    if not valid_ctc_evidence(evidence, units, index, opening):
        raise ValueError('The completed Arabic edge lacks reusable source evidence.')
    return evidence


def valid_ctc_evidence(e, units=None, index=None, opening=None):
    from timing import ALIGNMENT_REVISION
    if (not isinstance(e, dict) or not isinstance(e.get('method'), str) or e['method'] not in METHODS or
            e.get('model_revision') != ALIGNMENT_REVISION or type(e.get('opening')) is not bool or
            type(e.get('unit')) is not int or e['unit'] < 0 or
            any(not finite(e.get(k)) for k in ('source_clock', 'cut', 'word_start', 'word_end', 'confidence', 'match')) or
            not 0 <= e['word_start'] < e['word_end'] or e['source_clock'] < 0 or e['cut'] < 0 or
            not .18 <= e['confidence'] <= 1 or not .55 <= e['match'] <= 1 or
            e['opening'] and e['cut'] > e['word_start']+.002 or
            not e['opening'] and e['cut'] < e['word_end']-.002):
        return False
    digest = e.get('source_sha256')
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        return False
    if e['method'] == 'arabic_alignment_consensus':
        from acoustic_boundaries import valid_consensus
        p = e.get('consensus')
        if (not valid_consensus(p) or p.get('opening') != e['opening'] or
                p.get('source_clock') != e['source_clock'] or p.get('source_sha256') != digest or
                abs(e['cut']-round(sum(r['cut'] for r in p['readings'])/2, 3)) >= .001 or
                any(abs(e[k]-p['readings'][-1][k]) >= .002 for k in ('word_start', 'word_end')) or
                e['match'] != 1 or e['confidence'] < .6):
            return False
    if e['method'] == 'arabic_alignment_quiet':
        from quiet_alignment import valid
        p = e.get('quiet_gap')
        if (not valid(p) or p.get('opening') != e['opening'] or p.get('source_sha256') != digest or
                p.get('source_clock') != e['source_clock'] or e['match'] != 1 or e['confidence'] < .8 or
                abs(e['cut']-p['cut']) >= .001 or
                abs(e['word_start']-p['right_start' if e['opening'] else 'left_start']) >= .002 or
                abs(e['word_end']-p['right_end' if e['opening'] else 'left_end']) >= .002):
            return False
    if units is not None:
        from acoustic_boundaries import source_key
        if (type(index) is not int or not 0 <= index < len(units) or e['unit'] != index or
                e['opening'] != opening or e['source_clock'] != units[index]['start' if opening else 'end'] or
                e['source_sha256'] != source_key(units, index)):
            return False
    return True
