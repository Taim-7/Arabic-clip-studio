"""Bounded word readings for explaining failed joins; no paths or model dumps."""
import math

MAX_READINGS=16

def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def public_observation(raw):
    if (not isinstance(raw, dict) or raw.get('version') != 1 or type(raw.get('opening')) is not bool or
            not finite(raw.get('source_clock')) or not 0 <= raw['source_clock'] <= 1e8):
        return None
    expected = raw.get('expected')
    if (not isinstance(expected, list) or not 3 <= len(expected) <= 4 or
            any(not isinstance(w, str) or not w.strip() or len(w) > 100 for w in expected)):
        return None
    result = {'version': 1, 'opening': raw['opening'], 'source_clock': raw['source_clock'],
              'expected': list(expected), 'readings': []}
    if raw.get('phrase_policy') == 'nearest_sufficient_v1':
        result['phrase_policy'] = raw['phrase_policy']
    readings = raw.get('readings')
    if not isinstance(readings, list):
        return None
    for r in readings[:MAX_READINGS]:
        if (not isinstance(r, dict) or r.get('kind') not in ('context', 'left', 'right') or
                not finite(r.get('window_start')) or not finite(r.get('window_end')) or
                not 0 <= r['window_start'] < r['window_end'] <= 1e8 or
                r['window_end']-r['window_start'] > 30.002 or not isinstance(r.get('words'), list)):
            continue
        words = []
        for w in r['words'][:32]:
            if (not isinstance(w, dict) or not isinstance(w.get('text'), str) or len(w['text']) > 100 or
                    any(not finite(w.get(k)) for k in ('start', 'end', 'probability', 'avg_logprob', 'no_speech_prob')) or
                    not r['window_start'] <= w['start'] <= w['end'] <= r['window_end']+.002 or
                    not 0 <= w['probability'] <= 1 or not -100 <= w['avg_logprob'] <= 0 or
                    not 0 <= w['no_speech_prob'] <= 1):
                continue
            words.append({k: w[k] for k in ('text', 'start', 'end', 'probability', 'avg_logprob', 'no_speech_prob')})
        reading={'kind':r['kind'],'window_start':r['window_start'],'window_end':r['window_end'],'words':words}
        if r.get('words_limited') is True or len(r['words'])>32:
            reading['words_limited']=True
        result['readings'].append(reading)
    if raw.get('readings_limited') is True or len(readings)>MAX_READINGS:
        result['readings_limited']=True
    if isinstance(raw.get('quiet_candidates'), list):
        result['quiet_candidates'] = [[a, b] for pair in raw['quiet_candidates'][:3]
            if isinstance(pair, (list, tuple)) and len(pair) == 2
            for a, b in [pair] if finite(a) and finite(b) and
            max(0, raw['source_clock']-4) <= a < b <= raw['source_clock']+4]
    if raw.get('pause_status') in ('gap','no_gap','detector_failed'):
        result['pause_status']=raw['pause_status']
    if raw.get('word_join_status') in ('verified', 'rejected'):
        result['word_join_status'] = raw['word_join_status']
    if raw.get('context_retry') in ('single_disagreement', 'join_confidence', 'join_neighbour', 'join_clock'):
        result['context_retry'] = raw['context_retry']
    pair = raw.get('context_pair')
    if (isinstance(pair, list) and len(pair) == 2 and
            all(type(i) is int for i in pair) and 0 <= pair[0] < pair[1] <= 2):
        result['context_pair'] = list(pair)
    if raw.get('word_join_check') in ('clock', 'neighbour', 'confidence', 'cropped_phrase', 'measurement', 'proof'):
        result['word_join_check'] = raw['word_join_check']
    if type(raw.get('word_join_candidate_version')) is int and raw['word_join_candidate_version'] in (7,8,9):
        result['word_join_candidate_version']=raw['word_join_candidate_version']
    if isinstance(raw.get('word_join_search'),list):
        result['word_join_search']=[{'cut':r['cut'],'check':r['check']} for r in raw['word_join_search'][:3]
            if isinstance(r,dict) and finite(r.get('cut')) and
            max(0,raw['source_clock']-.4)<=r['cut']<=raw['source_clock']+.4 and
            r.get('check') in ('verified','cropped_phrase','confidence','clock')]
    if raw.get('pause_detector')=='silero-v6-two-contexts-v1':
        result['pause_detector']=raw['pause_detector']
    if isinstance(raw.get('pause_candidates'),list):
        result['pause_candidates']=[[a,b] for pair in raw['pause_candidates'][:3]
            if isinstance(pair,(list,tuple)) and len(pair)==2
            for a,b in [pair] if finite(a) and finite(b) and
            max(0,raw['source_clock']-4)<=a<b<=raw['source_clock']+4]
    return result
