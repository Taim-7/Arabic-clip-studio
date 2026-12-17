"""Bounded acoustic measurements for diagnostics, without words or paths."""
import math


def public_observation(value):
    if not isinstance(value, dict):
        return {}
    result = {}
    for name in ('window_start', 'window_end', 'source_clock', 'word_start', 'word_end', 'join'):
        number = value.get(name)
        if type(number) in (int, float) and math.isfinite(number) and 0 <= number <= 1e8:
            result[name] = round(number, 4)
    delta = value.get('clock_delta')
    if type(delta) in (int, float) and math.isfinite(delta) and abs(delta) <= 1e8:
        result['clock_delta'] = round(delta, 4)
    for name in ('average_match', 'join_confidence'):
        number = value.get(name)
        if type(number) in (int, float) and math.isfinite(number) and 0 <= number <= 1:
            result[name] = round(number, 4)
    for name in ('target_unit', 'target_word', 'context_attempt'):
        number = value.get(name)
        if type(number) is int and 0 <= number <= (2 if name == 'context_attempt' else 10**9):
            result[name] = number
    anchors = value.get('anchors')
    if isinstance(anchors, list):
        shown = []
        for row in anchors[:7]:
            if not isinstance(row, dict) or row.get('role') not in ('selected', 'neighbour', 'anchor'):
                continue
            item = {'role': row['role']}
            if row.get('source_timing') in ('native','estimated'):
                item['source_timing'] = row['source_timing']
            for name in ('unit', 'word'):
                number = row.get(name)
                if type(number) is int and 0 <= number <= 10**9:
                    item[name] = number
            for name in ('score', 'match', 'minimum_letter', 'first_letters', 'last_letters'):
                number = row.get(name)
                if type(number) in (int, float) and math.isfinite(number) and 0 <= number <= 1:
                    item[name] = round(number, 4)
            shown.append(item)
        result['anchors'] = shown
    return result
