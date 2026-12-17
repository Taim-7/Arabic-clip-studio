"""Unapproved lecture alternatives with a stable source layout.

Overlapping search results are alternatives, not conflicting accepted clips.
They receive isolated ownership for review; only disjoint, fully checked cuts
are committed. No word, source clock or approval is created here.
"""
import copy

from passages import apply_structure


PROTOCOL = 'independent_source_v1'
FIELDS = ('first', 'last', 'kind', 'question_end')
SOURCE_FIELDS = ('id', 'text', 'start', 'end', 'segment_start', 'segment_end',
                 '_source_first', '_source_last', '_word_times', 'precise')


def unique(spans):
    result = []
    seen = set()
    for span in spans:
        # Preserve discovery order. It is not a semantic preference for a
        # shorter, wider, later or higher-scoring version of the same point.
        item = {name: span[name] for name in FIELDS}
        identity = tuple(item[name] for name in FIELDS)
        if identity not in seen:
            seen.add(identity)
            result.append(item)
    return result


def primary(spans):
    """A provisional non-overlapping map; all alternatives remain available."""
    result = []
    for span in unique(spans):
        if not any(span['first'] <= p['last'] and p['first'] <= span['last'] for p in result):
            result.append(span)
    return sorted(result, key=lambda s: (s['first'], s['last']))


def packing_edges(atomic, spans, existing=()):
    edges = set(existing)
    for span in unique(spans):
        # Validate each alternative independently; apply_structure normally
        # rejects overlap, which is permitted only between these drafts.
        apply_structure(copy.deepcopy(atomic), {'spans': [span]})
        edges.update((span['first'], span['last']+1))
        if span['question_end'] >= 0:
            edges.add(span['question_end']+1)
    return sorted(edges)


def view(atomic, units, structure, span):
    """Give one draft its own map, preserving every already packed row."""
    # Keeping all current packing edges also keeps later source repairs
    # stable. Nothing can split/renumber a row with an existing audit.
    edges = [u['_source_first'] for u in units]+[len(atomic)]
    proposed = {**structure, 'spans': [{name: span[name] for name in FIELDS}],
                'packing_edges': edges}
    rebuilt = apply_structure(copy.deepcopy(atomic), proposed)
    if len(rebuilt) != len(units) or any(
            a.get(field) != b.get(field) for a, b in zip(units, rebuilt) for field in SOURCE_FIELDS):
        raise ValueError('A source alternative would change the saved text, clocks or row IDs.')
    return rebuilt, proposed


def choice_span(units, first, last):
    """Map an already reviewed packed cut back to its original source rows."""
    if (type(first) is not int or type(last) is not int or not 0 <= first <= last < len(units) or
            units[first].get('_structure_owner') != first or
            units[first].get('_turn_end') != last):
        raise ValueError('The source cut has no exact independent ownership.')
    query = units[first].get('_structure_query_end', -1)
    return {'first': units[first]['_source_first'], 'last': units[last]['_source_last'],
            'kind': 'question_answer' if query >= 0 else 'statement',
            'question_end': units[query]['_source_last'] if query >= 0 else -1}


def disjoint(span, accepted):
    return not any(span['first'] <= p['last'] and p['first'] <= span['last'] for p in accepted)


def commit(atomic, units, structure, accepted):
    """Persist checked disjoint cuts without inheriting another draft's map."""
    proposed = {**structure, 'spans': sorted(unique(accepted), key=lambda s: (s['first'], s['last'])),
                'packing_edges': [u['_source_first'] for u in units]+[len(atomic)]}
    rebuilt = apply_structure(copy.deepcopy(atomic), proposed)
    if len(rebuilt) != len(units) or any(
            a.get(field) != b.get(field) for a, b in zip(units, rebuilt) for field in SOURCE_FIELDS):
        raise ValueError('Committing checked cuts would change source text, clocks or row IDs.')
    return rebuilt, proposed
