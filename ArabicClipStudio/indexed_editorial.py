"""Literal evidence references for a full, unchanged editorial assessment.

IDs locate printed source words. They cannot move a cut, decide its meaning,
or replace the existing fixed-cut, caption and audio validation.
"""
import copy

from cut_decisions import conforms
import editorial_review as editorial

PROTOCOL = 'indexed_source_evidence_v1'
VERDICT_PROTOCOL = 'indexed_source_verdict_v2'


def rows(value, prefix='s'):
    words = value.split()
    groups = []
    for word in words:
        if groups and len(groups[-1]) < 8 and len(' '.join(groups[-1]+[word])) <= 300:
            groups[-1].append(word)
        else:
            groups.append([word])
    if len(groups) > 1 and len(groups[-1]) < 3:
        tail = groups[-2]+groups[-1]
        if len(tail) <= 12 and len(' '.join(tail)) <= 320:
            groups[-2:] = [tail]
    return [[prefix+str(i), ' '.join(group)] for i, group in enumerate(groups)]


def schema(selected, caption=None):
    contract = copy.deepcopy(editorial.schema(False))
    fields = contract['properties']
    del fields['setup_quote'], fields['payoff_quote']
    source = rows(selected)
    if not source:
        raise ValueError('Indexed editorial evidence needs nonempty selected source text.')
    captions = rows(caption, 'c') if caption is not None and editorial.signature(caption) != editorial.signature(selected) else []
    # The decoder also checks positions after resolving the selected ID.
    # Empty evidence is available for a refusal, never for approval.
    ids = ['']+[row[0] for row in source]
    fields['setup_id'] = {'type': 'string', 'enum': ids}
    fields['payoff_id'] = {'type': 'string', 'enum': ids}
    fields['faults']['items'] = {
        'type': 'object', 'additionalProperties': False,
        'properties': {
            'code': {'type': 'string', 'enum': list(editorial.FAULTS)},
            'evidence_id': {'type': 'string', 'enum': [row[0] for row in source+captions]},
        }, 'required': ['code', 'evidence_id']}
    contract['required'] = list(fields)
    return contract


def verdict_schema(selected, caption=None):
    """One choice per check: clear, or the literal row with the fault."""
    contract=schema(selected,caption)
    fields=contract['properties']
    ids=['clear']+fields['faults']['items']['properties']['evidence_id']['enum']
    fields.pop('decision')
    fields.pop('faults')
    for name in editorial.CHECKS:
        fields.pop(name)
    fields={'checks':{'type':'object','additionalProperties':False,'required':list(editorial.CHECKS),
                      'properties':{name:{'type':'string','enum':ids} for name in editorial.CHECKS}},**fields}
    return {**contract,'properties':fields,'required':list(fields)}


def verdict_answer(answer, selected, caption=None):
    """Resolve the verdict to the unchanged strict indexed review contract."""
    if not conforms(answer,verdict_schema(selected,caption)):
        raise ValueError('The editorial verdict did not use the available source evidence rows.')
    checks=answer['checks']
    faults=[{'code':editorial.CHECK_CODES[name],'evidence_id':checks[name]}
            for name in editorial.CHECKS if checks[name]!='clear']
    return {**{k:v for k,v in answer.items() if k!='checks'},
            **{name:checks[name]=='clear' for name in editorial.CHECKS},
            'decision':'reject' if faults else 'keep','faults':faults}


def resolve(answer, selected, caption=None):
    if not conforms(answer, schema(selected, caption)):
        raise ValueError('Indexed editorial response did not satisfy its source contract.')
    if answer['decision'] == 'keep' and (not answer['setup_id'] or not answer['payoff_id']):
        raise ValueError('An indexed approval needs both selected source evidence IDs.')
    source = dict(rows(selected))
    captions = dict(rows(caption, 'c')) if caption is not None and editorial.signature(caption) != editorial.signature(selected) else {}
    resolved = {k: copy.deepcopy(v) for k, v in answer.items() if k not in ('setup_id', 'payoff_id', 'faults')}
    resolved.update(setup_quote=source.get(answer['setup_id'], ''),
                    payoff_quote=source.get(answer['payoff_id'], ''), faults=[])
    for fault in answer['faults']:
        identity = fault['evidence_id']
        location, quote = ('selected', source[identity]) if identity in source else ('caption', captions[identity])
        resolved['faults'].append({'code': fault['code'], 'location': location, 'quote': quote})
    return resolved


def decode(answer, units, original, scope, minimum, maximum, caption=None, verdict=False):
    selected = editorial.text(units, original['first'], original['last'])
    if verdict:
        answer=verdict_answer(answer,selected,caption)
    resolved = resolve(answer, selected, caption)
    result = editorial.decode(resolved, units, original, scope, minimum, maximum, repair=False, caption=caption)
    if result is not None:
        result[1]['evidence_protocol'] = VERDICT_PROTOCOL if verdict else PROTOCOL
    return result
