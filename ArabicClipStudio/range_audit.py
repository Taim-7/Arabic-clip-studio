"""Explicit inclusive row ranges keep long audits small without inferring IDs."""
import copy
import json

MIN_RANGE_UNITS = 24


def range_schema(original, first, last):
    result = copy.deepcopy(original)
    group = result['properties']['issue_groups']['items']
    group['properties'] = {
        'topic': {'type': 'string'},
        'ranges': {'type': 'array', 'minItems': 1, 'maxItems': 8,
            'items': {'type': 'object', 'additionalProperties': False,
                'properties': {name: {'type': 'integer', 'minimum': first, 'maximum': last}
                               for name in ('first_unit', 'last_unit')},
                'required': ['first_unit', 'last_unit']}}}
    group['required'] = ['topic', 'ranges']
    # Identify the question before proposing subdivisions of its proof.
    order = ['reason', 'point', 'issue_groups', 'single_point', 'all_related',
             'complete_start', 'complete_end', 'faithful', 'opening_quote', 'closing_quote']
    result['properties'] = {name: result['properties'][name] for name in order}
    result['required'] = order
    return result


def range_prompt(compact, focus):
    start = compact.rsplit('\nOPENING_FOCUS:\n', 1)[0]
    # The compact body's BEFORE/AFTER follow its focus. Preserve them too.
    old_focus = compact.rsplit('\nOPENING_FOCUS:\n', 1)[1]
    context = '\nBEFORE:\n'+old_focus.split('\nBEFORE:\n', 1)[1]
    body = start+'\nOPENING_FOCUS:\n'+focus+context
    return body.replace('COMPACT_CORRECTIVE_INPUT', 'COMPACT_RANGE_AUDIT')+(
        '\nISSUE_RANGE_CONTRACT:\n'
        'First identify the specific question or claim in OPENING_FOCUS and give the Arabic reason and point. '
        'An issue group is an independently answerable question or teaching, not a paragraph, evidence section, '
        'narrator, cited view or lecture-outline heading. A ruling and the evidence proving THAT ruling belong '
        'to one group. A definition and a case testing THAT definition can belong to one group. '
        'Keep genuine independently useful questions or unrelated teachings separate. '
        'Each group lists ranges with first_unit and last_unit. Both endpoints and EVERY selected row between '
        'them belong to that group. Read their entire text before assigning the range. '
        'Use multiple ranges when a group has a gap; do not claim unrelated intervening text. '
        'Never repeat or overlap ranges within one group. Separate groups can share a row containing two issues. '
        'An acceptable cut has exactly one group whose ranges cover EVERY selected row once. '
        'False completeness, fidelity or meaning checks still reject it. Context remains outside. '
        'No unit_ids array is returned in this schema. Return the full schema object.\n')


def expand_ranges(answer, first, last):
    """Expand only explicitly supplied, bounded, non-overlapping ranges."""
    if not isinstance(answer, dict):
        return answer
    result = copy.deepcopy(answer)
    groups = answer.get('issue_groups')
    def invalid(code):
        result['issue_groups'] = []
        result['_audit_range_error'] = code
        return result
    if not isinstance(groups, list) or not groups or len(groups) > 8:
        return invalid('range_groups')
    expanded = []
    for group in groups:
        if not isinstance(group, dict) or set(group) != {'topic', 'ranges'} or not isinstance(group['topic'], str):
            return invalid('range_groups')
        ranges = group['ranges']
        if not isinstance(ranges, list) or not 1 <= len(ranges) <= 8:
            return invalid('range_type')
        covered = set()
        for item in ranges:
            if not isinstance(item, dict) or set(item) != {'first_unit', 'last_unit'}:
                return invalid('range_type')
            a, b = item['first_unit'], item['last_unit']
            if type(a) is not int or type(b) is not int or not first <= a <= b <= last:
                return invalid('range_bounds')
            ids = set(range(a, b+1))
            if ids & covered:
                return invalid('range_overlap')
            covered.update(ids)
        expanded.append({'topic': group['topic'], 'unit_ids': sorted(covered)})
    result['issue_groups'] = expanded
    return result
