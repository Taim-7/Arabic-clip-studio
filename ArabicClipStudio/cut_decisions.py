"""Correct a contradictory decision using the original full-cut contract.

A correction is a new read of the same source. It needs the same semantic,
coverage and literal boundary checks as an initial approval, rather than an
additional quote-writing task that can contradict the completed review.
"""
import copy
import json


def schema(original):
    result=copy.deepcopy(original)
    result['properties']['prior_rejection_supported']={'type':'boolean'}
    result['required'].append('prior_rejection_supported')
    return result


def prompt(base, previous):
    return (base+'\nRECONCILIATION: SAME_CUT_DECISION\n'
        'Independently reread the COMPLETE unchanged cut and its surrounding source. '
        'No previous verdict, flags, explanation or topic labels are supplied. '
        'Derive the specific question/claim from this source and use EXACTLY the original acceptance criteria. '
        'Keep the same candidate, source boundaries and every selected word. Do not include outside context '
        'in your assessment as though it were inside the cut. '
        'A rule, its proof, necessary qualification, opposing view and response can serve one specific point; '
        'separate independently answerable questions or teachings remain separate issues. '
        'An issue group is not a paragraph or outline heading. Classify EVERY selected row explicitly using '
        'the offered IDs/ranges. Do not add rows without reading their full text. '
        'A genuine missing setup, unfinished answer, source mismatch or second issue retains rejection. '
        'Judge the edit against the actual source, without adding remembered religious or factual information. '
        'Give a concise Arabic explanation and make all checks agree with it. '
        'Set prior_rejection_supported=false only when your independent full source assessment finds that the '
        'SAME cut meets ALL original checks. Otherwise set it true with the relevant false checks or empty clips. '
        'Return the complete original decision fields and matching literal opening/closing anchors. '
        'No extra excerpt selection or word-counting task is requested. No approval follows from prose alone.\n')


def conforms(value, contract):
    """Check returned shape before the unchanged semantic/source predicates."""
    kind=contract.get('type')
    if kind=='object':
        if not isinstance(value,dict) or any(k not in value for k in contract.get('required',[])):
            return False
        properties=contract.get('properties',{})
        if contract.get('additionalProperties') is False and set(value)-set(properties): return False
        if any(not conforms(v,properties[k]) for k,v in value.items() if k in properties): return False
    elif kind=='array':
        if not isinstance(value,list) or not contract.get('minItems',0)<=len(value)<=contract.get('maxItems',10**9):
            return False
        if contract.get('uniqueItems') and len({json.dumps(x,sort_keys=True) for x in value})!=len(value): return False
        if any(not conforms(v,contract.get('items',{})) for v in value): return False
    elif kind=='boolean':
        if type(value) is not bool: return False
    elif kind=='integer':
        if type(value) is not int or not contract.get('minimum',float('-inf'))<=value<=contract.get('maximum',float('inf')):
            return False
    elif kind=='string':
        if not isinstance(value,str) or not contract.get('minLength',0)<=len(value)<=contract.get('maxLength',10**9):
            return False
    if 'enum' in contract and value not in contract['enum']: return False
    return True
