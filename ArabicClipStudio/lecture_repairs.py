"""Nearby source-bound alternatives for unapproved lecture statements.

A caller remains indivisible. A lecture alternative cannot cross its source
section, another proposal or a source row. Nothing here approves a
cut: the chosen text still needs the ordinary exact-cut and audio reviews.
"""
import copy

from common import MAX_CLIP_SECONDS
from passages import apply_structure, passage_choice


def _target(units, structure, original, scopes):
    first,last=original['first'],original['last']
    if not 0<=first<=last<len(units):return None
    raw=units[first].get('_source_first'),units[last].get('_source_last')
    if any(type(i) is not int for i in raw) or raw in scopes:return None
    matches=[s for s in structure['spans'] if (s['first'],s['last'])==raw]
    if len(matches)!=1 or matches[0]['kind']!='statement':return None
    scope=next((s for s in scopes if s[0]<=raw[0]<=raw[1]<=s[1]),None)
    if scope is None:return None
    return matches[0],scope


def preview(units, structure, original, first, last, scopes):
    """Change ownership in a copy; preserve every word, clock and row ID."""
    target=_target(units,structure,original,scopes)
    if target is None or not 0<=first<=last<len(units):return None
    _,scope=target
    a,b=original['first'],original['last']
    if (last<a or first>b or
        not scope[0]<=units[first]['_source_first']<=units[last]['_source_last']<=scope[1] or
        abs(units[first]['start']-units[a]['start'])>20 or
        abs(units[last]['end']-units[b]['end'])>20 or
        any(u.get('_structure_owner') not in (None,a) for u in units[first:last+1])):return None
    result=list(units)
    for i in range(min(first,a),max(last,b)+1):
        if units[i].get('_structure_owner') not in (None,a):return None
        row=dict(units[i]);owner=first if first<=i<=last else None
        for field in ('_turn_end','_turn_boundary','_structure_query_end'):row.pop(field,None)
        row.update(_structure_owner=owner,_question_owner=owner,
                   _question_linked=owner is not None and i!=owner,
                   topic_start=owner==i,mixed_topics=False,_query_pending=False)
        result[i]=row
    result[first].update(_turn_end=last,_turn_boundary=last,_structure_query_end=-1)
    return result


def candidates(units, structure, original, scopes, options, edge_allowed):
    if _target(units,structure,original,scopes) is None:return {}
    a,b=original['first'],original['last']
    starts=sorted((i for i,u in enumerate(units) if
        abs(u['start']-units[a]['start'])<=20 and edge_allowed(units,i,True)),
        key=lambda i:(abs(units[i]['start']-units[a]['start']),i))[:9]
    ends=sorted((i for i,u in enumerate(units) if
        abs(u['end']-units[b]['end'])<=20 and edge_allowed(units,i,False)),
        key=lambda i:(abs(units[i]['end']-units[b]['end']),i))[:9]
    choices={}
    for first in starts:
        for last in ends:
            if (first,last)==(a,b):continue
            # A repaired cut keeps material from its original proposal.
            if last<a or first>b:continue
            proposed=preview(units,structure,original,first,last,scopes)
            if proposed is None:continue
            choice=passage_choice(proposed,first,last,options['min_length'],options['max_length'])
            if choice is not None:choices[choice['id']]=choice
    return choices


def commit(atomic, units, structure, original, choice, scopes):
    """Commit only after the changed text passes its own complete audit."""
    first,last=choice['first'],choice['last']
    proposed=preview(units,structure,original,first,last,scopes)
    if proposed is None:raise ValueError('The lecture alternative no longer has its source scope.')
    old,_=_target(units,structure,original,scopes)
    replacement={'first':units[first]['_source_first'],'last':units[last]['_source_last'],
                 'kind':'statement','question_end':-1}
    updated={**structure,'spans':sorted([s for s in structure['spans'] if s is not old]+[replacement],
                                      key=lambda s:(s['first'],s['last'])),
             'packing_edges':[u['_source_first'] for u in units]+[len(atomic)]}
    rebuilt=apply_structure(copy.deepcopy(atomic),updated)
    fields=('id','start','end','text','segment_start','segment_end','_word_times','_source_first','_source_last')
    if (len(rebuilt)!=len(units) or any(a.get(f)!=b.get(f) for a,b in zip(units,rebuilt) for f in fields)):
        raise ValueError('A lecture repair would change reviewed source rows.')
    checked=passage_choice(rebuilt,first,last,0,MAX_CLIP_SECONDS)
    if checked is None:raise ValueError('The lecture alternative failed its source boundary checks.')
    return updated,rebuilt
