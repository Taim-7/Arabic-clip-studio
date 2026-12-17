"""Weak context can propose one cut; two strong selected crops decide it."""
import copy
from itertools import combinations

import word_joins

POLICY='cropped_confirmation_v1'

def prepared(reader,evidence):
    from speech_edges import locate_details
    context=list(evidence['readings'])
    seen={(r['window_start'],r['window_end']) for r in context}
    for raw in (reader.observation or {}).get('readings',[]):
        pair=raw.get('window_start'),raw.get('window_end')
        if raw.get('kind')!='context' or pair in seen:continue
        located,_=locate_details(raw['words'],evidence['expected'],evidence['opening'],evidence['source_clock'])
        if located is not None:
            seen.add(pair);context.append({'window_start':pair[0],'window_end':pair[1],**located})
    choices=[]
    for a,b in combinations(context[:3],2):
        candidate={**evidence,'version':9,'context_proposal_policy':POLICY,'readings':[a,b]}
        try:span=word_joins.prepare(candidate)
        except ValueError:continue
        rank=(min(w['probability'] for r in (a,b) for w in r['phrase']),
              sum(w['probability'] for r in (a,b) for w in r['phrase']))
        choices.append((rank,candidate,span))
    if not choices:word_joins.fail('confidence')
    _,candidate,span=max(choices,key=lambda row:row[0])
    return candidate,span

def _read(reader,source,start,end,side,expected,meta):
    from isolated_speech import matches
    words=reader.read(source,start,end,meta);reader.observe(side,start,end,words)
    found=[(a,b) for a,b in matches(words,expected) if (b==len(words) if side=='left' else a==0)]
    if len(found)!=1:word_joins.fail('cropped_phrase')
    a,b=found[0]
    return {'side':side,'window_start':start,'window_end':end,'phrase':words[a:b]}

def inspect(reader,source,evidence,meta):
    if any(r.get('kind')!='context' for r in (reader.observation or {}).get('readings',[])):
        word_joins.fail('proof')
    base,span=prepared(reader,evidence)
    if reader.observation is not None:reader.observation['word_join_candidate_version']=9
    measured=word_joins.measure(source,span['low'],span['high'],meta);cut=measured['cut'];trials=[]
    for side,start,end in [('left',max(0,cut-10),cut),('right',cut,min(meta['duration'],cut+10))]:
        trial=_read(reader,source,start,end,side,span[side],meta)
        selected=(side=='right')==evidence['opening']
        # A provisional context never reduces a final crop score. Selected
        # speech now needs the original stronger context floors twice.
        if not word_joins.good(trial['phrase'],start,end,selected,cropped=not selected):
            word_joins.fail('confidence')
        trials.append(trial)
    side='right' if evidence['opening'] else 'left'
    start,end=(cut,min(meta['duration'],cut+7)) if side=='right' else (max(0,cut-7),cut)
    confirmation=_read(reader,source,start,end,side,span[side],meta)
    candidate={k:copy.deepcopy(v) for k,v in base.items() if k not in ('quiet_start','quiet_end','pause_evidence')}
    candidate.update(join_method='cropped_word_join',cut=cut,waveform=measured,cut_readings=trials,confirmation=confirmation)
    reason=word_joins.check(candidate)
    if reason:word_joins.fail(reason)
    return candidate

def valid_confirmation(e,span):
    from isolated_speech import text
    from speech_edges import number
    c=e.get('confirmation');side='right' if e['opening'] else 'left'
    if (not isinstance(c,dict) or set(c)!= {'side','window_start','window_end','phrase'} or c['side']!=side or
            any(not number(c.get(k)) for k in ('window_start','window_end')) or
            not 0<=c['window_start']<c['window_end'] or
            not .2<c['window_end']-c['window_start']<=7.001 or
            abs(c['window_start' if side=='right' else 'window_end']-e['cut'])>1e-7):return False
    previous=e['cut_readings'][1 if side=='right' else 0]
    if (max(abs(c[k]-previous[k]) for k in ('window_start','window_end'))<1 or
            not word_joins.good(c.get('phrase'),c['window_start'],c['window_end']) or
            text(c['phrase'])!=text(span[side])):return False
    for i,field in [(0,'start'),(-1,'end')]:
        if abs(c['phrase'][i][field]-previous['phrase'][i][field])>.040001:return False
    return True
