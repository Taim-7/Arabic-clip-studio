"""Explicit source cut sides. Proposals never approve changed cuts."""
import copy
import json

import boundary_context
import boundary_content
from cut_decisions import conforms
from passages import END,normalise

PROTOCOL='edge_context_cuts_v2'
COMBINED_PROTOCOL='selected_and_context_edges_v2'


def contract(table,legal=None):
    fields={}
    for edge in ('opening','ending'):
        ids=[r[0] for r in table[edge]]
        targets=ids if legal is None else [r for r in ids if any(r in v for v in legal[edge].values())]
        actions=['keep','start_with','start_after','unresolved'] if edge=='opening' else ['keep','end_with','end_before','unresolved']
        fields[edge]={'type':'object','additionalProperties':False,'properties':{
            'action':{'type':'string','enum':actions},'unit_id':{'type':'string','enum':['']+targets},
            'evidence_id':{'type':'string','enum':ids},
            'reason':{'type':'string','minLength':1,'maxLength':320}},
            'required':['action','unit_id','evidence_id','reason']}
    return {'type':'object','additionalProperties':False,'properties':fields,'required':list(fields)}


def _phrase_edge(units,index,opening,clause_edge):
    if not clause_edge(units,index,opening):return False
    previous=index-1 if opening else index
    if previous>=0:
        text=units[previous]['text'];words=normalise(text).split()
        # A recogniser cue or long pause can interrupt a live phrase.
        # A proposal cannot leave or borrow its dangling connector merely
        # because word timing marks a cue/pause there. Current keeps still
        # require their independent full semantic reviews.
        if (len(words)>1 and not END.search(text) and words[-1] in
                {'ما','لا','ليس','ليست','مو','مش','لم','لن','ان','انه','بان','في','من','الي','علي','عن','مع','لكن','ولكن','لان','لانه'}):
            return False
    return True


def legal_actions(table,units,first,last,clause_edge):
    found={}
    for edge,current,with_action,away,delta in (('opening',first,'start_with','start_after',1),
                                               ('ending',last,'end_with','end_before',-1)):
        ids=[r[0] for r in table[edge]]
        found[edge]={'keep':['u'+str(current)],with_action:[],away:[]}
        for i,ref in enumerate(ids):
            if _phrase_edge(units,int(ref[1:]),edge=='opening',clause_edge):found[edge][with_action].append(ref)
            if 0<=i+delta<len(ids) and _phrase_edge(units,int(ids[i+delta][1:]),edge=='opening',clause_edge):
                found[edge][away].append(ref)
    return found


def request(units,first,last,scope,clause_edge=None):
    table=boundary_context.panels(units,first,last,scope)
    legal=legal_actions(table,units,first,last,clause_edge) if clause_edge is not None else None
    prompt=('STAGE: EDGE CONTEXT SOURCE\nMODE: EXPLICIT_CUT_ACTIONS\n'
        'افحص البداية والنهاية من الكلام المحدد نفسه. هذا اقتراح حدود لا قبول مقطع. '
        'selected وحده يسمعه المشاهد. before وafter خارج المقطع. '
        'لا تعتبر سؤالا بدأ فقط في after سؤالا ناقصا داخل selected. '
        'إذا اكتمل جواب السؤال الحالي ثم بدأ سؤال جديد في after فأبق النهاية الحالية. '
        'إذا ترك آخر selected الجواب أو شرطه ناقصا فأدخل تتمته فقط أو احذف بداية الموقف الجديد. '
        'لا تفترض أن اكتمال جملة يعني اكتمال مشكلة جديدة ظهرت في النهاية. '
        'في البداية أبق ظروف السؤال والشخص وحالته اللازمة. يمكن حذف التحية وعندي سؤال وتفضل '
        'والكلام الإداري فقط إذا بقي السؤال المحدد وظروفه الضرورية كاملة داخل المقطع. '
        'لا تحذف مثالا أو شرطا لازما ولا تستعر معرفة من خارج المصدر. '
        'opening: start_with(u) يسمع أول كلمة في الصف u. start_after(u) يستبعد الصف u كله '
        'ويبدأ بأول كلمة في الصف المطبوع التالي. '
        'ending: end_with(u) يسمع آخر كلمة في الصف u. end_before(u) يستبعد الصف u كله '
        'وينتهي بآخر كلمة في الصف المطبوع السابق. '
        'إذا أردت التوقف قبل السؤال التالي فاختر end_before مع معرف أول صف لذلك السؤال؛ '
        'لا تختر end_with لأنه سيدخل السؤال الجديد. '
        'keep يتطلب معرف الطرف الحالي نفسه في unit_id وevidence_id. '
        'unresolved يتطلب unit_id فارغا ويحدد evidence_id موضع المشكلة. '
        'استعمل معرفات الصفوف المطبوعة فقط، دون إعادة صياغة أو اختراع توقيت. '
        'اشرح كل طرف بجملة عربية قصيرة. كل تغيير يعيد فحص المقطع الكامل والنقطة الواحدة والصوت. أعد JSON فقط.\n'
        'CURRENT_EDGES: '+json.dumps({'opening':'u'+str(first),'ending':'u'+str(last)})+'\n'
        'FIRST_SELECTED: '+json.dumps(['u'+str(first),units[first]['text']],ensure_ascii=False)+'\n'
        'LAST_SELECTED: '+json.dumps(['u'+str(last),units[last]['text']],ensure_ascii=False)+'\n'
        +(('LEGAL_ACTION_ROWS: '+json.dumps(legal,separators=(',',':'))+'\n'
           'A moved action may use only its own listed rows. These are source phrase edges, '
           'not meaning or audio approvals. Keep the whole question and answer.\n') if legal is not None else '')+
        'OPENING_WINDOW [id,role,text]:\n'+json.dumps(table['opening'],ensure_ascii=False,separators=(',',':'))+'\n'
        'ENDING_WINDOW [id,role,text]:\n'+json.dumps(table['ending'],ensure_ascii=False,separators=(',',':')))
    return prompt,contract(table,legal)


def decode(answer,units,first,last,scope,minimum,maximum,clause_edge=None):
    table=boundary_context.panels(units,first,last,scope)
    legal=legal_actions(table,units,first,last,clause_edge) if clause_edge is not None else None
    if not conforms(answer,contract(table,legal)):
        raise ValueError('The cut-action response did not match its source contract.')
    old={}
    for edge,current in (('opening',first),('ending',last)):
        row=answer[edge];action=row['action'];ids=[r[0] for r in table[edge]]
        if action in ('keep','unresolved'):
            target=row['unit_id'];decision=action
        else:
            if not row['unit_id']:raise ValueError('A moved cut needs a printed source row.')
            if legal is not None and row['unit_id'] not in legal[edge][action]:
                raise ValueError('The '+edge+' action is not at an eligible complete source phrase edge.')
            index=ids.index(row['unit_id'])
            delta=1 if action=='start_after' else -1 if action=='end_before' else 0
            if not 0<=index+delta<len(ids):
                raise ValueError('The adjacent included row is outside the printed source window.')
            target=ids[index+delta]
            # An explicit before/after action can describe the current cut.
            # It still has to bind to the actual current edge for a keep.
            decision='keep' if target=='u'+str(current) else 'move'
        old[edge]={'decision':decision,'unit_id':target,
                   'evidence_id':'u'+str(current) if decision=='keep' and action!='keep' else row['evidence_id'],
                   'reason':row['reason']}
    found=boundary_context.decode(old,units,first,last,scope,minimum,maximum)
    if not found['changed']:
        found['proof']={'protocol':PROTOCOL,**boundary_context.binding(units,first,last,scope),
                        'reading':copy.deepcopy(answer)}
    return found


def valid(proof,units,first,last,scope,minimum,maximum):
    try:
        if not isinstance(proof,dict) or proof.get('protocol')!=PROTOCOL:return False
        found=decode(proof.get('reading'),units,first,last,scope,minimum,maximum)
        return not found['changed'] and found['proof']==proof
    except (ValueError,KeyError,TypeError,IndexError):return False


def combine(selected,context,units,first,last,scope,minimum,maximum):
    if (not isinstance(selected,dict) or selected.get('protocol')!=boundary_content.REFERENCE_PROTOCOL or
            not boundary_content.valid_proof(selected,units,first,last,scope) or
            not valid(context,units,first,last,scope,minimum,maximum)):
        raise ValueError('Both source reads must cover the same complete unchanged cut.')
    return {'protocol':COMBINED_PROTOCOL,**boundary_context.binding(units,first,last,scope),
            'selected':copy.deepcopy(selected),'context':copy.deepcopy(context)}


def valid_combined(proof,units,first,last,scope,minimum,maximum):
    try:return (isinstance(proof,dict) and proof.get('protocol')==COMBINED_PROTOCOL and
                combine(proof.get('selected'),proof.get('context'),units,first,last,scope,minimum,maximum)==proof)
    except (ValueError,KeyError,TypeError,IndexError):return False
