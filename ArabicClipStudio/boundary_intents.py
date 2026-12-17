"""Selected-first boundary choices with checked direction and exact rows."""
import copy
import json
import boundary_actions
import boundary_context
import boundary_content
from cut_decisions import conforms
from editorial_review import SourceQualityError
from passages import arabic_text
import source_edge_variants

PROTOCOL='directional_source_edges_v3'
COMBINED_PROTOCOL='selected_and_context_edges_v3'
NARRATIVE_CONTEXT='directional_source_edges_v4'
NARRATIVE_PROTOCOL='selected_and_context_edges_v4'

def choices(units,first,last,scope,clause_edge=None):
    table=boundary_context.panels(units,first,last,scope);out={}
    for edge,current in [('opening',first),('ending',last)]:
        possible=[int(r[0][1:]) for r in table[edge] if int(r[0][1:])!=current and
                  (clause_edge is None or boundary_actions._phrase_edge(units,int(r[0][1:]),edge=='opening',clause_edge))]
        possible=sorted(possible,key=lambda i:(abs(i-current),i))[:24]
        out[edge]={'keep':current,**{('o' if edge=='opening' else 'e')+str(n):i for n,i in enumerate(possible,1)}}
    return table,out

def contract(options):
    fields={}
    for edge in ('opening','ending'):
        fields[edge]={'type':'object','additionalProperties':False,'properties':{
            'status':{'type':'string','enum':['complete','missing_setup','unrelated_prefix','unresolved'] if edge=='opening'
                      else ['complete','unfinished','unrelated_tail','unresolved']},
            'cut_id':{'type':'string','enum':['']+list(options[edge])},
            'reason':{'type':'string','minLength':1,'maxLength':320}},'required':['status','cut_id','reason']}
    return {'type':'object','additionalProperties':False,'properties':fields,'required':list(fields)}

def request(units,first,last,scope,clause_edge=None,narrative=False):
    table,options=choices(units,first,last,scope,clause_edge);printed={}
    for edge,current in [('opening',first),('ending',last)]:
        printed[edge]=[[label,'keep' if i==current else 'trim' if (i>current)==(edge=='opening') else 'extend',
                       'u'+str(i),units[i]['start' if edge=='opening' else 'end'],units[i]['text']]
                      for label,i in options[edge].items()]
    selected={e:[[r[0],r[2]] for r in rows if r[1]=='selected'] for e,rows in table.items()}
    before=[[r[0],r[2]] for r in table['opening'] if r[1]=='before']
    after=[[r[0],r[2]] for r in table['ending'] if r[1]=='after']
    prompt=('STAGE: EDGE CONTEXT SOURCE\nMODE: DIRECTIONAL_SELECTED_FIRST\n'
        'اقرأ HEARD أولا: وحده يسمعه المشاهد. BEFORE_NOT_HEARD وAFTER_NOT_HEARD خارج المقطع. '
        'لا تدخل سؤالا آخر من الخارج لحذف تحية، ولا تعتبر سؤالا بدأ فقط في AFTER سؤالا ناقصا داخل HEARD. '
        'إذا اكتمل السؤال وجوابه اختر status=complete وcut_id=keep. التحية أو رقم السؤال لا يعيبان مقطعا مفهوما. '
        'opening: missing_setup يحتاج تمديدا للخلف لتعريف ضروري؛ unrelated_prefix يحذف كلاما غير لازم من البداية فقط. '
        'ending: unfinished يمدد للأمام ليكمل نفس الجواب؛ unrelated_tail يرجع قبل سؤال أو كلام جديد دخل فعلا في HEARD. '
        'كل خيار يسمي أول صف مسموع للبداية أو آخر صف مسموع للنهاية، ولا يحتاج حساب الصف السابق أو التالي. '
        'trim يحذف من المقطع الحالي؛ extend يضيف إليه. لا تخلط الاتجاهين. '
        'احتفظ بسؤال المتصل كله وظروفه وشرطه والجواب والأمثلة والاستثناءات اللازمة. '
        'لا تحذف أول السؤال للوصول إلى جواب أقصر. لا تكمل الجملة بكلمة حتى أو لأن دون بقيتها. '
        'إذا لم تجد حدا مكتملا في الخيارات اختر unresolved مع cut_id فارغ. '
        'هذا اقتراح مصدر لا قبول؛ أي تغيير يعيد كل مراجعات النص والنقطة الواحدة والصوت. أعد JSON فقط.\n'
        'CURRENT_EDGES: '+json.dumps({'opening':'u'+str(first),'ending':'u'+str(last)})+'\n'
        'OPENING_HEARD [id,text]:\n'+json.dumps(selected['opening'],ensure_ascii=False,separators=(',',':'))+'\n'
        'ENDING_HEARD [id,text]:\n'+json.dumps(selected['ending'],ensure_ascii=False,separators=(',',':'))+'\n'
        'BEFORE_NOT_HEARD [id,text]:\n'+json.dumps(before,ensure_ascii=False,separators=(',',':'))+'\n'
        'AFTER_NOT_HEARD [id,text]:\n'+json.dumps(after,ensure_ascii=False,separators=(',',':'))+'\n'
        'CUT_CHOICES [cut_id,direction,included_row,clock,text]:\n'+json.dumps(printed,ensure_ascii=False,separators=(',',':')))
    if narrative:
        guidance=('\nLAST_EVENT_COMPLETENESS:\n'
            'المصدر قد يكون قصة أو درسا متصلا لا سؤال متصل. حدد آخر حدث بدأ فعلا داخل HEARD، '
            'وما نتيجته التي يسمعها المشاهد. تعدد الأشخاص أو الحوار أو الدليل داخل نفس الحدث ليس نقاطا مستقلة تلقائيا. '
            'لا تستعمل خاتمة حدث أسبق لإغلاق شخص أو مشكلة ظهرت بعده. '
            'وصول شخص يستنجد أو قوله إنه في خطر ليس حلا لمشكلته. '
            'انطلاق شخص إلى شخص آخر أو اقترابه منه ليس نتيجة اللقاء الذي لم يسمعه المشاهد بعد. '
            'الأمر أو النية أو الاستعداد لفعل ليس تنفيذ ذلك الفعل إذا كان التنفيذ هو النتيجة التي ترويها القصة. '
            'إذا كان AFTER يكمل نفس اللقاء أو الجواب أو تنفيذ الأمر الذي بدأ في آخر HEARD فاختر unfinished '
            'ومد النهاية إلى نتيجته، أو unrelated_tail واقطع قبل بدء الحدث الجديد. '
            'لا تطلب كل القصة الكبرى بعد اكتمال الحدث المحدد فعلا، ولا تمد لمجرد استمرار المتكلم. '
            'تأكد أن تعريف الشخص وحالته الضروريين داخل HEARD لا في BEFORE فقط.\n')
        prompt=prompt.replace('MODE: DIRECTIONAL_SELECTED_FIRST\n','MODE: DIRECTIONAL_SELECTED_FIRST\n'+guidance,1)
        prompt+=('\nFIRST_SELECTED: '+json.dumps(['u'+str(first),units[first]['text']],ensure_ascii=False)+
                 '\nLAST_SELECTED: '+json.dumps(['u'+str(last),units[last]['text']],ensure_ascii=False)+
                 '\nFINAL_ACTION_ROWS [id,text]: '+json.dumps(selected['ending'][-3:],ensure_ascii=False,separators=(',',':')))
    return prompt,contract(options)

def decode(answer,units,first,last,scope,minimum,maximum,clause_edge=None,narrative=False):
    _,options=choices(units,first,last,scope,clause_edge)
    if not conforms(answer,contract(options)):raise ValueError('The directional boundary reply did not match its printed choices.')
    target={};codes=[]
    for edge,current in [('opening',first),('ending',last)]:
        row=answer[edge];status=row['status'];fault='complete_start' if edge=='opening' else 'complete_end'
        if not arabic_text(row['reason']):raise ValueError('Each boundary needs an Arabic source explanation.')
        if status=='unresolved':
            if row['cut_id']:raise ValueError('An unresolved boundary cannot select a cut.')
            raise SourceQualityError(row['reason'],[fault])
        if not row['cut_id']:raise ValueError('A resolved boundary needs a printed cut.')
        i=options[edge][row['cut_id']]
        if status=='complete' and i!=current:raise ValueError('A complete boundary keeps its current cut; it cannot select a change.')
        if status!='complete':
            trim=status in ('unrelated_prefix','unrelated_tail')
            required=(i>current if edge=='opening' else i<current) if trim else (i<current if edge=='opening' else i>current)
            if not required:raise ValueError('The boundary status and trim/extend direction disagree; use the matching printed cut.')
            codes.append(fault)
        target[edge]=i
    a,b=target['opening'],target['ending']
    if (not scope['first']<=a<=b<=scope['last'] or b<first or a>last or
            not minimum<=units[b]['end']-units[a]['start']<=maximum):
        raise ValueError('The chosen source edges do not form a valid overlapping passage.')
    if source_edge_variants.dangling_end(units,a,b):
        raise SourceQualityError('The last selected source words end on an unfinished connector.',['complete_end'])
    changed=(a,b)!=(first,last)
    return {'first':a,'last':b,'changed':changed,'codes':codes,'reason':' '.join(answer[e]['reason'] for e in ('opening','ending')),
            'proof':None if changed else {'protocol':NARRATIVE_CONTEXT if narrative else PROTOCOL,**boundary_context.binding(units,first,last,scope),
                                         'reading':copy.deepcopy(answer)}}

def valid(proof,units,first,last,scope,minimum,maximum):
    try:
        if not isinstance(proof,dict) or proof.get('protocol') not in (PROTOCOL,NARRATIVE_CONTEXT):return False
        found=decode(proof.get('reading'),units,first,last,scope,minimum,maximum,narrative=proof['protocol']==NARRATIVE_CONTEXT)
        return not found['changed'] and found['proof']==proof
    except (ValueError,KeyError,TypeError,IndexError):return False

def combine(selected,context,units,first,last,scope,minimum,maximum):
    if (not boundary_content.valid_proof(selected,units,first,last,scope) or
            selected.get('protocol')!=boundary_content.REFERENCE_PROTOCOL or
            not valid(context,units,first,last,scope,minimum,maximum)):
        raise ValueError('Both unchanged source reads need the same complete source and clocks.')
    return {'protocol':NARRATIVE_PROTOCOL if context['protocol']==NARRATIVE_CONTEXT else COMBINED_PROTOCOL,**boundary_context.binding(units,first,last,scope),
            'selected':copy.deepcopy(selected),'context':copy.deepcopy(context)}

def valid_combined(proof,units,first,last,scope,minimum,maximum):
    try:return (isinstance(proof,dict) and proof.get('protocol') in (COMBINED_PROTOCOL,NARRATIVE_PROTOCOL) and
                combine(proof.get('selected'),proof.get('context'),units,first,last,scope,minimum,maximum)==proof)
    except (ValueError,KeyError,TypeError,IndexError,AttributeError):return False
