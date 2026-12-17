"""Read what a viewer actually hears before consulting excluded context.

This is a source-bound text check, never an audio approval. Failed readings
may request one ordinary context repair; they cannot inherit an old verdict.
The legacy context protocol stays available for exact saved-run replay.
"""
import copy
import json

import boundary_context
from cut_decisions import conforms
from editorial_review import SourceQualityError
from passages import arabic_text, normalise

PROTOCOL = 'selected_edge_content_v1'
REFERENCE_PROTOCOL = 'selected_edge_content_v2'
NARRATIVE_GUIDANCE = (
    '\nSOURCE_EVENT_SCOPE: A single complete event may contain its cause, actions, dialogue, '
    'objections and outcome, with more than one actor. Those connected steps are not automatically '
    'separate points. A change of speaker or a rhetorical question is not by itself a second issue. '
    'Still reject a new independent event, an unfinished outcome or a missing necessary premise. '
    'Do not require the whole larger story after this one event has reached its own outcome.\n')


def panels(units, first, last, scope):
    return {edge: [row for row in rows if row[1] == 'selected']
            for edge, rows in boundary_context.panels(units, first, last, scope).items()}


def contract(table, references=False):
    def reference(edge):
        ids = ['']+[r[0] for r in table[edge]]
        fields = {'first_id': {'type': 'string', 'enum': ids},
                  'last_id': {'type': 'string', 'enum': ids}}
        if not references:
            fields['quote']={'type':'string','maxLength':320}
        return {'type': 'object', 'additionalProperties': False,
                'properties': fields, 'required': list(fields)}
    condition = {'needed': {'type': 'boolean'}, 'present': {'type': 'boolean'},
                 'evidence': reference('opening')}
    opening = {'status': {'type': 'string', 'enum': ['complete', 'missing_setup', 'fragment', 'unclear']},
               'setup': reference('opening'),
               'condition': {'type': 'object', 'additionalProperties': False,
                             'properties': condition, 'required': list(condition)},
               'reason': {'type': 'string', 'minLength': 1, 'maxLength': 200}}
    ending = {'status': {'type': 'string', 'enum': ['complete', 'unfinished', 'fragment', 'unclear']},
              'latest_event': reference('ending'), 'outcome': reference('ending'),
              'reason': {'type': 'string', 'minLength': 1, 'maxLength': 200}}
    return {'type': 'object', 'additionalProperties': False,
            'properties': {edge: {'type': 'object', 'additionalProperties': False,
                'properties': fields, 'required': list(fields)}
                for edge, fields in (('opening', opening), ('ending', ending))},
            'required': ['opening', 'ending']}


def request(units, first, last, scope, references=False):
    table = panels(units, first, last, scope)
    if references:
        prompt=('STAGE: EDGE CUT CONTENT\nMODE: INDEXED_SOURCE\n'
            'اقرأ فقط الكلام المحدد الذي سيسمعه المشاهد. الكلام السابق واللاحق خارج المقطع غير معروض. '
            'لا تعوض نقصا بمعرفتك بالقصة أو بقبول محرر سابق. الوسط بين النافذتين موجود، '
            'لكن نتيجة حدث في الوسط لا تغلق حدثا جديدا بدأ في آخر المقطع. '
            'opening: هل تبدأ جملة مفهومة وتعرف الشخص والموقف اللازمين لفهم فعله؟ '
            'حدد في setup صفوف التعريف الموجودة هنا. لا تفترض مرجع ضمير أو شخص من خارج النص. '
            'condition: هل يتوقف فهم الفعل أو الحكم على حالة للشخص أو شرط؟ '
            'إذا احتاج تفسير الفعل معرفة حال فاعله أو اختلافه عن أصحابه فاختر needed=true. '
            'present=true فقط إذا ذكر الشرط داخل نافذة البداية، وحدد صفوفه في evidence. '
            'اسم الشخص أو فعل لاحق لا يثبت شرطا لم يذكر. إذا لزم شرط ولم يذكر فالبداية missing_setup. '
            'إن لم يلزم شرط فاختر needed=false وpresent=false ومرجع evidence فارغا. '
            'ending: حدد في latest_event آخر حدث أو سؤال بدأ داخل نافذة النهاية. '
            'حدد في outcome صفوف نتيجته أو جوابه التي تصل إلى آخر صف محدد. '
            'إذا بدأ موقف جديد بلا نتيجة أو جواب فاختر unfinished، ولا تستعر نتيجة موقف أسبق. '
            'إذا قطعت الجملة فاختر fragment، ولعدم الحسم اختر unclear. '
            'لا تطلب بقية القصة الكبرى عندما تكون نتيجة هذا الحدث مكتملة بالفعل. '
            'كل مرجع first_id وlast_id يحدد صفوفا متصلة داخل نافذته فقط. اختر صفوفا تحتوي '
            'ثلاث كلمات مصدر على الأقل. outcome المكتمل ينتهي بمعرف آخر صف في ENDING_SELECTED. '
            'الصلاة على النبي أو التحية وحدها ليست تعريفا للشخص وحالته ولا نتيجة للحدث. '
            'الصفوف نفسها هي الدليل الحرفي وسيستخرجها التطبيق؛ لا تنسخ أي اقتباس ولا تلخصه في حقول المراجع. '
            'عند الرفض يجوز المرجع الفارغ first_id="" وlast_id="". '
            'اشرح كل وصلة بجملة عربية قصيرة ووافق بين الشرح والحالة. أعد JSON فقط.\n'
            'CURRENT_EDGES: '+json.dumps({'opening':'u'+str(first),'ending':'u'+str(last)})+
            '\nOPENING_SELECTED [id,role,text]:\n'+json.dumps(table['opening'],ensure_ascii=False,separators=(',',':'))+
            '\nENDING_SELECTED [id,role,text]:\n'+json.dumps(table['ending'],ensure_ascii=False,separators=(',',':')))
        return prompt,contract(table,True)
    prompt = ('STAGE: EDGE CUT CONTENT\n'
        'اقرأ فقط ما سيسمعه مشاهد هذا المقطع. لم يعرض لك كلام قبل المقطع أو بعده عمدا. '
        'لا تستعمل معرفتك بالقصة أو بالدين لتعويض كلمات ناقصة، ولا تفترض أن المحرر السابق أصاب. '
        'هذه نافذتا أول المقطع وآخره؛ الوسط بينهما موجود لكنه ليس دليلا على اكتمال آخر حدث جديد. '
        'opening: هل تبدأ عبارة مفهومة وتعرف الشخص والموقف اللازمين لفهم فعله؟ '
        'انسخ في setup عبارة قصيرة من الصفوف المعروضة تعرف ذلك. '
        'condition: هل يتوقف تفسير الفعل أو الحكم على حالة للشخص أو شرط؟ '
        'مثل اختلاف حال الفاعل عن أصحابه أو قيد على السؤال: needed=true. '
        'present=true فقط إذا وجدت نص هذا الشرط داخل نافذة البداية، مع اقتباسه في evidence. '
        'ذكر اسم الشخص أو فعل لاحق لا يثبت شرطا مسكوتا عنه. إذا كان الشرط لازما ولا يذكر هنا '
        'فاختر missing_setup. لا تخمن حاله من قصة تعرفها. '
        'ending: حدد في latest_event آخر حدث أو سؤال بدأ فعلا في آخر المقطع. '
        'أين تنتهي نتيجته أو إجابته؟ انسخها في outcome حتى نهاية آخر صف محدد. '
        'لا تجعل نتيجة حدث أسبق خاتمة لشخص أو مشكلة ظهرت بعدها. '
        'ذكر اسم جديد أو بدء سؤال أو وعد أو أمر من دون نتيجته ليس إغلاقا. '
        'إن لم يعرض حل آخر حدث فاختر unfinished. عدم عرض تاريخ القصة الأكبر لا يعيب حدثا مكتملا. '
        'إذا اقتطعت الجملة فاختر fragment؛ إذا لم تستطع الحسم فاختر unclear. '
        'كل مرجع first_id وlast_id يحدد صفوفا متصلة داخل نافذته، والاقتباس حرفي قصير من تلك الصفوف '
        'من ثلاث كلمات على الأقل. لا تغير كلمات المصدر ولا تقتبس الصلاة على النبي وحدها كتعريف أو نتيجة. '
        'للرفض يجوز المرجع الفارغ: first_id وlast_id وquote كلها فارغة. '
        'إذا لم يوجد شرط لازم فاختر needed=false وpresent=false وevidence فارغا. '
        'اشرح كل وصلة بجملة عربية قصيرة. أعد JSON فقط.\n'
        'CURRENT_EDGES: '+json.dumps({'opening': 'u'+str(first), 'ending': 'u'+str(last)})+
        '\nOPENING_SELECTED [id,role,text]:\n'+json.dumps(table['opening'], ensure_ascii=False, separators=(',', ':'))+
        '\nENDING_SELECTED [id,role,text]:\n'+json.dumps(table['ending'], ensure_ascii=False, separators=(',', ':')))
    return prompt, contract(table)


def _reference(value, units, rows, required=False, ending=None, references=False):
    if not any(value.values()):
        if required:
            raise ValueError('A complete edge needs literal evidence inside the selected words.')
        return None
    ids = {row[0] for row in rows}
    if value['first_id'] not in ids or value['last_id'] not in ids:
        raise ValueError('Boundary evidence cannot borrow excluded source context.')
    a, b = int(value['first_id'][1:]), int(value['last_id'][1:])
    if a > b or ending is not None and b != ending:
        raise ValueError('The outcome evidence must reach the actual last selected row.')
    source = normalise(' '.join(u['text'] for u in units[a:b+1])).split()
    if references:
        if len(source)<3 or not arabic_text(' '.join(source)):
            raise ValueError('Boundary evidence needs at least three selected source words.')
        return a,b
    phrase = normalise(value['quote']).split()
    if (len(phrase) < 3 or not arabic_text(value['quote']) or
            not any(source[i:i+len(phrase)] == phrase for i in range(len(source)-len(phrase)+1)) or
            ending is not None and source[-len(phrase):] != phrase):
        raise ValueError('Boundary evidence did not quote its exact selected source span.')
    return a, b


def decode(answer, units, first, last, scope, references=False):
    table = panels(units, first, last, scope)
    if not conforms(answer, contract(table,references)):
        raise ValueError('The selected-content response did not match its source contract.')
    opening, ending = answer['opening'], answer['ending']
    if any(not arabic_text(answer[edge]['reason']) for edge in ('opening', 'ending')):
        raise ValueError('Each selected-content edge needs an Arabic explanation.')
    condition = opening['condition']
    setup = _reference(opening['setup'], units, table['opening'], opening['status'] == 'complete',references=references)
    condition_span = _reference(condition['evidence'], units, table['opening'], condition['present'],references=references)
    if (not condition['needed'] and (condition['present'] or condition_span is not None) or
            not condition['present'] and condition_span is not None):
        raise ValueError('The condition flags contradict their selected-source evidence.')
    event = _reference(ending['latest_event'], units, table['ending'], ending['status'] == 'complete',references=references)
    outcome = _reference(ending['outcome'], units, table['ending'], ending['status'] == 'complete',
                         ending=last if ending['status'] == 'complete' else None,references=references)
    if event and outcome and outcome[1] < event[0] and (not references or ending['status']=='complete'):
        raise ValueError('An earlier outcome cannot finish a later event.')
    faults = []
    if opening['status'] != 'complete' or condition['needed'] and not condition['present']:
        faults.append('complete_start')
    if ending['status'] != 'complete':
        faults.append('complete_end')
    if faults:
        raise SourceQualityError(' '.join(answer[e]['reason'] for e in ('opening', 'ending')), faults)
    proof={'protocol':REFERENCE_PROTOCOL if references else PROTOCOL,
           **boundary_context.binding(units,first,last,scope),'reading':copy.deepcopy(answer)}
    if references:
        proof['source_evidence']={name:{'first_id':'u'+str(a),'last_id':'u'+str(b),
            'text':' '.join(u['text'] for u in units[a:b+1])}
            for name,span in (('setup',setup),('condition',condition_span),('latest_event',event),('outcome',outcome))
            if span is not None for a,b in [span]}
    return {'first':first,'last':last,'changed':False,'codes':[],'proof':proof}


def valid_proof(proof, units, first, last, scope):
    if not isinstance(proof, dict) or proof.get('protocol') not in (PROTOCOL,REFERENCE_PROTOCOL):
        return False
    try:
        if not all(proof.get(k)==v for k,v in boundary_context.binding(units,first,last,scope).items()):
            return False
        found=decode(proof.get('reading'),units,first,last,scope,references=proof['protocol']==REFERENCE_PROTOCOL)
        return (found['changed'] is False and (proof['protocol']!=REFERENCE_PROTOCOL or
                proof.get('source_evidence')==found['proof']['source_evidence']))
    except (ValueError, KeyError, TypeError, IndexError):
        return False

def semantic_flags(answer):
    try:
        opening,ending=answer['opening'],answer['ending'];condition=opening['condition']
        if (opening['status'] not in ('complete','missing_setup','fragment','unclear') or
                ending['status'] not in ('complete','unfinished','fragment','unclear') or
                type(condition['needed']) is not bool or type(condition['present']) is not bool):return None
        return (opening['status'],ending['status'],condition['needed'],condition['present'])
    except (ValueError,KeyError,TypeError):return None

def correction_request(answer,units,first,last,scope,error):
    flags=semantic_flags(answer)
    if flags is None:return None
    prompt,schema=request(units,first,last,scope,references=True)
    opening=schema['properties']['opening']['properties'];ending=schema['properties']['ending']['properties']
    opening['status']['enum']=[flags[0]];ending['status']['enum']=[flags[1]]
    for name,value in zip(('needed','present'),flags[2:]):opening['condition']['properties'][name]['enum']=[value]
    prompt+=('\nMODE: FIX_SOURCE_REFERENCES_ONCE\nSOURCE_REFERENCE_ERROR: '+error[:300]+
        '\nCorrect only invalid source references against the SAME selected rows. '
        'The previous status and condition flags are fixed by the schema and cannot be upgraded. '
        'A complete evidence span needs at least three source words, across adjacent rows if necessary; '
        'a complete ending outcome reaches the actual last selected row. Never invent or copy new words. '
        'This fixes evidence fields only and cannot overrule an incomplete semantic decision.')
    return prompt,schema,flags
