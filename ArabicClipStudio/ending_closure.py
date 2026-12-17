"""A fixed opening and one source-bound proposal for a complete ending.

Source words choose the ending before audio can choose a pause. This read
sees the exact last selected words beside what follows, without earlier
approval messages or generated titles. A changed end repeats all reviews.
"""
import copy
import hashlib
import json
import re

from cut_decisions import conforms
from editorial_review import SourceQualityError
from passages import arabic_text,normalise

PROTOCOL='ending_lookahead_v1'
SOURCE_PROTOCOL='source_ending_lookahead_v1'
COMBINED_PROTOCOL='selected_and_context_edges_v5'
BINDERS={'في','علي','الي','عن','من','مع','بين','ان','بان','وان','لان','لانه','لانها',
         'حتي','كي','لكي','اذا','لو','لكن','ولكن','بسبب','رغم','قبل','بعد','لما'}
ORDINALS={'الاول','الاولي','الثاني','الثانية','الثالث','الثالثة','الرابع','الرابعة',
          'الخامس','الخامسة','السادس','السادسة','السابع','السابعة','الثامن','الثامنة'}
HEADINGS={'القضية','والقضية','النقطة','والنقطة','الخطوة','والخطوة','المسالة','والمسالة','الفائدة','والفائدة'}
NUMBERS={'واحد','اثنين','اتنين','ثنين','ثلاثة','اربعة','خمسة','ستة','سبعة','ثمانية','تسعة','عشرة',
         'اولا','ثانيا','ثالثا','رابعا','خامسا','سادسا'}
DISPUTED_KEEP = re.compile(
    r'\b(?:لا (?:يمكن|يصح) (?:اغلاق|انهاء|ايقاف) (?:النقط[هة]|المسال[هة]|الجواب|المقطع)|'
    r'(?:الفكر[هة]|المسال[هة]|الجمل[هة]|الاجاب[هة]|الجواب) (?:لم (?:تنته|ينته|تكتمل|يكتمل)|غير مكتمل[هة]?))\b')


def disputes_keep(reason):
    return bool(DISPUTED_KEEP.search(normalise(reason)))


def marker_offsets(words):
    for i in range(1,len(words)-1):
        heading=words[i] in HEADINGS and words[i+1] in ORDINALS
        numbered=words[i]=='طيب' and words[i+1] in NUMBERS
        recap=(words[i:i+3]==['طيب','اذا','قلنا'] and
               any(w in NUMBERS|ORDINALS for w in words[i+3:i+7]))
        intro=words[i:i+3] in [['والمشكلة','سبحان','الله'],['المشكلة','سبحان','الله']]
        if heading or numbered or recap or intro:yield i


def reserved_edges(atomic):
    """Make actual word edges selectable even inside a long source cue."""
    words=[];bounds={0:0}
    for i,row in enumerate(atomic):
        words.extend(normalise(row['text']).split());bounds[len(words)]=i+1
    return sorted({bounds[i] for i in marker_offsets(words) if i in bounds})


def fragment(units,first,last):
    if units[last].get('_scene_pending_command'):return True
    words=normalise(' '.join(u['text'] for u in units[first:last+1])).split()
    if not words:return True
    # A recogniser's full stop cannot finish a preposition or connector.
    # An explicit mention of that word is a different, complete statement.
    mention=re.search(r'(?:كلمة|لفظ|حرف|اداة|مصطلح)(?: (?:الجر|الربط))? '+re.escape(words[-1])+r'$', ' '.join(words[-8:]))
    adverb=words[-2:] in [['من','قبل'],['فيما','بعد'],['ما','في']]
    if words[-1] in BINDERS and mention is None and not adverb:return True
    tail=' '.join(words[-8:])
    intro=re.search(r'(?:^| )(?:و?المشكلة|و?المهم) (?:سبحان الله|ان|انه|اني|اللي)$',tail)
    if intro:
        before=tail[:intro.start()].split()
        return not before or before[-1].lstrip('و') not in {'هو','هي','هذا','هذه','تلك','ذلك'}
    return False


def panels(units,first,last,*,whole_source=False):
    if not 0<=first<=last<len(units):raise ValueError('Invalid ending source range.')
    low=last;count=len(units[last]['text'].split())
    while low>first and count<150 and units[last]['end']-units[low-1]['start']<=90:
        low-=1;count+=len(units[low]['text'].split())
    high=last;count=0
    while high+1<len(units):
        row=units[high+1];size=len(row['text'].split())
        if (count+size>280 or row['end']-units[last]['end']>90 or
                row['start']-units[high]['end']>8 and (not whole_source or high>last)):break
        high+=1;count+=size
    return {'heard':[['u'+str(i),units[i]['text']] for i in range(low,last+1)],
            'not_heard':[['u'+str(i),units[i]['text']] for i in range(last+1,high+1)],
            'first':first,'last':last,'tail_first':low,'lookahead_last':high,
            'source_end':last==len(units)-1,'lookahead_limited':high<len(units)-1}


def topic_stub(units,first,last):
    words=normalise(' '.join(u['text'] for u in units[first:last+1])).split()
    following=panels(units,first,last)['not_heard']
    after=normalise(' '.join(r[1] for r in following)).split()
    if not after or after[0] not in {'ليش','ليه','لماذا'}:return False
    # A short numbered introduction at the end, followed immediately by its
    # unheard "why", is not the conclusion of the preceding teaching point.
    return any(words[i] in HEADINGS and words[i+1] in ORDINALS
               for i in range(max(8,len(words)-16),len(words)-1))


def choices(units,first,last,minimum,maximum,clause_edge=None,*,whole_source=False):
    table=panels(units,first,last,whole_source=whole_source)
    question=units[first].get('_structure_query_end',-1)
    possible=[i for i in range(table['tail_first'],table['lookahead_last']+1)
              if minimum<=units[i]['end']-units[first]['start']<=maximum and
              (question<0 or i>question) and
              (i==last or clause_edge is None or clause_edge(units,i,False))]
    if len(possible)>96:
        # Keep nearby choices and an even sample of the full printed horizon.
        keep={last,*sorted(possible,key=lambda i:abs(i-last))[:32]}
        keep.update(possible[round(n*(len(possible)-1)/63)] for n in range(64))
        possible=[i for i in possible if i in keep]
    return table,{'u'+str(i):i for i in possible}


def anchors(table):
    return {'tail_quote':' '.join(' '.join(r[1] for r in table['heard']).split()[-8:]),
            'next_quote':' '.join(' '.join(r[1] for r in table['not_heard']).split()[:6])}


def contract(options,table,*,constrained=False):
    fields={
        'action':{'type':'string','enum':['keep','trim','extend','unresolved']},
        'end_id':{'type':'string','enum':['']+list(options)},
        'tail':{'type':'string','enum':['resolved','fragment','new_point','question','example','qualification','unclear']},
        'continuation':{'type':'string','enum':['independent','optional','required','source_end','unknown']},
        'tail_quote':{'type':'string','enum':[anchors(table)['tail_quote']]},
        'next_quote':{'type':'string','enum':[anchors(table)['next_quote']]},
        'reason':{'type':'string','minLength':1,'maxLength':320}}
    def object_with(properties):
        return {'type':'object','additionalProperties':False,'properties':properties,'required':list(properties)}

    if not constrained:
        return object_with(fields)
    last = table['last']
    continuation = ['independent','optional','required','unknown']
    if table['source_end']:
        continuation.append('source_end')
    cases = []
    for action,ends,tails,following in (
            ('keep',[name for name,i in options.items() if i == last],['resolved'],
             [kind for kind in continuation if kind in ('independent','optional','source_end')]),
            ('trim',[name for name,i in options.items() if i < last],fields['tail']['enum'],continuation),
            ('extend',[name for name,i in options.items() if i > last],
             [tail for tail in fields['tail']['enum'] if tail != 'new_point'],['required']),
            ('unresolved',[''],fields['tail']['enum'],continuation)):
        if ends:
            cases.append(object_with({**fields,'action':{'type':'string','enum':[action]},
                'end_id':{'type':'string','enum':ends},'tail':{'type':'string','enum':tails},
                'continuation':{'type':'string','enum':following}}))
    return {'anyOf':cases}


def request(units,first,last,minimum,maximum,clause_edge=None,*,whole_source=False,constrained=False,premise_end=None):
    table,options=choices(units,first,last,minimum,maximum,clause_edge,whole_source=whole_source)
    prompt=('STAGE: ENDING CLOSURE\nMODE: FIXED_OPENING_LOOKAHEAD\n'
        'افحص النهاية فقط. البداية ثابتة ولا تقترح تغييرها ولا تكتب عنوانا أو ملخصا. '
        'LAST_HEARD داخل المقطع، FIRST_NOT_HEARD خارجه. اقرأهما متجاورين قبل إصدار الحكم. '
        'هذا فحص لاكتمال الفكرة لا لاكتمال جملة أو لوجود سكتة في الصوت. '
        'تحقق من آخر سؤال أو مثال أو نقطة مرقمة أو مقارنة أو استثناء بدأ فعلا داخل المسموع. '
        'لا تستعمل خلاصة قديمة لإغلاق بداية جديدة دخلت بعد تلك الخلاصة. '
        'طرح عنوان النقطة التالية دون شرحها new_point؛ احذف عنوانها من النهاية بدلا من ضمه إلى النقطة السابقة. '
        'إذا كانت الكلمات التالية تكمل نفس الجملة أو تقدم سبب التفضيل أو نتيجة المثال أو قيدا لازما فهي required. '
        'ذكر الرأي وحده لا يجيب لماذا؛ مقدمات المثال ووصف طرفيه لا يعوضان نتيجته. '
        +('اقرأ أول صف غير مسموع حرفيا قبل أي صف بعده. قد يليه السلام أو موضوع مستقل، لكن ذلك لا يجعل الصف الأول سلاما. '
          'إذا أكمل أول الكلام غير المسموع شرح الطريقة أو الدليل أو المثال أو جواب أحد الطرفين في المسألة نفسها فهو required، '
          'ولو كانت آخر جملة مسموعة سليمة. أبق المثال التطبيقي إلى أن ينتهي واحتفظ بتصحيح له أثر. '
          'التحية أو تكرار النتيجة دون معنى جديد optional. السؤال المستقل independent. '
          if whole_source else
          'إذا أتم المتحدث النتيجة بالفعل ثم أضاف مثالا اختياريا، فالتفصيل optional ولا تجبره على ضمه. ')+
        'لا تطلب بقية الدرس بعد اكتمال النقطة المحددة. الجملة المقطوعة أو السؤال الحقيقي دون جوابه لا يقبلان keep. '
        'tail_quote اقتباس حرفي من آخر المسموع ينتهي بنفس آخر كلماته، لا من وسطه. '
        'next_quote اقتباس حرفي يبدأ بأول الكلمات غير المسموعة؛ اتركه فارغا فقط إن كانت نافذتها فارغة. '
        'الاقتباس ثلاثة ألفاظ على الأقل متى وجدت؛ لا تصلح الكلمات ولا تضف معرفة من خارج المصدر. '
        'keep: نفس end_id الحالي مع tail=resolved وcontinuation مستقلة أو اختيارية أو نهاية المصدر الفعلية. '
        'trim: آخر صف يدخل قبل الحد الحالي. extend: آخر صف يدخل بعده لإتمام نفس الفكرة فقط. '
        'كل صف بين البداية الثابتة وآخر صف تختاره سيبقى مسموعا؛ لا تحذف وسط القصة. '
        'إذا لم تعرض الخيارات نهاية صحيحة فاختر unresolved وend_id فارغ؛ لا توافق على حد غير مكتمل. '
        'أي تغيير اقتراح غير معتمد يعيد فحص النص كله والنقطة الواحدة والصوت. السبب بالعربية. JSON فقط.\n'
        'FIXED_OPENING: '+json.dumps(['u'+str(first),units[first]['start'],' '.join(units[first]['text'].split()[:45])],ensure_ascii=False)+'\n'
        'CURRENT_END: '+json.dumps(['u'+str(last),units[last]['end']])+'\n'
        'LAST_HEARD [id,text]:\n'+json.dumps(table['heard'],ensure_ascii=False,separators=(',',':'))+'\n'
        'FIRST_NOT_HEARD [id,text]:\n'+json.dumps(table['not_heard'],ensure_ascii=False,separators=(',',':'))+'\n'
        'ACTUAL_SOURCE_END: '+json.dumps(table['source_end'])+'\n'
        'LOOKAHEAD_LIMITED: '+json.dumps(table['lookahead_limited'])+'\n'
        'END_CHOICES [last_included_id,direction,end_clock]:\n'+json.dumps(
            [[label,'keep' if i==last else 'trim' if i<last else 'extend',units[i]['end']]
             for label,i in options.items()],ensure_ascii=False,separators=(',',':')))
    if type(premise_end) is int and first < premise_end <= last:
        premise = ' '.join(unit['text'] for unit in units[first:premise_end+1]).split()
        if len(premise)>100:
            premise = premise[:65]+['…']+premise[-35:]
        prompt += ('\nOPENING QUESTION OR PREMISE:\n'+' '.join(premise)+
                   '\nأجب عن المسألة في هذه المقدمة. إعادة ذكر الإشكال ليست نتيجة. '
                   'قد يكون السؤال التالي توضيحا لازما حتى يكتمل جواب المسألة الأولى.')
    return prompt,contract(options,table,constrained=constrained)


def binding(units,first,last,*,whole_source=False):
    def digest(value):return hashlib.sha256(value.encode()).hexdigest()
    return {'first':first,'last':last,'start':units[first]['start'],'end':units[last]['end'],
        'selected_sha256':digest(normalise(' '.join(u['text'] for u in units[first:last+1]))),
        'lookahead_sha256':digest(json.dumps(panels(units,first,last,whole_source=whole_source),
                                            ensure_ascii=False,sort_keys=True))}


def decode(answer,units,first,last,minimum,maximum,clause_edge=None,*,whole_source=False):
    table,options=choices(units,first,last,minimum,maximum,clause_edge,whole_source=whole_source)
    if not conforms(answer,contract(options,table)):raise ValueError('The ending decision did not match its literal source anchors and cut choices.')
    if not arabic_text(answer['reason']):raise ValueError('The ending needs an Arabic source explanation.')
    heard=normalise(' '.join(r[1] for r in table['heard'])).split()
    after=normalise(' '.join(r[1] for r in table['not_heard'])).split()
    tail=normalise(answer['tail_quote']).split();following=normalise(answer['next_quote']).split()
    if (len(tail)<min(3,len(heard)) or len(tail)>24 or tail!=heard[-len(tail):] or
            (not after and following) or (after and (len(following)<min(3,len(after)) or following!=after[:len(following)]))):
        raise ValueError('Ending evidence needs the literal selected suffix and following source prefix.')
    action=answer['action'];label=answer['end_id']
    if action=='unresolved':
        if label:raise ValueError('An unresolved ending cannot select a cut.')
        raise SourceQualityError(answer['reason'],['complete_end'])
    if not label:raise ValueError('An ending decision needs its printed end row.')
    target=options[label]
    if (action=='trim' and target>=last or action=='extend' and target<=last or action=='keep' and target!=last):
        raise ValueError('The ending action and cut direction disagree.')
    if answer['continuation']=='source_end' and not table['source_end']:
        raise SourceQualityError('The recording continues after this cut.',['complete_end'])
    if action=='keep' and fragment(units,first,last):
        raise SourceQualityError('The last selected words leave an unfinished phrase: '+answer['tail_quote'],['complete_end'])
    if action=='keep' and topic_stub(units,first,last):
        raise SourceQualityError('The cut starts another numbered point but leaves its explanation outside.',['complete_end'])
    if action=='keep' and (answer['tail']!='resolved' or answer['continuation'] in ('required','unknown')):
        raise SourceQualityError(answer['reason'],['complete_end'])
    if answer['tail']=='new_point' and action!='trim':
        raise SourceQualityError('The next independent point needs an ending before it starts.',['complete_end'])
    if whole_source and action=='extend' and answer['continuation']!='required':
        raise ValueError('An extension needs speech that completes or supports the selected point.')
    if fragment(units,first,target):raise SourceQualityError('The proposed last words still leave an unfinished phrase.',['complete_end'])
    changed=target!=last
    return {'first':first,'last':target,'changed':changed,'codes':['complete_end'] if changed else [],
        'reason':answer['reason'],'proof':None if changed else
        {'protocol':SOURCE_PROTOCOL if whole_source else PROTOCOL,
         **binding(units,first,last,whole_source=whole_source),'reading':copy.deepcopy(answer)}}


def valid(proof,units,first,last,minimum,maximum):
    try:
        if not isinstance(proof,dict) or proof.get('protocol') not in (PROTOCOL,SOURCE_PROTOCOL):return False
        found=decode(proof.get('reading'),units,first,last,minimum,maximum,
                     whole_source=proof['protocol']==SOURCE_PROTOCOL)
        return not found['changed'] and found['proof']==proof
    except (ValueError,KeyError,TypeError,IndexError):return False


def combine(base,ending,units,first,last,scope,minimum,maximum):
    from boundary_context import binding as source_binding,valid_proof
    from boundary_intents import NARRATIVE_PROTOCOL
    if (not isinstance(base,dict) or base.get('protocol')!=NARRATIVE_PROTOCOL or
            not valid_proof(base,units,first,last,scope,minimum,maximum) or
            not valid(ending,units,first,last,minimum,maximum)):
        raise ValueError('The ending and both earlier boundary reads need the same unchanged source.')
    return {'protocol':COMBINED_PROTOCOL,**source_binding(units,first,last,scope),
            'base':copy.deepcopy(base),'ending':copy.deepcopy(ending)}


def valid_combined(proof,units,first,last,scope,minimum,maximum):
    try:return (isinstance(proof,dict) and proof.get('protocol')==COMBINED_PROTOCOL and
        combine(proof.get('base'),proof.get('ending'),units,first,last,scope,minimum,maximum)==proof)
    except (ValueError,KeyError,TypeError,IndexError):return False


def candidates(atomic,originals,minimum,maximum):
    """Reserve real source edges before a new point or a dangling tail."""
    from source_edge_variants import _span,continuation_end
    seen={(s['first'],s['last']) for s in originals};result=[]
    def add(original,end,kind):
        key=original['first'],end
        if key in seen or not original['first']<=end<len(atomic):return
        if original.get('question_end',-1)>=0 and end<=original['question_end']:return
        if not minimum<=atomic[end]['end']-atomic[original['first']]['start']<=maximum:return
        seen.add(key);result.append((_span(original,*key),kind))
    for original in originals:
        first,last=original['first'],original['last'];words=[];bounds={0:first}
        for i in range(first,last+1):
            words.extend(normalise(atomic[i]['text']).split());bounds[len(words)]=i+1
        for offset in marker_offsets(words):
            if offset>=max(1,len(words)-45) and offset in bounds:
                unfinished=words[offset:] in [['والمشكلة','سبحان','الله'],['المشكلة','سبحان','الله']]
                add(original,bounds[offset]-1,'before_unfinished_tail' if unfinished else 'before_next_point')
        if fragment(atomic,first,last):
            end=continuation_end(atomic,first,last)
            if end is not None:add(original,end,'unfinished_tail_continuation')
    return result
