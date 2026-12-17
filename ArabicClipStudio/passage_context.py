"""Plan the complete source point before overlap filtering or audio trimming.

This map proposes a contiguous passage. It is never a text/audio approval.
Its setup, answer and qualifications all have to occur inside the proposed
source. The existing full-cut reviews still decide whether it can be saved.
"""
import copy
import hashlib
import json

from cut_decisions import conforms
from editorial_review import SourceQualityError
from passages import arabic_text,normalise
import ending_closure

PROTOCOL='whole_passage_context_v1'
COMBINED_PROTOCOL='selected_and_context_edges_v6'
GUIDANCE=('\nCOMPLETE_POINT_SCOPE: Retain the complete source discussion of the specific question or claim, necessary setup, '
    'reasoning, same-point examples, outcome and qualifications together. A short answer '
    'without its premise is not standalone. Connected steps required to answer one specific '
    'question can be one point. Rhetorical questions and supporting examples are not new '
    'issues by themselves. Separate independently introduced questions, not every sub-step. '
    'Do not select a quotable sentence from the middle while the same point is still being explained around it. '
    'Keep substantive same-point examples and reasoning, not just enough words to guess the topic. '
    'Do not prefer a shorter cut or remove context for pace.\n')


def opening_dependent(units,first,last):
    words=normalise(' '.join(u['text'] for u in units[first:min(last+1,first+4)])).split()
    causal={'لان','لانه','لانها','ولان','ولانه','ولانها','لذلك','ولذلك','بالتالي','فبالتالي'}
    return bool(words and (words[0] in causal or
        words[0] in {'ليش','ليه','لماذا'} and len(words)>1 and words[1] in causal))


def window(units,first,last,before=180,after=180):
    if type(first) is not int or type(last) is not int or not 0<=first<=last<len(units):
        raise ValueError('Invalid passage source seed.')
    a,b=first,last;count=0
    for i in range(first-1,-1,-1):
        n=len(units[i]['text'].split())
        if units[first]['start']-units[i]['start']>before or count+n>2*before:break
        a=i;count+=n
    count=0
    for i in range(last+1,len(units)):
        n=len(units[i]['text'].split())
        if units[i]['end']-units[last]['end']>after or count+n>2*after:break
        b=i;count+=n
    return {'first':a,'last':b,'before':before,'after':after,
        'limited_before':a>0,'limited_after':b<len(units)-1,
        'rows':[[i-a,units[i]['text']] for i in range(a,b+1)]}


def contract(view,first,last):
    n=len(view['rows'])-1
    integer=lambda:{'type':'integer','minimum':-1,'maximum':n}
    reference=lambda:{'type':'object','additionalProperties':False,
        'properties':{'first_row':integer(),'last_row':integer()},'required':['first_row','last_row']}
    fields={'status':{'type':'string','enum':['complete','need_context','no_complete_point']},
        'focus_row':{'type':'integer','minimum':first-view['first'],'maximum':last-view['first']},
        'first_row':integer(),'last_row':integer(),'setup':reference(),'answer':reference(),
        'qualifications':{'type':'array','maxItems':5,'items':reference()},
        'before_relation':{'type':'string','enum':['previous_point','filler','same_point','source_start','unknown']},
        'after_relation':{'type':'string','enum':['next_point','filler','same_point','source_end','unknown']},
        'need_before':{'type':'boolean'},'need_after':{'type':'boolean'},
        'reason':{'type':'string','minLength':1,'maxLength':320}}
    return {'type':'object','additionalProperties':False,'properties':fields,'required':list(fields)}


def request(units,first,last,view,minimum,maximum):
    prompt=('STAGE: COMPLETE PASSAGE CONTEXT\nMODE: SOURCE_DEPENDENCY_MAP\n'
        'أنت تختار فقرة مكتملة من المصدر، لا تصوت على جودة قص سابق. حدود SEED أولية وقد تقطع السبب أو الجواب. '
        'اختر نقطة محددة داخل SEED، ثم حدد كل المصدر اللازم لفهمها مستقلة: السؤال أو الدعوى، '
        'تعريف الشخص أو الحالة والشرط الضروري، الشرح والحجة والمثال ونتيجته والقيد أو التصحيح. '
        'يمكن تغيير البداية والنهاية معا؛ لا تحافظ على بداية ناقصة لمجرد أن صوتها نظيف. '
        'لا تعتبر عنوانا أو جوابا قصيرا بلا السؤال الكامل فقرة مستقلة. لا تستعر السؤال أو التعريف من الصفوف التي ستستبعدها. '
        'إذا بدأ النص لأن أو لماذا ثم لأن فابحث عن الدعوى التي يعللها قبل SEED. '
        'إذا عرضت قصة فاحتفظ بتعريف أصحابها وحالتهم وسبب المثال والنتيجة اللازمة، لا لقطة من وسطها. '
        'كل الأسئلة البلاغية وخطوات نفس الجواب والأدلة والأمثلة التابعة له تبقى معه. '
        'لا تقسمها لمجرد تغير المتكلم أو ظهور علامة استفهام. لا تجمع أسئلة مستقلة تحت موضوع عام. '
        'لا تبحث عن أقصر فقرة؛ احتفظ بالسياق المفيد ولو أصبحت أطول. لا تضف كلاما لا يخدم نفس النقطة. '
        'يمكن حذف التحية والحشو المستقل فقط وتصنيفهما filler، لا حذف ظروف السؤال أو شرطه أو مثال يشرحه. '
        'اختر من بداية شرح النقطة المحددة إلى اكتمال مناقشتها، لا جملة يمكن اقتباسها من وسط الشرح. '
        'تفسير السبب والأمثلة الجوهرية التابعة لنفس السؤال تبقى معه حتى ينتقل إلى نقطة مستقلة. '
        'اقرأ الكلمات التي تسبق البداية المقترحة وتلي النهاية: إذا كانت شرطا أو تعريفا أو شرحا أو تصحيحا ضروريا فأدخله. '
        'focus_row داخل SEED ويعين النقطة التي ستحتفظ بها. first_row أول صف مسموع وlast_row آخر صف مسموع، '
        'وكل الصفوف بينهما تدخل بلا حذف. setup يبدأ بأول صف اخترته، وanswer ينتهي بآخر صف اخترته. '
        'كل setup وanswer وqualifications داخل الحدود المختارة وتحتوي ثلاثة ألفاظ فعلية على الأقل من المصدر. '
        'before_relation يصنف الكلام المستبعد قبل بدايتك، وafter_relation يصنف المستبعد بعد نهايتك. '
        'إذا كان أيهما يكمل مناقشة نفس النقطة فاختر same_point وأدخل الجزء اللازم في الحدود. '
        'لا تقل complete مع same_point أو unknown خارجها؛ نهاية الموضوع العام ليست مطلوبة لكن النقطة المحددة كاملة مطلوبة. '
        'إذا كان التعريف أو اكتمال الجواب خارج النافذة فأعد need_context وحدد الجهة؛ سيقرأ التطبيق مصدرا أوسع مرة واحدة. '
        'إذا لا توجد نقطة مستقلة قابلة للعرض فأعد no_complete_point. للحالتين ضع الحدود والمراجع -1. '
        'لا تقل complete مع حاجة إلى كلام محذوف. لا تختلق معلومات أو توقيتا ولا تصلح التفريغ. '
        'هذه خريطة مصدر غير معتمدة؛ أي تغيير يعيد فحص النص الكامل والنقطة الواحدة والصوت. السبب بالعربية وJSON فقط.\n'
        'SEED [first_row,last_row]: '+json.dumps([first-view['first'],last-view['first']])+'\n'
        'LENGTH_SECONDS: '+json.dumps([minimum,maximum])+'\n'
        'MORE_SOURCE_EXISTS: '+json.dumps({'before':view['limited_before'],'after':view['limited_after']})+'\n'
        'SOURCE_ROWS [row,exact_text]:\n'+json.dumps(view['rows'],ensure_ascii=False,separators=(',',':')))
    return prompt,contract(view,first,last)


def decode(answer,units,first,last,view,minimum,maximum,clause_edge=None):
    if not conforms(answer,contract(view,first,last)):
        raise ValueError('The complete-passage map did not match its source-row contract.')
    if not arabic_text(answer['reason']):raise ValueError('The passage needs an Arabic source explanation.')
    if answer['status']!='complete':
        refs=[answer['setup'],answer['answer'],*answer['qualifications']]
        if (answer['first_row']!=-1 or answer['last_row']!=-1 or answer['qualifications'] or
                any(r!={'first_row':-1,'last_row':-1} for r in refs)):
            raise ValueError('An incomplete passage cannot select source boundaries or evidence.')
        if answer['status']=='need_context':
            if not(answer['need_before'] or answer['need_after']):
                raise ValueError('A context request needs its missing side.')
            return {'need_before':answer['need_before'],'need_after':answer['need_after'],'reason':answer['reason']}
        raise SourceQualityError(answer['reason'],['context'])
    if answer['need_before'] or answer['need_after']:
        raise SourceQualityError('The passage still needs excluded source context.',['context'])
    low,high=answer['first_row'],answer['last_row'];focus=answer['focus_row']
    if not 0<=low<=focus<=high<len(view['rows']):raise ValueError('The complete point must include its source focus.')
    a,b=view['first']+low,view['first']+high
    if (answer['before_relation'] in ('same_point','unknown') or
            answer['after_relation'] in ('same_point','unknown')):
        raise SourceQualityError('The selected boundaries still exclude part of the same point.',['context'])
    if (answer['before_relation']=='source_start')!=(a==0) or (answer['after_relation']=='source_end')!=(b==len(units)-1):
        raise ValueError('The passage boundary is not the claimed beginning or end of the recording.')
    if (a==view['first'] and view['limited_before']) or (b==view['last'] and view['limited_after']):
        raise SourceQualityError('The proposed boundary has no surrounding source in the reviewed window.',['context'])
    if not minimum<=units[b]['end']-units[a]['start']<=maximum:
        raise SourceQualityError('The complete point does not fit the passage length settings.',['context'])
    setup,finish=answer['setup'],answer['answer']
    if setup['first_row']!=low or finish['last_row']!=high:
        raise ValueError('Setup and answer evidence need the actual selected first and last rows.')
    for ref in [setup,finish,*answer['qualifications']]:
        x,y=ref['first_row'],ref['last_row']
        if not low<=x<=y<=high:raise ValueError('Required source evidence lies outside the chosen passage.')
        if len(normalise(' '.join(r[1] for r in view['rows'][x:y+1])).split())<3:
            raise ValueError('Each required source range needs at least three actual words.')
    if setup['last_row']>finish['last_row'] or finish['first_row']<setup['first_row']:
        raise ValueError('The explanation cannot precede its chosen setup.')
    query=units[first].get('_structure_query_end',-1)
    if query>=0:
        from source_edge_variants import permitted_edges
        starts,_=permitted_edges(units,first,last)
        if (a>first and a not in starts) or b<=query:
            raise SourceQualityError('The original complete question and its conditions need to remain inside.',['context'])
    if clause_edge and (not clause_edge(units,a,True) or not clause_edge(units,b,False)):
        raise ValueError('The passage boundaries do not have selectable source clocks.')
    if opening_dependent(units,a,b):
        raise SourceQualityError('The passage starts with an answer or reason before introducing its premise.',['complete_start'])
    if ending_closure.fragment(units,a,b) or ending_closure.topic_stub(units,a,b):
        raise SourceQualityError('The complete passage still leaves its last source point unfinished.',['complete_end'])
    digest=lambda s:hashlib.sha256(s.encode()).hexdigest()
    proof={'protocol':PROTOCOL,'seed_first':first,'seed_last':last,'first':a,'last':b,
        'start':units[a]['start'],'end':units[b]['end'],'before':view['before'],'after':view['after'],
        'source_sha256':digest(' '.join(u['text'] for u in units[a:b+1])),
        'window_sha256':digest(json.dumps(view,ensure_ascii=False,sort_keys=True)),
        'reading':copy.deepcopy(answer)}
    codes=(['complete_start'] if a!=first else [])+(['complete_end'] if b!=last else [])
    return {'first':a,'last':b,'changed':(a,b)!=(first,last),'codes':codes,
        'reason':answer['reason'],'context_complete':True,'proof':proof}


def valid(proof,units,first,last,minimum,maximum):
    try:
        if not isinstance(proof,dict) or proof.get('protocol')!=PROTOCOL:return False
        expanded=max(360,min(900,maximum))
        if proof.get('before') not in (180,expanded) or proof.get('after') not in (180,expanded):return False
        x,y=proof['seed_first'],proof['seed_last']
        view=window(units,x,y,proof['before'],proof['after'])
        found=decode(proof['reading'],units,x,y,view,minimum,maximum)
        return found.get('first')==first and found.get('last')==last and found.get('proof')==proof
    except (ValueError,KeyError,TypeError,IndexError):return False


def propose(model,units,first,last,minimum,maximum,generate,fits,report):
    before=after=180;previous=None
    for attempt in range(2):
        view=window(units,first,last,before,after)
        identity=view['first'],view['last']
        if identity==previous:break
        prompt,schema=request(units,first,last,view,minimum,maximum)
        if not fits(prompt,schema,1200):
            raise SourceQualityError('The required whole passage and source context did not fit the model input.',['context'])
        report['passage_context_reads']=report.get('passage_context_reads',0)+1
        answer=generate(model,prompt,schema,1200)
        try:plan=decode(answer,units,first,last,view,minimum,maximum)
        except ValueError as exc:
            exc.context_reading=copy.deepcopy(answer)
            raise
        if 'first' in plan:return plan
        previous=identity
        expanded=max(360,min(900,maximum))
        if plan['need_before']:before=expanded
        if plan['need_after']:after=expanded
        report['passage_context_expansions']=report.get('passage_context_expansions',0)+1
    raise SourceQualityError('The source window still lacks the setup or completed answer.',['context'])


def combine(base,context,units,first,last,scope,minimum,maximum):
    from boundary_context import binding,valid_proof
    from boundary_intents import NARRATIVE_PROTOCOL
    if (not isinstance(base,dict) or base.get('protocol')!=NARRATIVE_PROTOCOL or
            not valid_proof(base,units,first,last,scope,minimum,maximum) or
            not valid(context,units,first,last,minimum,maximum)):
        raise ValueError('The complete-passage map and cut reviews need identical unchanged source.')
    return {'protocol':COMBINED_PROTOCOL,**binding(units,first,last,scope),
        'base':copy.deepcopy(base),'passage':copy.deepcopy(context)}


def valid_combined(proof,units,first,last,scope,minimum,maximum):
    try:return (isinstance(proof,dict) and proof.get('protocol')==COMBINED_PROTOCOL and
        combine(proof.get('base'),proof.get('passage'),units,first,last,scope,minimum,maximum)==proof)
    except (ValueError,KeyError,TypeError,IndexError):return False
