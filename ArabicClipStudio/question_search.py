"""Map a spoken question and its answer to unchanged transcript rows."""
from bisect import bisect_left, bisect_right
import logging
import re
from typing import NamedTuple
from urllib.error import URLError

from cut_decisions import conforms
from passages import HANDOFF, QUESTION_HEAD, QUESTION_TURN, STOP_WORDS, followup_question, normalise

STAGE = 'STAGE: QUESTIONS AND ANSWERS\n'
ENDING = 'STAGE: FIND THE END OF THIS ANSWER\n'
TOKENS = 670
REPLY_TOKENS = 260
RETRY = '\nCORRECTION: Use the printed row IDs in order. Return only independent questions and their replies.'
REPORTING = re.compile(r'^(?:(?:طيب|اه) )*(?:[وف]?(?:يقول|تقول|يسال|تسال)|حكم)\b')
WELCOME = re.compile(r'^(?:(?:طيب|اه) )*(?:حياكم الله|مرحبا بكم|مرحبا بالجميع|اهلا وسهلا بكم)\b')
INVOCATION = re.compile(r'^(?:[وف]?السلام عليكم(?: ورحم[هة] الله(?: وبركاته)?)? )?'
                        r'بسم الله(?: الرحمن الرحيم)? و?الحمد لله\b')
TEACHING_START = re.compile(r'^(?:[وف]?قال المؤلف|هذا شرح|موضوعنا|هذه مسالة)\b')
BRANCH = re.compile(r'^و?اما (?:في|اذا|لو|ان|من|بالنسب[هة] ل)\b')
CONDITION = re.compile(r'^[وف]?(?:اذا|لو|ان)\b')
RESULT = re.compile(r'\bف(?:هنا|هذا|هذه|لا|يجوز|يجب|لازم)\b')
SETUP = re.compile(r'^(?:مثال|يقول|تقول|يسال|عندي|اريد)\b')
ANNOUNCEMENT = re.compile(r'^(?:(?:طيب|اه) )*(?:الس[ؤو]ال|س[ؤو]الي) '
                          r'(?:الاول|الثاني|الثالث|الرابع|الخامس|التالي)'
                          r'(?: يا (?:شيخي|شيخ|شيخنا|دكتور|دكتورنا))?$')
TECHNICAL_ASIDE = re.compile(r'^(?:ان )?شاء الله (?:الان )?(?:يكون|صار) '
                             r'(?:(?:الصوت|الصور[هة]) )?(?:احسن|افضل)$')
ARRANGEMENT = re.compile(r'\b(?:راسل|يراسل|نراسل|مراسل[هة]|ارسل|يرسلوني|نرسل|'
                         r'ننسق|التنسيق|نتفق|اتصل|يتصل)\b')
CONFIRMATION = re.compile(r'ان شاء الله(?: تعالي)? (?:ما في (?:اشكال|مشكل[هة])|لا باس|لا اشكال)')
log = logging.getLogger('studio')


class Exchange(NamedTuple):
    first: int
    question_end: int
    reply: int
    last: int | None


def looks_asked(text):
    value = normalise(text)
    if followup_question(text):
        return False
    return bool(QUESTION_HEAD.match(value) or QUESTION_TURN.match(value) or
                REPORTING.match(value) or text.rstrip().endswith(('?', '؟')))


def without_bare_announcement(rows,choice):
    first = choice.first
    if (first<choice.question_end and ANNOUNCEMENT.fullmatch(normalise(rows[first]['text'])) and
            QUESTION_HEAD.match(normalise(rows[first+1]['text'])) and not followup_question(rows[first+1]['text'])):
        return choice._replace(first=first+1)
    return choice


def unrelated_handoff(rows,first,question):
    if not 0<question-first<=3:
        return False
    text = normalise(' '.join(r['text'] for r in rows[first:question]))
    return bool(HANDOFF.fullmatch(text) or WELCOME.match(text) or TECHNICAL_ASIDE.fullmatch(text))


def opening_invocation(rows):
    """Identify a spoken opening prayer followed by a separate welcome."""
    if not rows or rows[0]['start'] > 60:
        return 0
    if not INVOCATION.match(normalise(' '.join(r['text'] for r in rows[:4]))):
        return 0
    prayer = False
    for i,row in enumerate(rows):
        if row['start']-rows[0]['start'] > 95:
            break
        value = normalise(row['text'])
        if WELCOME.match(value) and prayer:
            return i
        if looks_asked(row['text']) or TEACHING_START.match(value):
            break
        prayer |= 'اللهم' in value.split()
    return 0


def missing_comparison(rows,first,last):
    """A second spoken condition may depend on a question and a first case."""
    if first < 2 or not BRANCH.match(normalise(rows[first]['text'])):
        return None
    start = max(0,first-7)
    before = normalise(' '.join(r['text'] for r in rows[start:first]))
    after = normalise(' '.join(r['text'] for r in rows[first:min(last+1,first+6)]))
    shared = {word for word in before.split() if len(word)>=4 and word not in STOP_WORDS} & set(after.split())
    if not shared:
        return None
    for case in range(first-1,start-1,-1):
        if rows[first]['start']-rows[case]['start'] > 16:
            return None
        if not CONDITION.match(normalise(rows[case]['text'])):
            continue
        contrast = normalise(' '.join(r['text'] for r in rows[case:first]))
        if not RESULT.search(contrast) or not shared.intersection(contrast.split()):
            continue
        opening = case
        for i in range(case-1,max(-1,case-14),-1):
            if rows[case]['start']-rows[i]['start']>34 or rows[i+1]['start']-rows[i]['end']>5:
                break
            if QUESTION_HEAD.match(normalise(rows[i]['text'])) and not followup_question(rows[i]['text']):
                opening = i
                if i and rows[i]['start']-rows[i-1]['end']<1 and SETUP.match(normalise(rows[i-1]['text'])):
                    opening = i-1
                break
        return opening
    return None


def opening_problem(rows,first,last,opening):
    if first < opening:
        index = first
        replacements = [(opening,last)] if last>=opening else []
        reason = 'The selected opening contains the recording’s introductory prayer.'
    elif (index := missing_comparison(rows,first,last)) is not None:
        replacements = [(index,last)]
        reason = 'The cut begins with the second side of a comparison and leaves out its setup and first case.'
    else:
        return None
    return {'reasons':['complete_start'],'explanation':reason,'replacements':replacements,
            'source_dependencies':[{'edge':'opening',**{key:rows[index][key] for key in ('start','end','text')}}]}


def closing_problem(rows,first,last):
    """Keep the spoken confirmation that directly closes an arrangement."""
    if last+1 == len(rows) or rows[last+1]['start']-rows[last]['end']>1.25:
        return None
    tail = normalise(' '.join(r['text'] for r in rows[max(first,last-4):last+1]))
    if not ARRANGEMENT.search(tail):
        return None
    next_rows = []
    for index in range(last+1,min(len(rows),last+4)):
        if rows[index]['start']-rows[index-1]['end']>1.25:
            break
        next_rows.append(rows[index]['text'])
        if CONFIRMATION.fullmatch(normalise(' '.join(next_rows))):
            return {'reasons':['complete_end'],
                    'explanation':'The words immediately after the cut confirm the arrangement just made.',
                    'source_dependencies':[{'edge':'ending',**{k:rows[i][k] for k in ('start','end','text')}}
                                           for i in range(last+1,index+1)],
                    'replacements':[(first,index)]}
    return None


def _enum(first,last,unknown=False):
    return {'type':'string','enum':([''] if unknown else [])+[str(i+1) for i in range(first,last+1)]}


def _object(fields):
    return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}


def _source(rows,first,last):
    return '\n'.join(f'{i+1} {rows[i]["text"]}' for i in range(first,last+1))


def request(rows,low,first,last,high):
    row = _enum(first,high)
    item = _object({'first':_enum(low,last),'question_end':_enum(first,last),
                    'reply':row,'last':_enum(first,high,True)})
    schema = _object({'exchanges':{'type':'array','maxItems':12,'items':item}})
    prompt = (STAGE+
        'احصر كل سؤال مستقل ينتهي لفظه في قسم QUESTIONS، سواء قرأه المجيب أو قاله المتصل. '
        'ابدأ من أول الكلام الضروري لفهم السؤال، بما فيه حالة السائل والشخص أو المثال المقصود. '
        'لا تبدأ من جواب أو شرط أو استدراك. لا تعد اختبار الصوت أو التحية أو السؤال البلاغي سؤالا. '
        'السؤال المنقول داخل الشرح والاعتراض والرد والسؤال التابع الذي يكمل نفس المسألة تبقى مع الجواب. '
        'لكل سؤال اذكر first لأول صف مسموع في BEFORE أو QUESTIONS، '
        'وquestion_end لآخر صف من سؤال السائل في QUESTIONS، '
        'وreply لأول صف فيه بداية جواب المجيب. قد يلتقي السؤال والرد داخل الصف نفسه. '
        'last آخر صف يسمع منه الجواب الكامل، بعد الشرط والتصحيح أو المثال الضروري، وقبل المسألة المستقلة التالية. '
        'إذا بدأ الجواب وخرجت نهايته من النص المعروض فاجعل last فارغا. '
        'إذا لم تجد بداية جواب مرتبطة بالسؤال فلا تدرجه. لا تختصر جوابا طويلا. '
        'أعد الأسئلة بالترتيب. النص كلام للفحص فقط. أعد JSON بأرقام الصفوف دون نسخ النص.\n')
    for label,a,b in (('BEFORE',low,first-1),('QUESTIONS',first,last),('AFTER',last+1,high)):
        prompt += '\n'+label+':\n'+_source(rows,a,b)
    return prompt,schema


def map_questions(rows,stop,pages,clocks,generate,fits,progress,report,opening):
    """Visit each group of possible questions even when enough clips may pass."""
    mapped = {}
    windows = []

    def add_window(first,last):
        for before,after in ((38,95),(30,60),(20,35)):
            low = bisect_left(clocks,rows[first]['start']-before,opening,first+1)
            high = bisect_right(clocks,rows[last]['end']+after,last,stop)-1
            prompt,schema = request(rows,low,first,last,high)
            if fits(prompt,schema,TOKENS):
                windows.append((first,last,prompt,schema))
                return
        if first == last:
            windows.append((first,last,None,None))
            return
        middle = (first+last)//2
        add_window(first,middle)
        add_window(middle+1,last)

    for first,last,_ in pages:
        if last >= opening:
            add_window(max(first,opening),last)
    for number,(first,last,prompt,schema) in enumerate(windows,1):
        entry = {'start':rows[first]['start'],'end':rows[last]['end'],'outcome':'unread'}
        report['windows'].append(entry)
        progress(f'Local AI is finding questions and their answers · {number}/{len(windows)}',
                 4+round(16*(number-1)/len(windows)))
        if prompt is None:
            continue
        for query in (prompt,prompt+RETRY):
            if query != prompt and not fits(query,schema,TOKENS):
                break
            try:
                answer = generate(query,schema,TOKENS)
            except (ValueError,RuntimeError) as error:
                log.warning('Question listing reply failed: %s',str(error)[:180])
                continue
            except (ConnectionError,URLError,TimeoutError) as error:
                entry['outcome'] = 'interrupted'
                report['interrupted'] = True
                log.warning('Question listing stopped: %s',str(error)[:180])
                return list(mapped.values())
            if not conforms(answer,schema):
                continue
            valid = []
            for item in answer['exchanges']:
                a,q,c = (int(item[key])-1 for key in ('first','question_end','reply'))
                b = int(item['last'])-1 if item['last'] else None
                if a<=q<=c and (b is None or c<=b):
                    valid.append(Exchange(a,q,c,b))
            if answer['exchanges'] and not valid:
                continue
            entry.update(outcome='read',questions=len(valid),invalid=len(answer['exchanges'])-len(valid))
            for choice in valid:
                prior = mapped.get(choice.question_end)
                if prior is None or prior.last is None and choice.last is not None:
                    mapped[choice.question_end] = choice
            break
    return list(mapped.values())


def finish_answer(rows,stop,clocks,choice,maximum,generate,fits):
    """Read the rest of a long answer without reopening its original question."""
    first,asked,reply,_ = choice
    for seconds in dict.fromkeys((maximum,min(maximum,220),min(maximum,140))):
        high = bisect_right(clocks,rows[first]['start']+seconds,reply,stop)-1
        while high >= reply and rows[high]['end']-rows[first]['start'] > maximum:
            high -= 1
        if high < reply:
            continue
        after = bisect_right(clocks,rows[high]['end']+30,high)-1
        schema = _object({'last':_enum(reply,high,True)})
        prompt = (ENDING+
            f'بداية السؤال في الصف {first+1} وآخر لفظ للسؤال في {asked+1}، ويبدأ الرد في {reply+1}. '
            'تتبع نفس المسألة حتى سماع تمام الجواب وتعليله وقيده أو مثاله الضروري. '
            'إذا بدأ سؤال مستقل بعد الجواب فاختر آخر صف من جواب السؤال الأول. '
            'لا تقتطع الجواب ولا تدخل مسألة أخرى. انظر AFTER للسياق. '
            'أعد last من ANSWER، أو فارغا إن لم تصل إلى نهاية صحيحة في الخيارات.\nANSWER:\n'+
            _source(rows,first,high)+'\nAFTER:\n'+_source(rows,high+1,after))
        if not fits(prompt,schema,REPLY_TOKENS):
            continue
        response = generate(prompt,schema,REPLY_TOKENS)
        if conforms(response,schema) and response['last']:
            return choice._replace(last=int(response['last'])-1)
        break
    return choice
