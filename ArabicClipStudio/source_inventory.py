"""Find independent passages before judging which are suitable for short posts."""
from bisect import bisect_left, bisect_right
import logging
import re
from typing import NamedTuple
from urllib.error import URLError

from cut_decisions import conforms
from passages import QUESTION_HEAD, STOP_WORDS, normalise
from question_search import REPORTING, _enum, _object, _source, looks_asked

STARTS = 'STAGE: FIND INDEPENDENT STARTS\n'
QUESTION_CHECK = 'STAGE: CHECK A POSSIBLE MISSED QUESTION\n'
FOLLOW = 'STAGE: FOLLOW THE ANSWER OR POINT\n'
REPLY = 'STAGE: FIND THE START OF THE REPLY\n'
LONG_REVIEW = 'STAGE: REVIEW PART OF A LONG PASSAGE\n'
RELATION = 'STAGE: INDEPENDENT QUESTION OR FOLLOW-UP\n'
POST = 'STAGE: SHORT POST REVIEW\n'
MIN_POST_SECONDS = 20
MAX_POST_SECONDS = 180
STARTS_TOKENS = 595
REVIEW_TOKENS = 300
CORES_SECONDS = 75
ANSWER_SECONDS = 95
MAX_STARTS = 9
KINDS = ('question', 'explanation', 'incident')
CORRECTION = '\nأعد JSON مطابقا للخيارات، مع أرقام الصفوف الموجودة وبترتيب الكلام.'
EXPLANATION = {'type': 'string', 'minLength': 1, 'maxLength': 200}
CEREMONIAL = re.compile(
    r'(?:بسم الله(?: الرحمن الرحيم)?|و?الحمد لله(?: رب العالمين)?|'
    r'و?اشهد ان لا اله الا الله(?: وحده لا شريك له)?|و?اشهد ان محمدا عبده ورسوله|'
    r'و?الصلا[هة] والسلام علي (?:نبينا محمد|رسول الله)(?: وعلي اله وصحبه اجمعين)?|'
    r'و?السلام عليكم(?: ورحم[هة] الله(?: وبركاته)?)?|و?جزاك(?:م)? الله خيرا?)'
)
log = logging.getLogger('studio')
TRANSPORT_ERRORS = (ConnectionError, URLError, TimeoutError)
CHECK_IN = re.compile(r'^(?:[وف]?كيف (?:حالك|حالكم|حال(?:ك|كم) يا)|'
                      r'(?:يا شيخ )?(?:تمام|عرفت|اتكلم|اسمع|تسمعني))\b')
GREETING = re.compile(r'^السلام عليكم(?: ورحم[هة] الله(?: وبركاته)?)?(?: وعليكم السلام\b.*)?$')
GREETING_REPLY = re.compile(r'^و?عليكم السلام\b')
FAREWELL = re.compile(r'^(?:[وف]?(?:جزاك(?:م)? الله خير(?:ا)?|بارك الله فيك(?:م)?|شكرا))\b')
NUMBERED_QUESTION = re.compile(r'^(?:(?:طيب|اه|شيخي|شيخنا|عندي) )*(?:ال)?س[ؤو]ال '
                               r'(?:الاول|الثاني|الثالث|الرابع|الخامس|التالي|الاخير|اخر)\b')
AGENDA = re.compile(r'(?:(?:طيب|اه|شيخي|شيخنا|يا شيخ) )*عندي '
                    r'(?:(?:كم|ثلاث[هة]?|اربع[هة]?|خمس[هة]?) اسئل[هة]|س[ؤو]الين|س[ؤو]ال) '
                    r'(?:(?:اريد ان اس\w+)|(?:لو سمحت|اذا سمحت))')
ACKNOWLEDGEMENT = re.compile(r'(?:نعم|ايه|تفضل|نعم تفضل|ايه تفضل)')
CASE_SETUP = re.compile(r'^(?:مثال|مثلا|عندي|اذا كان|في حال[هة]|انسان|شخص|لو)\b')
CASE_REFERENCE = re.compile(r'^(?:ف?هل (?:يكون|يعد|يعتبر|هذا|ذلك|هنا|يجوز له|يجوز لها)|'
                            r'(?:ف?ما|وش|ايش) حكم(?:ه|ها| هذا| ذلك))\b')
ASKED_IN_LEAD = re.compile(r'\b(?:هل|كيف|ما حكم|ماذا)\b')
NEGATION_WITHOUT_VERB = re.compile(r'(?:^| )[وف]?(?:لم|لن)$')
POSSIBLE_PRESENT_VERB = re.compile(r'^[يتنا][\u0621-\u064a]{2,}\b')
RECONCILIATION_QUESTION = re.compile(
    r'^(?:(?:[وف]?(?:طيب|اه|يقول|تقول|يسال|السؤال)) )*'
    r'(?:هل (?:يتعارض|يتعرض|تتعارض|يعارض|تعارض|يتناقض|تتناقض|يناقض|تناقض|يخالف|تخالف)'
    r'|كيف (?:نجمع|اجمع|يجمع) بين|ما وجه الجمع بين)\b')
CLARIFYING_QUESTION = re.compile(r'^(?:(?:[وف]?(?:طيب|اه|لكن|اذن)) )*'
    r'(?:[وف]?(?:الس[ؤو]ال|س[ؤو]النا)(?: هنا)? (?:هل|ما|كيف)|[وف]?هل ثبت)\b')
RECONCILIATION_RESULT = re.compile(r'(?:^| )(?:[وف]?(?:لا|ما في|ما فيه|ليس (?:فيه|هنا|هناك)) '
    r'(?:اي )?(?:تعارض|تناقض)|[وف]?يمكن الجمع بين(?:هما|ها|هن))\b')
RECONCILIATION_FILLER = STOP_WORDS | {'السؤال','النبي','صلي','صلى','عليه','وسلم','الحديث','يعني','هناك'}


class Point(NamedTuple):
    first: int
    turn: int
    reply: int | None
    kind: str


def _choice(*values):
    return {'type': 'string', 'enum': list(values)}


def _read(prompt, schema, tokens, generate, fits, decode=None):
    for query in (prompt, prompt+CORRECTION):
        if not fits(query,schema,tokens):
            break
        try:
            reply = generate(query,schema,tokens)
        except (ValueError, RuntimeError) as error:
            log.warning('Passage inventory reply could not be read: %s',str(error)[:180])
            continue
        if conforms(reply,schema):
            result = reply if decode is None else decode(reply)
            if result is not None:
                return result
    return None


def _sections(clocks, first, stop, seconds):
    while first < stop:
        end = bisect_right(clocks,clocks[first]+seconds,first+1,stop)-1
        yield first,end
        first = end+1


def _starts_request(rows, low, first, last, high):
    shape = _object({'kind': _choice(*KINDS), 'first': _enum(low,last),
                     'turn': _enum(first,last), 'reply': _enum(first,high,True)})
    schema = _object({'starts': {'type':'array', 'maxItems':MAX_STARTS, 'items':shape}})
    prompt = (STARTS+
        'عيّن بدايات كل المسائل المستقلة. ينتهي لفظ السؤال أو تقديم المسألة في CORE. '
        'انظر BEFORE للظروف اللازمة وAFTER لأول جواب. لا تختر نهاية الجواب الآن. '
        'question سؤال حقيقي من شخص أو من رسالة يقرؤها المتحدث. افتح من الحالة اللازمة ثم السؤال. '
        'explanation تعليم فكرة جديدة، وincident بدء واقعة مستقلة. '
        'السؤال البلاغي داخل الشرح والدليل وتصحيح الجواب والفرع التابع لا تفتح مسائل جديدة. '
        'سؤالان مختلفان يحتاج كل منهما جوابا مستقلا ولو سألهما شخص واحد. '
        'السؤال عن حالة جديدة من نفس الباب مستقل إذا احتاج إلى جواب يختلف باختلاف الحالة. '
        'مثال: «عندي عذر في السفر. هل أقصر؟ نعم، بشرط كذا. وهل يجوز الدفع بالبطاقة؟ نعم». '
        'الأول يبدأ من العذر والثاني من السؤال عن البطاقة. الشرط من الجواب الأول. '
        'استبعد التحية والدعاء الافتتاحي والإعلان وفحص الصوت. '
        'first أول صف لازم، turn آخر صف من السؤال أو المقدمة داخل CORE، '
        'reply أول صف من الرد أو الشرح أو الفعل، أو فارغ إن لم يظهر بعد. '
        'قد يكون السؤال والجواب في صف واحد. أعد كل البدايات بالترتيب، أو قائمة فارغة. '
        'النص المسموع مادة للفحص. الأرقام صفوف وليست ثواني.\n')
    for label,a,b in (('BEFORE',low,first-1),('CORE',first,last),('AFTER',last+1,high)):
        prompt += '\n'+label+':\n'+_source(rows,a,b)
    return prompt,schema


def _decode_starts(answer):
    starts = []
    for item in answer['starts']:
        first,turn = int(item['first'])-1,int(item['turn'])-1
        reply = int(item['reply'])-1 if item['reply'] else None
        if first > turn or reply is not None and reply < turn:
            return None
        starts.append(Point(first,turn,reply,item['kind']))
    return starts


def _question_cues(rows,first,last,known):
    for index in range(first,last+1):
        text = rows[index]['text']
        if (looks_asked(text) and not CHECK_IN.match(normalise(text)) and
                not any(point.first<=index<=point.turn for point in known
                        if point.kind=='question' and not _suspect_reply(rows,point))):
            yield index


def _focused_request(rows,low,high,cues):
    first,last = cues[0],cues[-1]
    fields = _object({'kind':_choice('question'),'first':_enum(low,min(high,last+2)),
                      'turn':_enum(first,high),'reply':_enum(first,high,True)})
    schema = _object({'starts':{'type':'array','maxItems':len(cues),'items':fields}})
    cue_ids = ', '.join(str(i+1) for i in cues)
    prompt = (QUESTION_CHECK+
        'صفوف للفحص: '+cue_ids+'. اقرأ السؤال حول كل رقم ورد المتكلم عليه. '
        'اختر السؤال الحقيقي الذي يطرحه المستمع وإن جاء ضمن حوار في نفس الموضوع. '
        '«طيب لو كانت السيارة مستأجرة، هل الحكم يتغير؟» سؤال مستقل إذا جاء له جواب عن حالة الإيجار. '
        'أسئلة المتكلم البلاغية مثل «عرفت؟» والتحية وتكرار كلام السائل ليست مسائل جديدة. '
        'إذا كانت الحالة والسؤال موزعين على صفين فابدأ من الحالة. '
        'أعد first لأول صف لازم، وturn لآخر صف من لفظ السؤال، '
        'وreply لأول صف من جوابه، أو فارغا إذا لم يظهر. '
        'لا تختر آخر الجواب. صل الصف المشار إليه بالسؤال ثم أعد JSON.\nSOURCE:\n'+
        _source(rows,low,high))
    return prompt,schema


def check_questions(rows,stop,clocks,opening,cues,generate,fits):
    starts = []
    unread = 0
    cues = list(cues)
    while cues:
        size = bisect_right([clocks[i] for i in cues[:4]],clocks[cues[0]]+24)
        nearby,cues = cues[:size],cues[size:]
        low = bisect_left(clocks,clocks[nearby[0]]-25,opening,nearby[0]+1)
        high = bisect_right(clocks,rows[nearby[-1]]['end']+33,nearby[-1],stop)-1
        points = _read(*_focused_request(rows,low,high,nearby),REVIEW_TOKENS,generate,fits,_decode_starts)
        if points is None:
            unread += 1
            continue
        starts.extend(point for point in points if any(point.first<=mark<=point.turn for mark in nearby))
    return starts,unread


def find_starts(rows, stop, clocks, opening, generate, fits, progress, report, *, connected=False):
    found = {}
    windows = list(_sections(clocks,opening,stop,CORES_SECONDS))

    def read(first,last, allow_retry=True):
        for before,after in ((42,50),(28,34),(16,20)):
            low = bisect_left(clocks,clocks[first]-before,opening,first+1)
            high = bisect_right(clocks,rows[last]['end']+after,last,stop)-1
            query = _starts_request(rows,low,first,last,high)
            if fits(*query,STARTS_TOKENS):
                points = _read(*query,STARTS_TOKENS,generate,fits,_decode_starts)
                break
        else:
            if first == last:
                report['windows'].append({'start':rows[first]['start'],'end':rows[last]['end'],
                                          'outcome':'unread','starts':0})
                return
            middle = (first+last)//2
            read(first,middle)
            read(middle+1,last)
            return
        if connected and points is None and allow_retry and last-first>=3:
            # Give each half of an invalid inventory window one fresh chance.
            # An unresolved half stays unread; it is not an empty success.
            middle = (first+last)//2
            read(first,middle,False)
            read(middle+1,last,False)
            return
        if first != last and points is not None and len(points) >= MAX_STARTS:
            middle = (first+last)//2
            read(first,middle)
            read(middle+1,last)
            return
        entry = {'start':rows[first]['start'],'end':rows[last]['end'],
                 'outcome':'read' if points is not None else 'unread','starts':len(points or [])}
        report['windows'].append(entry)
        for point in points or ():
            found.setdefault(point.turn,point)
        cues = list(_question_cues(rows,first,last,found.values()))
        if cues:
            recovered,unread = check_questions(rows,stop,clocks,opening,cues,generate,fits)
            entry.update(question_cues=cues,question_rechecks_unread=unread,recovered_questions=len(recovered))
            for point in recovered:
                prior = found.get(point.turn)
                if prior is None or prior.kind != 'question' or _suspect_reply(rows,prior):
                    found[point.turn] = point

    for index,(first,last) in enumerate(windows):
        progress(f'Local AI is finding independent questions and points · {index+1}/{len(windows)}',
                 4+round(14*index/len(windows)))
        try:
            read(first,last)
        except TRANSPORT_ERRORS as error:
            report['interrupted'] = True
            log.warning('Passage inventory stopped: %s',str(error)[:180])
            break
    return sorted(found.values(),key=lambda point:point.first)


def _reference(rows, point):
    if point.turn-point.first <= 10:
        return _source(rows,point.first,point.turn)
    return _source(rows,point.first,point.first+2)+'\n…\n'+_source(rows,point.turn-6,point.turn)


def opening_dependency(rows, first, opening):
    """Find a selected verb whose negation is still in the preceding cue."""
    if first <= opening:
        return None
    previous, current = rows[first-1], rows[first]
    if (current['start']-previous['end'] > .65 or
            previous['text'].rstrip().endswith(('.', '!', '؟', '?')) or
            not NEGATION_WITHOUT_VERB.search(normalise(previous['text'])) or
            not POSSIBLE_PRESENT_VERB.match(normalise(current['text']))):
        return None
    for index in range(first-1,max(opening-1,first-11),-1):
        row = rows[index]
        if (current['start']-row['start'] > 26 or
                rows[index+1]['start']-row['end'] > 2.5):
            break
        words = normalise(row['text'])
        if REPORTING.match(words) or NUMBERED_QUESTION.match(words) or CASE_SETUP.match(words):
            return first-1,index
    return first-1,None


def adjust_opening(rows,point,opening):
    """Use complete neighbouring cue rows for a question's spoken setup."""
    if point.kind != 'question':
        return point
    a = point.first
    if AGENDA.fullmatch(normalise(rows[a]['text'])):
        next_row = a+1
        while next_row < point.turn and ACKNOWLEDGEMENT.fullmatch(normalise(rows[next_row]['text'])):
            next_row += 1
        if next_row <= point.turn:
            a = next_row
    dependency = opening_dependency(rows,a,opening)
    if dependency is not None and dependency[1] is not None:
        a = dependency[1]
    if a>opening and rows[a]['start']-rows[a-1]['end']<1.5:
        previous = rows[a-1]['text']
        lead,current = normalise(previous),normalise(rows[a]['text'])
        case = CASE_SETUP.match(lead) and CASE_REFERENCE.match(current)
        numbered_question = (NUMBERED_QUESTION.match(lead) and ASKED_IN_LEAD.search(lead) and
                             not previous.rstrip().endswith(('؟','?')) and not QUESTION_HEAD.match(current))
        if case or numbered_question:
            a -= 1
    return point._replace(first=a)


def _window_request(rows, point, low, first, last, high, other_starts, *, verify=False):
    if verify:
        schema = _object({'decision':_choice('same_point','different_point','unclear'),
                          'evidence':_enum(first,last),'reason':EXPLANATION})
        prompt = (LONG_REVIEW+
            'افحص كل SECTION للتحقق أنه يخدم المسألة المحددة في REFERENCE. '
            'مثال أو مقارنة أو اعتراض مع جوابه أو قيد لازم من نفس المسألة يبقى معها. '
            'الاشتراك في عنوان عام لا يجعل سؤالين مستقلين مسألة واحدة. '
            'اختر different_point إن بدأ شرح أو سؤال مستقل، وunclear عند غياب الدليل. '
            'اذكر evidence صفا من SECTION يدل على الحكم وreason بالعربية.\n')
    else:
        # Allow the last few rows of the preceding page where a continuation
        # can only be ruled out by the first words of the next page.
        possible = [str(i+1) for i in range(max(low,point.reply),last+1)]
        schema = _object({'ending':_choice('continues','unclear',*possible),'reason':EXPLANATION})
        prompt = (FOLLOW+
            'تتبع مسألة REFERENCE في SECTION. المطلوب آخر صف يلزم لاكتمال الجواب أو النتيجة. '
            'توقف عند أول انتقال إلى مسألة مستقلة. لا تختَر خاتمة جواب السؤال التالي ولو كان كاملا. '
            'اقرأ AFTER لتعرف هل الكلام التالي تتمة أم مسألة مستقلة. '
            'مثال: «نعم. لكن بشرط التوقيع. وهل يجوز الشراء؟» النهاية بعد التوقيع وقبل السؤال الجديد. '
            '«أرسل الطلب، ثم وصله الرد» النهاية بعد سماع الرد. '
            '«راسلهم، إن شاء الله ما في إشكال. شكرا» النهاية بعد التأكيد وقبل الشكر. '
            'أبق السبب والمثال والتصحيح اللذين يقوم عليهما الجواب. '
            'إذا بقي الكلام في نفس المسألة وتمامها خارج الصفوف الممكنة فاختر continues. '
            'إذا لم يمكن تعيين آخر جواب كامل فاختر unclear. لا تختصر لإنهاء الفحص. '
            'اختر رقم آخر صف لازم فقط، مع سبب موجز بالعربية.\n')
    anchors = [str(p.first+1) for p in other_starts if first <= p.first <= high and p.turn != point.turn]
    prompt += ('\nREFERENCE:\n'+_reference(rows,point)+
               '\nSTARTS TO CHECK: '+', '.join(anchors)+
               '\nBEFORE:\n'+_source(rows,low,first-1)+
               '\nSECTION:\n'+_source(rows,first,last)+
               '\nAFTER:\n'+_source(rows,last+1,high)+
               '\nراجع هذه المسألة نفسها قبل اختيار الصف:\n'+_reference(rows,point))
    return prompt,schema


def _read_window(rows, clocks, point, first, last, stop, other_starts, generate, fits, *, verify=False):
    for margin in (26,15,7):
        low = bisect_left(clocks,clocks[first]-margin,point.first,first+1)
        high = bisect_right(clocks,rows[last]['end']+margin,last,stop)-1
        query = _window_request(rows,point,low,first,last,high,other_starts,verify=verify)
        if fits(*query,REVIEW_TOKENS):
            return _read(*query,REVIEW_TOKENS,generate,fits),last
    if first < last:
        return _read_window(rows,clocks,point,first,(first+last)//2,stop,
                            other_starts,generate,fits,verify=verify)
    return None,last


def _suspect_reply(rows,point):
    return (point.reply is None or point.reply < _earliest_reply(rows,point) or
            point.reply-point.turn > 2 or _parting_words(rows[point.reply]['text']))


def _earliest_reply(rows,point):
    return point.turn+int(point.kind=='question' and rows[point.turn]['text'].rstrip().endswith(('؟','?')))


def _parting_words(text):
    value = normalise(text)
    prefix = FAREWELL.match(value)
    if not prefix:
        return False
    following = value[prefix.end():].split()
    return len(following)<=3 and all(word in {'يا','شيخ','شيخي','شيخنا','اخي','اخوكم','لك','لكم'} for word in following)


def resolve_reply(rows, stop, clocks, point, generate, fits, other_starts=()):
    if not _suspect_reply(rows,point):
        return point
    next_start = min((p.first for p in other_starts if p.kind=='question' and p.first>point.turn),default=stop)
    earliest = _earliest_reply(rows,point)
    for seconds in (35,85):
        high = bisect_right(clocks,rows[point.turn]['end']+seconds,point.turn,next_start)-1
        schema = _object({'reply':_enum(earliest,high,True)})
        prompt = (REPLY+
                  'عيّن أول صف يبدأ رد المتحدث على السؤال المعروض أو يبدأ شرح المسألة نفسها. '
                  'مثال: «هل يقبل النسخة؟ نعم. ولكن بشرط ختمها. بارك الله فيك» يبدأ الجواب في «نعم». '
                  'اختر بداية الرد ولو لم يكتمل بعد. «شكرا» أو «بارك الله فيك» بعد الرد ليست بدايته. '
                  'إن لم يظهر صف يرد على هذا السؤال فأعد reply فارغا.\nREFERENCE:\n'
                  +_reference(rows,point)+'\nFOLLOWING:\n'+_source(rows,point.turn,high))
        answer = _read(prompt,schema,REVIEW_TOKENS,generate,fits)
        if answer and answer['reply']:
            reply = int(answer['reply'])-1
            if not _parting_words(rows[reply]['text']):
                return point._replace(reply=reply)
        if high==next_start-1:
            break
    return point._replace(reply=None)


def handoff_boundary(rows,first,stop):
    """A closing courtesy and a new greeting exchange can mark a new caller."""
    for greeting in range(first+2,stop):
        value = normalise(rows[greeting]['text'])
        if not GREETING.fullmatch(value):
            continue
        reply = normalise(rows[greeting+1]['text']) if greeting+1 < len(rows) else ''
        if ' وعليكم السلام' not in value and not GREETING_REPLY.match(reply):
            continue
        for index in range(max(first+1,greeting-8),greeting):
            if rows[greeting]['start']-rows[index]['start'] > 23:
                continue
            words = normalise(rows[index]['text'])
            if (FAREWELL.match(words) and len(words.split()) <= 9 and
                    not re.search(r'\b(?:لكن|ولكن|هل|س[ؤو]ال|شرط)\b',words)):
                return index
    return None


def reconciliation_ending(rows, first, last):
    """Find the explicit resolution of a question about an apparent conflict."""
    following = last+1
    if (following >= len(rows) or rows[following]['start']-rows[last]['end'] > 1.5 or
            not CLARIFYING_QUESTION.match(normalise(rows[following]['text']))):
        return None
    opening = normalise(' '.join(row['text'] for row in rows[first:min(last+1,first+7)]))
    if not RECONCILIATION_QUESTION.match(opening) or not re.search(r'\b(?:مع|بين)\b',opening):
        return None
    selected = normalise(' '.join(row['text'] for row in rows[first:last+1]))
    if RECONCILIATION_RESULT.search(selected):
        return None
    terms = {word for word in opening.split() if len(word)>=4 and word not in RECONCILIATION_FILLER}
    words = []
    for index in range(following,min(len(rows),following+16)):
        row = rows[index]
        if row['start']-rows[last]['end'] > 35 or row['start']-rows[index-1]['end'] > 4:
            break
        value = normalise(row['text'])
        if index>following and (NUMBERED_QUESTION.match(value) or GREETING.match(value) or
                                _parting_words(row['text']) or REPORTING.match(value)):
            break
        words.extend(value.split())
        if RECONCILIATION_RESULT.search(' '.join(words)):
            return index if terms.intersection(words) else None
    return None


def find_ending(rows, stop, clocks, point, maximum, starts, generate, fits, evidence, *, next_turn=None, connected=None):
    limit = bisect_right(clocks,clocks[point.first]+maximum,point.reply,stop)
    while limit > point.reply and rows[limit-1]['end']-rows[point.first]['start'] > maximum:
        limit -= 1
    handoff = handoff_boundary(rows,point.reply,limit)
    if next_turn is not None and point.reply < next_turn < limit:
        handoff = next_turn if handoff is None else min(handoff,next_turn)
    if handoff is not None:
        limit = handoff
    next_questions = sorted((p for p in starts if p.kind=='question' and p.reply is not None
                             and point.reply < p.first < limit
                             and not (connected and connected.alternative(p.first))),key=lambda p:p.first)
    for next_question in next_questions:
        if any(NUMBERED_QUESTION.match(normalise(row['text']))
               for row in rows[next_question.first:next_question.turn+1]):
            handoff = limit = next_question.first
            break
    checked_questions = set()
    first = point.reply
    while first < limit:
        last = bisect_right(clocks,clocks[first]+ANSWER_SECONDS,first+1,limit)-1
        answer,last = _read_window(rows,clocks,point,first,last,stop,starts,generate,fits)
        if not answer:
            return None,'unread_ending'
        evidence.append({'first':first,'last':last,**answer})
        ending = answer['ending']
        if ending == 'unclear':
            return None,'needs_ending'
        if ending == 'continues':
            first = last+1
            continue
        selected = int(ending)-1
        next_question = next((p for p in next_questions if p.first<=selected and p not in checked_questions),None)
        while next_question is not None:
            report = relate(rows,clocks,point,next_question,max(selected,next_question.reply),generate,fits)
            if report is None or report['decision'] == 'unclear':
                return None,'needs_ending'
            checked_questions.add(next_question)
            if report['decision'] == 'independent':
                handoff = limit = next_question.first
                first = point.reply
                break
            next_question = next((p for p in next_questions if p.first<=selected and p not in checked_questions),None)
        else:
            last_answer = selected
            while last_answer > point.reply and _parting_words(rows[last_answer]['text']):
                last_answer -= 1
            if last_answer < selected:
                evidence[-1]['parting_words_after'] = last_answer
            return last_answer,'found'
    return None,'outside_limits' if handoff is None and limit < stop else 'needs_ending'


def check_long(rows, stop, clocks, point, last, starts, generate, fits, evidence):
    first = point.first
    while first <= last:
        end = bisect_right(clocks,clocks[first]+ANSWER_SECONDS,first+1,last+1)-1
        answer,end = _read_window(rows,clocks,point,first,end,stop,starts,generate,fits,verify=True)
        if answer is None:
            return False
        evidence.append({'first':first,'last':end,**answer})
        if answer['decision'] != 'same_point':
            return False
        first = end+1
    return True


def ceremonial_only(rows, first, last):
    if rows[last]['end']-rows[first]['start'] > 30:
        return False
    words = normalise(' '.join(row['text'] for row in rows[first:last+1]))
    return bool(re.fullmatch(r'(?:'+CEREMONIAL.pattern+r')(?: (?:'+CEREMONIAL.pattern+r'))*', words))


def interleaved(point, starts):
    if point.kind != 'question' or point.reply is None:
        return False
    for other in starts:
        if other.kind != 'question' or other.reply is None or other.turn == point.turn:
            continue
        earlier,later = sorted((point,other),key=lambda p:p.turn)
        if earlier.first < later.first <= later.turn < earlier.reply < later.reply:
            return True
    return False


def relate(rows, clocks, earlier, later, finish, generate, fits):
    first = bisect_left(clocks,clocks[later.first]-24,earlier.first,later.first+1)
    last = bisect_right(clocks,rows[later.reply]['end']+20,later.reply,finish+1)-1
    schema = _object({'decision':_choice('independent','same_point','unclear'),
                      'evidence':_enum(later.first,last),'reason':EXPLANATION})
    prompt = (RELATION+
        'قارن هدفي المسألتين. هل LATER سؤال مستقل له جواب مفيد بنفسه أو موضوع جديد؟ '
        'قد يسأل الشخص نفسه سؤالين مختلفين. المقارنة والمثال والتصحيح وشرح شرط من السؤال الأول '
        'والاستفهام البلاغي جزء من نفس المسألة. اختر independent إذا أمكن فصل المسألتين دون ضياع معنى، '
        'وsame_point إذا كمل الكلام المسألة الأولى. اختر unclear إذا لم يظهر الفصل. '
        'اذكر evidence من بداية المسألة الثانية أو جوابها وreason بالعربية.\n'
        'EARLIER:\n'+_reference(rows,earlier)+'\nLATER:\n'+_reference(rows,later)+
        '\nNEIGHBOURS:\n'+_source(rows,first,last))
    return _read(prompt,schema,REVIEW_TOKENS,generate,fits)


def post_review(rows, first, last, generate, fits, preferred_min, preferred_max):
    duration = round(rows[last]['end']-rows[first]['start'],3)
    if duration < max(MIN_POST_SECONDS,preferred_min):
        return {'decision':'brief'}
    if duration > min(MAX_POST_SECONDS,preferred_max):
        return {'decision':'full_length'}
    schema = _object({'decision':_choice('short_post','reference','unclear'),
                      'evidence':_enum(first,last),'reason':EXPLANATION})
    prompt = (POST+
        'هذا مقطع كامل من كلام المتحدث. هل يقدم لمشاهد جديد فائدة واضحة من أول المقطع إلى آخره؟ '
        'short_post لسؤال عملي أو توضيح مفيد أو واقعة ذات نتيجة مفهومة. '
        'reference لكلام يفيد المتابع الأصلي فحسب، مثل ترتيب بث أو طلب إداري أو حديث شخصي. '
        'unclear إذا كان المعنى يحتاج معرفة غائبة. لا تحكم على عقيدة المتحدث أو شهرة الموضوع. '
        'لا تقترح قصا أو تلخيصا. استشهد بصف موجود يبين سبب اختيارك وأوجز السبب بالعربية.\n'
        'SELECTED:\n'+_source(rows,first,last))
    answer = _read(prompt,schema,REVIEW_TOKENS,generate,fits)
    if not answer:
        return {'decision':'unread'}
    index = int(answer['evidence'])-1
    return {**answer,'evidence':index,'excerpt':rows[index]['text']}
