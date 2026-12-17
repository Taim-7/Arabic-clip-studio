"""Find concrete dependencies at a cut's own source rows."""
import re

import editorial_review
from passages import ANSWER_BEGIN, HANDOFF, NEW_ANNOUNCEMENT, QUESTION_HEAD, QUESTION_TURN, QUOTED, STOP_WORDS
from passages import followup_question, normalise
import source_outro

REPEATED_QUERY = re.compile(
    r'^(?:السؤال (?:هو )?)?(?:طيب )?هل (?:هذا|هذه|ذلك|هالشي|ده|دي) '
    r'(?:ال)?(جائز|مسموح|صحيح|حرام|واجب|كفر|بدع[هة])\b')
REPORTED_SETUP = re.compile(
    r'^(?:اه |طيب )?(?:شخص|شاب|رجل|واحد|احدهم|احد الاشخاص|السائل|امرا[هة]|فلان[هة]?) '
    r'(?:قال|قالت|يقول|تقول|سال|سالت|يسال|تسال)\b')
QUALIFY_COMPARISON = re.compile(
    r'^[وف]?(التشبيه|المقارن[هة])\b(?: \w+){0,7} (?:ليس|ليست|لا)\b')
COMPARISON = {
    'التشبيه': re.compile(r'\b[وف]?(?:شبه|يشبه|شبهه|شبهوا|شبهوه|تشبيه|التشبيه)\b'),
    'المقارنه': re.compile(r'\b[وف]?(?:قارن|يقارن|مقارن[هة]|المقارن[هة])\b'),
}
ASK_TO_NAME = re.compile(r'^(?:(?:طيب|مثلا|يعني|اه|شيخنا|يا شيخ|يا دكتور) )*'
                        r'اذكر اسم (?:شيخ|استاذ|عالم|شخص|دكتور)\b')
NAME_CHOICE = re.compile(r'^(?:اذكر|اقول) (?:ام لا|ولا لا)$')
RESTART = re.compile(r'^(?:(?:طيب|مثلا|يعني) )+(?:في|عن) ')
VALIDITY = r'(?:جيد|سليم|صحيح|مناسب|مقبول)[ةه]?'
VALIDITY_QUESTION = re.compile(r'^[وف]?هل (?:هذا|هذه) ال(\w+) '+VALIDITY+r'(?: ام لا)?$')
RETURN_TO_NAME = re.compile(r'^(?:بالنسب[ةه] (?:للشيخ|للاستاذ|للدكتور|للمعلم)|'
                            r'اما (?:الشيخ|الاستاذ|الدكتور|المعلم)) (\w+) ')
UNFAMILIAR = re.compile(r'^(?:(?:حقيق[ةه]|صراح[ةه]|والله) )?(?:ما|لم|لا) (?:سمعت|اسمع|اعرف|قرات|اقرا|اطلعت)\b')
QUALIFICATION = re.compile(r'\b(?:الا|بشرط|شرط|يجب|ينبغي|لا بد|لكن|مع ذلك|قبل ان|بعد ان)\b')
SPOKEN_LEAD = r'(?:(?:طيب|اه|يعني|شوف|والله) )*'
CONDITIONAL_REPLY = re.compile(r'^'+SPOKEN_LEAD+r'(?:اذا|لو) (?:احب|اراد|شاء) (?:ان )?(ي\w+)\b')
WHENEVER = re.compile(r'^'+SPOKEN_LEAD+r'(?:متي|كلما) (?:ما )?(?:احب|اراد|شاء)\b')
RESTATED_REPLY = re.compile(r'^'+SPOKEN_LEAD+r'(?:يحتمل|محتمل) (?:ان|انه|انها)\b')
REPORTED_CLAIM = re.compile(r'^'+SPOKEN_LEAD+
    r'(?:بنت|ولد|رجل|امرا[هة]|شاب[هة]?|شخص|واحد[هة]?|سائل[هة]?) (?:يقول|تقول|قال|قالت) (?:ان|انه|انها) ')
CONSIDER_CLAIM = re.compile(r' (?:هل )?(?:هذا صحيح|هذه صحيح[هة]) '+SPOKEN_LEAD+
                            r'(?:خلونا|دعونا) (?:نفكر|ننظر|نتامل)\b')
VIEWER_QUERY = re.compile(r'^'+SPOKEN_LEAD+r'(?:الاخ|الاخت|السائل|السائل[هة]) (?:اللي |الذي |التي )?'
                          r'(?:يسال|يسالني|تسال|تسالني|سال|سالت) (?:عن|اذا)\b')
QUALIFIED_YES = re.compile(r'^(?:طبعا |نعم |اجل )?(?:هذا|هذه|ذلك) ((?:\w+ ){0,5}\w+) '
                           r'(?:اذا|بشرط|ان كنت)\b')
CONTRAST_BRANCH = re.compile(r'^(?:[وف]?اما) (?:مجرد|لو|اذا|من)\b')
CONTRAST_VERDICT = re.compile(r'^(?:[وف]?(?:هذا|هذه|ذلك) )?(?:و?ليس[ت]?|لا يعد|لا يعتبر|ما يعتبر|مش|مو) ')
REFER_BACK = re.compile(r'^'+SPOKEN_LEAD+r'(?:[وف]?لكن|مع ذلك) (?:\w+ ){0,8}'
                      r'(?:هذا|ذلك|هذه) (?:القول|الكلام|الحكم|الشرط|الفعل|الامر|المساله|الحال)\b')
HYPOTHETICAL = re.compile(r'\b(?:[وف]?لنفترض|[وف]?افترض|[وف]?افترضنا)\b')
CONCLUDING_CONDITION = re.compile(r'^[وف]?اذا (?:علمت|عرفت|تبين|ثبت|علمنا|عرفنا)\b')
REPORTED_NEXT = re.compile(r'^'+SPOKEN_LEAD+r'(?:(?:هو|هي) (?:تقول|يقول) )?'
                           r'(?:هو|هي) (?:سالت|سال|علقت|علق) (?:عن|علي)\b')
QUESTION_STUB = {'هل','وهل','فهل'}
WORD_MENTION = re.compile(r'\b[بوف]?(?:ال)?(?:كلم[هة]|لفظ|حرف|ادا[هة]|مصطلح)(?: (?:الاستفهام|السؤال))?$')
CONTRAST_OPENING = re.compile(r'^(?:[وف]?لكن|[وف]?اما) (?:اذا|لو)\b')
CASE_CONDITION = re.compile(r'^'+SPOKEN_LEAD+r'(?:[وف]?اما )?(?:[وف]?لو|[وف]?اذا) (?:كان|كانت|كنت|كنا)\b')
REFERENTIAL_CHECK = re.compile(r'^(?:هو|هي|هذا|هذه|ذلك) (.+?) (?:صح|صحيح|اليس كذلك)(?: (?:يا )?شيخ(?:نا)?)?$')
DEFINITION_EXAMPLE = re.compile(r'^(?:فاذا|واذا) جاء (\w+)\b')
DEFINITION = re.compile(r'^(?:(?:نحن|احنا) )?(?:نقول|قلنا) ان\b')
QUESTION_LEAD = re.compile(r'^'+SPOKEN_LEAD+r'(?:يسال|يسالني|سال|تسال|يقول|تقول) ')
TAIL_STUBS = {'بس','ايها','ايتها'}
NEXT_QUESTION = re.compile(
    r'\b[وف]?(?:(?:عندي|لدي|معي|لي) (?:سؤال|استفسار) اخر|'
    r'(?:سؤال|السؤال|سؤالي) (?:اخر|الاخر|اخير|الاخير|التالي|الثاني|الثالث|جديد))\b')
QUESTION_HANDOFF = re.compile(
    r'(?:(?:نعم|طيب|اه|حسنا|شيخنا|يا شيخ|يا دكتور|عفوا) |'
    r'(?:[وف]?جزا(?:ك|كم) الله خيرا?|شكرا(?: لك)?|[وف]?بارك الله فيك(?:م)?) )*')
QUESTION_ADDRESS = re.compile(r'(?<!\w)(?:شيخي|يا شيخنا|يا دكتورنا) ')
SAME_QUESTION = re.compile(r'^(?:في|عن|بخصوص) (?:نفس|ذات|هذه|هذا)\b')
ADDRESS_QUESTION = re.compile(r'^(?:السؤال|سؤال) (?:شيخنا|يا شيخ|يا دكتور)(?:$| )')
THANKS = re.compile(r'\b(?:[وف]?جزا(?:ك|كم) الله|[وف]?جزا الله|شكرا)\b')
RETAINED_TOPIC = re.compile(r'^طيب بالنسب[هة] ل(.+)$')
CAUSAL_REPLY = re.compile(r'^'+SPOKEN_LEAD+r'(?:[وف]?لان(?:ه|ها|هم|هما)|[وف]?عشان كده)\b')
EARLIER_CONTRAST = re.compile(r'^[وف]?اما (?!بعد\b)\w+')
CASE_OPENING = re.compile(r'^(?:(?:اه|اا|طيب|يعني) ){1,3}'
    r'(?:انا|عندي|لدينا|الاخ|الاخت|الام|الاب|الوالد[هة]?|والدي|والدتي|امي|ابي|'
    r'اخي|اختي|شخص|رجل|امرا[هة]|ولد|بنت|السائل)\b')
CONDITIONAL_ANSWER = re.compile(r'^(?:طيب )?(?:(?:هو|هي) اذا|فعند ذلك)\b')
TOPIC_FILLER = STOP_WORDS | {'عليه','عليها','عليهم','عنها','عنهم','لماذا','اليس','ايصح','ايجوز'}
DIRECT_REPLY = re.compile(r'^(?:[وف]?(?:طبعا|نعم|اجل|لا|يجوز|يصح|يجب))\b')
INQUIRY = re.compile(r'\b(?:بحث|نقاش|نظر|فحص|دراس[هة]|مراجع[هة]|تحقق|مقارن[هة])\b')
INQUIRY_ACTION = re.compile(r'^[وف](?:اشوف|نشوف|انظر|ننظر|ابحث|نبحث|افحص|نفحص|'
                            r'اراجع|نراجع|اقارن|نقارن|اتحقق|نتحقق) \w+ \w+')
DEMONSTRATION = re.compile(r'\b(?:[وف]?نحن|فانا|فنحن) (?:نقرا|اقرا|نقول|اقول|نكتب|اكتب|نفعل|افعل)\b')
DEMONSTRATION_END = {'هكذا','وهكذا','مثل كذا','بهذه الطريقه','بهذه الطريقة'}


def source_span(clip, rows):
    first, last = clip.get('unit_start'), clip.get('unit_end')
    if (type(first) is int and type(last) is int and 0 <= first <= last < len(rows) and
            clip.get('selection_text') == editorial_review.text(rows,first,last)):
        return first,last
    return None


def opening_setup(rows, first):
    """A repeated bare question can leave the reported situation just before it."""
    current = REPEATED_QUERY.match(normalise(rows[first]['text']))
    if current is None:
        return None
    for index in range(first-2,-1,-1):
        if rows[first]['start']-rows[index]['end'] > 35:
            break
        previous = REPEATED_QUERY.match(normalise(rows[index]['text']))
        if previous and previous.group(1) == current.group(1):
            prefix = normalise(editorial_review.text(rows,index+1,first-1))
            if len(prefix.split()) >= 8 and REPORTED_SETUP.match(prefix):
                return index+1
            break
    return None


def comparison_qualification(rows, first, last):
    if last+1 == len(rows) or rows[last+1]['start']-rows[last]['end'] > 3:
        return None
    after = normalise(editorial_review.text(rows,last+1,min(last+2,len(rows)-1)))
    match = QUALIFY_COMPARISON.match(after)
    if match is None:
        return None
    selected = normalise(editorial_review.text(rows,max(first,last-2),last))
    comparison = 'التشبيه' if match.group(1) == 'التشبيه' else 'المقارنه'
    return last+1 if COMPARISON[comparison].search(selected) else None


def following_question(rows, start):
    """Find an explicit next question after the qualification, while it is close."""
    for index in range(start+1,len(rows)):
        if (rows[index]['start']-rows[start]['start'] > 50 or
                rows[index]['start']-rows[index-1]['end'] > 8):
            break
        value = normalise(rows[index]['text'])
        marker = QUESTION_TURN.search(value)
        if marker and NEW_ANNOUNCEMENT.search(marker.group()) and len(value[:marker.start()].split()) <= 3:
            return index
    return None


def dependencies(rows, first, last):
    before = opening_setup(rows,first)
    after = comparison_qualification(rows,first,last)
    if before is None and after is None:
        return None
    sources = []
    codes = []
    reasons = []
    for side,index,code,reason in (
            ('opening',before,'complete_start','The opening refers to the situation described just before it.'),
            ('ending',after,'complete_end','The following speech qualifies the comparison in the cut.')):
        if index is not None:
            row = rows[index]
            sources.append({'edge':side,'start':row['start'],'end':row['end'],'text':row['text']})
            codes.append(code)
            reasons.append(reason)
    following = following_question(rows,after) if after is not None else None
    replacement = None if after is not None and following is None else (
        before if before is not None else first, following-1 if following is not None else last)
    return {'reasons':codes,'explanation':' '.join(reasons),'source_dependencies':sources,
            'replacement':replacement}


def courtesy_tail(rows, first, last):
    """Offer a shorter cut before parting thanks, with the same source words."""
    for index in range(max(first+1,last-3),last+1):
        tail = normalise(editorial_review.text(rows,index,last))
        tail = re.sub(r' (?:يا شيخ|شيخنا|يا شيخنا)$','',tail)
        if HANDOFF.fullmatch(tail) and tail not in {'طيب','حسنا'}:
            return index-1
    return None


def named_preamble(rows, first, last):
    """Separate a request to name someone from a later self-contained question."""
    if (last-first < 6 or not ASK_TO_NAME.match(normalise(rows[first]['text'])) or
            not NAME_CHOICE.fullmatch(normalise(rows[first+1]['text']))):
        return None
    clean_last = courtesy_tail(rows,first,last)
    if clean_last is not None:
        last = clean_last
    for question in range(first+4,min(last-1,first+13)):
        match = VALIDITY_QUESTION.fullmatch(normalise(rows[question]['text']))
        if match is None or rows[question]['start']-rows[first]['start'] > 25:
            continue
        subject = match.group(1)
        subject_pattern = r'(?:ال)?'+re.escape(subject)
        answer = normalise(rows[question+1]['text'])
        verdict = re.fullmatch(r'(?:نعم |اي )?'+subject_pattern+' ('+VALIDITY+')',answer)
        if verdict is None or rows[question+1]['start']-rows[question]['end'] > 2:
            continue
        opening = next((i for i in range(first+2,question)
                        if RESTART.match(value := normalise(rows[i]['text'])) and
                        re.search(r'\b'+subject_pattern+r'\b',value)),None)
        if opening is None:
            continue
        reply = normalise(editorial_review.text(rows,question+2,last))
        returned = RETURN_TO_NAME.match(reply)
        if returned is None:
            continue
        name = re.escape(returned.group(1))
        prefix = normalise(editorial_review.text(rows,first+2,opening-1))
        selected = normalise(editorial_review.text(rows,opening,question+1))
        if (not re.search(r'\b(?:الشيخ|الاستاذ|الدكتور|المعلم)(?: \w+){0,2} '+name+r'\b',prefix) or
                re.search(r'\b'+name+r'\b',selected)):
            continue
        comment, separator, repeated = reply[returned.end():].rpartition(' لكن ')
        if (not separator or not UNFAMILIAR.match(comment) or QUALIFICATION.search(comment) or
                not re.fullmatch(subject_pattern+r'(?: الذي ذكرته| المذكور| هذا)? '+verdict.group(1),repeated)):
            continue
        return {'reasons':['complete_start'],
                'explanation':'The clip opens with a request to name a person. A separate question starts later '
                              'and receives its own answer before the speaker returns to that person.',
                'source_dependencies':[{'edge':side,'start':rows[i]['start'],'end':rows[i]['end'],
                                        'text':rows[i]['text']}
                                       for side,i in (('opening',opening),('ending',question+1))],
                'replacement':(opening,question+1)}
    return None


def _spoken(rows, first, last):
    return normalise(editorial_review.text(rows,first,last))


def _has_phrase(text, phrase):
    return f' {phrase} ' in f' {text} '


def _direct_question(text):
    value = normalise(text)
    marked = str(text).rstrip().endswith(('؟','?'))
    return not followup_question(text) and bool(marked or QUESTION_HEAD.match(value) and not WHENEVER.match(value))


def _opening_question(rows, first, last):
    """Find an explicitly asked question or reported challenge before its reply."""
    opening = _spoken(rows,first,first)
    conditional = CONDITIONAL_REPLY.match(opening)
    restatement = RESTATED_REPLY.match(opening)
    for i in range(first-1,max(-1,first-13),-1):
        if rows[first]['start']-rows[i]['end'] > 28 or rows[i+1]['start']-rows[i]['end'] > 8:
            break
        before = _spoken(rows,i,first-1)
        reported = REPORTED_CLAIM.match(before)
        framing = CONSIDER_CLAIM.search(before,reported.end()-1) if reported else None
        if framing:
            claim = before[reported.end():framing.start()].split()
            if len(claim) >= 3 and _has_phrase(_spoken(rows,first,last),' '.join(claim[-2:])):
                return i
        if not (conditional or restatement):
            continue
        question = _direct_question(rows[i]['text'])
        if conditional and question and _has_phrase(_spoken(rows,i+1,first-1),conditional[1]):
            return i
        if restatement:
            # A repeated start to the same explanation is not a fresh question.
            subject = opening[restatement.end():].split()
            earlier = _spoken(rows,max(i+1,first-2),first-1)
            restated = len(subject) >= 2 and _has_phrase(earlier,' '.join(subject[:2]))
            # Speech recognition can write مع حكم for ما حكم. Only treat it
            # as a question here when it leads into the repeated explanation.
            speech_query = re.match(r'^مع حكم \w+ الذين\b',before)
            if restated and (question or speech_query):
                return i
        if question:
            break
    return None


def _unfinished_contrast(rows, first, last):
    """Keep both sides of an answer contrasting two cases of the same question."""
    if last+1 >= len(rows) or rows[last+1]['start']-rows[last]['end'] > 3:
        return None
    after = _spoken(rows,last+1,min(last+2,len(rows)-1))
    if not CONTRAST_BRANCH.match(after):
        return None
    for answer in range(last,max(first,last-6)-1,-1):
        response = QUALIFIED_YES.match(_spoken(rows,answer,last))
        if not response:
            continue
        predicate = response[1]
        question = next((i for i in range(answer-1,max(first-1,answer-7),-1)
                         if _direct_question(rows[i]['text'])),None)
        if question is None or not _has_phrase(_spoken(rows,question,answer-1),predicate):
            continue
        for end in range(last+1,min(len(rows),last+14)):
            if rows[end]['start']-rows[last]['end'] > 23 or rows[end]['start']-rows[end-1]['end'] > 4:
                break
            for start in range(max(last+1,end-2),end+1):
                verdict = CONTRAST_VERDICT.match(value := _spoken(rows,start,end))
                if not verdict or not _has_phrase(value[verdict.end():],predicate):
                    continue
                earlier_query = (question > first and rows[question]['start']-rows[question-1]['end'] >= 1 and
                    rows[question]['start']-rows[first]['start'] >= 20 and
                    VIEWER_QUERY.match(_spoken(rows,first,min(first+3,question-1))) and
                    not _has_phrase(_spoken(rows,first,question-1),predicate))
                return (question if earlier_query else first),end
    return None


def _reported_conclusion(rows, first, last):
    """Locate a postponed conclusion before the speaker takes up a new comment."""
    end = min(len(rows),last+17)
    opening = _spoken(rows,first,min(first+2,last))
    claim = REPORTED_CLAIM.match(opening)
    if not claim or not HYPOTHETICAL.search(_spoken(rows,max(first,last-15),last)):
        return None
    subject = {word for word in opening[claim.end():].split() if len(word) >= 4}
    for i in range(last+1,min(last+5,end)):
        if rows[i]['start']-rows[last]['end'] > 5:
            break
        if not CONCLUDING_CONDITION.match(_spoken(rows,i,i)):
            continue
        summary = _spoken(rows,i,min(i+4,end-1)).split()
        if len(subject.intersection(summary)) < 2:
            continue
        following = next((j for j in range(i+2,end)
                          if rows[j]['start']-rows[j-1]['end'] >= 1.5 and
                          REPORTED_NEXT.match(_spoken(rows,j,min(j+1,len(rows)-1)))),None)
        return i, (following-1 if following is not None else None)
    return None


def passage_problem(rows, first, last):
    """Reject concrete source omissions even when a model approves the draft."""
    opening = _opening_question(rows,first,last)
    ending = last
    facts = []
    if opening is not None:
        facts.append(('opening',opening,'complete_start','The opening leaves out the question or claim being answered.'))
    if contrast := _unfinished_contrast(rows,first,last):
        start,ending = contrast
        if start > first:
            opening = start
            facts.append(('opening',start,'single_point','A separate question starts inside the selected speech.'))
        facts.append(('ending',ending,'complete_end','The following contrast completes the answer.'))
    elif last+1 < len(rows) and rows[last+1]['start']-rows[last]['end'] <= 2 and REFER_BACK.match(_spoken(rows,last+1,last+1)):
        ending = last+1
        facts.append(('ending',ending,'complete_end','The next sentence qualifies the ruling or statement just made.'))
    elif _spoken(rows,last,last) in QUESTION_STUB and last > first and not WORD_MENTION.search(_spoken(rows,max(first,last-2),last-1)):
        ending = last-1
        facts.append(('ending',last,'complete_end','The ending contains the opening word of a new question.'))
    elif conclusion := _reported_conclusion(rows,first if opening is None else opening,last):
        row,ending = conclusion
        facts.append(('ending',row,'complete_end','The speaker gives the concluding condition after the selected ending.'))
    if not facts:
        return None
    return {'reasons':list(dict.fromkeys(code for _,_,code,_ in facts)),
            'explanation':' '.join(reason for _,_,_,reason in facts),
            'source_dependencies':[{'edge':side,'start':rows[i]['start'],'end':rows[i]['end'],'text':rows[i]['text']}
                                   for side,i,_,_ in facts],
            'replacement':(first if opening is None else opening,ending) if ending is not None else None}


def _earlier_setup(rows, first):
    if first == 0:
        return None
    opening = _spoken(rows,first,first)
    if rows[first]['start']-rows[first-1]['end'] <= 1:
        check = REFERENTIAL_CHECK.match(opening)
        preceding = set(_spoken(rows,first-1,first-1).split())
        if check and preceding.intersection(check[1].split()):
            return first-1
    contrast, definition = CONTRAST_OPENING.match(opening), DEFINITION_EXAMPLE.match(opening)
    if not (contrast or definition):
        return None
    for i in range(first-1,max(-1,first-10),-1):
        if rows[first]['start']-rows[i]['start'] > 27 or rows[i+1]['start']-rows[i]['end'] > 8:
            break
        if contrast and CASE_CONDITION.match(_spoken(rows,i,i)):
            return i
        if definition and rows[first]['start']-rows[first-1]['end'] <= .8:
            previous = _spoken(rows,i,first-1)
            if (DEFINITION.match(previous) and _has_phrase(previous,definition[1])
                    and re.search(r'\b(?:يطلق|تطلق) بمعني\b',previous)):
                return i
    return None


def concrete_cut_problem(rows, first, last):
    """Identify a dependent opening or a literal unfinished tail."""
    opening = _earlier_setup(rows,first)
    changes = []
    ending = last
    if opening is not None:
        changes.append(('opening',opening,'complete_start','The cut starts at a reply or contrast whose setup comes before it.'))
    tail = _spoken(rows,last,last)
    if last > first and tail in TAIL_STUBS and (
            last+1 == len(rows) or rows[last+1]['start']-rows[last]['end'] >= 4):
        ending = last-1
        changes.append(('ending',last,'complete_end','The ending contains a stray word after the answer.'))
    if ending == last and last > first+2:
        question = rows[last]['text'].rstrip()
        if (question.endswith(('؟','?')) and QUESTION_HEAD.match(tail) and not followup_question(question)
                and rows[last]['start']-rows[last-1]['end'] >= 2
                and any(_direct_question(rows[i]['text']) or QUESTION_LEAD.match(_spoken(rows,i,i))
                        for i in range(first,min(last,first+5)))
                and not set(word for word in tail.split() if len(word) >= 4).intersection(
                    _spoken(rows,first,last-1).split())):
            ending = last-1
            changes.append(('ending',last,'complete_end','The last row asks a different question without its reply.'))
    if ending == last and last+1 < len(rows) and tail.endswith(' قد') and (
            rows[last+1]['start']-rows[last]['end'] <= 1 and _spoken(rows,last+1,last+1).startswith(('ي','ت'))):
        changes.append(('ending',last+1,'complete_end','The last sentence continues after the selected ending.'))
        ending = None
    if not changes:
        return None
    return {'reasons':[code for _,_,code,_ in changes],
            'explanation':' '.join(reason for _,_,_,reason in changes),
            'source_dependencies':[{'edge':side,'start':rows[i]['start'],'end':rows[i]['end'],'text':rows[i]['text']}
                                   for side,i,_,_ in changes],
            'replacement':(first if opening is None else opening,ending) if ending is not None else None}


def question_answer_neighbours(rows, last):
    """Find an explicit question with the immediate start of its reply."""
    if not 0 <= last < len(rows)-1 or rows[last+1]['start']-rows[last]['end'] > 3:
        return False
    question = rows[last]['text'].rstrip()
    answer = _spoken(rows,last+1,last+1)
    return bool((QUESTION_HEAD.match(normalise(question)) or question.endswith(('؟','?'))) and
                (ANSWER_BEGIN.match(answer) or CONDITIONAL_ANSWER.match(answer)))


def case_setups(rows, first, question, last):
    """Locate scenario rows whose own details recur in the following answer."""
    answer = set(_spoken(rows,question+1,last).split())
    for opening in range(question-1,max(first,question-4),-1):
        if (rows[question]['start']-rows[opening]['start'] > 12 or
                not rows[opening-1]['text'].rstrip().endswith(('.', '!', '؟', '?')) or
                rows[opening]['start']-rows[opening-1]['end'] < 1 or
                not CASE_OPENING.match(_spoken(rows,opening,opening))):
            continue
        setup = set(_spoken(rows,opening,question-1).split())
        details = {word for word in answer & setup if len(word) >= 4}
        if len(details) >= 2:
            yield opening,details


def _clauses(text):
    return re.split(r'(?<=[.!?؟؛،,])\s*',QUOTED.sub(' ',text))


def _answers_question(question, reply):
    """A direct response can repeat a phrase from the question before its verdict."""
    words = reply.split()
    if DIRECT_REPLY.match(reply):
        return True
    return any(word in _topic_words(question) for word in words[:4]) and any(
        DIRECT_REPLY.match(word) for word in words[1:5])


def _answered_question(clauses, *, prefaced=False):
    question = ''
    for clause in clauses:
        value = normalise(clause)
        if question and (ANSWER_BEGIN.match(value) or prefaced and _answers_question(question,value)):
            return True
        if _direct_question(clause):
            question = value
    return False


def _next_question(text, *, preceding_clauses=None, spoken_address=False, prefaced=False):
    """Return whether an explicit handoff can be removed at the start of its row."""
    def courtesy(prefix):
        if spoken_address:
            prefix = QUESTION_ADDRESS.sub('',prefix)
        return bool(QUESTION_HANDOFF.fullmatch(prefix))

    clauses = _clauses(text)
    prior_clause = False
    for i,clause in enumerate(clauses):
        value = normalise(clause)
        match = NEXT_QUESTION.search(value)
        if match and courtesy(value[:match.start()]):
            query = value[match.end():].lstrip()
            has_reply = preceding_clauses is None or _answered_question(preceding_clauses+clauses[:i],prefaced=prefaced)
            if has_reply and not SAME_QUESTION.match(query) and not followup_question(query):
                return not prior_clause
        prior_clause |= bool(value and not courtesy(value+' '))
    return None


def _topic_words(text):
    return {word for word in text.split() if len(word) >= 4 and word not in TOPIC_FILLER}


def _separate_exchange(rows, first, last):
    for i in range(first+3,last):
        if (rows[i]['start']-rows[i-1]['end'] < 3 or rows[i]['start']-rows[first]['start'] < 12 or
                not QUESTION_HEAD.match(_spoken(rows,i,i)) or followup_question(rows[i]['text'])):
            continue
        previous = _topic_words(_spoken(rows,first,i-1))
        for answer in range(i+1,min(last+1,i+4)):
            if rows[answer]['start']-rows[answer-1]['end'] > 2:
                break
            question = _spoken(rows,i,answer-1)
            reply = _spoken(rows,answer,min(answer+2,last))
            terms = _topic_words(question)
            # A new question has its own subject and a reply that picks
            # up its words. A pause or a question-shaped example alone
            # does not separate two exchanges.
            echoed = any(_has_phrase(reply,' '.join(pair)) for pair in
                         zip(question.split(),question.split()[1:]) if any(len(w)>=3 for w in pair))
            if (len(terms)>=2 and not terms.intersection(previous) and
                    _answers_question(question,reply) and (terms.intersection(reply.split()) or echoed)):
                return i,True,'A new question and its reply follow earlier speech about a separate subject.'
    return None


def _topic_switch(rows, first, last, *, compact, independent=False):
    if compact:
        preceding = []
        for i in range(first,min(last+1,first+3)):
            text = rows[i]['text']
            if (outside := _next_question(text,preceding_clauses=preceding,spoken_address=True,
                                          prefaced=independent)) is not None:
                return i,outside,'The selected answer continues into an explicitly announced new question.'
            preceding.extend(_clauses(text))
    asked = any(_direct_question(rows[i]['text']) or QUESTION_TURN.match(_spoken(rows,i,i))
                for i in range(first,min(last+1,first+3)))
    for i in range(first+3,last+1):
        gap = rows[i]['start']-rows[i-1]['end']
        if asked and (outside := _next_question(rows[i]['text'],spoken_address=compact)) is not None:
            return i,outside,'The selected answer continues into an explicitly announced new question.'
        opening = _spoken(rows,i,i)
        if (asked and ADDRESS_QUESTION.match(opening) and THANKS.search(_spoken(rows,i-1,i-1)) and
                any(_direct_question(row['text']) for row in rows[i+1:i+9])):
            return i,True,'The selected speech moves from a finished exchange to a new question.'
        named = RETAINED_TOPIC.match(opening)
        if named and 1 < len(named[1].split()) <= 4 and gap >= 3 and (
                _spoken(rows,max(first,i-2),i-1).endswith('والله المستعان') and
                not _has_phrase(_spoken(rows,first,i-1),named[1]) and
                _has_phrase(_spoken(rows,i+1,min(last,i+6)),named[1])):
            return i,True,'After the answer closes, the selected speech moves on to another named subject.'
        reported = QUESTION_LEAD.match(opening)
        if (asked and reported and gap >= 4 and rows[i]['text'].rstrip().endswith(('؟','?')) and
                QUESTION_HEAD.match(query := opening[reported.end():]) and not followup_question(query) and
                not _topic_words(query).intersection(_spoken(rows,first,i-1).split())):
            return i,True,'The cut continues into a separate reported question.'
        asked |= _direct_question(rows[i]['text']) or bool(QUESTION_TURN.match(opening))

    for question in range(first+3,last):
        if not question_answer_neighbours(rows,question) or followup_question(rows[question]['text']):
            continue
        for opening,details in case_setups(rows,first,question,last):
            prior = _topic_words(_spoken(rows,first,opening-1))
            query = _topic_words(_spoken(rows,question,question))
            if opening >= first+3 and query and not prior.intersection(query | details):
                return opening,True,'The ending contains a separate case with its own question and reply.'
    return _separate_exchange(rows,first,last) if independent else None


def _causal_setup(rows, first):
    if first < 3 or not CAUSAL_REPLY.match(_spoken(rows,first,first)):
        return None
    if rows[first]['start']-rows[first-1]['end'] > 1:
        return None
    contrast = False
    for i in range(first-1,max(-1,first-10),-1):
        if rows[first]['start']-rows[i]['start'] > 20 or rows[i+1]['start']-rows[i]['end'] > 2:
            break
        text = _spoken(rows,i,i)
        if contrast and re.match(r'^[وف]?(?:اذا|لو) (?:كان|كانت|كنت|كنا)\b',text):
            return i-1 if i > 0 and _spoken(rows,i-1,i-1) == 'حسب المسالة' else i
        contrast |= bool(EARLIER_CONTRAST.match(text))
    return None


def scope_problem(rows, first, last, *, compact=True, independent=True):
    """Check the actual selected words for a missing setup or change of subject."""
    setup = _causal_setup(rows,first)
    switch = _topic_switch(rows,first,last,compact=compact,independent=independent and compact)
    if setup is None and switch is None:
        return None
    evidence = []
    if setup is not None:
        evidence.append(('opening',setup,'complete_start',
                         'The opening gives a reason for a comparison that starts before the cut.'))
    if switch is not None:
        row,can_split,reason = switch
        evidence.append(('ending',row,'complete_end',reason))
        # A mixed cue can contain the answer too. Leave that edge for review
        # rather than inventing a word clock or dropping part of the answer.
        replacements = [(setup if setup is not None else first,row-1),(row,last)] if can_split else []
    else:
        replacements = [(setup,last)]
    return {'reasons':[code for _,_,code,_ in evidence],
            'explanation':' '.join(reason for _,_,_,reason in evidence),
            'source_dependencies':[{'edge':side,**{key:rows[i][key] for key in ('start','end','text')}}
                                   for side,i,_,_ in evidence],
            'replacements':replacements}


def ending_problem(rows, first, last):
    if last+1 >= len(rows) or rows[last+1]['start']-rows[last]['end'] > 1.25:
        return None
    heard = _spoken(rows,max(first,last-2),last)
    next_text = _spoken(rows,last+1,last+1)
    target = None
    if INQUIRY.search(heard) and INQUIRY_ACTION.match(next_text):
        target = last+1
        reason = 'The next words give a concrete step in the method the speaker just described.'
    elif DEMONSTRATION.search(heard):
        for i in range(last+1,min(len(rows),last+8)):
            value = _spoken(rows,i,i)
            if (rows[i]['start']-rows[i-1]['end'] > 2.5 or
                    _direct_question(rows[i]['text']) or _next_question(rows[i]['text']) is not None):
                break
            if value in DEMONSTRATION_END and i>last+1:
                target = i
                reason = 'The spoken example continues after the cut and reaches its conclusion a few rows later.'
                break
    if target is None:
        return None
    return {'reasons':['complete_end'],'explanation':reason,
            'source_dependencies':[{'edge':'ending',**{key:rows[i][key] for key in ('start','end','text')}}
                                   for i in dict.fromkeys((last+1,target))],
            'replacements':[(first,target)]}


def review_problem(clip, rows, *, question_boundaries=False):
    """Apply concrete findings while preserving an existing cut and its export."""
    if clip.get('method') != 'ollama' or clip.get('user_edited') or not (span := source_span(clip,rows)):
        return None
    if question_boundaries:
        from question_search import closing_problem, opening_invocation, opening_problem
        if problem := (opening_problem(rows,*span,opening_invocation(rows)) or closing_problem(rows,*span)):
            return problem
    proof = clip.get('editorial_review') or {}
    if source_outro.greeting_only(proof.get('payoff_quote','')):
        return {'reasons':['complete_end'],
                'explanation':'The previous review cited only a greeting as the outcome.'}
    return (named_preamble(rows,*span) or dependencies(rows,*span) or
            ((scope_problem(rows,*span) or ending_problem(rows,*span) or
              concrete_cut_problem(rows,*span) or passage_problem(rows,*span))
             if clip.get('boundary_review_method') == 'whole_source_read_v1' else None))


def flag(clip, problem):
    changed = not clip.get('needs_context') or any(clip.get(k) for k in (
        'context_reviewed','single_point_reviewed','cut_audited','boundary_reviewed'))
    clip.update(needs_context=True,context_reviewed=False,single_point_reviewed=False,
                cut_audited=False,boundary_reviewed=False,
                boundary_review_failure={'protocol':'whole_source_dependencies_v1',
                                         'reasons':problem['reasons'],'explanation':problem['explanation']})
    return changed


def boundary_seeds(clips):
    """Keep only source references needed to reproduce a later terminal repair."""
    return [{'first':c['unit_start'],'last':c['unit_end'],
             'source_sha256':editorial_review.signature(c['selection_text'])}
            for c in clips if c.get('method')=='ollama' and not c.get('user_edited') and
            type(c.get('unit_start')) is int and type(c.get('unit_end')) is int and
            0 <= c['unit_start'] < c['unit_end'] and isinstance(c.get('selection_text'),str) and
            c['selection_text']]


def verified_coverage(clip, rows, segments, duration):
    """The older cue splitter cannot overturn these exact reviewed bounds."""
    if (clip.get('boundary_review_method') != 'whole_source_read_v1' or clip.get('needs_context') or
            not all(clip.get(k) is True for k in ('context_reviewed','single_point_reviewed',
                         'cut_audited','boundary_reviewed','audio_edges_checked')) or
            set(clip.get('audio_edge_methods') or {}) != {'opening','ending'} or
            not (span := source_span(clip,rows))):
        return False
    first,last = span
    if not (editorial_review.valid_proof(clip.get('editorial_review'),clip['selection_text']) or
            _valid_paged_review(clip,rows,first,last)):
        return False
    previous = rows[first-1]['end'] if first else 0
    following = rows[last+1]['start'] if last+1 < len(rows) else duration
    from media import caption_source_matches
    return (previous-.002 <= clip['start'] <= rows[first]['start']+.002 and
            rows[last]['end']-.002 <= clip['end'] <= following+.002 and
            caption_source_matches(segments,clip))


def _valid_paged_review(clip,rows,first,last):
    proof = clip.get('editorial_review')
    if (not isinstance(proof,dict) or proof.get('evidence_protocol') != 'paged_passage_v1' or
            proof.get('source_sha256') != editorial_review.signature(clip['selection_text']) or
            editorial_review.mixed_script_errors(clip['selection_text'])):
        return False
    sections = proof.get('reviewed_sections')
    if not isinstance(sections,list) or not sections:
        return False
    cursor = first
    for section in sections:
        if not isinstance(section,dict) or section.get('decision') != 'same_point':
            return False
        a,b = section.get('first'),section.get('last')
        evidence = section.get('evidence')
        if (type(a) is not int or type(b) is not int or a != cursor or not a <= b <= last or
                not isinstance(evidence,str) or not evidence.isdecimal() or len(evidence) > 7 or
                not a <= int(evidence)-1 <= b):
            return False
        cursor = b+1
    if cursor != last+1:
        return False
    from common import MAX_CLIP_SECONDS
    import boundary_context
    import ending_closure
    context = clip.get('boundary_context_review')
    return (isinstance(context,dict) and isinstance(context.get('scope'),dict) and
            boundary_context.valid_proof(context,rows,first,last,context['scope'],5,MAX_CLIP_SECONDS) and
            ending_closure.valid(clip.get('ending_closure_reading'),rows,first,last,5,MAX_CLIP_SECONDS))
