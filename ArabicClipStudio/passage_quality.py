"""Hold cuts with direct evidence of missing speech or a new question."""
from bisect import bisect_left, bisect_right
import re

from passages import QUESTION_HEAD, QUESTION_TURN, STOP_WORDS, followup_question, normalise
import source_inventory


LEAD = r'(?:(?:طيب|اه|اا|يعني|بس|والله|شيخنا|يا شيخ) )*'
CONTINUED_START = re.compile(r'^'+LEAD+
    r'(?:[وف]?لكن|[وف]?لان(?:ه|ها|هم|هما)?|[وف]?لهذا|[وف]?لذلك|[وف]?فلهذا|فماذا|وليس كل|ولا يعني|'
    r'عليه وسلم|عليها السلام|قبل .{2,65} (?:فما هو الحكم|فما الحكم|فهل)|'
    r'هل (?:هذا|هذه) (?:ال\w+ ){0,3}(?:سليم|صحيح|جائز)|هل .{2,65} حينها)\b')
REFERRED_START = re.compile(r'^'+LEAD+
    r'(?:هو (?:بعض الناس|ناس) (?:قالوها|قالوه|قالوا ذلك)|'
    r'(?:لما|اذا) (?:ما يكون عندك|لم يكن عندك|ما عندك) بديل|'
    r'(?:المسال[هة]|المشكل[هة]|النقط[هة]) (?:وين|فين|اين))\b')
JOINED_GREETING = re.compile(r'^'+LEAD+r'(?:وعليكم السلام|السلام عليكم|كيف حالك(?:م)?|بخير والله الحمد)\b')
FALSE_START = re.compile(r'^'+LEAD+r'(?:لدي|عندي|معي|كان عندي) (?:س[ؤو]ال|استفسار)(?:$| )')
PURE_INVITE = re.compile(r'(?:[وف]?تفضل(?:ي|وا)?|فضل|نعم|ايه|تمام|سم|اسمع|اتكلم)')
NEXT_TOPIC = re.compile(r'^'+LEAD+r'(?:يسال(?:ني)? (?:عن|ما|هل|كيف|من)|'
    r'(?:الاخ|الاخت) (?:اللي|الذي|التي) يسال(?:ني)?|'
    r'ما (?:رايك|قولك|موضع|حكم)|هل عندما|[فع]?عندي مشكل[هة])\b')
NEW_CASE = re.compile(r'^'+LEAD+r'(?:شاك(?:ك|ه)|انا|عندي|اريد|عندنا|اعاني)\b')
SCENARIO = re.compile(r'^'+LEAD+r'(?:الام|الاب|رجل|امرا[هة]|شخص|انا|عندي|اخي|اختي|والدي|والدتي)\b')
CASE_QUESTION = re.compile(r'\b(?:فما (?:هو )?الحكم|ف?هل (?:جاز|يجوز|تجوز|يصلي|علي|يلزم|تكفي)|'
    r'ما (?:الذي افعل|العمل)|كيف (?:افعل|اقدر))\b')
STREAM_ASIDE = re.compile(r'^'+LEAD+r'(?:هل استطيع صعود|ساجيب علي بعض الاسئل[هة] المكتوب[هة]|'
    r'لا اخلي البث اليوم|بدي ادخل علي اعدادات الرسائل|عندي مشكل[هة] لا استطيع تسجيل|'
    r'(?:في )?(?:اخ|واحد) (?:يعني )?(?:تابعني|طلب مني المتابع[هة]))\b')
PARTING = re.compile(r'\b(?:جزا\w* الله|احبك الله|نحبك في الله|بارك الله فيك|الله يسلمك|الله يحفظك|'
                     r'الله ي[زج][ي]?\w* الخير|شكرا لك)\b')
CALLER_QUEUE = re.compile(r'^'+LEAD+r'(?:لحظات فقط|لحظ[هة] فقط|فضل|تفضل(?:وا)?|انتظر(?:وا)?)\b')
COORDINATION = re.compile(r'\b(?:راسل(?:ه|هم)|ارسل(?: له| لهم)?|ابعث|تواصل|نتواصل|نسق|'
    r'التسجيل في الموقع|كلمك في الخاص|الوسيل[هة])\b')
ADMIN_PROOF = re.compile(r'\b(?:رقم|اخو[هة] المشرفين|الخاص|الموقع|الايميل|اعدادات|البث|صعود|وسيل[هة])\b')
BARE_METHOD = re.compile(r'^ما (?:هو|هي) (?:يعني )?(?:الوسيل[هة]|الطريق[هة])$')
VERDICT = re.compile(r'\b(?:لا باس|نعم|يجوز|لا يجوز|لا يصح|يجب|المقصود|الافضل|الراجح|هذا صحيح)\b')
AFTER_QUALIFICATION = re.compile(r'^'+LEAD+
    r'(?:وليس كل|ولا يعني|يعني لا يقصد|[وف]?فلا يجوز|فهذ[اه] (?:الكلم[هة]|المعني|الحكم)|'
    r'فماذا|فالمقصود|وباسناد وان كان|فلهذا|ولذلك|بعد (?:ان|ما)|ولكنه (?:يجب|لا يجوز|ينبغي))\b')
CORRECTION = re.compile(r'^'+LEAD+r'(?:مو|مش|ليس|اقصد|عفوا) (\w+)')
HANGING_WORDS = {'هل','فهل','وهل','هل يوجد','هل يجوز','فماذا','قبل','اذا','لو','لما','لكن','ولكن','ان','فان',
                 'انه','انهما','لم','لن','يعني','مثل','بعض','هذا اللي','ما قولك','ايها','ايتها'}
FILLER = STOP_WORDS | {'عندما','عليه','عليها','الله','الشيخ','سؤال','السؤال','تقول','يقول','يعني','مثلا','الصواب'}


def _terms(words):
    return {word for word in words.split() if len(word)>=4 and word not in FILLER}


class SourceScreen:
    """Look for literal evidence against a model's proposed cut."""
    def __init__(self, rows, *, connected=False):
        from continuity import Continuity
        self.continuity = Continuity(rows) if connected else None
        self.rows = rows
        self.words = [normalise(row['text']) for row in rows]
        self.clocks = []
        for row in rows:
            self.clocks.append(max(row['start'],self.clocks[-1]) if self.clocks else row['start'])

    def _text(self, first, stop):
        return ' '.join(self.words[first:stop])

    def _clock(self, index):
        return self.rows[index]['start']

    def _gap(self, index):
        return self._clock(index)-self.rows[index-1]['end']

    def _problem(self, edge, code, reason, indices, replacements=()):
        sources = [{'edge':edge,**{key:self.rows[i][key] for key in ('start','end','text')}} for i in indices]
        return {'reasons':[code],'explanation':reason,'source_dependencies':sources,
                'replacements':list(replacements)}

    def _ask(self, index):
        text = self.rows[index]['text']
        words = self.words[index]
        return (not followup_question(text) and not source_inventory.CHECK_IN.match(words) and
                not CONTINUED_START.match(words) and
                bool(QUESTION_HEAD.match(words) or QUESTION_TURN.match(words) or
                     NEXT_TOPIC.match(words) or text.rstrip().endswith(('؟','?'))))

    def _opening_for(self, first):
        beginning = bisect_left(self.clocks,self._clock(first)-45,0,first)
        for index in range(first-1,beginning-1,-1):
            if self._gap(index+1)>5 or JOINED_GREETING.match(self.words[index]):
                break
            if NEW_CASE.match(self.words[index]) and CASE_QUESTION.search(self._text(index,first+1)):
                return index
            if self._ask(index) and len(self.words[index].split())>=4:
                return index
        return None

    def _turn(self, index, earliest, selected_terms):
        words = self.words[index]
        if (source_inventory.NUMBERED_QUESTION.match(words) or
                STREAM_ASIDE.match(self._text(index,min(index+3,len(self.rows))))):
            return True
        if source_inventory.GREETING.fullmatch(words) and index>=earliest+3:
            return bool(re.search(r'\b(?:وعليكم السلام|كيف حالك|بارك الله|جزا\w* الله)\b',
                                  self._text(max(earliest,index-4),min(index+4,len(self.rows)))))
        look = self._text(index,min(index+3,len(self.rows)))
        if NEW_CASE.match(words) and CASE_QUESTION.search(look):
            return not _terms(look).intersection(selected_terms)
        if not NEXT_TOPIC.match(look):
            return False
        # A prefix split across native rows belongs to its first row.
        if not NEXT_TOPIC.match(words) and words not in {'ما','طيب','اه','اا','الاخ','الاخت','يسال','يسالني'}:
            return False
        return bool(_terms(look) and not _terms(look).intersection(selected_terms))

    def _next_turn(self, first, last, stop, *, repair=False):
        for index in range(last+1,stop):
            if self._clock(index)-self._clock(first)<5:
                continue
            selected = self._subject(first,index)
            if self._turn(index,first,selected):
                return index
            if (repair and index>last+1 and self._ask(index) and
                    not source_inventory.CLARIFYING_QUESTION.match(self.words[index])):
                other = _terms(self._text(index,min(index+3,len(self.rows))))
                if len(other)>=2 and not other.intersection(selected):
                    return index
        return None

    def _subject(self, first, index):
        return (_terms(self._text(first,min(index,first+7))) |
                _terms(self._text(max(first,index-4),index)))

    def reply_limit(self, first, reply, stop):
        """Offer a lower ceiling only at an explicit turn after the reply begins."""
        stop = bisect_right(self.clocks,self._clock(first)+900,reply,stop)
        return self._next_turn(first,reply,stop)

    def inspect(self, first, last):
        if self.continuity and (problem := self.continuity.inspect(first,last)):
            return problem
        start,end = self.words[first],self.words[last]
        selected = self._text(first,last+1)
        beginning = self._text(first,min(last+1,first+3))
        if (len(selected.split())<=35 and FALSE_START.match(beginning) and
                not re.search(r'[؟?]', ' '.join(row['text'] for row in self.rows[first:last+1])) and
                not VERDICT.search(selected) and (PURE_INVITE.fullmatch(end) or self._next_question(last))):
            return self._problem('ending','low_usefulness','This is an invitation to ask, before the actual question.',(last,))
        if (len(selected.split())<=65 and COORDINATION.search(selected) and ADMIN_PROOF.search(selected) and
                not VERDICT.search(selected) and (not self._ask(first) or BARE_METHOD.fullmatch(start))):
            return self._problem('opening','low_usefulness','This exchange arranges contact or manages the live session.',
                                 (first,last))
        for index in range(first,min(last+1,first+3)):
            if STREAM_ASIDE.match(self.words[index]):
                return self._problem('opening','complete_start','The opening is a live-session aside before the passage.',
                                     (index,))
        if first and self._gap(first)<=3:
            if CONTINUED_START.match(beginning) or REFERRED_START.match(beginning) or (
                    start in {'لو','لكن','ولكن','فماذا'} and len(self.words[first-1].split())>=2):
                target = self._opening_for(first)
                return self._problem('opening','complete_start','The opening relies on speech before the cut.',
                                     (first-1,),[(target,last)] if target is not None else ())
        if JOINED_GREETING.match(start):
            for index in range(first+1,min(last+1,first+12)):
                if self._ask(index) and not JOINED_GREETING.match(self.words[index]):
                    return self._problem('opening','complete_start','Caller greetings precede the actual question.',
                                         (first,index),[(index,last)])
            return self._problem('opening','complete_start','The opening is a greeting or microphone check.',(first,))

        # A first question can span more than a few short subtitle rows.
        # Numbered handoffs and session asides are explicit transitions.
        for index in range(first+3,last+1):
            if self._clock(index)-self._clock(first)<5:
                continue
            subject = self._subject(first,index)
            if self._turn(index,first,subject):
                return self._problem('ending','single_point','A separate question or session aside starts inside the cut.',
                                     (index,),[(first,index-1),(index,last)])
        tail_start = max(first+1,last-8)
        if any(CALLER_QUEUE.match(self.words[i]) for i in range(max(tail_start,last-3),last+1)):
            tail = [i for i in range(tail_start,last) if PARTING.search(self.words[i])]
            if len(tail)>=2:
                return self._problem('ending','complete_end','Parting thanks and a caller handoff follow the answer.',
                                     (tail[0],last),[(first,tail[0]-1)])
        if last+1 >= len(self.rows) or self._gap(last+1)>3:
            return None
        after = self.words[last+1]
        correction = CORRECTION.match(after)
        next_text = self._text(last+1,min(len(self.rows),last+4))
        question_after_setup = (len(selected.split())<=25 and SCENARIO.match(beginning) and
            not VERDICT.search(selected) and not self._ask(first) and self._next_question(last) and
            re.search(r'\b(?:عليه|عليها|له|لها|ذلك|هذا|فيها|فيه)\b',after))
        if (end in HANGING_WORDS or question_after_setup or
                correction and correction[1] in end.split() and len(end.split())<=4 or
                AFTER_QUALIFICATION.match(next_text) or
                (end=='لا' and after.startswith(('يعني','لان','ينبغي','يجوز','يصح')))):
            later = bisect_right(self.clocks,self.rows[last]['end']+62,last+1)
            turn = self._next_turn(first,last,later,repair=True)
            repaired = turn-1 if turn is not None else last
            while repaired>last and self.words[repaired] in {'طيب','اه','اا','يعني'}:
                repaired -= 1
            return self._problem('ending','complete_end','The original speech continues the sentence or gives its qualification.',
                                 (last,last+1),[(first,repaired)] if repaired>last else ())
        return None

    def _next_question(self, last):
        return last+1 < len(self.rows) and self._gap(last+1)<=4 and self._ask(last+1)
