"""Build complete, timed speech choices before asking the local editor to rank them."""
import math
import hashlib
import json
import re
import unicodedata
import uuid
from timing import reliable_word_times, aligned_source_coverage

SELECTION_VERSION = 56
END = re.compile(r'[.!؟?!؛][\s\"\'»”)]*$')
CJK = re.compile(r'[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af\U00020000-\U0003134f]')
DEPENDENT = re.compile(r'^(?:ولكن|لكن|لان|لانه|لانها|وهذا|وهذه|وهو|وهي|فهو|فهي|ولذلك|ولهذا|بالتالي|بناء علي ذلك|كما سبق|كما ذكرنا|ثم|الجواب|والجواب|ثانيا|ثالثا|رابعا|خامسا)\b')
FOLLOW_UP = re.compile(r'^(?:ولكن|لكن|بل|الا|غير ان|والصحيح|والجواب|الجواب|فالصحيح|وهذا خطا|وهذا باطل|هذا خطا|هذا باطل|'
    r'(?:و|ف)?(?:يعني|اي|معني ذلك|معني هذا|المراد|المقصود|مثال ذلك|الدليل علي ذلك|ذلك لان)\b|'
    r'(?:و)?هذا (?:الكلام|القول) (?:خطا|باطل|غير صحيح)|'
    r'(?:و)?هذه (?:العبار[ةه]|الفكر[ةه]) (?:خطا|باطل[ةه]|غير صحيح[ةه])|ثانيا|ثالثا|رابعا|خامسا)\b')
TAIL = re.compile(r'(?<!\w)(?:(?:[وف])?(?:لكن|الا ان|لان|لانه|حيث ان|بسبب|اما|اذا|ان قال|اولا|ثانيا)|والدليل)\s*$')
BACK_REFERENCE = re.compile(r'^(?:و|ف)?(?:هذا|هذه|ذلك|تلك)(?: (?:هو|هي))? '
    r'(?:السبب|الحكم|المراد|المقصود|النتيج[ةه]|الجواب|الكلام|الامر|الدليل)\b.{0,50}'
    r'(?:الذي ذكرنا|التي ذكرنا|كما سبق|كما قلنا|السابق|سبق ذكر)')
PROMISED_END = re.compile(r'(?:سنذكر|سنوضح|سنبين|سنشرح|سنفصل)(?:ه|ها)?'
                          r'(?:\s+\w+){0,4}\s+(?:بعد قليل|لاحقا|فيما بعد)\s*$')
NECESSARY_CONTINUATION = re.compile(r'^(?:و|ف)?(?:بشرط|شرط ذلك|الا اذا|اما اذا|الا|في هذه الحال[ةه]|'
    r'المقصود هنا|مثال ذلك|علي سبيل المثال)\b')
REFERENTIAL_START = re.compile(r'^(?:و|ف)?(?:في (?:هذه|تلك) (?:الحال[ةه]|الصور[ةه])|'
    r'هذا (?:يجوز|لا يجوز|جائز|غير جائز|حلال|حرام|واجب|لا يصح))\b')
STOP_WORDS = set('في من علي الي عن ان انما هذا هذه هو هي هم ما لا قد كان يكون ثم و او الله قال'.split())
TOPIC_BEGIN = re.compile(
    r'^(?:و|ف)?(?:الان )?(?:'
    r'(?:ننتقل|ننتقل الان|ناتي|ناتي الان) الي (?:موضوع|مسال[ةه]|سؤال) (?:اخر|اخري|جديد|جديد[ةه]|التالي|التالي[ةه])|'
    r'نبدا (?:موضوعا?|مسال[ةه]|سؤالا?) (?:جديدا?|جديد[ةه]|اخري|اخر)|'
    r'(?:اما )?(?:المسال[ةه]|مسال[ةه]) (?:الاخري|اخري|الثاني[ةه]|الثالث[ةه])|'
    r'(?:اما )?(?:السؤال|سؤال) (?:التالي|الاخر|اخر|الثاني)|'
    r'(?:ننتقل الي|ناتي الي) السؤال التالي)\b')
def topic_opening_at(value, position=0):
    """A comparison's grammatical object is not an announced new point.

    value is normalised source text. Keep the broad detector for actual
    announcements; exclude only a literal comparison immediately before
    a bare numbered/other-issue noun phrase.
    """
    match = TOPIC_BEGIN.match(value[position:])
    if match is None:
        return False
    bare = re.fullmatch(r'(?:و|ف)?(?:المسال[ةه]|مسال[ةه]) '
                        r'(?:الاخري|اخري|الثاني[ةه]|الثالث[ةه])', match.group())
    comparison = re.search(r'\b(?:تتوافق|يتوافق|تتفق|يتفق|متوافق[ةه]?|متفق[ةه]?) مع\s*$',
                           value[:position])
    return not (bare and comparison)


QUESTION_NOUNS = (r'(?:حكم|معني|سبب|الدليل|الفرق|شروط|حقيق[ةه]|المراد|هي|هو|'
    r'موضع|مكان|رايك|رايكم|اسم|نوع|وقت|الوقت|مد[ةه]|المد[ةه]|طريق[ةه]|الطريق[ةه]|'
    r'عدد|مقدار|تفسير|التفسير|افضل|الافضل|العمل|الحل|المطلوب|نصيحتك|نصيحتكم)')
QUESTION_QUERY = (r'(?:هل|كيف|لماذا|ليش|ماذا|متي|اين|اليس|ايجوز|ايصح|ايمكن|ايهما|'
    r'ما (?!(?:هو|هي) (?:اذا|لو|يعني|انت|انتم|لان|لانه)\b)'+QUESTION_NOUNS+
    r'|من (?:هو|هي)|(?:ايش|وش|شو) (?:حكم|معني|سبب|رايك|رايكم|الفرق|الحل|فيها|فيه))\b')
QUESTION_HEAD = re.compile(r'^(?:و|ف)?(?:(?:و|ف)?(?:طيب|الان|ثم) ){0,3}'+QUESTION_QUERY)
QUESTION_TURN = re.compile(r'(?<!\w)(?:و|ف)?(?:(?:و|ف)?(?:ثم|الان|طيب|هذا) ){0,3}(?:'
    r'(?:لدي|عندي|معي|لي) (?:سؤال|استفسار)(?: اخر)?|'
    r'سؤالي(?: هو| الاول| التالي| الثاني| الثالث)?|(?:السؤال|سؤال) هو|'
    r'اريد ان (?:اسال(?:ك|كم)?|استفسر)|'
    r'(?:يقول|قال) (?:السائل|سائل)(?: اخر)?|'
    r'(?:يسال|سال) (?:السائل|سائل|احدهم|احد الاخوة|احد الاخوه)(?: اخر)?|'
    r'(?:السائل|سائل(?: اخر)?) (?:يقول|يسال)|'
    r'(?:السؤال|سؤال) (?:اخر|التالي|الثاني|الثالث|جديد)|'
    r'(?:السؤال|سؤال)(?: هو)? (?='+QUESTION_QUERY+r'))\b')
QUOTED = re.compile(r'«[^»]*»|“[^”]*”|"[^"]*"')
QUESTION_ANYWHERE = re.compile(QUESTION_HEAD.pattern.replace('^', r'(?<!\w)', 1))
QUESTION_CIRCUMSTANCES = re.compile(r'^(?:و|ف)?(?:(?:طيب|الان|اه|اا) ){0,3}'
    r'(?:انا|عندي|لدي|اريد|اعاني|عمري)\b')
ANSWER_BEGIN = re.compile(r'^(?:و|ف)?(?:الجواب|اجيب|اقول|نعم|لا يجوز|لا يصح|يجب|يجوز|يصح)\b')
NEW_ANNOUNCEMENT = re.compile(r'\b(?:اخر|الاخر|التالي|الثاني|الثالث|جديد)\b')
REFERENTIAL_QUESTION = re.compile(r'^(?:و|ف)?(?:'
    r'ما (?:الدليل|السبب|وجه الدلال[ةه]) (?:علي|في) (?:ذلك|هذا|هذه الحال[ةه])|'
    r'(?:كيف|لماذا) (?:ذلك|هذا|هو|هي)|'
    r'هل (?:يعني ذلك|هذا يعني|المقصود بذلك|المقصود بهذا|ينطبق هذا الحكم|ينطبق ذلك الحكم|'
    r'(?:هو|هي) (?:ثابت|ثابت[ةه]|صحيح|صحيح[ةه])))\b')
REPORTED_SPEAKER = (r'(?:النبي|الرسول|الله|تعالي|الشاعر|المؤلف|الكاتب|'
    r'المعترض|المخالف|البعض|بعضهم|بعض الناس|الناس)')
QUESTION_FRAME = re.compile(r'(?:^|\s)(?:'
    r'(?:و|ف)?(?:ان قيل|ان قال قائل|قد يقال|قد يقول قائل)|'
    r'(?:و|ف)?(?:يقول|قال|يسال|سال) '+REPORTED_SPEAKER+r'|'
    r'(?:و|ف)?(?:اعلم|نعلم|يعلم|تعلم|اعرف|نعرف|يعرف|تعرف|ادري|ندري|يدري|تدري|'
    r'شرح|اشرح|نشرح|يشرح|شرحنا|وضح|اوضح|نوضح|يوضح|انظر|انظروا|تري|نري|'
    r'معرف[ةه]|لمعرف[ةه]|بمعرف[ةه]|بيان|تحديد|فهم|حول|عن))\s*$')
HANDOFF = re.compile(r'(?:(?:و|ف)?(?:طيب|حسنا|شكرا(?: لك| لكم)?|جزاك الله خيرا|جزاكم الله خيرا|'
                     r'بارك الله فيك|بارك الله فيكم|احسن الله اليك|احسن الله اليكم))')


def followup_question(text):
    value = normalise(text)
    if re.fullmatch(r'(?:و|ف)?(?:لماذا|كيف|ما الدليل|ما السبب|واضح|فهمتم|اتضح|صحيح)', value):
        return True
    if re.match(r'^(?:و|ف)?(?:ان قيل|ان قال قائل|قد يقال)\b', value):
        return True
    if re.match(r'^فهل (?:نعمم|تعمم|يعمم|ينطبق|يلزم|يترتب|نستنتج)\b',value):
        return True
    # A demonstrative can introduce a completely different object/question.
    # Only explicit references to the explanation/evidence are a follow-up.
    return bool(REFERENTIAL_QUESTION.search(value))


def _standalone_question(text):
    value = normalise(text)
    punctuation = str(text).rstrip(' \"\'»”)').endswith(('؟', '?'))
    return bool((QUESTION_HEAD.search(value) or punctuation) and not followup_question(text))


def _introduced_turn(text):
    value = normalise(text)
    return bool(TOPIC_BEGIN.search(value) or QUESTION_TURN.match(value))


def _explicit_new_announcement(text):
    value = normalise(text)
    announcement = QUESTION_TURN.match(value)
    return bool(TOPIC_BEGIN.search(value) or announcement and NEW_ANNOUNCEMENT.search(announcement.group()))


def _introduced_turn_after(preceding, following):
    if not _introduced_turn(following):
        return False
    prefix = normalise(QUOTED.sub(' ', str(preceding)))
    # A repeated "my question is..." before any actual query still belongs
    # to the announced question's original circumstances.
    if (_introduced_turn(preceding) and not QUESTION_ANYWHERE.search(prefix) and
            not _explicit_new_announcement(following)):
        return False
    return True


def _open_quote(text):
    return (text.count('«') > text.count('»') or text.count('“') > text.count('”') or text.count('"') % 2 != 0)


def _announcement_fragment(text):
    words = normalise(text).split()
    headings = {'ثم', 'الان', 'طيب', 'هذا', 'سائل', 'السائل', 'يقول', 'قال', 'يسال',
                'السؤال', 'سؤال', 'اخر', 'التالي', 'هو', 'لدي', 'عندي', 'معي', 'لي',
                'استفسار', 'سؤالي', 'اريد', 'ان', 'اسال', 'اسالك', 'اسالكم', 'استفسر'}
    return 0 < len(words) <= 6 and all(word in headings or word[1:] in headings and word[:1] in 'وف'
                                      for word in words)


def _new_question_after(preceding, following):
    """Recognise a direct query without breaking an indirect/quoted explanation."""
    value = normalise(following)
    if not QUESTION_HEAD.search(value) or followup_question(following):
        return False
    if (_announcement_fragment(preceding) or _open_quote(preceding) or
            str(following).lstrip().startswith(('«', '“', '"'))):
        return False
    prefix = normalise(preceding)
    if QUESTION_FRAME.search(prefix):
        return False
    # Keep the first actual query with an unpunctuated caller's setup. A
    # second direct query following that question/answer is a new boundary.
    if ((_introduced_turn(preceding) or QUESTION_CIRCUMSTANCES.match(prefix)) and
            not QUESTION_ANYWHERE.search(prefix)):
        return False
    return True


def question_structure(units, with_pending=False):
    """Attach the first actual query to its caller's preface, never a later query."""
    if units and all(u.get('_structure_text') == u['text'] for u in units):
        owners = [u['_structure_owner'] for u in units]
        linked = {i for i, owner in enumerate(owners) if owner is not None and i != owner}
        return (owners, linked, [False]*len(units)) if with_pending else (owners, linked)
    owners, linked, pending = [], set(), []
    owner, waiting = None, False
    for index, unit in enumerate(units):
        visible = QUOTED.sub(' ', str(unit['text']))
        value = normalise(visible)
        if TOPIC_BEGIN.search(value):
            owner, waiting = None, False
        if QUESTION_TURN.search(value):
            if owner is not None and waiting and not _explicit_new_announcement(visible):
                linked.add(index)
            else:
                owner = index
            waiting = not (QUESTION_ANYWHERE.search(value) or visible.rstrip().endswith(('؟', '?')))
        elif _standalone_question(visible):
            if owner is not None and waiting:
                linked.add(index)
                waiting = False
            else:
                owner, waiting = index, False
        elif ANSWER_BEGIN.search(value):
            waiting = False
        owners.append(owner)
        pending.append(waiting)
    return (owners, linked, pending) if with_pending else (owners, linked)


def _query_pending(units, index):
    unit = units[index]
    owner = unit.get('_question_owner')
    if ('_query_pending' in unit and unit.get('_question_text') == unit['text'] and
            (owner is None or all(u.get('_question_text') == u['text'] for u in units[owner:index+1]))):
        return unit['_query_pending']
    return question_structure(units, with_pending=True)[2][index]


def question_anchor(units, index):
    unit = units[index]
    owner = unit.get('_question_owner')
    if unit.get('_question_text') == unit['text'] and (owner is None or
            all(u.get('_question_text') == u['text'] for u in units[owner:index+1])):
        return owner
    return question_structure(units)[0][index]


def question_turn_ends(units, owners=None):
    """Keep all of a recognised question's answer, up to the next turn."""
    if owners is None:
        owners = question_structure(units)[0]
    ends = {}
    for index, owner in enumerate(owners):
        if owner is not None:
            ends[owner] = index
    if units and all(u.get('_structure_text') == u['text'] for u in units):
        return ends
    for first, last in ends.items():
        while last > first and HANDOFF.fullmatch(normalise(units[last]['text'])):
            last -= 1
        ends[first] = last
    return ends


def question_turn_end(units, first):
    unit = units[first]
    if (unit.get('_question_text') == unit['text'] and '_question_owner' in unit and
            unit['_question_owner'] is None):
        return None
    boundary = unit.get('_turn_boundary')
    if (boundary is not None and all(u.get('_question_text') == u['text']
                                    for u in units[first:min(len(units), boundary+2)])):
        return unit['_turn_end']
    return question_turn_ends(units).get(first)


def repair_question_anchor(units, clip):
    """Ignore a small neighbouring spill; refuse two fully included answers."""
    owners = question_structure(units)[0]
    ends = question_turn_ends(units, owners)
    covered = [first for first, last in ends.items()
               if clip['start'] <= units[first]['start']+.002 and clip['end'] >= units[last]['end']-.002]
    if len(covered) > 1:
        return None
    overlap = {}
    for unit, owner in zip(units, owners):
        amount = min(clip['end'], unit['end'])-max(clip['start'], unit['start'])
        if owner is not None and amount > .002:
            overlap[owner] = overlap.get(owner, 0)+amount
    ranked = sorted(overlap, key=overlap.get, reverse=True)
    if not ranked:
        return None
    if len(ranked) > 1 and overlap[ranked[1]] > 2 and overlap[ranked[1]] > .2*overlap[ranked[0]]:
        return None
    return ranked[0]


def source_markers(unit):
    if unit.get('_structure_text') == unit['text'] and unit['_structure_owner'] is not None:
        return unit['_structure_owner'] == unit['id'], False
    if unit.get('_marker_text') == unit['text']:
        start, mixed = unit['_markers']
        if unit.get('_question_text') == unit['text'] and unit.get('_question_linked'):
            start = False
        return start, mixed
    return topic_markers(unit['text'])


def topic_markers(text):
    # Quoted questions belong to their explanation/refutation, not a new caller.
    visible = QUOTED.sub(' ', str(text))
    parts = [match.group().strip() for match in re.finditer(r'[^.!?؟؛]+(?:[.!?؟؛]+|$)', visible)
             if match.group().strip()]
    starts = bool(parts and (_introduced_turn(parts[0]) or _standalone_question(parts[0])))
    _, linked = question_structure([{'text': part} for part in parts])
    mixed = any((_introduced_turn(part) or _standalone_question(part)) and index not in linked
                for index, part in enumerate(parts[1:], 1))
    # An untimed cue can contain a new question without any punctuation. Reject
    # that cue rather than invent a timestamp inside it.
    for part in parts:
        value = normalise(part)
        if any(match.start() > 0 and _introduced_turn_after(value[:match.start()], value[match.start():])
               for match in QUESTION_TURN.finditer(value)):
            mixed = True
        # Even the unfinished start of ONE later query is unrelated material.
        # Untimed cues cannot be split inside their text at a guessed time.
        if any(match.start() > 0 and _new_question_after(value[:match.start()], value[match.start():])
               for match in QUESTION_ANYWHERE.finditer(value)):
            mixed = True
    return starts, mixed


def focus_conflict(clip, units):
    # A cut can contain the start of the next question without its full cue.
    # Test actual overlap; merely touching its first timestamp is harmless.
    inside = (units[clip['unit_start']:clip['unit_end']+1] if aligned_source_coverage(clip,units) else
              [u for u in units if min(u['end'], clip['end'])-max(u['start'], clip['start']) > .002])
    markers = [source_markers(u) for u in inside]
    return any(mixed for _, mixed in markers) or any(start for start, _ in markers[1:])


def normalise(text):
    text = ''.join(c for c in str(text) if not unicodedata.combining(c)).replace('ـ', '')
    text = text.translate(str.maketrans('أإآى', 'اااي')).lower()
    return ' '.join(re.findall(r'\w+', text))


def citation_continuation(units, first):
    """An unclosed attribution cannot start halfway through its book title."""
    if not 0 < first < len(units) or units[first]['start']-units[first-1]['end'] > .5:
        return False
    if re.search(r'[.!?؟؛]\s*$', units[first-1]['text']):
        return False
    before = first-1
    while before and first-before < 16 and units[first]['start']-units[before-1]['start'] <= 15:
        if re.search(r'[.!?؟؛]\s*$', units[before-1]['text']):
            break
        before -= 1
    prefix = normalise(' '.join(u['text'] for u in units[before:first]))
    head = normalise(' '.join(u['text'] for u in units[first:first+6]))
    book = r'شرح (?:السنن|السن|السنه|السنة)\b'
    continuing = bool(re.match(r'^في '+book, head) or
                      prefix.endswith(' في') and re.match(r'^'+book, head))
    return continuing and bool(re.search(r'\b(?:اعترض|اعتراض|ذكر|نقل|قال|اشار|اورد|روي)\b.{0,100}$', prefix))


def arabic_text(text):
    if not isinstance(text, str) or CJK.search(text):
        return False
    letters = [c for c in text if c.isalpha()]
    arabic = sum('\u0600' <= c <= '\u06ff' or '\u0750' <= c <= '\u077f' or
                 '\u08a0' <= c <= '\u08ff' for c in letters)
    return arabic >= 3 and arabic >= .8 * len(letters)


def arabic_title(text):
    words = re.findall(r'[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]+', text)
    return ' '.join(words[:12])[:100].strip('،؛؟') or 'مقطع من المحاضرة'


def localise_generated(clip, segments):
    if clip.get('method') == 'manual':
        return
    if CJK.search(str(clip.get('title', ''))):
        speech = ' '.join(s['text'] for s in segments
                          if s['end'] > clip['start'] and s['start'] < clip['end'])
        clip['title'] = arabic_title(speech)
    if CJK.search(str(clip.get('reason', ''))):
        clip['reason'] = 'اقتراح سابق؛ راجع بداية المقطع ونهايته والكلام المحيط به.'
    version = clip.get('selection_version', 0)
    if clip.get('method') == 'ollama' and (type(version) is not int or version < SELECTION_VERSION):
        clip['context_reviewed'] = False
        clip['single_point_reviewed'] = False
        clip['cut_audited'] = False
        clip['boundary_reviewed'] = False
        clip['needs_context'] = True


def transcript_key(segments, duration):
    # Bind the map to exact text AND timing. An edited transcript or changed
    # word alignment must not inherit a previous model's turn decisions.
    rows = [[s.get('start'), s.get('end'), s.get('text'), s.get('original_text'),
             [[w.get('start'), w.get('end'), w.get('text')] for w in s.get('words') or []]]
            for s in segments]
    return hashlib.sha256(json.dumps([duration, rows], ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def apply_structure(units, structure):
    spans = structure.get('spans')
    if not isinstance(spans, list):
        raise ValueError('The saved passage map is invalid.')
    previous = -1
    for span in spans:
        if not isinstance(span, dict):
            raise ValueError('The saved passage map has an invalid entry.')
        first, last = span.get('first'), span.get('last')
        if (type(first) is not int or type(last) is not int or
                not 0 <= first <= last < len(units) or first <= previous or
                span.get('kind') not in {'question_answer', 'statement'} or
                type(span.get('question_end')) is not int or
                (span['kind'] == 'question_answer' and not first <= span['question_end'] <= last) or
                (span['kind'] == 'statement' and span['question_end'] != -1)):
            raise ValueError('The saved passage map has overlapping or invalid boundaries.')
        previous = last
    # Discovery needs individual word edges, but reviewing hundreds of one-word
    # rows wastes input/output tokens. Group only reliable interior words; every
    # mapped opening, query end and answer end remains an exact source edge.
    edges = {s['first'] for s in spans} | {s['last']+1 for s in spans} | {
        s['question_end']+1 for s in spans if s['question_end'] >= 0}
    fixed = structure.get('packing_edges', [])
    if (not isinstance(fixed, list) or any(type(i) is not int or not 0 <= i <= len(units) for i in fixed)
            or fixed != sorted(set(fixed))):
        raise ValueError('The saved source packing has invalid boundaries.')
    edges.update(fixed)
    packed, group, indices = [], [], {}
    def finish():
        if not group:
            return
        text = ' '.join(u['text'] for u in group)
        start, mixed = topic_markers(text)
        row = {**group[0], 'id': len(packed), 'text': text,
               '_source_first': group[0]['id'], '_source_last': group[-1]['id'],
               'end': group[-1]['end'], 'segment_end': group[-1]['segment_end'],
               'review': any(u['review'] for u in group), '_marker_text': text,
               '_markers': (start, mixed), 'topic_start': start, 'mixed_topics': mixed}
        row['_word_times'] = [w for unit in group for w in unit.get('_word_times', [])]
        for unit in group:
            indices[unit['id']] = row['id']
        packed.append(row)
        group.clear()
    for i, unit in enumerate(units):
        if i in edges or not unit['precise'] or (group and unit['start']-group[-1]['end'] >= .5):
            finish()
        group.append(unit)
        if (not unit['precise'] or END.search(unit['text']) or len(group) >= 12 or
                unit['end']-group[0]['start'] >= 8):
            finish()
    finish()
    spans = [{**s, 'first': indices[s['first']], 'last': indices[s['last']],
              'question_end': indices[s['question_end']] if s['question_end'] >= 0 else -1} for s in spans]
    units[:] = packed
    owners = [None]*len(units)
    for s in spans:
        for i in range(s['first'], s['last']+1):
            owners[i] = s['first']
    for i, unit in enumerate(units):
        owner = owners[i]
        unit.update(_structure_text=unit['text'], _structure_owner=owner,
                    _question_text=unit['text'], _question_owner=owner,
                    _question_linked=owner is not None and i != owner, _query_pending=False,
                    topic_start=owner == i, mixed_topics=False)
    for span in spans:
        units[span['first']].update(_turn_end=span['last'], _turn_boundary=span['last'],
                                    _structure_query_end=span['question_end'])
    return units


def speech_units(segments, duration, structure=None, atomic=False):
    if (not atomic and isinstance(structure, dict) and structure.get('version') == SELECTION_VERSION and
            structure.get('key') == transcript_key(segments, duration)):
        try:
            return apply_structure(speech_units(segments, duration, atomic=True), structure)
        except (ValueError, TypeError, KeyError):
            # A broken/stale map cannot relax ordinary source checks.
            pass
    tokens = []
    for index, segment in enumerate(segments):
        text = str(segment.get('text', '')).strip()
        if not text:
            continue
        words = segment.get('words') or []
        precise = bool(reliable_word_times(words, duration) and text == segment.get('original_text', text) and
                       normalise(text) == normalise(' '.join(w.get('text', '') for w in words)))
        rows = words if precise else [segment]
        for row in rows:
            start, end = float(row['start']), float(row['end'])
            if not (math.isfinite(start) and math.isfinite(end)):
                continue
            start, end = max(0, start), min(duration, end)
            if end <= start or not row['text'].strip():
                continue
            tokens.append({'start': start, 'end': end, 'text': row['text'].strip(),
                           'segment': index, 'precise': precise, 'review': segment.get('review', False),
                           '_word_times': [{'start': start, 'end': end, 'text': row['text'].strip()}] if precise else []})
    units, pending = [], []
    def finish(boundary):
        if pending:
            text = ' '.join(t['text'] for t in pending)
            topic_start, mixed_topics = topic_markers(text)
            units.append({'id': len(units), 'start': pending[0]['start'],
                          'end': max(t['end'] for t in pending),
                          'text': text, 'topic_start': topic_start, 'mixed_topics': mixed_topics,
                          '_marker_text': text, '_markers': (topic_start, mixed_topics),
                          'segment_start': pending[0]['segment'], 'segment_end': pending[-1]['segment'],
                          'precise': all(t['precise'] for t in pending),
                          '_word_times': [w for token in pending for w in token.get('_word_times', [])],
                          'review': any(t['review'] for t in pending),
                          'boundary': boundary})
            pending.clear()
    for index, token in enumerate(tokens):
        if atomic:
            pending.append(token)
            finish('word' if token['precise'] else 'cue')
            continue
        # Direct questions also create a boundary when ASR omits a stop.
        # Use real word/cue edges and retain their short prefaces.
        lookahead = ' '.join(t['text'] for t in tokens[index:index+12])
        if pending:
            preceding = ' '.join(t['text'] for t in pending)
            if (not _announcement_fragment(preceding) and not _open_quote(preceding) and
                    not lookahead.lstrip().startswith(('«', '“', '"')) and
                    (_introduced_turn_after(preceding, lookahead) or _new_question_after(preceding, lookahead))):
                finish('question')
        pending.append(token)
        final = index == len(tokens)-1
        sentence = bool(END.search(token['text']))
        pause = not final and tokens[index+1]['start']-token['end'] >= .5
        if sentence or pause or final:
            finish('sentence' if sentence else 'pause' if pause else 'recording')
    if atomic:
        return units
    owners, linked, pending_queries = question_structure(units, with_pending=True)
    ends = question_turn_ends(units, owners)
    boundaries = {owner: index for index, owner in enumerate(owners) if owner is not None}
    for index, unit in enumerate(units):
        unit.update(_question_text=unit['text'], _question_owner=owners[index], _question_linked=index in linked,
                    _query_pending=pending_queries[index])
        if index in linked:
            unit['topic_start'] = False
        if index in ends:
            unit.update(_turn_end=ends[index], _turn_boundary=boundaries[index])
    return units


def independent_start(text):
    if _introduced_turn(text) or (QUESTION_HEAD.search(normalise(text)) and not followup_question(text)):
        return True
    text = normalise(text)
    return bool(text and not DEPENDENT.search(text) and not BACK_REFERENCE.search(text) and not FOLLOW_UP.search(text) and
                not REFERENTIAL_START.search(text) and
                not followup_question(text) and not re.match(r'^نعم\b', text))


def complete_end(units, first, last):
    full_end = question_turn_end(units, first)
    if full_end is not None and last != full_end:
        return False
    # A caller's circumstances are not the promised question/answer by
    # themselves. Keep waiting until the actual query or an explicit answer.
    if _query_pending(units, last):
        return False
    text = ' '.join(u['text'] for u in units[first:last+1])
    if (TAIL.search(normalise(text)) or PROMISED_END.search(normalise(text)) or
            units[last]['text'].rstrip(' \"\'»”)').endswith(('؟', '?'))):
        return False
    if (units[first].get('_structure_text') != units[first]['text'] and
            last+1 < len(units) and not source_markers(units[last+1])[0] and (
            FOLLOW_UP.search(normalise(units[last+1]['text'])) or
            NECESSARY_CONTINUATION.search(normalise(units[last+1]['text'])) or
            followup_question(units[last+1]['text']))):
        return False
    return (text.count('«') == text.count('»') and text.count('“') == text.count('”') and
            text.count('"') % 2 == 0)


def passage_choice(units, first, last, lo, hi):
    if citation_continuation(units, first):
        return None
    owner = question_anchor(units, first)
    if owner is not None and owner < first:
        return None
    length = units[last]['end']-units[first]['start']
    mapped = all(u.get('_structure_text') == u['text'] for u in units) if units else False
    if mapped and (owner != first or question_turn_end(units, first) != last):
        return None
    if mapped:
        visible = normalise(QUOTED.sub(' ', ' '.join(u['text'] for u in units[first:last+1])))
        # Even an optimistic model map cannot include an explicitly announced
        # NEXT question/subject. Rhetorical questions are left to the separate
        # semantic reviews, rather than treated as new callers by punctuation.
        if any(m.start() > 0 and NEW_ANNOUNCEMENT.search(m.group())
               for m in QUESTION_TURN.finditer(visible)) or any(
                topic_opening_at(visible, i) for i in range(1, len(visible)) if visible[i-1] == ' '):
            return None
    if (not lo <= length <= hi or (not mapped and not independent_start(units[first]['text'])) or
            not complete_end(units, first, last)):
        return None
    # Do not detach an answer from the immediately preceding unanswered question.
    if (not mapped and first and units[first-1]['text'].rstrip(' \"\'»”)').endswith(('؟', '?')) and
            not units[first]['text'].rstrip(' \"\'»”)').endswith(('؟', '?')) and not units[first].get('topic_start')):
        return None
    if any(b['start']-a['end'] > 8 for a, b in zip(units[first:last], units[first+1:last+1])):
        return None
    # Repeat this from literal text so a stale/AI-supplied topic flag cannot
    # admit another question during repair or the final audit.
    markers = [source_markers(u) for u in units[first:last+1]]
    if (any(mixed for _, mixed in markers) or any(start for start, _ in markers[1:]) or
            any(u.get('mixed_topics') for u in units[first:last+1]) or
            any(u.get('topic_start') for u in units[first+1:last+1])):
        return None
    if not mapped and ((first and units[first-1]['end'] > units[first]['start']+.05) or
            (last+1 < len(units) and units[last+1]['start'] < units[last]['end']-.05)):
        return None
    return {'id': f'C{first}-{last}', 'first': first, 'last': last, 'seconds': round(length, 3)}


def passage_choices(units, options):
    choices = []
    lo, hi = options['min_length'], options['max_length']
    target = (lo+hi)/2
    if units and all(u.get('_structure_text') == u['text'] for u in units):
        return [choice for first, last in question_turn_ends(units).items()
                if (choice := passage_choice(units, first, last, lo, hi)) is not None]
    for first, unit in enumerate(units):
        if not independent_start(unit['text']):
            continue
        owner = question_anchor(units, first)
        if owner is not None and owner < first:
            continue
        if owner == first:
            last = question_turn_end(units, first)
            choice = passage_choice(units, first, last, lo, hi) if last is not None else None
            if choice:
                choices.append(choice)
            continue
        endings = []
        for last in range(first, len(units)):
            if units[last]['end']-unit['start'] > hi:
                break
            choice = passage_choice(units, first, last, lo, hi)
            if choice:
                endings.append(choice)
        if endings:
            selected = [endings[0], min(endings, key=lambda c: abs(c['seconds']-target)), endings[-1]]
            seen = set()
            for choice in selected:
                if choice['id'] not in seen:
                    choices.append(choice)
                    seen.add(choice['id'])
    return choices


def make_clip(units, choice, duration, max_length, method='rules'):
    first, last = choice['first'], choice['last']
    start, end = units[first]['start'], units[last]['end']
    a = max(0, min(start, max(start-.15, units[first-1]['end'] if first else 0)))
    next_start = units[last+1]['start'] if last+1 < len(units) else duration
    b = min(duration, end+min(.2, max(0, next_start-end)/2))
    if b-a > max_length:
        a, b = start, end
    text = ' '.join(u['text'] for u in units[first:last+1])
    return {'id': uuid.uuid4().hex, 'start': round(a, 3), 'end': round(b, 3),
            'title': arabic_title(text), 'selected': False, 'method': method,
            'segment_start': units[first]['segment_start'], 'segment_end': units[last]['segment_end'],
            'unit_start': first, 'unit_end': last, 'selection_version': SELECTION_VERSION,
            'selection_text': text, 'transcript_review': any(u['review'] for u in units[first:last+1]),
            'timing_review': not (units[first]['precise'] and units[last]['precise']),
            'reason': 'اقتراح يعتمد على حدود الجمل والتوقفات؛ راجع المعنى قبل النشر.'}


def quote_matches(quote, text, closing=False):
    words, source = normalise(quote).split(), normalise(text).split()
    if not words or len(words) < min(3, len(source)) or len(words) > 8:
        return False
    return words == (source[-len(words):] if closing else source[:len(words)])


def content_fingerprint(text):
    words = [w for w in normalise(text).split() if w not in STOP_WORDS]
    return set(zip(words, words[1:], words[2:]))
