"""Separate source repair proposals from the review of an exact finished cut.

A proposal never proves quality or audio timing. The final review sees the
selected words once, with explicitly excluded neighbouring context.
"""
import hashlib
import json
import re

from passages import arabic_text, arabic_title, normalise
from cut_decisions import conforms

PROTOCOL = 'source_editorial_v4'
PROPOSAL_PROTOCOL = 'source_repair_v1'
CHECKS = ('standalone', 'complete_start', 'complete_end', 'single_point', 'faithful', 'readable', 'useful')
CHECK_CODES = dict(zip(CHECKS, ('context', 'complete_start', 'complete_end', 'single_point', 'faithful', 'unreadable', 'low_usefulness')))
FAULTS = tuple(CHECK_CODES.values())


class SourceQualityError(ValueError):
    def __init__(self, message, codes):
        super().__init__(message)
        self.codes = tuple(codes)


class EvidencePlacementError(ValueError):
    """A valid literal citation did not support the required part of the cut."""


def signature(value):
    return hashlib.sha256(normalise(value).encode('utf-8')).hexdigest()


def mixed_script_errors(value):
    found = []
    for token in value.split():
        # A captured source contained "economicsим" inside an Arabic
        # blessing. Long Latin/Cyrillic corruption escaped the old one- or
        # two-letter Arabic/Latin check. Separate foreign words and ordinary
        # acronyms remain available for the model's readability judgement.
        if any(re.search(r'[\u0400-\u052f]', part) and re.search(r'[A-Za-z\u0621-\u064a]', part)
               for part in re.findall(r'[A-Za-z\u0400-\u052f\u0621-\u064a]+', token)):
            found.append(token)
            continue
        if re.search(r'[\u0621-\u064a]', token) and re.search(r'[A-Za-z]', token):
            if len(''.join(re.findall(r'[A-Za-z]', token))) <= 2:
                found.append(token)
    return found


def schema(repair=True):
    if repair:
        # Locating words is distinct from deciding whether a cut is good.
        fields = {
            'decision': {'type': 'string', 'enum': ['keep', 'repair', 'none']},
            'first_unit': {'type': 'integer', 'minimum': -1},
            'last_unit': {'type': 'integer', 'minimum': -1},
            'opening_quote': {'type': 'string', 'maxLength': 480},
            'closing_quote': {'type': 'string', 'maxLength': 480},
            'reason': {'type': 'string', 'minLength': 1, 'maxLength': 320},
        }
    else:
        fields = {
            'takeaway': {'type': 'string', 'maxLength': 240},
            'setup_quote': {'type': 'string', 'maxLength': 480},
            'payoff_quote': {'type': 'string', 'maxLength': 480},
            'title': {'type': 'string', 'maxLength': 150},
            **{name: {'type': 'boolean'} for name in CHECKS},
            'faults': {'type': 'array', 'maxItems': 7, 'items': {
                'type': 'object', 'additionalProperties': False,
                'properties': {
                    'code': {'type': 'string', 'enum': list(FAULTS)},
                    'location': {'type': 'string', 'enum': ['selected', 'caption']},
                    'quote': {'type': 'string', 'minLength': 1, 'maxLength': 320},
                }, 'required': ['code', 'location', 'quote']}},
            'reason': {'type': 'string', 'minLength': 1, 'maxLength': 320},
            'decision': {'type': 'string', 'enum': ['keep', 'reject']},
        }
    return {'type': 'object', 'additionalProperties': False,
            'properties': fields, 'required': list(fields)}


def text(units, first, last):
    return ' '.join(u['text'] for u in units[first:last+1])


def unresolved_edges(selected, after='', before=''):
    value = normalise(selected)
    following = normalise(after)
    faults = []
    if re.match(r'^(?:وأن|فأن)(?:هم|ها|ه)\b', selected.strip()):
        faults.append('complete_start')
    if re.match(r'^(?:هذا كله|هذه كلها|كل هذا) (?:في|خلال) (?:لحظات|ثوان|دقائق)\b', value):
        faults.append('context')
    preceding = normalise(before).split()
    if (len(value.split()) <= 60 and re.match(r'^من (?:هو|هي) (?:رجل|شخص|امراه|واحد|واحده)\b', value) and
            re.search(r'\b(?:نبغي|نريد|نحتاج) (?:ان )?(?:نرسل|نختار|نطلب|نستدعي)\b', value) and
            re.match(r'^من (?:هو|هي)\b', following) and
            not re.search(r'\b(?:فقال|قال|اسمه|اسمها|اجاب|فاجاب)\b', value)):
        # An identity-seeking question which is still being repeated in the
        # excluded continuation has not supplied its chosen person or answer.
        faults.append('complete_end')
    if (re.match(r'^يقول(?: \w+){0,3} فقلت\b', value) and
            any(w in value.split()[:18] for w in ('نعم', 'اعطيته', 'اعطيتها')) and
            re.search(r'\b[وف]?(?:سال|سالنا|سالني|ساله|سالها|سالهم|سالت|سالته|سالتني)\b', ' '.join(preceding[-45:]))):
        faults.extend(('context', 'complete_start'))
    if re.match(r'^(?:القرار هذا|هذا القرار)\b', value):
        decision = re.search(r'\bقرر(?:ت|وا)? (?:ان|انه) ((?:\w+ ){1,5}\w+)', ' '.join(preceding[-20:]))
        if (decision and decision.group(1) not in value and
                not any(w in value.split()[:10] for w in ('هو', 'يعني', 'ان', 'انه'))):
            faults.append('context')
    if (re.search(r'\b(?:امرين|شرطين|حاجتين)\b', value) and
            re.search(r'\b(?:اولا|الاول|الاولي)\b', value) and
            not re.search(r'\b(?:ثانيا|الثاني|الثانيه)\b', value)):
        faults.append('complete_end')
    if (len(value.split()) < 80 and
            re.match(r'^(?:(?:تخيلوا|تخيل|تصوروا|تصور) )?هذا الكلام كله\b', value)):
        faults.append('context')
    if following and not re.match(r'^(?:طيب|الان|اذا|ثم|لكن|فاذا|ثانيا|ثلاثه|اولا)\b', following):
        if (re.search(r'\b(?:قالت|حكت|قلت) (?:له|لها|لهم|لي|لك|لكم)$', value) or
                re.search(r'\b(?:يريد|تريد|اريد|نريد) ان (?:يحضر|تحضر|يقول|تقول|يذكر|تذكر|يشرح|تشرح)$', value)):
            faults.append('complete_end')
    return list(dict.fromkeys(faults))


def _source_rows(units, original, scope):
    """Print each word once and expose original edges inside recogniser cues."""
    rows = []
    for i in range(scope['first'], scope['last']+1):
        unit = units[i]
        role = 'before' if i < original['first'] else 'after' if i > original['last'] else 'selected'
        if (rows and rows[-1][5] == unit.get('segment_start') and rows[-1][2] == role and
                len(rows[-1][3].split()) < 60):
            rows[-1][1] = i
            rows[-1][3] += ' '+unit['text']
        else:
            rows.append([i, i, role, unit['text'], unit['start'], unit.get('segment_start')])
    return [row[:4] for row in rows]


def request(units, original, scope, minimum, maximum, repair=True, caption=None, references=False, verdict=False):
    first, last = original['first'], original['last']
    a, b = scope['first'], scope['last']
    if not 0 <= a <= first <= last <= b < len(units):
        raise ValueError('Invalid editorial source scope.')
    contract = schema(repair)
    if repair:
        rows = _source_rows(units, original, scope)
        contract['properties']['first_unit']['enum'] = [-1]+[row[0] for row in rows]
        contract['properties']['last_unit']['enum'] = [-1]+[row[1] for row in rows]
        prompt = ('STAGE: SOURCE EDITORIAL\nMODE: PROPOSE_REPAIR\n'
            'أنت تقترح حدود مقطع عربي فقط؛ لا تصدر حكم قبول نهائي. اقرأ الصفوف ككلام متصل. '
            'اختر قصة لها بداية ونتيجة، أو فكرة محددة مع شرحها، أو سؤالا مع جوابه الكامل. '
            'احتفظ بالتعريف بالشخص والموضوع وبالقيود والأمثلة اللازمة لنفس الفكرة. '
            'الأحداث المتتابعة داخل قصة واحدة ليست موضوعات مستقلة لمجرد تغير الشخص أو المكان. '
            'احذف الإعلان عن القناة وبداية المسألة التالية. لا تختصر الكلام ولا تعيد صياغته. '
            'selected هي الحدود الأصلية، وbefore وafter مصدر متاح لإكمالها. '
            'keep يعني نفس الحدود، وrepair حدودا أفضل متصلة تتداخل مع الأصل. '
            'اختر first_unit من أول رقم في صف وlast_unit من ثاني رقم في صف. '
            'انسخ كلمات البداية والنهاية حرفيا في الاقتباسين؛ يكفي نحو ست كلمات لكل طرف. '
            'إذا لم تجد إصلاحا فأعد none مع الرقمين -1 والاقتباسين فارغين. '
            'لا تضف عيوبا عن الأصل إلى حكم على إصلاحه. الاقتراح سيخضع لفحص مستقل للنص والصوت.\n'
            'LIMIT_SECONDS: '+json.dumps([minimum, maximum])+'\n'
            'ORIGINAL_RANGE: '+json.dumps([first, last])+'\n'
            'SOURCE_ROWS [first_unit,last_unit,role,text]:\n'+
            json.dumps(rows, ensure_ascii=False, separators=(',', ':')))
        return prompt, contract
    if references:
        import indexed_editorial
        builder=indexed_editorial.verdict_schema if verdict else indexed_editorial.schema
        contract = builder(text(units, first, last), caption)
    evidence_instructions = (
        'SOURCE CHECK ROWS: لكل فحص في checks اختر clear إن كان سليما، وإلا معرف الصف الذي يظهر عنده العيب. '
        'النص المحدد في صفوف [evidence_id,text]؛ افهمه متصلا ولا تحذف شيئا. اختر s من النص المحدد أو c من النص المعروض. '
        'عند غياب مقدمة ضرورية اختر الصف المحدد الذي يعتمد عليها. عند نقص نتيجة اختر الصف الذي بقي سؤاله أو فعله بلا خاتمة. '
        'عند التردد اذكر موضع النقص من النص ولا تخمن أنه كامل. لا يوجد حكم قبول أو رفض منفصل. '
        'إذا كانت كل الفحوص clear فاختر setup_id من المقدمة وpayoff_id من النتيجة داخل المقطع، واكتب العنوان والفكرة بالعربية. '
        'يجوز ترك معرفَي المقدمة والنتيجة فارغين عند وجود عيب فقط. لا تستعمل صفوف السياق كدليل داخل المقطع. '
        if verdict and references else
        'النص المحدد مطبوع مرة واحدة في صفوف [evidence_id,text]؛ اقرأ جميع الصفوف ككلام متصل. '
        'الأرقام تقسيم للعرض وليست موضوعات مستقلة. لا تحذف كلمة ولا تغير الحدود. '
        'إذا قبلت فحدد الفكرة في takeaway وعنوان عربي، واختر setup_id من صف يمهد للفكرة '
        'في النصف الأول وpayoff_id من صف يبين نتيجتها أو شرحها المكتمل في النصف الأخير. '
        'إذا رفضت فاربط كل فحص false بعيب من نفس النوع في faults مع evidence_id يحدد موضعه. '
        'اختر معرفا من s للنص المحدد أو c للنص المعروض عند اختلافه؛ السياق خارج هذه المعرفات. '
        'لا تنسخ الاقتباسات ولا تصحح كلماتها. يجوز ترك setup_id وpayoff_id فارغين عند الرفض فقط. '
        if references else
        'إذا قبلت فحدد الفكرة في takeaway، وانسخ setup_quote من بدايتها وpayoff_quote '
        'من النتيجة أو الشرح المكتمل داخل المقطع نفسه، مع عنوان عربي محدد. '
        'اجعل كل اقتباس قصيرا بنحو ثلاث إلى اثنتي عشرة كلمة؛ لا تنسخ الفقرة كلها. ')
    fault_instructions = ('' if references else
        'إذا رفضت فاربط كل فحص false بعيب من نفس النوع في faults، مع اقتباس حرفي قصير '
        'من selected أو caption يحدد موضع العيب. لا تقتبس كلام before أو after كأنه selected. ')
    # Excluded context comes first, exact cut last, with no duplicate row copy.
    prompt = ('STAGE: SOURCE EDITORIAL\nMODE: FIXED_CUT\n'
        'راجع المقطع المحدد وحده كمحرر عربي. قبلَه وبعدَه سياق خارج الفيديو المختار، '
        'يفيد لمعرفة مرجع الضمير أو اكتشاف جواب مقطوع فقط. لا تنسب كلام السياق إلى المقطع. '
        'لا تغير الحدود ولا تقترح مقطعا بديلا في هذا الرد. '
        'القصة التي تعرف أشخاصها وموقفها وتصل إلى نتيجة تصلح حتى لو استمرت القصة الكبرى بعدها. '
        'الحكم مع تطبيقه أو تعليله، والاعتراض مع جوابه، والأمثلة التي تخدم فكرة محددة، نقطة واحدة. '
        'تغير الشخص أو تعدد أفعال القصة لا يعني تعدد موضوعاتها. '
        'لا تطلب تاريخ الحلقة كله أو تفاصيل لا يحتاجها فهم هذه الفكرة. '
        'ارفض البداية التي تعتمد فعلا على كلام غائب، والجواب أو الاقتباس المقطوع، '
        'والوعود التي لم تكتمل، والموضوع المستقل الثاني. '
        'faithful يعني حفظ معنى المتحدث وقيوده في المقطع؛ ليس فحص صحة مذهبه أو معلوماته من الذاكرة. '
        'readable يعني أن الفكرة مفهومة؛ الخطأ الإملائي الصغير واللهجة والتكرار الطبيعي لا يبطلونها. '
        'ارفض فساد النص الذي يغير المعنى أو يمنع فهم الفكرة. '
        + evidence_instructions +
        'اجعل كل فحص حكما مستقلا: العيب في البداية لا يجعل faithful أو readable خطأ تلقائيا. '
        + fault_instructions +
        ('اكتب سببك بالعربية وأعد JSON فقط.\n' if verdict and references else
         'لا تضع عيبا لفحص true. اكتب سببك بالعربية وأعد JSON فقط.\n')+
        'BEFORE_TEXT (خارج المقطع؛ لا يظهر فيه):\n'+text(units, a, first-1)+'\nEND_BEFORE_TEXT\n'
        'AFTER_TEXT (خارج المقطع؛ لا يظهر فيه):\n'+text(units, last+1, b)+'\nEND_AFTER_TEXT\n')
    if caption is not None and normalise(caption) != normalise(text(units, first, last)):
        displayed = json.dumps(indexed_editorial.rows(caption, 'c'), ensure_ascii=False, separators=(',', ':')) if references else caption
        prompt += 'CAPTION_TEXT (النص المعروض؛ افحص اختلافه عن المصدر):\n'+displayed+'\nEND_CAPTION_TEXT\n'
    displayed = json.dumps(indexed_editorial.rows(text(units, first, last)), ensure_ascii=False, separators=(',', ':')) if references else text(units, first, last)
    prompt += ('FIXED_RANGE: '+json.dumps([first, last])+'\n'
               'SELECTED_TEXT:\n'+displayed+'\nEND_SELECTED_TEXT\n'
               'احكم على SELECTED_TEXT وحده. السياق السابق واللاحق خارج حدوده.')
    return prompt, contract


def _occurrences(needle, haystack):
    return [i for i in range(len(haystack)-len(needle)+1) if haystack[i:i+len(needle)] == needle]


def _decode_proposal(answer, units, original, scope, minimum, maximum):
    if answer['decision'] == 'none':
        if (answer['first_unit'], answer['last_unit']) != (-1, -1) or answer['opening_quote'] or answer['closing_quote']:
            raise ValueError('A missing repair needs -1 bounds and empty quotes.')
        return None
    a, b = answer['first_unit'], answer['last_unit']
    rows = _source_rows(units, original, scope)
    if (a not in {r[0] for r in rows} or b not in {r[1] for r in rows} or a > b or
            b < original['first'] or a > original['last']):
        raise ValueError('Repair bounds do not identify overlapping printed source rows.')
    if answer['decision'] == 'keep' and (a, b) != (original['first'], original['last']):
        raise ValueError('Keep cannot move the original source bounds.')
    if not minimum <= units[b]['end']-units[a]['start'] <= maximum:
        raise ValueError('Repair bounds are outside the clip length limits.')
    selected = text(units, a, b)
    words = normalise(selected).split()
    for field, ending in (('opening_quote', False), ('closing_quote', True)):
        quote = normalise(answer[field]).split()
        if (len(quote) < min(3, len(words)) or
                quote != (words[-len(quote):] if ending else words[:len(quote)])):
            raise ValueError('Repair '+field+' does not match its exact source edge.')
    span = {**original, 'first': a, 'last': b}
    if (a, b) != (original['first'], original['last']):
        span.update(kind='statement', question_end=-1)
    # A locator deliberately cannot satisfy valid_proof().
    return span, {'protocol': PROPOSAL_PROTOCOL, 'reason': answer['reason'],
                  'source_sha256': signature(selected)}


def decode(answer, units, original, scope, minimum, maximum, repair=True, caption=None):
    if not 0 <= scope['first'] <= original['first'] <= original['last'] <= scope['last'] < len(units):
        raise ValueError('Invalid editorial source scope.')
    if not conforms(answer, schema(repair)) or not arabic_text(answer['reason']):
        raise ValueError('Editorial response did not satisfy its source contract.')
    if repair:
        return _decode_proposal(answer, units, original, scope, minimum, maximum)
    first, last = original['first'], original['last']
    if not minimum <= units[last]['end']-units[first]['start'] <= maximum:
        raise ValueError('The fixed cut is outside the clip length limits.')
    selected = text(units, first, last)
    locations = {'selected': selected, 'caption': caption or ''}
    for index, fault in enumerate(answer['faults']):
        needle = normalise(fault['quote']).split()
        if not needle or not _occurrences(needle, normalise(locations[fault['location']]).split()):
            raise ValueError('faults['+str(index)+'] quotes words absent from '+fault['location']+
                             '. BEFORE_TEXT and AFTER_TEXT are excluded from this cut.')
    failed = {CHECK_CODES[name] for name in CHECKS if not answer[name]}
    faults = {fault['code'] for fault in answer['faults']}
    if answer['decision'] == 'reject':
        if not failed or failed != faults:
            raise ValueError('Each false check needs a matching literal fault in the selected cut; '
                             'fault codes must equal '+json.dumps(sorted(failed))+'.')
        return None
    if failed or faults:
        raise ValueError('A fixed-cut approval conflicts with its failed checks.')
    edge_faults = unresolved_edges(selected, text(units, last+1, scope['last']),
                                   text(units, scope['first'], first-1))
    if edge_faults:
        raise SourceQualityError('The chosen source range still has an unresolved opening or ending.', edge_faults)
    selected_tokens = normalise(selected).split()
    for field in ('setup_quote', 'payoff_quote'):
        quote = normalise(answer[field]).split()
        found = _occurrences(quote, selected_tokens)
        if len(quote) < min(3, len(selected_tokens)) or not found:
            raise ValueError('The '+field+' is absent from the selected cut.')
    if not any(i <= max(12, len(selected_tokens)//2) for i in _occurrences(normalise(answer['setup_quote']).split(), selected_tokens)):
        raise EvidencePlacementError('The stated setup is absent from the opening part of the cut.')
    if not any(i+len(normalise(answer['payoff_quote']).split()) >= len(selected_tokens)//2 for i in _occurrences(normalise(answer['payoff_quote']).split(), selected_tokens)):
        raise EvidencePlacementError('The stated payoff does not cover the developed part of the cut.')
    if mixed_script_errors(selected) or caption is not None and mixed_script_errors(caption):
        raise SourceQualityError('The clip still contains broken mixed-script caption tokens.', ['unreadable'])
    if not arabic_text(answer['takeaway']):
        raise ValueError('Editorial takeaway is missing or invalid.')
    proof = {name: answer[name] for name in ('title', 'takeaway', 'setup_quote', 'payoff_quote', 'reason')}
    if not arabic_text(proof['title']) or not 4 <= len(proof['title'].split()) <= 12:
        proof['title'] = arabic_title(selected)
    proof.update(checks={name: answer[name] for name in CHECKS}, protocol=PROTOCOL,
                 source_sha256=signature(selected), caption_sha256=signature(caption if caption is not None else selected))
    return dict(original), proof


def valid_proof(proof, source_text, caption=None):
    return (isinstance(proof, dict) and proof.get('protocol') == PROTOCOL and
            isinstance(proof.get('checks'), dict) and all(proof['checks'].get(k) is True for k in CHECKS) and
            proof.get('source_sha256') == signature(source_text) and
            proof.get('caption_sha256') == signature(caption if caption is not None else source_text) and
            not mixed_script_errors(source_text) and not mixed_script_errors(caption or ''))
