"""Unapproved source-boundary proposals from a separate, local context read.

This read deliberately cannot see an earlier story's outcome in the middle
of a long clip. Moving an edge still requires all ordinary text/audio checks.
"""
import hashlib
import json
import copy

from cut_decisions import conforms
from passages import arabic_text, normalise
from editorial_review import SourceQualityError

PROTOCOL = 'edge_context_source_v1'
COMBINED_PROTOCOL = 'selected_and_context_edges_v1'
MAX_WORDS = 120


def _signature(value):
    return hashlib.sha256(normalise(value).encode('utf-8')).hexdigest()


def panels(units, first, last, scope):
    if not 0 <= scope['first'] <= first <= last <= scope['last'] < len(units):
        raise ValueError('Invalid boundary context source scope.')
    opening, ending = first, last
    count = len(units[first]['text'].split())
    while opening < last and count < MAX_WORDS:
        opening += 1
        count += len(units[opening]['text'].split())
    count = len(units[last]['text'].split())
    while ending > first and count < MAX_WORDS:
        ending -= 1
        count += len(units[ending]['text'].split())
    def rows(a, b):
        return [['u'+str(i), 'before' if i < first else 'after' if i > last else 'selected',
                 units[i]['text']] for i in range(a, b+1)]
    return {'opening': rows(scope['first'], opening), 'ending': rows(ending, scope['last'])}


def _edge_choices(field, current):
    properties = field['properties']
    ids = properties['evidence_id']['enum']
    other_edges = [value for value in ids if value != current]
    choices = []
    for decision,edges,evidence in (('keep',[current],[current]), ('move',other_edges,ids),
                                    ('unresolved',[''],ids)):
        if edges:
            choices.append({**field,'properties':{**properties,
                'decision':{'type':'string','enum':[decision]},
                'unit_id':{'type':'string','enum':edges},
                'evidence_id':{'type':'string','enum':evidence}}})
    return {'anyOf':choices}


def contract(table, current_edges=None):
    fields = {}
    for edge in ('opening', 'ending'):
        ids = [row[0] for row in table[edge]]
        fields[edge] = {'type': 'object', 'additionalProperties': False, 'properties': {
            'decision': {'type': 'string', 'enum': ['keep', 'move', 'unresolved']},
            'unit_id': {'type': 'string', 'enum': ['']+ids},
            'evidence_id': {'type': 'string', 'enum': ids},
            'reason': {'type': 'string', 'minLength': 1, 'maxLength': 320}},
            'required': ['decision', 'unit_id', 'evidence_id', 'reason']}
        if current_edges is not None:
            fields[edge] = _edge_choices(fields[edge],current_edges[edge])
    return {'type': 'object', 'additionalProperties': False, 'properties': fields,
            'required': list(fields)}


def request(units, first, last, scope, crosscheck=False, *, whole_passage=False, constrained=False):
    table = panels(units, first, last, scope)
    current_edges = {'opening':'u'+str(first),'ending':'u'+str(last)}
    prompt = ('STAGE: EDGE CONTEXT SOURCE\n'
        'افحص وصلتي البداية والنهاية فقط. هذا اقتراح حدود، وليس قبول مقطع. '
        'لكل وصلة نافذة مستقلة؛ الوسط غير المعروض ليس محذوفا من الفيديو. '
        'selected كلام داخل المقطع الحالي؛ before وafter خارج المقطع ولا يسمعهما المشاهد. '
        'لا تقيم طول القصة أو صحة معتقد المتكلم ولا تكتب عنوانا أو ملخصا. '
        'في opening: هل تبدأ الجملة والتعريف اللازم بالشخص وحالته داخل selected؟ '
        'إذا كان التعريف أو القيد الذي يفسر أفعاله موجودا في before فقط، فاقترح إدخاله. '
        'لا تستعر معرفة المتكلم أو حالته من الذاكرة أو من before لتقبل البداية الحالية. '
        'في ending: اقرأ آخر selected أولا ثم after. ما آخر حدث أو سؤال بدأ؟ '
        'إذا بدأ شخص أو موقف جديد ولم تظهر نتيجته، فلا تعتبر نهاية الحدث الأسبق نتيجة له. '
        'يمكن إنهاء المقطع قبل بداية ذلك الحدث الجديد، أو إدخال نتيجته من after إذا كانت قريبة. '
        'القصة الكبرى قد تستمر بعد فكرة مكتملة؛ لا تمدد لمجرد استمرار المتكلم. '
        'keep يعني نفس الوصلة؛ اختر unit_id وevidence_id من أول selected للبداية '
        'ومن آخر selected للنهاية، لا من منتصف النافذة. move اقتراح حد مختلف من الصفوف المطبوعة: '
        'unit_id أول صف يدخل المقطع للبداية أو آخر صف يدخل للنهاية، وevidence_id موضع سبب التغيير. '
        'لا تغير كلمات الصفوف ولا تختلق أرقاما أو زمنا. unresolved يعني أن الوصلة غير محسومة، '
        'مع unit_id فارغ وevidence_id يحدد موضع المشكلة. اجعل سبب كل وصلة محددا بالعربية. '
        'أي تغيير سيخضع من جديد لفحص النص الكامل والنقطة الواحدة والصوت. أعد JSON فقط.\n'
        'CURRENT_EDGES: '+json.dumps(current_edges)+'\n'
        'OPENING_WINDOW [id,role,text]:\n'+json.dumps(table['opening'],ensure_ascii=False,separators=(',',':'))+'\n'
        'ENDING_WINDOW [id,role,text]:\n'+json.dumps(table['ending'],ensure_ascii=False,separators=(',',':')))
    if crosscheck:
        prompt += ('\nINDEPENDENT_CONTEXT_CROSSCHECK:\n'
            'هذا فحص مستقل للحدود؛ لم يعرض عليك حكم الفحص السابق. '
            'تتبع آخر موقف جديد نفسه، لا مجرد آخر جملة مكتملة نحويا. '
            'وصول شخص يطلب النجدة أو قوله إنه في خطر ليس نتيجة لمشكلته. '
            'إعلان نية الفعل أو الأمر به ليس تنفيذه إذا كان تنفيذه هو الحل الذي يرويه الكلام التالي. '
            'إذا كانت after تكمل الفعل أو الجواب الجاري في آخر selected فاقترح إدخال اكتماله، '
            'أو التوقف قبل بدء الموقف الجديد. لا تقبل نهاية تعلق نتيجة هذا الموقف. '
            'لا تقبل بداية جملة أو تعريف شخص موجودين في before فقط. '
            'ولا تمدد إذا كان الكلام التالي موقفا مستقلا بعد نتيجة مكتملة بالفعل.')
    if whole_passage:
        first_middle = int(table['opening'][-1][0][1:])+1
        last_middle = int(table['ending'][0][0][1:])-1
        middle = [['u'+str(i),units[i]['text']] for i in range(first_middle,last_middle+1)]
        prompt += ('\nWHOLE_PASSAGE_CONTEXT:\n'
            'تحقق أن المقطع كله يجيب مسألة واحدة. اقرأ أول كلام من داخل المقطع ثم الوسط إن وجد ثم آخره. '
            'المقارنة والاعتراض مع رده ومثال الفكرة نفسها لا تقسمها. '
            'إذا بدأ سؤال أو موضوع مستقل في آخر المقطع، انقل النهاية إلى آخر جواب قبله. '
            'إذا كان أول الكلام «لكن إذا» لقسم يقابله قسم قبله أو «هو» يجيب عن كلام سابق لازم، '
            'اقرأ الكلام السابق بحثا عن بداية تعرف المسألة. '
            'إذا نقلت حدا فاجعل evidence_id صفا يدخل أو يخرج بسبب ذلك النقل. '
            'إذا لم تجد حدودا لمسألة كاملة واحدة فاختر unresolved.\n'
            'MIDDLE_SELECTED [id,text]:\n'+json.dumps(middle,ensure_ascii=False,separators=(',',':')))
    return prompt, contract(table,current_edges if constrained else None)


def binding(units, first, last, scope):
    return {'first': first, 'last': last,
            'selected_sha256': _signature(' '.join(u['text'] for u in units[first:last+1])),
            'context_sha256': _signature(json.dumps(panels(units,first,last,scope),ensure_ascii=False)),
            'start': units[first]['start'], 'end': units[last]['end']}


def decode(answer, units, first, last, scope, minimum, maximum, *, edge_evidence=False):
    table = panels(units,first,last,scope)
    if not conforms(answer,contract(table)):
        raise ValueError('The source-boundary response did not match its printed rows.')
    targets = {}; codes = []
    for edge, current, fault in (('opening',first,'complete_start'),('ending',last,'complete_end')):
        row = answer[edge]
        if not arabic_text(row['reason']):
            raise ValueError('Each boundary needs its own Arabic source explanation.')
        if row['decision'] == 'unresolved':
            if row['unit_id']:
                raise ValueError('An unresolved boundary cannot choose a new source edge.')
            raise SourceQualityError(row['reason'],[fault])
        target = int(row['unit_id'][1:]) if row['unit_id'] else -1
        if row['decision'] == 'keep':
            if target != current or row['evidence_id'] != 'u'+str(current):
                raise ValueError('Keeping a boundary needs evidence at that exact edge, not a middle outcome.')
        elif target == current:
            raise ValueError('A moved boundary must select a different printed source row.')
        else:
            lower,upper = sorted((target,current))
            evidence = int(row['evidence_id'][1:])
            if edge_evidence and not (lower <= evidence < upper if edge=='opening' else lower < evidence <= upper):
                raise ValueError('The cited source words are outside the proposed boundary change.')
            codes.append(fault)
        targets[edge] = target
    a,b = targets['opening'],targets['ending']
    if (not scope['first'] <= a <= b <= scope['last'] or b < first or a > last or
            not minimum <= units[b]['end']-units[a]['start'] <= maximum):
        raise ValueError('The proposed edges do not form an overlapping cut within the length limits.')
    changed = (a,b) != (first,last)
    return {'first':a,'last':b,'changed':changed,'codes':codes,
            'reason':' '.join(answer[edge]['reason'] for edge in ('opening','ending')),
            'proof':None if changed else {'protocol':PROTOCOL,**binding(units,first,last,scope),
                                         'opening':dict(answer['opening']),'ending':dict(answer['ending'])}}


def combine(selected, context, units, first, last, scope, minimum, maximum):
    from boundary_content import REFERENCE_PROTOCOL, valid_proof as valid_content
    if (not isinstance(selected,dict) or selected.get('protocol') != REFERENCE_PROTOCOL or
            not valid_content(selected,units,first,last,scope) or
            not isinstance(context,dict) or context.get('protocol') != PROTOCOL or
            not valid_proof(context,units,first,last,scope,minimum,maximum)):
        raise ValueError('Both selected-content and independent context checks must pass the same source edges.')
    return {'protocol':COMBINED_PROTOCOL,**binding(units,first,last,scope),
            'selected':copy.deepcopy(selected),'context':copy.deepcopy(context)}


def valid_proof(proof, units, first, last, scope, minimum, maximum):
    if isinstance(proof,dict) and proof.get('protocol')=='selected_and_context_edges_v7':
        from passage_recovery import valid_combined
        return valid_combined(proof,units,first,last,scope,minimum,maximum)
    if isinstance(proof,dict) and proof.get('protocol')=='selected_and_context_edges_v6':
        from passage_context import valid_combined
        return valid_combined(proof,units,first,last,scope,minimum,maximum)
    if isinstance(proof,dict) and proof.get('protocol')=='selected_and_context_edges_v5':
        from ending_closure import valid_combined
        return valid_combined(proof,units,first,last,scope,minimum,maximum)
    if isinstance(proof,dict) and proof.get('protocol') in ('selected_and_context_edges_v3','selected_and_context_edges_v4'):
        from boundary_intents import valid_combined
        return valid_combined(proof,units,first,last,scope,minimum,maximum)
    if isinstance(proof,dict) and proof.get('protocol')=='selected_and_context_edges_v2':
        from boundary_actions import valid_combined
        return valid_combined(proof,units,first,last,scope,minimum,maximum)
    if isinstance(proof,dict) and proof.get('protocol') == COMBINED_PROTOCOL:
        try:
            rebuilt=combine(proof.get('selected'),proof.get('context'),units,first,last,scope,minimum,maximum)
            return rebuilt == proof
        except (ValueError,KeyError,TypeError,IndexError):
            return False
    if isinstance(proof,dict):
        from boundary_content import PROTOCOL as CONTENT_PROTOCOL, REFERENCE_PROTOCOL, valid_proof as content_proof
        if proof.get('protocol') in (CONTENT_PROTOCOL,REFERENCE_PROTOCOL):
            try:
                return (0 <= first <= last < len(units) and
                        minimum <= units[last]['end']-units[first]['start'] <= maximum and
                        content_proof(proof,units,first,last,scope))
            except (ValueError,KeyError,TypeError,IndexError):
                return False
    if not isinstance(proof,dict) or proof.get('protocol') != PROTOCOL:
        return False
    try:
        if any(proof.get(k) != v for k,v in binding(units,first,last,scope).items()):
            return False
        found = decode({edge:proof.get(edge) for edge in ('opening','ending')},
                       units,first,last,scope,minimum,maximum)
        return not found['changed']
    except (ValueError,KeyError,TypeError,IndexError):
        return False


def retire_rejected_clips(clips, decisions, newly_verified=(), required_protocol=None):
    """Keeping saved files after an empty run cannot preserve a refuted badge."""
    failures=[row for row in decisions if isinstance(row,dict) and row.get('stage') in
              ('boundary_context','boundary_content','ending_closure','passage_context',
               'whole_passage_cut_context','whole_passage_source_scope','whole_passage_ending','saved_cut_context')
              and row.get('status')=='rejected_text' and
              set(row.get('reasons') or ()) & {'complete_start','complete_end'}]
    def same(clip,row):
        try:
            return (abs(clip['start']-row['start'])<=.3 and abs(clip['end']-row['end'])<=.3 and
                    bool(clip.get('selection_text')) and
                    normalise(clip['selection_text'])==normalise(row.get('selection_text','')))
        except (KeyError,TypeError,ValueError):
            return False
    retired=0
    for clip in clips:
        if clip.get('method')!='ollama' or clip.get('user_edited') or any(same(clip,c) for c in newly_verified):
            continue
        failure=next((row for row in failures if same(clip,row)),None)
        proof=clip.get('boundary_context_review')
        if (failure is None and required_protocol and
                (not isinstance(proof,dict) or proof.get('protocol') != required_protocol) and
                (not clip.get('needs_context') or any(clip.get(k) for k in
                    ('context_reviewed','single_point_reviewed','cut_audited','boundary_reviewed')))):
            failure={'reasons':['source_boundary'],
                     'explanation':'The saved automatic approval has no current selected-content boundary evidence. '
                                   'Its source and cut times were kept for review.'}
        if failure is None:
            continue
        clip.update(context_reviewed=False,single_point_reviewed=False,cut_audited=False,
                    boundary_reviewed=False,needs_context=True)
        clip.pop('editorial_review',None)
        clip.pop('boundary_context_review',None)
        clip['boundary_review_failure']={'protocol':required_protocol or PROTOCOL,'reasons':list(failure['reasons']),
                                        'explanation':str(failure.get('explanation',''))[:1400]}
        retired+=1
    return retired
