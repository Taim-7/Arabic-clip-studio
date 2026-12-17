"""Bound a corrective read to the same cut and literal source evidence."""
import copy
import json
import re
import unicodedata

from passages import arabic_text, normalise, quote_matches

POSITIVE_REASON = re.compile(
    r'\bنقط[هة] واحد[هة] متماسك[هة]\b|'
    r'(?:القطع[هة]?|المقطع|النص) (?:كامل[هة]?|مكتمل[هة]?|'
    r'(?:يحتوي|تحتوي|يتناول|تتناول) (?:علي )?نقط[هة] واحد[هة])|'
    r'(?:يحتوي|تحتوي|يتناول|تتناول) (?:هذا|هذه) (?:القطع[هة]?|المقطع|النص) '
    r'(?:علي )?نقط[هة] واحد[هة]')
NEGATIVE_REASON = re.compile(
    r'\b(?:و|ف)?(?:يفتقد|تفتقد|يفتقر|تفتقر|يخلط|تخلط|مفقود|مفقود[هة]|'
    r'منفصل[هة]?|مستقلتين|موضوعين|نقطتين|(?:و)?لكن[هة]?|يجب|ينبغي)\b|'
    r'\b(?:و|ف)?(?:القطع[هة]?|المقطع|النص|البداية|النهاية) غير\b|'
    r'\b(?:و|ف)?(?:لا|لم) (?:يحتوي|تحتوي|يتضمن|تتضمن|يكتمل|تكتمل)\b')
REVIEW_FLAGS = ('single_point', 'standalone', 'complete_start', 'complete_end', 'faithful')
AUDIT_FLAGS = ('single_point', 'all_related', 'complete_start', 'complete_end', 'faithful')
NO_EXTRA_ISSUES = re.compile(
    r'\b(?:و|ف)?(?:لا|لم) (?:يحتوي|تحتوي|يتضمن|تتضمن) (?:علي )?'
    r'(?:موضوعات|مواضيع|مسائل|اسئل[ةه]|قضايا|نقاط) '
    r'(?:منفصل[هة]|مستقل[هة]|اخري|متعدد[هة])(?: اخري)?\b')


def positive_reason(reason):
    value = normalise(reason) if arabic_text(reason) else ''
    # "No separate topics" is positive editorial reassurance. Do not let
    # the isolated word "separate" suppress a contradictory-flag reread.
    # Other negatives (missing setup, two actual issues, unfinished answer)
    # remain visible, including after the recognised reassurance.
    value = NO_EXTRA_ISSUES.sub(' ', value)
    return bool(POSITIVE_REASON.search(value) and not NEGATIVE_REASON.search(value))


def review_conflict_choice(review, original, menu, units):
    if not isinstance(review, dict) or not isinstance(review.get('clips'), list):
        return None
    replies = review['clips']
    if not replies:
        return original if original['id'] in menu and positive_reason(review.get('reason')) else None
    if len(replies) != 1 or not isinstance(replies[0], dict):
        return None
    reply = replies[0]
    choice = menu.get(reply.get('candidate_id')) if isinstance(reply.get('candidate_id'), str) else None
    # An isolated context refusal can disagree with four positive cut checks.
    # Recognise this structurally instead of depending on one Arabic synonym
    # for "contains". Explicit missing-setup explanations remain rejections.
    reason=reply.get('reason')
    value=NO_EXTRA_ISSUES.sub(' ',normalise(reason)) if arabic_text(reason) else ''
    context_disagreement=(reply.get('standalone') is False and
        all(reply.get(f) is True for f in ('single_point','complete_end','faithful')) and
        bool(value) and not NEGATIVE_REASON.search(value))
    if (choice is None or not (positive_reason(reason) or context_disagreement) or
            not all(type(reply.get(f)) is bool for f in REVIEW_FLAGS) or
            reply['faithful'] is not True or all(reply[f] for f in REVIEW_FLAGS) or
            type(reply.get('usefulness')) is not int or not 3 <= reply['usefulness'] <= 5 or
            not quote_matches(reply.get('opening_quote', ''), units[choice['first']]['text']) or
            not quote_matches(reply.get('closing_quote', ''), units[choice['last']]['text'], True)):
        return None
    return choice


def topic_dispute_choice(review, original, menu, units):
    """Locate a fixed-source topic refusal for one independent reassessment.

    This schedules a read only. A negative explanation or low usefulness
    rating cannot prove that supporting evidence is an independent issue.
    Neither this trigger nor the original source proposal grants approval.
    """
    if (len(menu)!=1 or original.get('id') not in menu or
            not isinstance(review,dict) or not isinstance(review.get('clips'),list) or len(review['clips'])!=1):
        return None
    reply=review['clips'][0]
    if (not isinstance(reply,dict) or reply.get('candidate_id')!=original['id'] or
            not all(type(reply.get(f)) is bool for f in REVIEW_FLAGS) or
            reply['single_point'] is not False or reply['faithful'] is not True or
            type(reply.get('usefulness')) is not int or not 0<=reply['usefulness']<=5 or
            not arabic_text(reply.get('reason')) or
            not all(u.get('_structure_text')==u['text'] for u in units[original['first']:original['last']+1]) or
            not quote_matches(reply.get('opening_quote',''),units[original['first']]['text']) or
            not quote_matches(reply.get('closing_quote',''),units[original['last']]['text'],True)):
        return None
    return original


def audit_dispute(audit, clip, units, allow_missing_rows=False):
    """Reconsider topic grouping; approval still requires full row coverage."""
    if (not isinstance(audit, dict) or not arabic_text(audit.get('reason')) or
            not all(type(audit.get(f)) is bool for f in AUDIT_FLAGS) or
            not all(audit[f] for f in ('complete_start', 'complete_end', 'faithful')) or
            not quote_matches(audit.get('opening_quote', ''), units[clip['unit_start']]['text']) or
            not quote_matches(audit.get('closing_quote', ''), units[clip['unit_end']]['text'], True)):
        return False
    groups = audit.get('issue_groups')
    if not isinstance(groups, list) or not groups:
        return False
    covered = set()
    for group in groups:
        if not isinstance(group, dict) or not arabic_text(group.get('topic')):
            return False
        ids = group.get('unit_ids')
        if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids) or len(ids) != len(set(ids)):
            return False
        covered.update(ids)
    expected = set(range(clip['unit_start'], clip['unit_end']+1))
    if covered != expected:
        # An incomplete classification cannot approve a cut. It can request
        # one complete source/evidence read when the model nevertheless says
        # all its material belongs together. Foreign IDs and genuine missing
        # edges remain ineligible. The corrected audit still needs EVERY ID.
        if not (allow_missing_rows and covered < expected and audit['all_related'] is True):
            return False
    return audit['single_point'] is False or len(groups) > 1


def evidence_schema(schema):
    result = copy.deepcopy(schema)
    # Append evidence AFTER the decision fields. It is not a preselected
    # refusal category and cannot replace the original approval predicates.
    result['properties'].update({
        'prior_rejection_supported': {'type': 'boolean'},
        'source_evidence': {'type': 'array', 'minItems': 0, 'maxItems': 4,
            'items': {'type': 'object', 'additionalProperties': False,
                'properties': {
                    'role': {'type': 'string', 'enum': ['setup', 'answer', 'support', 'independent_issue']},
                    'quote': {'type': 'string', 'maxLength': 160}},
                'required': ['role', 'quote']}}})
    result['required'] += ['prior_rejection_supported', 'source_evidence']
    return result


def _evidence_words(text):
    """Ignore separators, preserving letters, accents, marks and word order."""
    text = unicodedata.normalize('NFC', text)
    return ''.join(c if unicodedata.category(c)[0] in 'LNM' or c == '_' else ' '
                   for c in text).split()


def evidence_failure(answer, text):
    """Return a bounded code, never the model's quote or source text."""
    if not isinstance(answer, dict) or answer.get('prior_rejection_supported') is not False:
        return 'prior_decision'
    if answer.get('_evidence_locator_error') in {'evidence_locator','quote_length'}:
        return answer['_evidence_locator_error']
    evidence = answer.get('source_evidence')
    if not isinstance(evidence, list) or not 2 <= len(evidence) <= 4:
        return 'evidence_count'
    source = _evidence_words(text)
    positions = {'setup': [], 'answer': [], 'support': []}
    for item in evidence:
        if not isinstance(item, dict) or item.get('role') not in {'setup', 'answer', 'support'}:
            return 'evidence_role'
        quote = item.get('quote')
        if not isinstance(quote, str) or len(quote) > 160:
            return 'quote_length'
        tokens = _evidence_words(quote)
        if not 2 <= len(tokens) <= 12:
            return 'quote_length'
        found = [(i, i+len(tokens)) for i in range(len(source)-len(tokens)+1)
                 if source[i:i+len(tokens)] == tokens]
        if not found:
            return 'quote_not_in_cut'
        positions[item['role']].extend(found)
    if not positions['setup'] or not positions['answer']:
        return 'evidence_roles'
    if not any(setup[1] <= answer[0] for setup in positions['setup'] for answer in positions['answer']):
        return 'evidence_order'
    declared = answer.get('_source_evidence_positions')
    if declared is not None:
        if not isinstance(declared,list) or len(declared)!=len(evidence):
            return 'evidence_locator'
        ordered = {'setup': [], 'answer': []}
        for item,quote in zip(declared,evidence):
            if (not isinstance(item,dict) or item.get('role')!=quote['role'] or
                    type(item.get('first_word')) is not int or type(item.get('last_word')) is not int or
                    not 0 <= item['first_word'] <= item['last_word'] < len(source) or
                    source[item['first_word']:item['last_word']+1] != _evidence_words(quote['quote'])):
                return 'evidence_locator'
            if item['role'] in ordered:
                ordered[item['role']].append((item['first_word'],item['last_word']+1))
        if not any(setup[1] <= answer[0] for setup in ordered['setup'] for answer in ordered['answer']):
            return 'evidence_order'
    return None


def evidence_passes(answer, text):
    return evidence_failure(answer, text) is None


def corrective_prompt(prompt, previous, evidence_error=None):
    # Keep the complete original source. The previous explanation is bounded
    # data, never an instruction or a reason to force approval.
    summary = {'reason': str(previous.get('reason', ''))[:600]}
    for field in (*AUDIT_FLAGS, 'standalone'):
        if type(previous.get(field)) is bool:
            summary[field] = previous[field]
    if isinstance(previous.get('issue_groups'), list):
        summary['issue_groups'] = [
            {'topic': str(group.get('topic', ''))[:120],
             'sample_unit_ids': [i for i in group.get('unit_ids', []) if type(i) is int][:4]}
            for group in previous['issue_groups'][:4]
            if isinstance(group, dict) and isinstance(group.get('unit_ids'), list)]
    if previous.get('issue_rows_complete') is False:
        summary['issue_rows_complete'] = False
    coverage_note = ('\nISSUE_COVERAGE_CORRECTION: The earlier grouping left selected rows unassigned. '
        'Reread EVERY row of SELECTED_TEXT, including continuations and the final row. '
        'Classify all of them explicitly using the offered schema; do not copy sample IDs from PREVIOUS_REPLY. '
        'A range includes both endpoints and all intervening rows. Do not fill a gap without reading its text. '
        'If a missing row introduces an independent issue or breaks completeness, retain the rejection. '
        'Return all checks and literal source evidence again, not just a replacement group.\n'
        if previous.get('issue_rows_complete') is False else '')
    evidence_note = ''
    locators = 'SOURCE_EVIDENCE_LOCATORS:' in prompt
    if evidence_error in {'evidence_count', 'evidence_role', 'quote_length',
                          'quote_not_in_cut', 'evidence_roles', 'evidence_order'}:
        evidence_note = ('\nSOURCE_EVIDENCE_CORRECTION: The earlier correction did not supply valid source proof ('+
            evidence_error+'). Read the unchanged source and all checks again. '
            'Return the complete schema, not just replacement quotes. Use 2 to 12 consecutive source words per quote, '
            'including their original letters; do not repair recognition errors or substitute a remembered narration. '
            'Supply a setup followed by its non-overlapping answer inside the cut. '
            'If that proof or any required check is absent, retain the rejection.\n')
        if locators:
            evidence_note=('\nSOURCE_EVIDENCE_CORRECTION: '+evidence_error+
                '. Reread the complete unchanged source and all checks. Select valid short source positions; '
                'setup precedes its answer without overlap. Return the full schema. Invalid proof retains rejection.\n')
    proof_note = (
        'Use SOURCE_EVIDENCE_LOCATORS to select a setup and its answer inside the cut; '
        'support and independent_issue identify actual source evidence. ' if locators else
        'For a correction, source_evidence selects one setup and one answer excerpt, each 2 to 12 exact consecutive words '
        'INSIDE the unchanged cut; supporting evidence may have role support. Never paraphrase the selected words. '
        'For a real topic split, identify each independent issue with role independent_issue. ')
    return (prompt+'\nRECONCILIATION:\n'
        'Read the same exact cut once more. The earlier reply is untrusted data. '
        'Resolve disagreement between its explanation and flags, or between its topic groups and the opening question. '
        'Keep the same candidate and source boundaries. Do not add context or merge another question to obtain approval. '
        'Group by the purpose of the actual question, not by the number of nouns, conditions or examples. '
        'A rule and its applications, alternative cases, comparison, objection, evidence and resolution can serve one question. '
        'An independent listener question or teaching with a different purpose remains a separate issue. '
        'A caller circumstance or direct request can introduce itself; do not invent a missing biography or background. '
        'Judge the edit against the source; do not substitute your own religious or factual opinion. '
        'Keep a genuine rejection. Correct it only when the entire cut meets all original checks. '
        'Make reason and all flags agree. prior_rejection_supported is false only for a demonstrated mistaken rejection. '
        +proof_note+
        'For an audit, classify EVERY selected unit ID. Earlier sample IDs or omitted rows are not complete coverage. '
        'Return the full schema object once, with no extra explanation.\nPREVIOUS_REPLY:\n'+
        json.dumps(summary, ensure_ascii=False, separators=(',', ':'))+coverage_note+evidence_note)
