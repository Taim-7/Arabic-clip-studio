"""Select literal review evidence by bounded source positions, not retyping.

The model supplies every endpoint. Decoding copies only that declared span;
it neither guesses omitted endpoints nor chooses evidence for the model.
"""
import copy
import json

from review_reconciliation import _evidence_words


def locator_schema(schema, units, first, last):
    result = copy.deepcopy(schema)
    maximum = max((len(_evidence_words(u['text'])) for u in units[first:last+1]), default=0)-1
    result['properties']['source_evidence']['items'] = {
        'type': 'object', 'additionalProperties': False,
        'properties': {
            'role': {'type': 'string', 'enum': ['setup','answer','support','independent_issue']},
            **{k: {'type':'integer','minimum':first,'maximum':last} for k in ('first_unit','last_unit')},
            **{k: {'type':'integer','minimum':0,'maximum':max(0,maximum)} for k in ('first_word','last_word')}},
        'required': ['role','first_unit','first_word','last_unit','last_word']}
    return result


def locator_prompt(prompt, units, first, last):
    rows = [[i, len(_evidence_words(units[i]['text']))] for i in range(first,last+1)]
    head,separator,body=prompt.partition('\n')
    guide=('SOURCE_EVIDENCE_LOCATORS:\n'
        'Use existing unit IDs and ZERO-BASED word offsets; punctuation separates words. '
        'Include both endpoints and every middle word. Select 2–12 consecutive words, at most 160 characters. '
        'Setup precedes its non-overlapping answer, INSIDE the cut. ROW_WORD_COUNTS [unit_id,count]:\n'+
        json.dumps(rows,separators=(',',':'))+'\n')
    return head+'\n'+guide+body if separator else guide+prompt


def decode_locators(answer, units, first, last):
    if not isinstance(answer,dict) or not isinstance(answer.get('source_evidence'),list):
        return answer
    items = answer['source_evidence']
    # Strict literal-quote replies from a recorded/older evaluator remain
    # subject to the original proof validator. Live requests offer locators.
    if all(isinstance(item,dict) and set(item) == {'role','quote'} for item in items):
        return answer
    result = copy.deepcopy(answer)
    def invalid(code):
        result['_evidence_locator_error'] = code
        result['source_evidence'] = []
        return result
    if not 0 <= first <= last < len(units) or len(items)>4:
        return invalid('evidence_locator')
    rows = {i:_evidence_words(units[i]['text']) for i in range(first,last+1)}
    offsets, count = {}, 0
    for i,row in rows.items():
        offsets[i] = count
        count += len(row)
    quotes, positions = [], []
    for item in items:
        if (not isinstance(item,dict) or set(item) != {'role','first_unit','first_word','last_unit','last_word'} or
                item['role'] not in {'setup','answer','support','independent_issue'} or
                any(type(item[k]) is not int for k in ('first_unit','first_word','last_unit','last_word'))):
            return invalid('evidence_locator')
        a,b,x,y = item['first_unit'],item['last_unit'],item['first_word'],item['last_word']
        if not first <= a <= b <= last or not 0 <= x < len(rows[a]) or not 0 <= y < len(rows[b]):
            return invalid('evidence_locator')
        start,stop = offsets[a]+x,offsets[b]+y+1
        if not 2 <= stop-start <= 12:
            return invalid('quote_length')
        tokens = [word for i in range(a,b+1) for word in
                  rows[i][x if i==a else 0:y+1 if i==b else len(rows[i])]]
        quote = ' '.join(tokens)
        if len(quote)>160:
            return invalid('quote_length')
        quotes.append({'role':item['role'],'quote':quote})
        positions.append({'role':item['role'],'first_word':start,'last_word':stop-1})
    result['source_evidence'] = quotes
    result['_source_evidence_positions'] = positions
    return result
