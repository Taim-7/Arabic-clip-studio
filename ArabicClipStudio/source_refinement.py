"""Find complete independent points inside continuous lecture source regions.

Source chapter headings are search anchors, not a requirement to select the
entire chapter. Caller questions keep their complete answer. Refined ranges
are unapproved proposals and go through the ordinary exact-cut reviews.
"""
import json

from passages import END, arabic_text, citation_continuation
from reading_sections import EDITORIAL_GUIDANCE
from source_drafts import unique as unique_drafts


def packed_rows(units, first, last):
    result, group = [], []
    def finish():
        if group:
            result.append({'id':len(result),'first':group[0],'last':group[-1],
                'start':units[group[0]]['start'],'end':units[group[-1]]['end'],
                'text':' '.join(units[i]['text'] for i in group)})
            group.clear()
    for i in range(first,last+1):
        if group and (not units[i]['precise'] or not units[group[-1]]['precise'] or
                      units[i]['start']-units[group[-1]]['end']>=.5):
            finish()
        # A row-size limit is an input-packing decision, not a licence to
        # separate a noun from its adjective. Finish at an original cue edge;
        # genuine punctuation and timed pauses can still split a long cue.
        if (group and units[i]['segment_start'] != units[group[-1]]['segment_end'] and
                (len(group)>=12 or units[group[-1]]['end']-units[group[0]]['start']>=8)):
            finish()
        group.append(i)
        if not units[i]['precise'] or END.search(units[i]['text']):
            finish()
    finish()
    return result


def search_regions(units, spans, barriers, protected):
    """Open soft mapped partitions for search; retain originals on decline.

    This changes the search envelope only. It neither approves a merged clip
    nor changes source clocks. An announced topic, protected question, overlap
    or recording discontinuity starts a separate envelope.
    """
    regions=[]
    for span in spans:
        current=regions[-1] if regions else None
        first,last=span['first'],span['last']
        join=bool(current and not current['protected'] and first not in barriers and
                  first not in protected and first>current['last'] and
                  not any(i in barriers or i in protected for i in range(current['last']+1,first)) and
                  all(units[i+1]['start']-units[i]['end']<=8
                      for i in range(current['last'],first)))
        if join:
            current['last']=last
            current['originals'].append(span)
        else:
            regions.append({'first':first,'last':last,'kind':'statement','question_end':-1,
                            'protected':first in protected,'originals':[span]})
    return regions


def search_pages(units, span, seconds=240, words=420, overlap=60):
    """Cover a declined lecture block with overlapping, whole-row search pages."""
    rows=packed_rows(units,span['first'],span['last'])
    pages=[]; first=0
    while first<len(rows):
        last=first; count=len(rows[first]['text'].split())
        while last+1<len(rows):
            following=rows[last+1]
            if following['end']-rows[first]['start']>seconds or count+len(following['text'].split())>words:
                break
            last+=1; count+=len(following['text'].split())
        pages.append({'first':rows[first]['first'],'last':rows[last]['last'],
                      'kind':'statement','question_end':-1})
        if last==len(rows)-1:
            break
        next_first=last
        while next_first>first and rows[next_first-1]['start']>=rows[last]['end']-overlap:
            next_first-=1
        first=next_first if next_first>first else last+1
    # Repeating an identical full-block request adds no search opportunity.
    return pages if len(pages)>1 else []


def search_envelope(units, core, region, seconds=90):
    """Make nearby setup/continuation selectable without crossing ownership.

    Packing is taken from the enclosing source region, so expansion cannot
    invent a new boundary inside an original row. The core remains the search
    target; a point wholly in this extra margin is not a result for this page.
    """
    rows=packed_rows(units,region['first'],region['last'])
    start=units[core['first']]['start']-seconds
    end=units[core['last']]['end']+seconds
    included=[r for r in rows if r['last']>=core['first'] and r['first']<=core['last'] or
              r['end']>=start and r['start']<=end]
    return {**core,'first':included[0]['first'],'last':included[-1]['last']}


def uncovered_pages(units, region, proposals, minimum=5):
    """Search unselected source after a partial result, without making cuts.

    The missing rows define search targets only. search_envelope supplies
    selectable context across these targets when an answer needs it.
    A complete accepted source proposal never creates an extra search.
    """
    first,last=region['first'],region['last']
    cursor=first;gaps=[]
    for point in sorted(proposals,key=lambda s:(s['first'],s['last'])):
        a,b=max(first,point['first']),min(last,point['last'])
        if a>b or b<cursor:continue
        if a>cursor:gaps.append((cursor,a-1))
        cursor=max(cursor,b+1)
    if cursor<=last:gaps.append((cursor,last))
    pages=[]
    for a,b in gaps:
        if units[b]['end']-units[a]['start']<minimum:continue
        gap={'first':a,'last':b,'kind':'statement','question_end':-1}
        pages.extend(search_pages(units,gap) or [gap])
    return pages


def merge_search_results(spans):
    """Identity is included source rows; labels cannot duplicate the same cut."""
    unique={}; duplicates=0
    for span in spans:
        key=span['first'],span['last']
        if key in unique:
            duplicates+=1
            previous=unique[key]
            if span['kind']=='question_answer':
                unique[key]={**span,'question_end':max(span['question_end'],previous['question_end'])}
        else:
            unique[key]=dict(span)
    result=[]; group=[]; last=-1; conflicts=0
    def finish():
        nonlocal conflicts
        if len(group)==1: result.append(group[0])
        elif group: conflicts+=len(group)
    for span in sorted(unique.values(),key=lambda s:(s['first'],s['last'])):
        if group and span['first']>last:
            finish(); group=[]
        group.append(span); last=max(last,span['last'])
    finish()
    return result,duplicates,conflicts


def request(units, span, minimum, maximum, page=False, whole_question=False, core=None, whole_section=False,
            context_bounds=None, preserve_rows=False, section_kind='reading', proposals_only=False):
    # A protected caller keeps its original complete-question contract.
    proposals_only = proposals_only and not whole_question
    first,last=span['first'],span['last']
    # A rejected section is searched against its already reviewed, stable
    # rows. Packing those a second time can hide a real cue boundary and
    # leave no selectable opening for a smaller complete point.
    rows=([{'id':i-first,'first':i,'last':i,'start':units[i]['start'],
            'end':units[i]['end'],'text':units[i]['text']} for i in range(first,last+1)]
          if preserve_rows else packed_rows(units,first,last))
    endpoint={'type':'integer','minimum':0,'maximum':len(rows)-1}
    passage={'type':'object','additionalProperties':False,'properties':{
        'point':{'type':'string'},'first_row':endpoint,'last_row':endpoint,
        'kind':{'type':'string','enum':['statement','question_answer']},
        'question_end_row':{'type':'integer','minimum':-1,'maximum':len(rows)-1},
        **{k:{'type':'boolean'} for k in ('single_point','standalone','complete_start','complete_end','faithful')}},
        'required':['point','first_row','last_row','kind','question_end_row',
                    'single_point','standalone','complete_start','complete_end','faithful']}
    schema={'type':'object','additionalProperties':False,'properties':{
        'reason':{'type':'string'},'found_points':{'type':'boolean'},
        'passages':{'type':'array','maxItems':8,'items':passage}},
        'required':['reason','found_points','passages']}
    if proposals_only:
        # Discovery proposes source intervals. Repeating the five final
        # meaning decisions here used to discard validly located drafts
        # before their independent complete-text review could read them.
        checks=('single_point','standalone','complete_start','complete_end','faithful')
        for name in checks:
            passage['properties'].pop(name)
        passage['required']=[name for name in passage['required'] if name not in checks]
    if whole_question:
        # A caller gets a complete-question search, never an arbitrary
        # shorter teaching from inside the answer. The scope's first source
        # row is mandatory; only a complete answer end may be proposed.
        passage['properties']['first_row']={'type':'integer','enum':[0]}
        passage['properties']['kind']={'type':'string','enum':['question_answer']}
        passage['properties']['question_end_row']={'type':'integer','minimum':0,'maximum':len(rows)-1}
        schema['properties']['passages']['maxItems']=1
    if whole_section:
        if whole_question: raise ValueError('A caller is not a book-reading section.')
        passage['properties']['first_row']={'type':'integer','enum':[0]}
        passage['properties']['last_row']={'type':'integer','enum':[len(rows)-1]}
        passage['properties']['kind']={'type':'string','enum':['statement']}
        passage['properties']['question_end_row']={'type':'integer','enum':[-1]}
        schema['properties']['passages']['maxItems']=1
    a,b=first,last
    while a and units[first]['start']-units[a-1]['start']<=12:
        a-=1
    while b+1<len(units) and units[b+1]['end']-units[last]['end']<=20:
        b+=1
    if context_bounds is not None:
        a, b = context_bounds
        if (type(a) is not int or type(b) is not int or not 0 <= a <= first <= last <= b < len(units)):
            raise ValueError('Invalid complete-source context bounds.')
    prompt=(('STAGE: SOURCE POINT SEARCH\n' if page else 'STAGE: SOURCE POINT REFINEMENT\n')+
        (('MODE: COMPLETE NUMBERED LECTURE POINT\n' if section_kind=='numbered' else
          'MODE: COMPLETE READING SECTION\n')+
         'This literal section has an announced source opening and ends before the next section. '
         'Read the ENTIRE section. If it explains one complete specific point, propose its full range only. '
         'A comparison, classification or numbered explanation can be one point with its full parts. '
         'If it contains independent teachings, unresolved references or an unfinished explanation, decline. '
         'A later search may locate independent complete points; do not shorten this proposal.\n'
         if whole_section else '')+
        ('MODE: WHOLE CALLER QUESTION\n'
         'This scope begins with an explicit caller/question introduction. Read its ENTIRE source. '
         'Propose only that original question with its necessary circumstances and COMPLETE answer. '
         'first_row MUST be 0 and kind MUST be question_answer. Do not select a subpoint inside its answer. '
         'Unrelated later teaching may remain outside, but never shorten this answer to fit. '
         'If that complete question and answer cannot be proposed, return false with no passages.\n'
         if whole_question else '')+
        'Read every word of this Arabic lecture search block. Its earlier map is an unapproved search proposal. '
        'Question-like phrases inside a lecture are search hints, not fixed clip boundaries. '
        'A proposed point may cross those earlier partitions when its necessary setup or continuation is here. '
        'Find complete independently useful points whose setup and full explanation are INSIDE this block. '
        'A chapter can contain multiple separate teachings, but a ruling and its proof, alternative cases, '
        'comparison, necessary example, objection and resolution can be ONE point. Do not split those just '
        'because they are paragraphs or to meet a length limit. A quotation or narration keeps its explanation '
        'and any required correction; never present a narrator chain, open question or unfinished answer alone. '
        'A new standalone claim can introduce its own point without a caller question. '
        'For each proposed range read EVERY included word, the preceding setup and the following continuation. '
        'Keep necessary conditions, qualifications, negation and the speaker\'s actual conclusion. '
        'No evidence or necessary referent outside a range may be treated as included. BEFORE and AFTER are context only. '
        'Do not repair ASR words or supply remembered religious or factual information. '
        'This is a search for complete points, not a requirement to partition or cover the entire chapter. '+
        ('found_points=true when at least ONE promising source-bound candidate merits a complete clip review. '
         'Uncertainty about its meaning checks belongs in that later review, not in this location search. '
         if proposals_only else
         'found_points=true when at least ONE complete independently useful point can be proposed inside this block. ')+
        ('One candidate is sufficient; do not manufacture a second. The rest may remain unselected. '
         if proposals_only else
         'One qualifying point is sufficient; do not manufacture a second. The rest may remain unselected. ')+
        'A short standalone explanation can pass even when other parts discuss the same broad chapter. '+
        ('If no source candidate merits review, return false and an empty passages list. '
         if proposals_only else 'If none is complete, return false and an empty passages list. ')+
        'Keep a genuinely indivisible answer whole. '
        'Return chronological ranges with first_row and last_row INCLUDED, together with every intervening row. '+
        ('Give the Arabic reason and an Arabic point title. Locating a candidate is not a meaning approval. '
         if proposals_only else
         'All five checks describe that range, not the whole block. Give the Arabic reason first and an Arabic point title. ')+
        'kind=question_answer keeps the whole question through its complete answer, with question_end_row inside the range. '
        'kind=statement introduces and completes its own claim/explanation, with question_end_row=-1. '
        f'Each complete range has duration {minimum:g} to {maximum:g} seconds. Never cut a connected point to fit. '
        'Greetings, administration and filler can remain outside. Omitted teaching is not silently claimed as covered. '
        'These are source proposals, not accepted clips. Every proposal will receive separate full meaning and audio reviews.\n'+
        (('CORE_ROWS: '+json.dumps([r['id'] for r in rows if
            r['last']>=core['first'] and r['first']<=core['last']],separators=(',',':'))+
          '\nThis page has selectable source margins. A proposed point must include at least one CORE row. '
          'Include its necessary opening and continuation from the other BLOCK_ROWS when needed. '
          'The page edge is not the end of an answer. Do not select unrelated points wholly in the margins.\n')
         if core is not None else '')+
        EDITORIAL_GUIDANCE+'BEFORE:\n'+json.dumps(' '.join(u['text'] for u in units[a:first]),ensure_ascii=False)+
        '\nAFTER:\n'+json.dumps(' '.join(u['text'] for u in units[last+1:b+1]),ensure_ascii=False)+
        '\nBLOCK_ROWS [row_id,start_seconds,end_seconds,exact_text]:\n'+
        json.dumps([[r['id'],round(r['start'],3),round(r['end'],3),r['text']] for r in rows],
                   ensure_ascii=False,separators=(',',':')))
    if proposals_only:
        header,_,body=prompt.partition('\n')
        prompt=(header+'\nMODE: UNAPPROVED SOURCE CANDIDATES\n'
            'Locate promising complete source ranges, with the necessary setup and continuation. '
            'Do not perform or report final clip approval in this search. Each located candidate will '
            'receive its own full text review, exact-cut audit and recording join checks. '
            'A doubtful candidate can be proposed for those reviews; do not invent text or times.\n'+body)
    return prompt,schema,rows


class SourcePointError(ValueError):
    def __init__(self,code,message):
        super().__init__(message)
        self.code=code


def _decision(answer,whole_question,reason_metadata=False):
    decision=answer.get('found_points',answer.get('can_partition')) if isinstance(answer,dict) else None
    reason=answer.get('reason') if isinstance(answer,dict) else None
    reason_valid=(isinstance(reason,str) and bool(reason.strip()) and len(reason)<=6000
                  if reason_metadata else arabic_text(reason))
    if (not isinstance(answer,dict) or type(decision) is not bool or
            'found_points' in answer and 'can_partition' in answer and answer['found_points'] is not answer['can_partition'] or
            not reason_valid or not isinstance(answer.get('passages'),list)):
        raise SourcePointError('response_shape','Invalid source point refinement.')
    if decision is False:
        if answer['passages']:
            raise SourcePointError('contradictory_decision','A declined refinement contained proposals.')
        return False
    if not 1<=len(answer['passages'])<=8:
        raise SourcePointError('proposal_count','Search needs at least one complete point.')
    if whole_question and len(answer['passages'])!=1:
        raise SourcePointError('caller_scope','A caller search may propose only its original complete question.')
    return True


def decode(answer,rows,units,minimum,maximum,whole_question=False,core=None,proposals_only=False,
           reason_metadata=False):
    # Only unapproved ordinary source proposals can treat the explanation's
    # language as metadata. This cannot relax a caller or any meaning check.
    reason_metadata=reason_metadata and proposals_only and not whole_question
    if not _decision(answer,whole_question,reason_metadata):
        return None
    result,previous=[], -1
    for raw in answer['passages']:
        if (not isinstance(raw,dict) or not arabic_text(raw.get('point')) or
                (not proposals_only or whole_question) and any(raw.get(k) is not True for k in
                    ('single_point','standalone','complete_start','complete_end','faithful')) or
                any(type(raw.get(k)) is not int for k in ('first_row','last_row','question_end_row'))):
            raise SourcePointError('source_checks','A refined proposal did not pass its source checks.')
        a,b,q=raw['first_row'],raw['last_row'],raw['question_end_row']
        kind=raw.get('kind')
        if whole_question and (a!=0 or kind!='question_answer'):
            raise SourcePointError('caller_scope','A caller proposal omitted its necessary question opening.')
        if (not 0<=a<=b<len(rows) or a<=previous or kind not in {'statement','question_answer'} or
                kind=='statement' and q!=-1 or kind=='question_answer' and not a<=q<=b):
            raise SourcePointError('source_rows','Invalid or overlapping refined source rows.')
        first,last=rows[a]['first'],rows[b]['last']
        if core is not None and (last<core['first'] or first>core['last']):
            raise SourcePointError('outside_core','A refined proposal did not include the searched page.')
        if (not minimum<=units[last]['end']-units[first]['start']<=maximum or
                citation_continuation(units,first) or
                any(y['start']-x['end']>8 for x,y in zip(units[first:last],units[first+1:last+1]))):
            raise SourcePointError('ineligible_range','The complete refined range is not eligible.')
        result.append({'first':first,'last':last,'kind':kind,
                       'question_end':rows[q]['last'] if q>=0 else -1})
        previous=b
    return result


def decode_checked(answer,rows,units,minimum,maximum,whole_question=False,core=None,whole_section=False,
                   proposals_only=False,reason_metadata=False):
    """Validate siblings independently; none of these proposals is approved.

    A malformed envelope or caller response still rejects the entire reply.
    Within an ordinary lecture search, one invalid item does not erase a
    separate valid item. Conflicting alternatives are both left unselected.
    """
    reason_metadata=reason_metadata and proposals_only and not whole_question and not whole_section
    if not _decision(answer,whole_question,reason_metadata):
        return None,{}
    if whole_section:
        if len(answer['passages'])!=1:
            raise SourcePointError('section_scope','A section read needs its one full range.')
        found=decode(answer,rows,units,minimum,maximum,core=core,proposals_only=proposals_only)
        if (found[0]['first']!=rows[0]['first'] or found[0]['last']!=rows[-1]['last'] or
                found[0]['kind']!='statement'):
            raise SourcePointError('section_scope','The proposed reading section was shortened.')
        return found,{}
    if whole_question:
        return decode(answer,rows,units,minimum,maximum,True,core),{}
    valid=[];issues={}
    for raw in answer['passages']:
        try:
            valid.extend(decode({**answer,'passages':[raw]},rows,units,minimum,maximum,core=core,
                                proposals_only=proposals_only,reason_metadata=reason_metadata))
        except SourcePointError as exc:
            issues[exc.code]=issues.get(exc.code,0)+1
    if proposals_only:
        # Overlap between unapproved alternatives is permitted. Their
        # source layout and final accepted cuts remain strictly disjoint.
        result=unique_drafts(valid)
        duplicates=len(valid)-len(result)
        if duplicates: issues['duplicate_proposals']=duplicates
        return result or None,issues
    result,duplicates,conflicts=merge_search_results(valid)
    if conflicts: issues['conflicting_proposals']=conflicts
    if duplicates: issues['duplicate_proposals']=duplicates
    return result or None,issues
