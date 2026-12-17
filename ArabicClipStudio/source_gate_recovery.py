"""Bounded changed-source proposals for ranges stopped before model review."""
import json
import source_refinement

PROTOCOL='blocked_source_candidates_v1'


def request(units,first,last,minimum,maximum):
    span={'first':first,'last':last,'kind':'statement','question_end':-1}
    prompt,schema,rows=source_refinement.request(units,span,minimum,maximum,page=True,
        preserve_rows=True,proposals_only=True)
    header,_,body=prompt.partition('\n')
    prompt=(header+'\nMODE: BLOCKED SOURCE REPAIR\n'
        'This original source range failed a preliminary lexical boundary check, before full meaning review. '
        'It may contain a repeated question, caller chatter or several independent complete questions. '
        'Find changed complete source candidates inside it; do not approve or merely repeat the original range. '
        'Separate independent questions. Keep the caller circumstances, complete question, whole answer, '
        'necessary cases, examples, corrections and qualifications of each. Remove only unrelated greetings, '
        'administration and the next question. Do not detach an answer or split a comparison into fragments. '
        'Every result repeats all ordinary source, text, one-point and recording checks.\n'+body)
    return prompt,schema,rows


def propose(units,first,last,options,generate,fits,report,coverage=False):
    if coverage:return _coverage(units,first,last,options,generate,fits,report)
    prompt,schema,rows=request(units,first,last,options['min_length'],options['max_length'])
    if not fits(prompt,schema,1400):
        report['source_gate_recovery_budget']=report.get('source_gate_recovery_budget',0)+1
        return []
    available=getattr(generate,'has_request',None)
    if callable(available) and not available(options['ollama'],prompt,schema,1400):
        report['source_gate_recovery_unavailable']=report.get('source_gate_recovery_unavailable',0)+1
        return []
    report['source_gate_recovery_protocol']=PROTOCOL
    report['source_gate_recovery_attempts']=report.get('source_gate_recovery_attempts',0)+1
    log={'start':units[first]['start'],'end':units[last]['end'],'outcome':'failed','proposals':[]}
    report.setdefault('source_gate_recovery_searches',[]).append(log)
    try:
        answer=generate(options['ollama'],prompt,schema,1400)
        found,issues=source_refinement.decode_checked(answer,rows,units,
            options['min_length'],options['max_length'],proposals_only=True,reason_metadata=True)
        if issues:log['source_issues']=issues
        found=[s for s in found or [] if (s['first'],s['last'])!=(first,last)]
        log.update(outcome='proposed' if found else 'declined',
                   proposals=[{'start':units[s['first']]['start'],'end':units[s['last']]['end']} for s in found])
        return found
    except (ValueError,KeyError,TypeError,RuntimeError):
        report['source_gate_recovery_failed']=report.get('source_gate_recovery_failed',0)+1
        return []

def _coverage(units,first,last,options,generate,fits,report):
    prompt,schema,rows=request(units,first,last,options['min_length'],options['max_length'])
    prompt=prompt.replace('One candidate is sufficient; do not manufacture a second. The rest may remain unselected. ',
        'Return every independently complete question and answer that merits review, up to eight. '
        'Do not stop after the first when other complete independent questions remain. ')
    answer_spans=[];seen={(first,last)};log=None;available=getattr(generate,'has_request',None)
    for attempt in range(3):
        previous=[[next(r['id'] for r in rows if r['first']==s['first']),next(r['id'] for r in rows if r['last']==s['last'])]
                  for s in answer_spans]
        current=(prompt+'\nMODE: BLOCKED SOURCE COVERAGE\nALREADY_PROPOSED_ROWS: '+json.dumps(previous)+
            '\nRead the SAME entire source for other complete questions left unselected. '
            'Do not repeat an exact listed range. Overlap is allowed only to retain necessary setup or an answer. '
            'A proposal is not approval. Return false if no other complete independent point is present.')
        if not fits(current,schema,1400):
            report['source_gate_recovery_budget']=report.get('source_gate_recovery_budget',0)+1;break
        if callable(available) and not available(options['ollama'],current,schema,1400):
            report['source_gate_recovery_unavailable']=report.get('source_gate_recovery_unavailable',0)+1;break
        if log is None:
            report['source_gate_recovery_protocol']=PROTOCOL
            report['source_gate_recovery_attempts']=report.get('source_gate_recovery_attempts',0)+1
            log={'start':units[first]['start'],'end':units[last]['end'],'outcome':'failed','proposals':[],'reads':0}
            report.setdefault('source_gate_recovery_searches',[]).append(log)
        log['reads']+=1;report['source_gate_coverage_reads']=report.get('source_gate_coverage_reads',0)+1
        try:
            answer=generate(options['ollama'],current,schema,1400)
            found,issues=source_refinement.decode_checked(answer,rows,units,options['min_length'],options['max_length'],
                                                        proposals_only=True,reason_metadata=True)
            if issues:
                counts=log.setdefault('source_issues',{})
                for code,n in issues.items():counts[code]=counts.get(code,0)+n
            fresh=[s for s in found or [] if (s['first'],s['last']) not in seen]
            if not fresh:break
            for span in fresh:
                key=span['first'],span['last']
                if key in seen:continue
                seen.add(key);answer_spans.append(span)
                if len(answer_spans)==8:break
            if len(answer_spans)==8:break
        except (ValueError,KeyError,TypeError,RuntimeError):
            report['source_gate_recovery_failed']=report.get('source_gate_recovery_failed',0)+1;break
    if log is not None:
        log.update(outcome='proposed' if answer_spans else 'declined',proposals=[
            {'start':units[s['first']]['start'],'end':units[s['last']]['end']} for s in answer_spans])
    return answer_spans
