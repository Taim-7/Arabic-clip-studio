"""Source proposals for text-reviewed passages with unverified audio edges.

This module never repairs a clock or grants approval. A changed range must
come from existing source rows and return to the ordinary clip reviews.
"""
import json
import logging

import section_recovery
import source_refinement

MAX_PARENTS = 8
MAX_CHILDREN = 3
PROTOCOL = 'audio_source_points_v1'
FEEDBACK_PROTOCOL = 'audio_source_points_v2'


def failed_edge(failure):
    for field in ('speech', 'alignment'):
        detail = failure.get(field)
        if isinstance(detail, dict) and detail.get('edge') in ('opening', 'ending'):
            return detail['edge']
    return failure.get('reason') if failure.get('reason') in ('opening', 'ending', 'both') else 'both'


def representatives(held, views, limit=MAX_PARENTS, duration=None):
    """One full context per failed source edge, rather than repeated fragments."""
    groups = {}
    for item in held:
        clip = item['clip']; units = views[item['boundary']][0]
        edge = failed_edge(item['failure'])
        first = units[clip['unit_start']]['_source_first']
        last = units[clip['unit_end']]['_source_last']
        identity = (edge, first if edge == 'opening' else last if edge == 'ending' else (first, last))
        previous = groups.get(identity)
        rank = (clip['end']-clip['start'], clip.get('score', 0), -clip['start'])
        if previous is None or rank > previous[0]:
            groups[identity] = (rank, item)
    chosen = [item for _, item in groups.values()]
    chosen.sort(key=lambda item: (-item['clip'].get('score', 0), item['clip']['start'], item['clip']['end']))
    if type(limit) is not int or not 1 <= limit <= 24:
        raise ValueError('Invalid audio source repair limit.')
    if duration is not None:
        import math
        if type(duration) not in (int,float) or not math.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid audio source repair duration.')
        bands={}
        for item in chosen:
            clip=item['clip']
            if not 0 <= clip['start'] < clip['end'] <= duration+.002:
                raise ValueError('Invalid audio source repair clocks.')
            band=min(limit-1,int(limit*(clip['start']+clip['end'])/(2*duration)))
            bands.setdefault(band,[]).append(item)
        chosen=[]
        while bands and len(chosen)<limit:
            for band in sorted(list(bands)):
                chosen.append(bands[band].pop(0))
                if not bands[band]:del bands[band]
                if len(chosen)==limit:break
    return chosen[:limit]


def propose(units, structure, original, scopes, options, generate, report,
            failure, failed_cuts, fits, clause_edge, feedback=False,owned_scope=False,owned_limits=False):
    """Ask for bounded changed source ranges; retain no old text/audio proof."""
    edge = failed_edge(failure)
    expected = failure.get('speech', {}).get('observation', {}).get('expected', [])
    if not isinstance(expected, list) or any(not isinstance(w, str) for w in expected):
        expected = []
    search = None
    limited=None
    if owned_scope and owned_limits:
        from source_edge_variants import permitted_edges
        limited=permitted_edges(units,original['first'],original['last'])
    for margin in (20, 0):
        if owned_scope:
            scope=section_recovery.owned_scope(units,original)
        else:
            scope = section_recovery.search_scope(units, structure, original, scopes, seconds=margin)
        finding = {'reason': 'The original text passed review, but its '+edge+' audio edge stayed unverified.'}
        prompt, schema, rows = section_recovery.request(units, original, scope,
            options['min_length'], options['max_length'], (scope['first'], scope['last']),
            finding, 'audio', failed_cuts, True, proposals_only=True,
            **({'owned_question':True} if owned_scope else {}))
        schema['properties']['passages']['maxItems'] = min(
            schema['properties']['passages'].get('maxItems', MAX_CHILDREN), MAX_CHILDREN)
        prompt += ('\nAUDIO_FAILED_EDGE: '+edge+'\nFAILED_SOURCE_WORDS: '+
                   json.dumps(expected[:4], ensure_ascii=False)+
                   '\nReturn at most '+str(MAX_CHILDREN)+' complete source alternatives.')
        if owned_scope:
            prompt+=('\nMODE: OWNED QUESTION AUDIO REPAIR\n'
                'Only the original question source is selectable. The beginning may contain greetings, '
                'I have a question, please go ahead or microphone chatter. A changed opening can omit '
                'only such unnecessary preface while keeping the actual whole question and all caller '
                'circumstances needed for its answer. Do not select an isolated subpoint of the answer. '
                'Keep the complete answer, examples, alternatives, corrections and qualifications. '
                'A changed range repeats every full text and audio check. Do not repair transcription words.')
        if feedback or limited is not None:
            properties=schema['properties']['passages']['items']['properties']
            eligible={}
            for field,opening in (('first_row',True),('last_row',False)):
                choices=[row['id'] for row in rows if
                    ((row['first'] if opening else row['last']) in limited[0 if opening else 1] if limited is not None else
                     clause_edge(units,row['first'] if opening else row['last'],opening))
                    and not (edge==('opening' if opening else 'ending') and
                        (row['first'] if opening else row['last'])==original['first' if opening else 'last'])]
                if not choices:
                    report['audio_source_repair_no_changed_edges']=report.get('audio_source_repair_no_changed_edges',0)+1
                    return []
                properties[field]={'type':'integer','enum':choices}
                eligible[field]=choices
            prompt+=('\nMODE: CHANGED SOURCE EDGES\n'
                'Choose endpoints only from the eligible row indices in the JSON schema. '
                'The failed edge must change; changing only the other edge cannot repair it. '
                'These indices mark source clause edges, not verified audio or complete ideas. '
                'Read the whole range before proposing it. Give a short Arabic reason and Arabic point title. '
                'A reason explains the search only; it never approves the source or audio.\n'
                'ELIGIBLE_EDGE_ROWS: '+json.dumps(eligible,separators=(',',':')))
            if limited is not None:
                prompt+=('\nQUESTION_SOURCE_LIMIT: Eligible edges remove fixed conversation prefaces or a final '
                    'farewell only. The whole actual question, caller conditions and complete answer remain. '
                    'An isolated answer, partial question or shortened answer is not selectable.')
        if fits(prompt, schema, 1400):
            search = prompt, schema, rows, scope
            break
    if search is None:
        report['audio_source_repair_budget'] = report.get('audio_source_repair_budget', 0)+1
        return []
    prompt, schema, rows, scope = search
    available = getattr(generate, 'has_request', None)
    if callable(available) and not available(options['ollama'], prompt, schema, 1400):
        report['audio_source_repair_unavailable'] = report.get('audio_source_repair_unavailable', 0)+1
        return []
    report['audio_source_repair_protocol'] = FEEDBACK_PROTOCOL if feedback else PROTOCOL
    report['audio_source_repair_attempts'] = report.get('audio_source_repair_attempts', 0)+1
    record = {'start': units[original['first']]['start'], 'end': units[original['last']]['end'],
              'selectable_start': units[scope['first']]['start'], 'selectable_end': units[scope['last']]['end'],
              'failed_edge': edge, 'outcome': 'failed', 'proposals': 0}
    if owned_scope:
        record['source_scope']='owned_question'
        report['owned_audio_source_repair_attempts']=report.get('owned_audio_source_repair_attempts',0)+1
    report.setdefault('audio_source_repair_searches', []).append(record)
    base_prompt=prompt
    for attempt in range(2 if feedback else 1):
        issues={};result=[];declined=False;error=None
        try:
            answer = generate(options['ollama'], prompt, schema, 1400)
            replacements, issues = source_refinement.decode_checked(answer, rows, units,
                options['min_length'], options['max_length'], core=original, proposals_only=True,
                reason_metadata=feedback)
            declined=answer.get('found_points',answer.get('can_partition')) is False
            for choice in replacements or []:
                a, b = choice['first'], choice['last']
                code=('unchanged_cut' if (a,b)==(original['first'],original['last']) else
                      'question_source_coverage' if limited is not None and (a not in limited[0] or b not in limited[1]) else
                      'known_cut' if f'C{a}-{b}' in failed_cuts else
                      'unchanged_opening' if edge=='opening' and a==original['first'] else
                      'unchanged_ending' if edge=='ending' and b==original['last'] else
                      'clause_edge' if limited is None and (not clause_edge(units,a,True) or not clause_edge(units,b,False)) else None)
                if code:
                    if feedback:issues[code]=issues.get(code,0)+1
                    continue
                result.append(choice)
                if len(result)==MAX_CHILDREN:break
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            error=exc
            issues[getattr(exc,'code','response_shape')]=1
        if issues:
            counts=report.setdefault('audio_source_repair_invalid_reasons',{})
            for code,count in issues.items():counts[code]=counts.get(code,0)+count
            if feedback:
                recorded=record.setdefault('rejected_proposals',{})
                for code,count in issues.items():recorded[code]=recorded.get(code,0)+count
        if result or declined:
            record.update(outcome='proposed' if result else 'declined',proposals=len(result))
            report['audio_source_repair_proposals']=report.get('audio_source_repair_proposals',0)+len(result)
            return result
        if feedback and attempt==0:
            prompt=(base_prompt+'\nSOURCE_RESPONSE_FEEDBACK: '+json.dumps(issues,separators=(',',':'))+
                '\nThe previous response provided no eligible changed source cut. Correct these source-contract '
                'problems once, using the SAME complete source rows and eligible endpoints above. '
                'This is not a request for approval. Return found_points=false and passages=[] when no '
                'complete changed point exists. Do not repeat a failed edge or invent source text.')
            if not fits(prompt,schema,1400):
                report['audio_source_repair_feedback_budget']=report.get('audio_source_repair_feedback_budget',0)+1
            elif callable(available) and not available(options['ollama'],prompt,schema,1400):
                report['audio_source_repair_feedback_unavailable']=report.get('audio_source_repair_feedback_unavailable',0)+1
            else:
                report['audio_source_repair_response_retries']=report.get('audio_source_repair_response_retries',0)+1
                record['response_retries']=1
                continue
        record['outcome']='failed' if error else 'declined'
        if error:
            report['audio_source_repair_failed']=report.get('audio_source_repair_failed',0)+1
            logging.getLogger('studio').warning('Audio source proposal search stayed unapproved: %s',str(error)[:250])
        return []
