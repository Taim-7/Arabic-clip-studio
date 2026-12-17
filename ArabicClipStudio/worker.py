"""One isolated process per job, releasing GPU memory when it exits."""
import sys
import logging
import subprocess
import time
import traceback
import uuid
from pathlib import Path
from common import DATA, ROOT, APP_VERSION, JobProgress, atomic_json, read_json, load_project, save_project, initialise, suggestion_estimate
from passages import SELECTION_VERSION
from media import probe, render, make_preview, export_fingerprint, align_legacy_timeline, selection_source
from selection import (choose_clips, distinct_suggestions, merge_suggestions, rebuild_exclusions,
                       selection_exclusions, PassageMapError)
from local_ai import prepare_ollama
from recording_identity import assert_source_unchanged, source_stamp


def run(jobid):
    job_path = DATA/'jobs'/(jobid+'.json')
    job = read_json(job_path)
    pid = job['project_id']
    project = load_project(pid)
    task = job['kind']

    progress = JobProgress(job_path, job)
    turn_analysis = None
    selection_complete = False
    selection_started = False
    selection_recorder = None
    selection_replay = None

    try:
        if task == 'youtube':
            from youtube import download
            from media import parse_srt
            project['state'] = 'downloading'
            save_project(project)
            existing = Path(project['source']) if project.get('source') else None
            if existing and existing.is_file():
                receipt = {'source': str(existing), 'title': project.get('youtube_title') or project['name']}
                progress('Using the saved recording. No download is needed.', 100)
            else:
                receipt = download(pid, project['youtube_url'], project['youtube_height'], progress)
            project['source'] = receipt['source']
            project['youtube_title'] = receipt['title']
            if project.get('name_from_youtube'):
                project['name'] = receipt['title']
            project['meta'] = probe(project['source'])
            save_project(project)
            if project.get('pending_srt'):
                project['segments'] = parse_srt(project['pending_srt'], project['meta']['duration'])
                project.pop('pending_srt')
                project['imported'] = True
                project['device'] = 'imported SRT'
                save_project(project)
            task = 'select' if project.get('imported') else 'transcribe'
        if task == 'transcribe':
            project['state'] = 'transcribing'
            project['warnings'] = []
            project['meta'] = probe(project['source'])
            save_project(project)

            # A separate process releases all CUDA allocations before Ollama starts.
            result = subprocess.run([sys.executable, str(ROOT/'transcription.py'), jobid],
                                    capture_output=True, text=True, encoding='utf-8', errors='replace')
            project = load_project(pid)
            job = read_json(job_path)
            progress = JobProgress(job_path, job)
            if result.returncode:
                raise RuntimeError((result.stderr or result.stdout)[-2500:] or 'Speech recognition stopped unexpectedly.')
            project['state'] = 'selecting'
            save_project(project)
        if task in {'transcribe', 'select'}:
            if not project.get('segments'):
                raise ValueError('Transcribe the recording before selecting clips.')
            selection_started = True
            if job.get('replay'):
                from selection_replay import Replay
                selection_replay = Replay.load(project, job.get('replay_source_run'),
                    recover_checked=job.get('replay_recover_checked') is True)
            options = job.get('options', project['settings'])
            if selection_replay is not None:
                options = selection_replay.options
            previous_structure = project.get('selection_structure')
            project['state'] = 'selecting'
            # Persist the attempted run before preflight/model work. A native
            # worker exit can leave a useful partial trace and an older report.
            project['selection_trace_run'] = jobid
            save_project(project)
            rebuild = job.get('rebuild') is True
            replace_automatic = task == 'select' and rebuild and selection_replay is None
            keep_ai_clips = (replace_automatic and not options.get('ollama') and any(
                clip.get('method') == 'ollama' and not clip.get('user_edited')
                for clip in project.get('clips', [])))
            if keep_ai_clips:
                rebuild = replace_automatic = False
            preserved = merge_suggestions(project, [], rebuild, replace_automatic=replace_automatic)
            capacity = 100-len(preserved)
            keep_existing = False
            if capacity <= 0:
                clips, warnings = [], ['This project has 100 clips. Remove a clip before requesting more suggestions.']
                keep_existing = True
                project['selection_report'] = {'app_version': APP_VERSION, 'selection_version': SELECTION_VERSION,
                    **suggestion_estimate(project['meta']['duration']),
                    'accepted': 0, 'outcome': 'clip_capacity', 'kept_existing': True}
                project.pop('selection_explanations', None)
                project.pop('selection_run_structure', None)
            else:
                # Keep old request settings for exact replay, while new runs
                # inspect every eligible cut up to the project capacity.
                search_options = {**options, 'clip_count': options['clip_count'] if selection_replay is not None
                                  else capacity}
                progress('Checking the saved recording before passage discovery', 0)
                previous_duration = project['meta']['duration']
                checked_meta = selection_source(project)
                # ffprobe returns floats. Keep the existing hash representation
                # when its numeric clock is exactly unchanged, including 100
                # versus 100.0; real duration/source changes still fail below.
                if checked_meta['duration'] == previous_duration:
                    checked_meta['duration'] = previous_duration
                project['meta'] = checked_meta
                estimate = suggestion_estimate(project['meta']['duration'])
                search_options.update(estimate)
                search_options['clip_capacity'] = options['clip_count'] if selection_replay is not None else capacity
                timing_warnings = align_legacy_timeline(project)
                if timing_warnings:
                    project['transcription_warnings'] = list(dict.fromkeys(project.get('transcription_warnings', [])+timing_warnings))
                if selection_replay is not None:
                    selection_replay.check_source(project)
                if search_options.get('ollama') and selection_replay is None:
                    prepare_ollama(search_options['ollama'], progress)
                turn_analysis = {} if search_options.get('ollama') else None
                if turn_analysis is not None:
                    turn_analysis['_focused_equal_score'] = (selection_replay.supports('focused_equal_score')
                        if selection_replay is not None else True)
                    turn_analysis['_audio_source_repair'] = (selection_replay.supports('audio_source_repair')
                        if selection_replay is not None else True)
                    turn_analysis['_audio_source_feedback'] = (selection_replay.supports('audio_source_feedback')
                        if selection_replay is not None else True)
                    turn_analysis['_audited_titles'] = (selection_replay.supports('audited_titles')
                        if selection_replay is not None else True)
                    turn_analysis['_distributed_source_repairs'] = (selection_replay.supports('distributed_source_repairs')
                        if selection_replay is not None else True)
                    turn_analysis['_editorial_references'] = (selection_replay.supports('editorial_references')
                        if selection_replay is not None else True)
                    turn_analysis['_editorial_semantic_recheck'] = (selection_replay.supports('editorial_semantic_recheck')
                        if selection_replay is not None else True)
                    turn_analysis['_source_edge_context_repair'] = (selection_replay.supports('source_edge_context_repair')
                        if selection_replay is not None else True)
                    turn_analysis['_source_edge_content'] = (selection_replay.supports('source_edge_content')
                        if selection_replay is not None else True)
                    turn_analysis['_source_edge_references'] = (selection_replay.supports('source_edge_references')
                        if selection_replay is not None else True)
                    turn_analysis['_source_edge_context_crosscheck'] = (selection_replay.supports('source_edge_context_crosscheck')
                        if selection_replay is not None else True)
                    turn_analysis['_duration_recovery'] = (selection_replay.supports('duration_recovery')
                        if selection_replay is not None else True)
                    for capability in ('source_edge_cut_actions','blocked_source_recovery','owned_audio_source_repair','owned_source_repair',
                                       'native_source_edges','source_edge_intents','selected_evidence_correction',
                                       'source_gate_coverage','owned_question_edge_limits','source_event_boundaries','source_ending_closure',
                                       'source_passage_context','source_passage_recovery','source_literal_passages',
                                       'source_scene_search','source_scene_drafts','source_scene_recovery',
                                       'source_scene_edge_menus','editorial_verdict_rows','source_scene_final_repairs',
                                       'source_scene_native_clause_choices','source_scene_coverage_gaps','source_scene_text_review',
                                       'source_scene_dependency_review', 'grounded_scene_review', 'source_scene_audience_context'):
                        turn_analysis['_'+capability]=(selection_replay.supports(capability)
                            if selection_replay is not None else True)
                    from selection_trace import CAPABILITIES
                    for capability in ('whole_source_read','whole_source_final_review','whole_source_boundary_repairs',
                                       'whole_source_dependency_repairs','whole_source_review_recovery',
                                       'whole_source_passage_edges','whole_source_qa_repairs','whole_source_end_pause',
                                       'whole_source_coverage_pass','whole_source_settled_ending',
                                       'whole_source_discovery_recovery','whole_source_ordered_windows',
                                       'whole_source_context_audit','whole_source_cut_scope',
                                       'whole_source_scope_recovery','whole_source_context_correction',
                                       'whole_source_ending_review','whole_source_range_recovery',
                                       'whole_source_ending_conflict_review','whole_source_constrained_endings',
                                       'whole_source_audio_coverage','whole_source_question_coverage',
                                       'whole_source_passage_inventory','whole_source_quality_checks','whole_source_continuity'):
                        turn_analysis['_'+capability] = (selection_replay.supports(capability)
                            if selection_replay is not None else capability in CAPABILITIES)
                exclusions = (selection_replay.excluded if selection_replay is not None else
                              preserved if rebuild else selection_exclusions(project))
                if turn_analysis is not None and turn_analysis.get('_whole_source_dependency_repairs'):
                    from whole_source_edges import boundary_seeds
                    if selection_replay is not None:
                        turn_analysis['_boundary_seeds'] = selection_replay.boundary_seeds
                    elif rebuild:
                        exclusions = rebuild_exclusions(preserved)
                        turn_analysis['_boundary_seeds'] = boundary_seeds(project.get('clips',[]))
                if selection_replay is not None:
                    turn_analysis['_replay'] = selection_replay
                    progress('Recovering checked clips from the interrupted run' if selection_replay.recovery_targets else
                             'Reusing the saved text reviews and checking the audio joins again', 1)
                elif turn_analysis is not None:
                    from selection_trace import Recorder
                    try:
                        selection_recorder=Recorder(project,jobid,search_options,excluded=exclusions,
                            capabilities=CAPABILITIES,boundary_seeds=turn_analysis.get('_boundary_seeds'))
                        turn_analysis['_recorder']=selection_recorder
                    except (OSError,ValueError,KeyError,TypeError):
                        logging.getLogger('studio').warning('Selection diagnostics could not start; clip checks continue normally.')
                def selection_progress(message, percent):
                    if selection_replay is not None and message.startswith('Local AI'):
                        done = selection_replay.used+selection_replay.failed_replayed
                        message = f'Reusing saved text checks · {done}/{len(selection_replay.data["calls"])} · '+message[8:].lstrip()
                    progress(message, percent)
                clips, warnings = choose_clips(project['segments'], project['meta']['duration'], search_options, selection_progress,
                                               excluded=exclusions,
                                               source=project.get('source'), turn_analysis=turn_analysis)
                if selection_replay is not None:
                    reviewed_count = len(clips)
                    new_clips = distinct_suggestions(clips,selection_exclusions(project))
                    clips = new_clips[:capacity]
                    turn_analysis.setdefault('report',{}).update(replayed_text_responses=selection_replay.used,
                        replayed_invalid_responses=selection_replay.failed_replayed,
                        fresh_text_model_calls=0, replayed_passages_passed=reviewed_count,
                        replayed_existing_or_removed=reviewed_count-len(new_clips),
                        replayed_capacity_skipped=len(new_clips)-len(clips))
                    warnings.insert(0, f'Reused {selection_replay.used} saved local-AI response(s). '
                                    'Audio joins were checked again; text decisions were reused. '
                                    'Choose Find clips automatically to reassess rejected text.')
                    if reviewed_count > len(new_clips):
                        warnings.append(f'{reviewed_count-len(new_clips)} rechecked passage(s) overlap saved or removed '
                                        'suggestions and were not added again.')
                assert_source_unchanged(project)
                selection_complete = True
                if selection_recorder is not None:
                    interrupted = turn_analysis.get('report', {}).get('followup_checks_interrupted', False)
                    available=selection_recorder.finish(turn_analysis, complete=not interrupted)
                    turn_analysis.setdefault('report',{})['selection_trace_available']=available
                if turn_analysis:
                    project['selection_report'] = turn_analysis.get('report', {})
                    project['selection_report'].update(estimate)
                    project['selection_report'].pop('requested', None)
                    project['selection_report'].pop('capacity_limited', None)
                    project['selection_explanations'] = turn_analysis.get('diagnostics', [])
                    project['timing_review_candidates'] = turn_analysis.get('review_candidates', [])
                    project['timing_review_key'] = turn_analysis.get('structure', {}).get('key')
                    # Failed joins belong to this run's packing, even when
                    # saved clips retain a previous usable ownership map.
                    if turn_analysis.get('structure'):
                        project['selection_run_structure'] = turn_analysis['structure']
                    else:
                        project.pop('selection_run_structure', None)
                    # A rebuild with no verified replacements cannot retire
                    # saved automatic work or its usable passage ownership.
                    keep_existing = not clips
                    if keep_existing:
                        project['selection_report']['kept_existing'] = True
                        if project.get('clips'):
                            warnings.append('No replacement clips passed this run. Existing clips were kept.')
                else:
                    if replace_automatic and not clips:
                        keep_existing = True
                        if project.get('clips'):
                            warnings.append('No replacement clips passed this run. Existing clips were kept.')
                    project.pop('selection_report', None)
                    project.pop('selection_explanations', None)
                    project.pop('selection_decisions', None)
                    project.pop('selection_decisions_key', None)
                    if not keep_existing and not keep_ai_clips:
                        project.pop('selection_structure', None)
                    project.pop('selection_run_structure', None)
                    project.pop('timing_review_candidates', None)
                    project.pop('timing_review_key', None)
                if len(clips) >= capacity:
                    warnings.append('The project has reached its 100-clip storage limit. Remove clips to make room for more.')
            if keep_ai_clips:
                warnings.append('The local model is blank. Rule-based suggestions can be added beside saved Local AI clips. '
                                'Choose an installed local model to rebuild the automatic list.')
            project['settings'] = options
            from source_outro import affected, clock, flag, REASON as OUTRO_REASON
            outro_options = {'include_session_close':bool(turn_analysis and turn_analysis.get('_whole_source_boundary_repairs'))}
            cutoff=clock(project.get('segments',[]),project['meta']['duration'],**outro_options)
            if cutoff is not None and turn_analysis:
                allowed=[c for c in clips if not affected(c,cutoff,**outro_options)]
                removed=len(clips)-len(allowed)
                if removed:
                    forbidden={(c['start'],c['end']) for c in clips if affected(c,cutoff,**outro_options)}
                    for record in turn_analysis.get('diagnostic_decisions',[]):
                        if record.get('status')=='accepted_in_run' and (record.get('start'),record.get('end')) in forbidden:
                            record.update(status='rejected_text',stage='terminal_outro',
                                          reasons=['complete_end'],explanation=OUTRO_REASON)
                    clips=allowed
                    keep_existing=not clips
                    report=project['selection_report']
                    report['rejected']=report.get('rejected',0)+removed
                    report['terminal_outro_rejected']=removed
            prior = project.get('clips', [])
            report = project.get('selection_report', {})
            partial_rebuild = False
            if report.get('followup_checks_interrupted'):
                warnings.append('The local model connection stopped during the later passage checks.')
            unfinished = (report.get('followup_checks_interrupted') or any(
                report.get(field, 0) > 0 for field in ('incomplete', 'complete_passage_survey_unread')))
            if replace_automatic and prior and clips and unfinished:
                keep_existing = True
                partial_rebuild = bool(turn_analysis and turn_analysis.get('_whole_source_context_audit')
                                       and report.get('mapping_protocol') == 'whole_source_read_v1')
                warnings.append('Some passage checks could not finish. The earlier clip list was kept.')
            if partial_rebuild:
                clips = distinct_suggestions(clips,selection_exclusions(project))
                existing = merge_suggestions(project,clips)
            else:
                target = report.get('verified_clip_target',0)
                short_rebuild = (replace_automatic and not keep_existing and not unfinished and
                                 type(target) is int and len(clips)<target)
                if short_rebuild:
                    clips = distinct_suggestions(clips,project.get('dismissed_suggestions',[]))
                    keep_existing = not clips
                existing = list(prior) if keep_existing else merge_suggestions(
                    project, clips, rebuild, replace_automatic=replace_automatic)
                if short_rebuild and clips:
                    preserved = {c['id'] for c in rebuild_exclusions(prior)}
                    earlier = [c for c in prior if c['id'] not in preserved]
                    retained = distinct_suggestions(earlier,existing)[:100-len(existing)]
                    if retained:
                        existing.extend(retained)
                        keep_existing = True
                        report['earlier_automatic_kept'] = len(retained)
                        warnings.append(f'The search was below its target. Kept {len(retained)} earlier automatic '
                                        'clip(s) outside the new cut ranges.')
            old_ids = {c['id'] for c in prior}
            added = sum(c['id'] not in old_ids for c in existing)
            if (replace_automatic or turn_analysis) and clips and not added and not keep_existing:
                keep_existing = True
                existing = list(prior)
                warnings.append('No new reviewed clips could be added. Existing clips were kept.')
            replaced = len(old_ids - {c['id'] for c in existing}) if replace_automatic and added else 0
            if turn_analysis and turn_analysis.get('_source_edge_context_repair'):
                from boundary_context import retire_rejected_clips
                # A new proof format is not a rejection of an untouched cut.
                # Only an exact, substantive boundary finding can retire it.
                retired=retire_rejected_clips(existing,turn_analysis.get('diagnostic_decisions',[]),clips)
                retired+=sum(flag(c,cutoff,**outro_options) for c in existing)
                if turn_analysis.get('_whole_source_dependency_repairs'):
                    from clip_layout import units_for_clip
                    import whole_source_edges
                    cache = {}
                    for clip in prior:
                        if clip not in existing or clip.get('method')!='ollama' or clip.get('user_edited'):
                            continue
                        try:
                            problem = whole_source_edges.review_problem(clip,units_for_clip(project,clip,cache),
                                question_boundaries=bool(turn_analysis.get('_whole_source_question_coverage')))
                        except (ValueError,TypeError,KeyError,IndexError):
                            continue
                        if problem:
                            retired += whole_source_edges.flag(clip,problem)
                if retired:
                    project['selection_report']['saved_boundary_reviews_retired']=retired
                    warnings.append(f'{retired} saved automatic clip(s) now need boundary review; their cut times were kept.')
            if added:
                from clip_layout import bind_layout
                bind_layout(project, project.get('clips', []), previous_structure)
                if turn_analysis:
                    bind_layout(project, clips, turn_analysis.get('structure'))
            if turn_analysis:
                report = project['selection_report']
                from passages import transcript_key
                project['selection_decisions'] = turn_analysis.get('diagnostic_decisions', [])
                project['selection_decisions_key'] = transcript_key(project.get('segments', []), project['meta']['duration'])
                before_merge = report.get('accepted', len(clips))
                if before_merge != added:
                    report['accepted_before_merge'] = before_merge
                report['accepted'] = added
                if partial_rebuild:
                    report['partial_rebuild_added'] = added
                if keep_existing:
                    report['kept_existing'] = True
                elif turn_analysis.get('structure'):
                    project['selection_structure'] = turn_analysis['structure']
            elif (replace_automatic or keep_ai_clips) and 'selection_report' not in project:
                report = project['selection_report'] = {
                    'app_version': APP_VERSION, 'selection_version': SELECTION_VERSION,
                    **suggestion_estimate(project['meta']['duration']),
                    'accepted': added, 'outcome': 'rules_only',
                }
                if keep_existing or keep_ai_clips:
                    report['kept_existing'] = True
            if replaced:
                report['replaced_automatic'] = replaced
            if len(existing) >= 100:
                warnings.append('This project has reached 100 clips. Remove clips before requesting more suggestions.')
            project['clips'] = existing
            from clip_layout import prune_layouts
            prune_layouts(project)
            if selection_replay is not None and turn_analysis:
                # The capture's final count describes newly added clips,
                # including filtering against today's saved/removed cuts.
                available = selection_replay.save(project, jobid, turn_analysis)
                project['selection_report']['selection_trace_available'] = available
            if turn_analysis:
                from selection_replay import Replay
                project['selection_report']['saved_audio_retry_available'] = Replay.available(project)
            if rebuild and not keep_existing:
                project['dismissed_suggestions'] = []
            previous = project.get('transcription_warnings', [w for w in project.get('warnings', [])
                        if w not in project.get('selection_warnings', []) and
                        not w.startswith(('Rule-based', 'Local AI', 'No valid AI', 'AI suggestions', 'This project has reached'))])
            project['selection_warnings'] = warnings
            project['selection_warning_run'] = jobid
            project['warnings'] = list(dict.fromkeys(previous+warnings))
            project['state'] = 'ready'
            try:
                save_project(project)
            except OSError:
                # A recovery save must use the previously committed collection,
                # rather than publishing a rebuild that the job reports as failed.
                project = load_project(pid)
                selection_complete = False
                raise
        elif task == 'reviewed':
            from reviewed_plan import checked_project
            revision=job.get('revision')
            if type(revision) is not int or revision!=project.get('revision'):
                raise ValueError('This project changed before checking the reviewed cuts. Reopen it and import again.')
            updated,result=checked_project(project,job.get('plan'),progress)
            latest=load_project(pid)
            if latest.get('revision')!=revision:
                raise ValueError('This project changed during the checks. Reopen it and import again.')
            assert_source_unchanged(latest)
            save_project(updated)
            job['reviewed_clip_result']=result
        elif task == 'preview':
            assert_source_unchanged(project)
            preview_source_stamp=source_stamp(project['source'])
            output = DATA/'previews'/(pid+'.mp4')
            temporary = output.with_name(pid+'.partial.mp4')
            try:
                make_preview(project['source'], temporary, lambda pct: progress('Creating browser preview…', pct))
                if source_stamp(project['source'])!=preview_source_stamp:
                    raise ValueError('The recording changed while creating the browser preview. The earlier preview was kept.')
                assert_source_unchanged(project)
                def publish_preview():
                    saved={name:project[name] for name in ('preview','revision','updated') if name in project}
                    project['preview']=True
                    try:save_project(project)
                    except Exception:
                        for name in ('preview','revision','updated'):
                            if name in saved:project[name]=saved[name]
                            else:project.pop(name,None)
                        raise
                from file_bundle import publish_files
                publish_files([(temporary,output)],publish_preview)
            finally:
                try:temporary.unlink(missing_ok=True)
                except OSError:
                    logging.getLogger('studio').warning('Could not remove the temporary preview %s',temporary,exc_info=True)
        elif task == 'render':
            assert_source_unchanged(project)
            chosen = [next(c for c in project['clips'] if c['id'] == cid) for cid in job['clip_ids']]
            failures = []
            for index, clip in enumerate(chosen):
                exportid = uuid.uuid4().hex
                out = DATA/'exports'/pid/(exportid+'.mp4')
                message = f'Rendering {index+1}/{len(chosen)} · {clip["title"][:50]}'
                progress(message, int(index/len(chosen)*100))
                try:
                    def publish_export(result):
                        previous=list(project.get('exports',[]))
                        saved={name:project[name] for name in ('revision','updated') if name in project}
                        project.setdefault('exports',[]).append({'id':exportid,'clip_id':clip['id'],'title':clip['title'],
                            'start':clip['start'],'end':clip['end'],'created':time.time(),
                            'content_digest':export_fingerprint(project,clip),'options':job['options'],**result})
                        try:save_project(project)
                        except Exception:
                            project['exports']=previous
                            for name in ('revision','updated'):
                                if name in saved:project[name]=saved[name]
                                else:project.pop(name,None)
                            raise
                    result = render(project['source'], out, clip, project['segments'], job['options'],
                                    lambda pct: progress(message, (index+pct/100)/len(chosen)*100),
                                    lambda msg: progress(msg, index/len(chosen)*100),publish=publish_export)
                except Exception as exc:
                    failures.append(clip['title'][:60]+': '+str(exc)[-800:])
            if failures:
                raise RuntimeError(f'{len(failures)} clip export(s) failed. Completed exports are still available.\n'+'\n'.join(failures))
        message='Finished. Your changes are saved.'
        if task=='reviewed':
            result=job['reviewed_clip_result']
            message=(f'Finished · {result["added"]} added · {result["already_saved"]} already saved · '
                     f'{result["needs_listening"]} need listening under Unaccepted passages.')
        if selection_started:
            report=project.get('selection_report',{})
            accepted=report.get('accepted')
            unfinished=max(report.get('incomplete',0), report.get('complete_passage_survey_unread',0))
            interrupted=report.get('followup_checks_interrupted')
            counts=[report.get(k,0) for k in ('rejected','source_rejected','audio_rejected')]
            if interrupted or (type(unfinished) is int and unfinished>0):
                missing=[]
                if type(unfinished) is int and unfinished>0:
                    missing.append(f'{unfinished} unreviewed passage window'+('' if unfinished==1 else 's'))
                if interrupted:
                    missing.append('later checks interrupted')
                result=('Your saved clips were kept.' if report.get('kept_existing') and project.get('clips')
                        else 'Reviewed results are saved.')
                if report.get('partial_rebuild_added'):
                    count=report['partial_rebuild_added']
                    result += f' Added {count} fully checked new clip'+('' if count==1 else 's')+'.'
                message=f'Finished with {" and ".join(missing)}. {result}'
            elif type(accepted) is int and accepted>=0 and all(type(n) is int and n>=0 for n in counts):
                message=f'Finished · {accepted} new clip'+('' if accepted==1 else 's')+f' · {sum(counts)} rejected.'
                if accepted==0 and project.get('clips') and report.get('kept_existing'):
                    message+=' Saved clips were kept.'
                if report.get('earlier_automatic_kept'):
                    count = report['earlier_automatic_kept']
                    message+=f' Kept {count} earlier automatic clip'+('' if count==1 else 's')+'.'
                if report.get('verified_clip_target') and report.get('complete_passage_shortfall'):
                    checked = report.get('accepted_before_merge',accepted)
                    message+=f' {checked} verified in this search out of the target {report["verified_clip_target"]}.'
            if report.get('replaced_automatic',0)>0:
                count=report['replaced_automatic']
                message+=f' Replaced {count} earlier automatic cut'+('' if count==1 else 's')+'.'
        job.update({'state': 'done', 'progress': 100, 'message': message, 'updated': time.time()})
    except Exception as exc:
        traceback.print_exc()
        job.update({'state': 'error', 'message': str(exc)[-3000:], 'updated': time.time()})
        if task in {'youtube', 'transcribe', 'select'}:
            if selection_started and not selection_complete:
                if selection_recorder is not None:
                    available=selection_recorder.finish(turn_analysis or {},complete=False)
                    if turn_analysis is not None:
                        turn_analysis.setdefault('report',{})['selection_trace_available']=available
                # Record the failed run, without replacing the last usable map,
                # any saved cuts, or the removed-suggestion history.
                report = {'outcome': 'selection_failed', **(turn_analysis or {}).get('report', {})}
                if not isinstance(exc, PassageMapError):
                    report['outcome'] = 'selection_failed'
                report.update(app_version=APP_VERSION, selection_version=SELECTION_VERSION,
                              accepted=0, kept_existing=True)
                if project.get('meta', {}).get('duration'):
                    report.update(suggestion_estimate(project['meta']['duration']))
                report.pop('requested', None)
                report.pop('replaced_automatic', None)
                from selection_replay import Replay, ReplayRequestError
                retry_mode = None if isinstance(exc, ReplayRequestError) else Replay.retry_mode(project)
                report['saved_audio_retry_available'] = retry_mode is not None
                project['selection_report'] = report
                project['selection_explanations'] = (turn_analysis or {}).get('diagnostics', [])
                project['selection_decisions'] = (turn_analysis or {}).get('diagnostic_decisions', [])
                from passages import transcript_key
                project['selection_decisions_key'] = transcript_key(project.get('segments', []), project['meta']['duration'])
                if (turn_analysis or {}).get('structure'):
                    project['selection_run_structure'] = turn_analysis['structure']
                else:
                    project.pop('selection_run_structure', None)
                project.pop('timing_review_candidates', None)
                project.pop('timing_review_key', None)
                previous = project.get('selection_warnings', [])
                warning = 'The latest selection run did not finish. Saved clips were kept. '+str(exc)[-600:]
                if retry_mode == 'recover_checked':
                    warning += ' Use Recover checked clips to recheck and save the finished cuts.'
                elif retry_mode == 'audio':
                    warning += ' Saved text reviews are still available through Retry saved audio checks.'
                project['selection_warnings'] = [warning]
                project['selection_warning_run'] = jobid
                project['warnings'] = [w for w in project.get('warnings', []) if w not in previous]+[warning]
            complete = task == 'select' or project.get('state') == 'selecting'
            project['state'] = ('ready' if complete else 'partial') if project.get('segments') else 'error'
            try:
                save_project(project)
            except OSError as recovery_error:
                print('Could not save project recovery state: ' + str(recovery_error), file=sys.stderr)
    atomic_json(job_path, job)


def configure_logging():
    # Jobs capture this process's stderr. The server's logging configuration
    # does not carry into the fresh worker interpreter.
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='backslashreplace')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


if __name__ == '__main__':
    configure_logging()
    initialise()
    run(sys.argv[1])
