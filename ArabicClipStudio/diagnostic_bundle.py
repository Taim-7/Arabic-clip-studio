"""One read-only download: saved decisions, edge context, audio and logs."""
import copy
import html
import io
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import tempfile
import time
import zipfile

from common import APP_VERSION, DATA, ROOT, identifier, source_file, tool
from passages import normalise, transcript_key
from timing import reliable_word_times
from timing_diagnostics import nearby_transcript

CONTEXT_SECONDS = 20
AUDIO_MARGIN = 10
MAX_AUDIO_BYTES = 96 * 1024**2
MAX_BUNDLE_BYTES = 192 * 1024**2
MAX_AUDIO_SECONDS = 180
MAX_SAMPLES = 256
MAX_LOG_BYTES = 1024**2
MAX_TRACE_BYTES = 16 * 1024**2


def clock(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1e8


def stamp(value):
    whole,milliseconds=divmod(max(0,round(value*1000)),1000)
    return f'{whole//60}:{whole%60:02d}.{milliseconds:03d}'


def edge_context(segments, point, duration):
    """Show what lies on either side when the cue has unchanged word clocks."""
    start, end = max(0, point-CONTEXT_SECONDS), min(duration, point+CONTEXT_SECONDS)
    try:
        rows = nearby_transcript(segments, start, end)
    except ValueError:
        return {'cut_clock': point, 'window_start': start, 'window_end': end,
                'before': [], 'crosses_cut': [], 'after': [], 'context_status': 'too_large',
                'note': 'Context exceeds the per-edge limit. The complete source remains in transcript.json.'}
    crossing = [row for row in rows if row['start'] < point < row['end']]
    for row in crossing:
        words=row.get('words',[])
        if ('recognised_text' in row or not reliable_word_times(words,duration) or
                normalise(' '.join(w['text'] for w in words))!=normalise(row['text']) or
                words[0]['start']<row['start']-.005 or words[-1]['end']>row['end']+.005):
            continue
        parts={}
        for w in words:
            side='before' if w['end']<=point else 'after' if w['start']>=point else 'crosses_cut'
            part=parts.setdefault(side,{'start':w['start'],'end':w['end'],'words':[]})
            part['end']=w['end']
            part['words'].append(w['text'])
        row['timed_parts']={side:{'start':part['start'],'end':part['end'],'text':' '.join(part['words'])}
                            for side,part in parts.items()}
    return {'cut_clock': point, 'window_start': start, 'window_end': end,
            'context_status': 'included',
            'before': [row for row in rows if row['end'] <= point],
            'crosses_cut': crossing,
            'after': [row for row in rows if row['start'] >= point]}


def decisions(project):
    """Keep alternative cuts and separate verdicts; distinguish saved work."""
    duration = (project.get('meta') or {}).get('duration')
    if not clock(duration) or duration < .2:
        return [], {'status': 'no_saved_timeline'}
    segments = project.get('segments', [])
    key = transcript_key(segments, duration)
    stored = project.get('selection_decisions')
    report = project.get('selection_report') or {}
    current = (isinstance(stored, list) and project.get('selection_decisions_key') == key and
               report.get('diagnostic_decisions_version') == 1)
    result = []
    exports = {}
    for export in project.get('exports', []):
        if (isinstance(export,dict) and isinstance(export.get('id'),str) and
                isinstance(export.get('clip_id'),str) and clock(export.get('start')) and clock(export.get('end'))):
            export_key = (export['clip_id'],export['start'],export['end'])
            exports.setdefault(export_key,[]).append({'id':export['id'],'status':export.get('status','saved')})
    def add(raw, status, origin):
        if (not isinstance(raw, dict) or not clock(raw.get('start')) or not clock(raw.get('end')) or
                not 0 <= raw['start'] < raw['end'] <= duration+.002):
            return
        row = {name: copy.deepcopy(raw[name]) for name in (
            'start', 'end', 'title', 'selection_text', 'stage', 'reason', 'reasons', 'explanation',
            'checks', 'review_checks', 'missing_checks', 'usefulness', 'opening_quote_matches',
            'closing_quote_matches', 'issue_group_count', 'unit_start', 'unit_end', 'alignment',
            'speech', 'audio_alignment', 'audio_edge_methods', 'caption_timing', 'generated',
            'method', 'context_reviewed', 'single_point_reviewed', 'cut_audited', 'boundary_reviewed', 'boundary_review_method',
            'audio_edges_checked', 'timing_review', 'needs_context', 'selected', 'source_layout',
            'editorial_review', 'editorial_faults', 'validation_error', 'boundary_context_review',
            'boundary_source_repair', 'boundary_review_failure', 'boundary_content_reading','ending_closure_reading',
            'passage_context_reading','passage_context_review','source_dependencies','ending_words') if name in raw}
        row.update(id=f'decision-{len(result)+1:04d}', status=status, origin=origin)
        score = raw.get('score')
        if type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 100:
            row['score'] = score
        if raw.get('proposal_kind') in ('statement','question_answer'):
            row['proposal_kind'] = raw['proposal_kind']
        parent = raw.get('audio_source_repair')
        if (isinstance(parent, dict) and clock(parent.get('start')) and clock(parent.get('end')) and
                parent['start'] < parent['end'] <= duration+.002 and
                parent.get('failed_edge') in ('opening', 'ending', 'both')):
            row['audio_source_repair'] = {name: parent[name] for name in ('start', 'end', 'failed_edge')}
        if isinstance(raw.get('id'), str):
            row['clip_id'] = raw['id']
            if matching := exports.get((raw['id'],raw['start'],raw['end'])):
                row['exports'] = matching
        row['opening'] = edge_context(segments, raw['start'], duration)
        row['ending'] = edge_context(segments, raw['end'], duration)
        result.append(row)
    for clip in project.get('clips', []):
        if not isinstance(clip, dict):
            continue
        flags = ('context_reviewed', 'single_point_reviewed', 'cut_audited', 'boundary_reviewed', 'audio_edges_checked')
        status = ('accepted' if all(clip.get(k) is True for k in flags) else
                  'manual' if clip.get('method') == 'manual' else 'saved_needs_review')
        add(clip, status, 'saved_clip')
    saved = {(row['start'], row['end'], row.get('selection_text')) for row in result if row['status'] == 'accepted'}
    if current:
        for row in stored:
            if not isinstance(row, dict) or row.get('status') not in ('rejected_text', 'rejected_audio', 'accepted_in_run'):
                continue
            if row['status'] == 'accepted_in_run' and (row.get('start'), row.get('end'), row.get('selection_text')) in saved:
                continue
            add(row, row['status'], 'latest_run')
    else:
        explanations = project.get('selection_explanations', [])
        failures = report.get('text_failures', [])
        for row in failures if isinstance(failures, list) else []:
            enriched = dict(row) if isinstance(row, dict) else {}
            for explanation in explanations if isinstance(explanations, list) else []:
                if isinstance(explanation, dict) and all(explanation.get(k) == enriched.get(k) for k in ('start', 'end', 'stage')):
                    enriched['explanation'] = explanation.get('explanation', '')
                    break
            add(enriched, 'rejected_text', 'legacy_report')
        for row in report.get('audio_failures', []) if isinstance(report.get('audio_failures'), list) else []:
            add(row, 'rejected_audio', 'legacy_report')
    source_failures=report.get('source_gate_failures')
    if report.get('source_gate_source_key')==key and isinstance(source_failures,list):
        for row in source_failures[:128]:
            add(row,'rejected_text','source_checks')
    capture = {'status': 'current' if current else 'legacy_report',
               'transcript_key': key, 'records': len(result),
               'text_rejections_reported': sum(report.get(k, 0) for k in ('rejected', 'edge_rejected', 'source_rejected')
                   if type(report.get(k, 0)) is int),
               'text_decisions_included': sum(row['status'] == 'rejected_text' for row in result),
               'audio_rejections_reported': report.get('audio_rejected', 0),
               'audio_decisions_included': sum(row['status'] == 'rejected_audio' for row in result),
               'decision_capture_limited': report.get('diagnostic_decisions_limited') is True,
               'mapping_windows_failed': report.get('mapping_failed', 0)}
    capture['source_decisions_included']=sum(row['origin']=='source_checks' for row in result)
    incomplete=report.get('incomplete',0)
    if type(incomplete) is int and incomplete>0:
        capture['unreviewed_windows']=incomplete
        if isinstance(report.get('review_interruption'),dict):
            capture['review_interruption']=copy.deepcopy(report['review_interruption'])
        if isinstance(report.get('review_interruptions'),list):
            capture['review_interruptions']=copy.deepcopy(report['review_interruptions'][-32:])
            if report.get('review_interruptions_limited') is True:
                capture['review_interruptions_limited']=True
    if report.get('source_gate_failures_limited') is True:
        capture['source_decision_capture_limited']=True
    if not current:
        capture['note'] = 'Older runs saved at most 64 text/audio failures. Missing historical decisions cannot be reconstructed from totals.'
    if report.get('followup_checks_interrupted') is True:
        capture['followup_checks_interrupted'] = True
        capture['note'] = (capture.get('note', '')+' The local model connection stopped during later passage checks. '
                           'See selection-report.json for the interrupted stage.').strip()
    capture['source_rejections_reported'] = report.get('source_rejected', 0)
    capture['source_duplicate_proposals'] = report.get('source_duplicate_proposals', 0)
    capture['unrecorded_text_rejections'] = max(0, capture['text_rejections_reported']-
                                               capture['text_decisions_included'])
    if capture['unrecorded_text_rejections']:
        capture['note'] = (capture.get('note', '')+' '+
            f'Reported rejection counts exceed stored text-decision records by {capture["unrecorded_text_rejections"]}. '
            'Per-cut context covers the stored records. The full transcript and available AI trace remain in this pack.').strip()
    return result, capture


class Redactor:
    def __init__(self, project):
        candidates = [(str(DATA), '[data]'), (str(ROOT), '[app]'), (str(Path.home()), '[home]')]
        if project.get('source'):
            candidates.append((str(project['source']), '[recording]'))
        self.paths = sorted(candidates, key=lambda pair: len(pair[0]), reverse=True)

    def text(self, value):
        for path, replacement in self.paths:
            if len(path) > 2:
                value = value.replace(path, replacement).replace(path.replace('\\', '/'), replacement)
        value = re.sub(r'(?i)(authorization|x-studio-token)([\s"\']*[:=][\s"\']*)(?:Bearer\s+)?[^\s,"\'}]+',
                       r'\1\2[redacted]', value)
        value = re.sub(r'''(?i)(https?://)[^\s/'"<>]+@''', r'\1[redacted]@', value)
        value = re.sub(r'(?i)\b[A-Z]:\\Users\\[^\\\r\n]+', r'[home]', value)
        return value

    def value(self, value):
        if isinstance(value, dict):
            return {key: self.value(item) for key, item in value.items()
                    if key.lower() not in ('token', 'authorization', 'x-studio-token')}
        if isinstance(value, (list, tuple)):
            return [self.value(item) for item in value]
        return self.text(value) if isinstance(value, str) else value


def _tail(path):
    size = path.stat().st_size
    with path.open('rb') as handle:
        handle.seek(max(0, size-MAX_LOG_BYTES))
        payload = handle.read(MAX_LOG_BYTES)
    text = payload.decode('utf-8', errors='replace')
    if size > MAX_LOG_BYTES:
        text = text.partition('\n')[2]
    return text, {'original_bytes': size, 'tail_only': size > MAX_LOG_BYTES}


def _audio(source, destination, start, end, meta):
    subprocess.run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-y', '-copyts', '-ss', str(start),
        '-i', str(source), '-map', f"0:{meta['audio_index']}", '-vn', '-t', str(end-start),
        '-af', f"asetpts=PTS-({meta.get('timeline_origin', 0)+start})/TB,aresample=16000:async=1:first_pts=0",
        '-ar', '16000', '-ac', str(meta['audio_channels']), '-c:a', 'flac', '-sample_fmt', 's16',
        '-compression_level', '5', str(destination)], check=True, capture_output=True, timeout=25)
    if not destination.is_file() or destination.stat().st_size < 44:
        raise ValueError('No sample audio was decoded.')


def review_page(rows, coverage):
    """Self-contained dark review page; playback never changes saved verdicts."""
    esc = lambda value: html.escape(str(value), quote=True)
    labels = {'accepted': 'Accepted', 'accepted_in_run': 'Passed this run',
              'rejected_text': 'Text rejected', 'rejected_audio': 'Audio blocked',
              'manual': 'Manual clip', 'saved_needs_review': 'Saved · needs review'}
    def context_row(row, heading=''):
        def line(r,label=''):
            clock=f'{stamp(r["start"])}–{stamp(r["end"])}'
            return f'<p dir="auto"><small>{esc(label+clock)}</small>{esc(r["text"])}</p>'
        if not row.get('timed_parts'):
            return line(row,heading)
        return ('<div class="timed-context">'+''.join(line(row['timed_parts'][side],label) for side,label in
                (('before','Before · '),('crosses_cut','Word spans cut · '),('after','After · '))
                if side in row['timed_parts'])+'</div>')
    def context(edge, name, decision_id):
        sections = []
        for label, key in (('Before the cut', 'before'), ('Cue crosses the cut', 'crosses_cut'), ('After the cut', 'after')):
            parts = ''.join(context_row(r) for r in edge[key])
            sections.append(f'<section class="context-section {key}"><h4>{label}</h4>'
                f'{parts or "<p class=empty>No saved text in this section.</p>"}</section>')
        audio = edge.get('audio', {})
        player = f'<p class="audio-note">Audio: {esc(audio.get("status", "unavailable"))}</p>'
        if audio.get('status') == 'included':
            offset = edge['cut_clock']-audio['sample_start']
            duration = audio['sample_end']-audio['sample_start']
            marker = max(0, min(100, 100*offset/duration)) if duration > 0 else 0
            player = (f'<audio controls preload="none" src="{esc(audio["file"])}" '
                      f'data-cut="{offset:.6f}" data-duration="{duration:.6f}" '
                      f'aria-label="{name.capitalize()} audio context"></audio>'
                      f'<div class="sample-track" style="--cut:{marker:.3f}%" aria-hidden="true"><i></i></div>'
                      f'<p class="audio-note">Cut at {offset:.3f}s in this sample. '
                      'Play start/end hears up to 4s on either side. The audio controls play the full sample.</p>')
        note = f'<p class="audio-note">{esc(edge["note"])}</p>' if edge.get('note') else ''
        return (f'<section class="edge" data-edge="{name}" id="{esc(decision_id)}-{name}" '
                f'role="tabpanel" aria-labelledby="{esc(decision_id)}-{name}-tab"'+(' hidden' if name == 'ending' else '')+'>' 
                f'<div class="edge-heading"><h3>{name.capitalize()}</h3>'
                f'<time>{esc(stamp(edge["cut_clock"]))}</time></div>'+player+note+''.join(sections)+'</section>')
    def ending_details(row):
        source = []
        words = row.get('ending_words')
        if isinstance(words,list):
            for entry in words[:2]:
                if not isinstance(entry,dict) or not all(clock(entry.get(k)) for k in ('start','end')):
                    continue
                label = 'Last selected row' if entry.get('position')=='selected' else 'First excluded row'
                source.append(context_row({**entry,'text':entry.get('text','')},label+' · '))
        reading = row.get('ending_closure_reading')
        if isinstance(reading,dict):
            reply = reading.get('reading',reading)
            if isinstance(reply,dict) and reply.get('reason'):
                source.append(f'<p dir="auto">{esc(reply["reason"])}</p>')
        for export in row.get('exports',[]):
            source.append(f'<p>Export file <code>{esc(export["id"])}</code> · {esc(export["status"])}</p>')
        if not source:
            return ''
        return ('<details class="evidence"><summary>Ending decision and matching exports</summary>'
                f'<p>Cut time {esc(stamp(row["end"]))}</p>'+''.join(source)+'</details>')

    cards, navigation = [], []
    for index, row in enumerate(rows):
        status = row['status']
        verdict = labels.get(status, status.replace('_', ' '))
        failure = row.get('boundary_review_failure') or {}
        reasons = row.get('explanation') or failure.get('explanation') or row.get('reason') or ', '.join(row.get('reasons', []))
        title = row.get('title') or f'Decision {index+1}'
        clocks = f'{stamp(row["start"])}–{stamp(row["end"])}'
        available = lambda edge: '' if row[edge].get('audio', {}).get('status') == 'included' else ' disabled'
        details = {k: row[k] for k in ('stage', 'origin', 'checks', 'review_checks', 'missing_checks', 'reasons',
            'alignment', 'speech', 'audio_alignment', 'audio_edge_methods', 'caption_timing',
            'editorial_review', 'editorial_faults', 'validation_error', 'boundary_context_review',
            'boundary_source_repair', 'boundary_review_failure', 'boundary_content_reading','ending_closure_reading',
            'passage_context_reading','passage_context_review','source_dependencies','ending_words','exports') if k in row}
        navigation.append(f'<button class="decision-link" data-target="{esc(row["id"])}" data-status="{esc(status)}">'
            f'<span class="verdict">{esc(verdict)}</span><small>{esc(clocks)}</small>'
            f'<strong dir="auto">{esc(title)}</strong></button>')
        cards.append(f'<article id="{esc(row["id"])}" data-status="{esc(status)}"'+(' hidden' if index else '')+'>'
            f'<div class="decision-header"><div><h2 dir="auto">{esc(title)}</h2>'
            f'<p class="reference">{esc(clocks)} · {esc(row["id"])} · {esc(row.get("stage", row["origin"]))}</p></div>'
            f'<span class="badge {esc(status)}">{esc(verdict)}</span></div><p class="reason" dir="auto">{esc(reasons)}</p>'
            f'<div class="transport"><button class="primary" data-play="opening"{available("opening")}>▶ Play start</button>'
            f'<button class="primary" data-play="ending"{available("ending")}>▶ Play end</button>'
            '<button data-stop>Pause</button></div><p class="playback-status" role="status">Listen across each cut and compare the context below.</p>'
            f'<div class="edge-tabs" role="tablist" aria-label="Source context">'
            f'<button id="{esc(row["id"])}-opening-tab" data-edge-view="opening" role="tab" '
            f'aria-controls="{esc(row["id"])}-opening" aria-selected="true">Opening context</button>'
            f'<button id="{esc(row["id"])}-ending-tab" data-edge-view="ending" role="tab" tabindex="-1" '
            f'aria-controls="{esc(row["id"])}-ending" aria-selected="false">Ending context</button></div>'
            f'<div class="edges">{context(row["opening"], "opening", row["id"])}{context(row["ending"], "ending", row["id"])}</div>' 
            +ending_details(row)+
            '<details class="evidence"><summary>Exact selected text, when recorded</summary>'
            f'<p dir="auto">{esc(row.get("selection_text", "Not recorded in this older report; see transcript.json."))}</p></details>'
            '<details class="evidence"><summary>Saved checks and detector evidence</summary>'
            f'<pre>{esc(json.dumps(details, ensure_ascii=False, indent=2))}</pre></details></article>')
    counts = [('accepted', sum(r['status'] in ('accepted', 'accepted_in_run') for r in rows), 'accepted / passed'),
              ('rejected', sum(r['status'] == 'rejected_text' for r in rows), 'text rejected'),
              ('rejected', sum(r['status'] == 'rejected_audio' for r in rows), 'audio blocked'),
              ('', len(rows), 'included decisions')]
    page = (ROOT/'diagnostic_view.html').read_text(encoding='utf-8')
    # One replacement pass prevents transcript text that resembles a marker from
    # being interpreted as template markup.
    substitutions = {'__COUNTS__': ''.join(f'<div class="{cls}"><strong>{count}</strong>{label}</div>' for cls, count, label in counts),
        '__NAVIGATION__': ''.join(navigation), '__DECISIONS__': ''.join(cards),
        '__COVERAGE__': esc(coverage.get('note', 'Both edges of every included decision appear here.'))}
    return re.sub('|'.join(map(re.escape, substitutions)), lambda match: substitutions[match.group()], page)


def create_bundle(project=None, system=None, client=None):
    """Best-effort components with explicit gaps; never queue a processing job."""
    project = copy.deepcopy(project or {})
    redact = Redactor(project)
    rows, coverage = decisions(project)
    manifest = {'format': 'acs-diagnostics-v1', 'app_version': APP_VERSION,
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'project_id': project.get('id'), 'revision': project.get('revision'),
        'run_id': project.get('selection_warning_run'), 'coverage': coverage, 'components': {},
        'audio': {'sample_rate': 16000, 'margin_seconds': AUDIO_MARGIN, 'samples': 0, 'bytes': 0},
        'read_only': True, 'fresh_model_inference': False, 'fresh_text_model_calls': 0,
        'alignment_replays': {'limit': 4, 'attempted': 0, 'bytes': 0}}
    manifest['runtime'] = {'python': platform.python_version(), 'platform': platform.platform()}
    manifest['selection_app_version'] = (project.get('selection_report') or {}).get('app_version')
    client = client if isinstance(client, dict) else {}
    manifest['browser'] = {name: client[name] for name in ('app_version', 'preview_mode', 'active_tab', 'unsaved_changes')
            if type(client.get(name)) is bool or isinstance(client.get(name), str) and len(client[name]) <= 100}
    output = io.BytesIO()
    total = 0
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        def add(name, payload, clean=True):
            nonlocal total
            if not isinstance(payload, bytes):
                payload = (redact.text(payload) if clean else payload).encode('utf-8')
            if total+len(payload) > MAX_BUNDLE_BYTES-1024**2:
                manifest['components'][name] = {'status': 'size_limit', 'bytes': len(payload)}
                return False
            archive.writestr(name, payload, compress_type=zipfile.ZIP_STORED if name.endswith('.flac') else zipfile.ZIP_DEFLATED)
            total += len(payload)
            manifest['components'][name] = {'status': 'included', 'bytes': len(payload)}
            return True
        def add_json(name, value):
            return add(name, json.dumps(redact.value(value), ensure_ascii=False, indent=2, allow_nan=False), clean=False)
        add_json('system.json', system or {})
        fields = ('id', 'name', 'revision', 'state', 'meta', 'settings', 'transcription_settings', 'imported', 'device', 'compute',
            'media_revision', 'exports', 'selection_structure', 'selection_run_structure', 'selection_layouts',
            'selection_warning_run', 'selection_trace_run', 'timing_review_candidates', 'warnings')
        add_json('project.json', {name: project[name] for name in fields if name in project})
        add_json('selection-report.json', project.get('selection_report') or {})
        segments = project.get('segments', [])
        add_json('transcript.json', segments)
        if segments:
            from media import srt_text
            add('transcript.srt', srt_text([(row['start'], row['end'], row['text']) for row in segments]))
        if project.get('id'):
            pid = identifier(project['id'])
            try:
                from selection_trace import create_bundle as saved_trace
                with zipfile.ZipFile(io.BytesIO(saved_trace(project))) as trace:
                    captured = json.loads(trace.read('selection-trace.json'))
                    if add_json('selection-trace.json', captured):
                        manifest['components']['selection-trace.json'].update(
                            captured_requests=len(captured.get('calls', [])), complete=captured.get('complete'),
                            limited=captured.get('limited'))
                        if captured.get('checked_recovery') is True:
                            manifest['components']['selection-trace.json']['checked_recovery'] = True
            except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, json.JSONDecodeError):
                manifest['components']['selection-trace.json'] = {'status': 'unavailable_or_stale'}
            jobs = []
            for path in (DATA/'jobs').glob('*.json'):
                try:
                    if path.stat().st_size > 512*1024:
                        continue
                    job = json.loads(path.read_text(encoding='utf-8'))
                    if job.get('project_id') == pid:
                        identifier(job.get('id'))
                        jobs.append(job)
                except (OSError, ValueError, TypeError, AttributeError):
                    continue
            # Job timestamps are Unix epochs, not bounded media clocks.
            # The media validator rejects every current epoch, silently
            # leaving filesystem order and omitting the latest run's log.
            latest=(project.get('selection_warning_run'),project.get('selection_trace_run'))
            def job_priority(job):
                created=job.get('created')
                epoch=created if type(created) in (int,float) and math.isfinite(created) and 0<=created<=1e12 else 0
                return job['id'] in latest,epoch
            jobs.sort(key=job_priority,reverse=True)
            add_json('jobs.json', jobs[:12])
            if len(jobs) > 12:
                manifest['older_jobs_omitted'] = len(jobs)-12
            for job in jobs[:12]:
                name = f'logs/job-{job["id"]}.log'
                try:
                    text, info = _tail(DATA/'logs'/(job['id']+'.log'))
                    add(name, text)
                    manifest['components'][name].update(info)
                except OSError:
                    manifest['components'][name] = {'status': 'unavailable'}
        for log_name in ('server.log', 'ollama-startup.log', 'ollama-startup.previous.log'):
            name = 'logs/'+log_name
            try:
                text, info = _tail(DATA/'logs'/log_name)
                add(name, text)
                manifest['components'][name].update(info)
            except OSError:
                manifest['components'][name] = {'status': 'unavailable'}
        meta, source = None, None
        if project.get('source'):
            try:
                from media import selection_source
                meta = selection_source(project)
                source = source_file(project['source'])
                if type(meta.get('audio_channels')) is not int or not 1 <= meta['audio_channels'] <= 8:
                    raise ValueError('Unsupported audio channels.')
                manifest['audio']['channels'] = meta['audio_channels']
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
                meta = None
        sample_cache = {}
        reserved_text = (len(json.dumps(redact.value(rows), ensure_ascii=False, indent=2).encode('utf-8'))+
                         len(review_page(redact.value(rows), coverage).encode('utf-8'))+1024**2)
        audio_budget = max(0, min(MAX_AUDIO_BYTES, MAX_BUNDLE_BYTES-total-reserved_text))
        budget_full = False
        started = time.monotonic()
        # Round-robin statuses: a large rejected set cannot crowd out accepted examples.
        groups = [[row for row in rows if row['status'] == status] for status in
                  ('accepted', 'manual', 'saved_needs_review', 'rejected_audio', 'rejected_text', 'accepted_in_run')]
        ordered = [group[index] for index in range(max(map(len, groups), default=0)) for group in groups if index < len(group)]
        with tempfile.TemporaryDirectory(prefix='acs-diagnostics-') as directory:
            for row in ordered:
                for edge_name in ('opening', 'ending'):
                    edge = row[edge_name]
                    a, b = max(0, edge['cut_clock']-AUDIO_MARGIN), min((project.get('meta') or {}).get('duration', 0), edge['cut_clock']+AUDIO_MARGIN)
                    cache_key = (a, b)
                    if cache_key in sample_cache:
                        edge['audio'] = dict(sample_cache[cache_key])
                        continue
                    audio = {'sample_start': a, 'sample_end': b, 'status': 'recording_unavailable_or_changed'}
                    if meta:
                        audio['status'] = 'size_limit' if budget_full or manifest['audio']['bytes'] >= audio_budget else 'sample_limit' if manifest['audio']['samples'] >= MAX_SAMPLES else 'time_limit' if time.monotonic()-started >= MAX_AUDIO_SECONDS else 'pending'
                    if audio['status'] == 'pending':
                        name = f'audio/edge-{manifest["audio"]["samples"]+1:04d}.flac'
                        destination = Path(directory)/Path(name).name
                        try:
                            _audio(source, destination, a, b, meta)
                            size = destination.stat().st_size
                            if manifest['audio']['bytes']+size > audio_budget:
                                audio['status'] = 'size_limit'
                                budget_full = True
                            elif add(name, destination.read_bytes()):
                                audio.update(status='included', file=name)
                                manifest['audio']['bytes'] += size
                                manifest['audio']['samples'] += 1
                            else:
                                audio['status'] = 'bundle_size_limit'
                        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
                            audio['status'] = 'decode_failed'
                        finally:
                            destination.unlink(missing_ok=True)
                    edge['audio'] = audio
                    sample_cache[cache_key] = dict(audio)
        manifest['audio']['edges_included'] = sum(row[e]['audio']['status'] == 'included' for row in rows for e in ('opening', 'ending'))
        manifest['audio']['edges_omitted'] = len(rows)*2-manifest['audio']['edges_included']
        # Retain the older cached-model frame diagnostic in this same pack.
        # These are new diagnostic readings, separate from the saved verdict.
        failed = [row for row in rows if row['status'] == 'rejected_audio' and
                  isinstance(row.get('alignment'), dict) and row['alignment'].get('edge') in ('opening', 'ending')]
        collector = None
        if meta and failed:
            try:
                from alignment_trace import TraceCollector
                collector = TraceCollector(project, source,
                    {**meta, 'duration': (project.get('meta') or {}).get('duration', meta['duration'])})
            except (ImportError, OSError, ValueError, RuntimeError):
                pass
        timing_samples = []
        for index, row in enumerate(failed):
            edge_name = row['alignment']['edge']
            if not collector or index >= 4:
                row[edge_name]['alignment_replay'] = {'status': 'unavailable' if not collector else 'sample_limit'}
                continue
            sample = {'edge': edge_name, 'file': f'check-{index+1:02d}.wav', 'checked_by_alignment': True,
                      'observation': row['alignment'].get('observation', {})}
            try:
                trace, files = collector.collect(sample)
                if trace.get('records'):
                    manifest['fresh_model_inference'] = True
                    manifest['alignment_replays']['attempted'] += 1
                for record in trace.get('records', []):
                    record['file'] = 'alignment/'+record['file']
                payload_size = sum(len(payload) for _, payload in files)
                if manifest['alignment_replays']['bytes']+payload_size > MAX_TRACE_BYTES:
                    trace = {'status': 'size_limit'}
                else:
                    for filename, payload in files:
                        if add('alignment/'+filename, payload):
                            manifest['alignment_replays']['bytes'] += len(payload)
                row[edge_name]['alignment_replay'] = trace
                audio = row[edge_name]['audio']
                timing_samples.append({'edge': edge_name, 'cut_clock': row[edge_name]['cut_clock'],
                    'file': audio.get('file', ''), 'sample_start': audio['sample_start'],
                    'sample_end': audio['sample_end'], 'model_trace': trace, 'checked_by_alignment': True})
            except (ImportError, OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
                row[edge_name]['alignment_replay'] = {'status': 'inspection_failed'}
        if timing_samples:
            add_json('timing-details.json', {'app_version': APP_VERSION, 'sample_rate': 16000,
                'audio_channels': meta['audio_channels'], 'samples': timing_samples})
        add_json('decisions.json', {'coverage': coverage, 'decisions': rows})
        add('START-HERE.html', review_page(redact.value(rows), coverage), clean=False)
        add('README.txt', 'Open START-HERE.html after extracting this ZIP. decisions.json contains both edges of every recorded decision.\n'
            'transcript.json and transcript.srt contain the full saved source. Whole cues crossing a cut are labelled separately.\n'
            'Audio files preserve original channels at 16 kHz in lossless FLAC. Subtract sample_start from cut_clock to find the cut.\n'
            'The manifest lists missing/stale data, legacy capture limits, log tails and any audio size/time limits.\n'
            'Saved clips and accepted-in-run proposals are distinct. Manual clips carry no automatic approval.\n'
            'The pack includes saved AI requests/replies when current. It makes no fresh text-model call or model download.\n'
            'For up to four checked failures, a locally cached Arabic aligner can make a new diagnostic reading and save replayable frames.\n'
            'alignment_replay is separate from the saved verdict. A matching diagnostic reading grants no clip approval.\n'
            'It includes saved state; unsaved browser changes are not applied. Local paths and tokens are redacted.\n'
            'Audio, source text and logs can contain private material. This download sends nothing and changes no project or export.\n')
        archive.writestr('manifest.json', json.dumps(redact.value(manifest), ensure_ascii=False, indent=2))
    return output.getvalue()
