"""Arabic Clip Studio: local browser application, bound to loopback only."""
import argparse
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit, quote
from common import (ROOT, DATA, APP_VERSION, MAX_CLIP_SECONDS, MEDIA_EXTENSIONS, atomic_json, identifier, initialise, load_project,
                    project_path, save_project, settings, export_settings, source_file, validate_clip, read_json,
                    invalidate_source_reviews)
from media import subtitle_events, srt_text, export_status
from selection import remember_removed
from jobs import JobQueue
from youtube import normalise_url, download_height
from projects import move_to_trash, restore_project, purge_project
from local_ai import prepare_ollama, LocalAIError

MAX_UPLOAD = 32 * 1024**3
TOKEN = secrets.token_urlsafe(32)
QUEUE = None
DIAGNOSTICS = None
DIAG_LOCK = threading.Lock()
SUMMARY_CACHE = {}
LOGGER = logging.getLogger('studio')
CLIENT_DISCONNECT = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)


def diagnostics():
    global DIAGNOSTICS
    with DIAG_LOCK:
        from diagnostics import inspect
        DIAGNOSTICS = inspect()
        return DIAGNOSTICS


def list_projects(deleted=False):
    result = []
    for path in (DATA/'projects').glob('*.json'):
        if path.name.startswith('storage-check-'):
            continue
        try:
            stamp = path.stat().st_mtime_ns
            cached = SUMMARY_CACHE.get(path.stem)
            if cached and cached[0] == stamp:
                if bool(cached[1].get('deleted_at')) == deleted:
                    result.append(cached[1])
                continue
            p = load_project(path.stem, include_deleted=True)
            summary = {'id': p['id'], 'name': p['name'], 'state': p.get('state', 'ready'),
                       'clips': len(p.get('clips', [])), 'updated': p.get('updated', path.stat().st_mtime),
                       'deleted_at': p.get('deleted_at')}
            SUMMARY_CACHE[path.stem] = (stamp, summary)
            if bool(p.get('deleted_at')) == deleted:
                result.append(summary)
        except (ValueError, OSError, KeyError):
            LOGGER.exception('Unreadable project %s', path)
    return sorted(result, key=lambda p:p['updated'], reverse=True)


def present_project(project):
    from passages import focus_conflict, question_anchor, question_turn_end
    from timing import aligned_source_coverage, valid_caption_timing
    from media import clip_subtitle_events
    from clip_layout import units_for_clip
    from passage_quality import SourceScreen
    import whole_source_edges
    segments = project.get('segments', [])
    from source_outro import clock, flag
    cutoff=clock(segments,(project.get('meta') or {}).get('duration'),include_session_close=True)
    layout_cache = {}
    source_screens = {}
    clips = []
    for clip in project.get('clips', []):
        if valid_caption_timing(clip, segments):
            clip = {**clip, 'caption_events': clip_subtitle_events(segments, clip)}
        else:
            clip = {k: v for k, v in clip.items() if k != 'caption_events'}
        flag(clip,cutoff,include_session_close=True)
        try:
            units = units_for_clip(project, clip, layout_cache)
        except (ValueError, TypeError, KeyError, IndexError):
            clips.append({**clip, 'context_reviewed': False, 'single_point_reviewed': False,
                          'cut_audited': False, 'boundary_reviewed': False, 'audio_edges_checked': False,
                          'needs_context': True, 'timing_review': True, 'focus_conflict': False})
            continue
        problem = whole_source_edges.review_problem(clip,units,question_boundaries=True)
        if (problem is None and clip.get('method') == 'ollama' and not clip.get('user_edited') and
                clip.get('boundary_review_method') == 'whole_source_read_v1' and
                (span := whole_source_edges.source_span(clip,units))):
            key = id(units)
            if key not in source_screens:
                source_screens[key] = SourceScreen(units, connected=True)
            problem = source_screens[key].inspect(*span)
        if problem:
            whole_source_edges.flag(clip,problem)
            clips.append({**clip,'focus_conflict':False})
            continue
        if whole_source_edges.verified_coverage(clip,units,segments,(project.get('meta') or {}).get('duration',0)):
            clips.append({**clip,'focus_conflict':False})
            continue
        conflict = focus_conflict(clip, units)
        if aligned_source_coverage(clip,units):
            clips.append({**clip,'focus_conflict':conflict})
            continue
        first = next((i for i, u in enumerate(units) if u['end'] > clip['start']+.002), None)
        owner = question_anchor(units, first) if first is not None else None
        question_start = units[owner]['start'] if owner is not None and units[owner]['start'] < clip['start']-.002 else None
        last = question_turn_end(units, owner) if owner is not None else None
        answer_end = (units[last]['end'] if last is not None and
                      (clip['end'] < units[last]['end']-.002 or
                       last+1 < len(units) and clip['end'] > units[last+1]['start']+.002) else None)
        flags = {'context_reviewed': False, 'single_point_reviewed': False, 'cut_audited': False,
                 'boundary_reviewed': False, 'needs_context': True} if conflict or question_start is not None or answer_end is not None else {}
        clips.append({**clip, **flags, 'focus_conflict': conflict,
                      **({'question_start': question_start} if question_start is not None else {}),
                      **({'answer_end': answer_end} if answer_end is not None else {})})
    report = project.get('selection_report')
    if (isinstance(report, dict) and project.get('selection_trace_run') and
            (type(report.get('audio_rejected')) is int and report['audio_rejected'] > 0 or
             report.get('outcome') == 'selection_failed')):
        from selection_replay import Replay
        retry_mode = Replay.retry_mode(project)
        project = {**project, 'selection_report': {**report, 'saved_audio_retry_available': retry_mode is not None,
            'saved_audio_retry_recovers_checked': retry_mode == 'recover_checked'}}
    review_ids = {clip['id'] for clip in clips if clip.get('boundary_review_failure')}
    return {**project, 'clips': clips, 'exports': [{**record, 'status': export_status(project, record),
                                  'cut_needs_review':record.get('clip_id') in review_ids}
                                 for record in project.get('exports', [])]}


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def setup(self):
        super().setup()
        self.connection.settimeout(120)

    def handle(self):
        try:
            super().handle()
        except CLIENT_DISCONNECT:
            self.close_connection = True

    def finish(self):
        try:
            super().finish()
        except CLIENT_DISCONNECT:
            pass

    def handle_one_request(self):
        self.response_started = False
        super().handle_one_request()

    def log_message(self, fmt, *args):
        LOGGER.info(fmt, *args)

    def end_headers(self):
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Cache-Control', 'no-store')
        self.response_started = True
        super().end_headers()

    def request_error(self, message, status):
        self.close_connection = True
        if not self.response_started:
            self.respond({'error': message}, status)

    def respond(self, body, status=200, mime='application/json; charset=utf-8', download=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        elif isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        if download:
            self.send_header('Content-Disposition', "attachment; filename*=UTF-8''"+quote(download))
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def trusted_host(self):
        host = self.headers.get('Host', '')
        port = self.server.server_port
        return host in {f'127.0.0.1:{port}', f'localhost:{port}'}

    def body(self):
        if self.headers.get_content_type() != 'application/json':
            raise ValueError('Expected a JSON request.')
        size = int(self.headers.get('Content-Length', 0))
        if not 0 < size <= 20*1024*1024:
            raise ValueError('Request body is empty or too large.')
        value = json.loads(self.rfile.read(size))
        if not isinstance(value, dict):
            raise ValueError('Expected an object.')
        return value

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        try:
            if not self.trusted_host():
                return self.respond({'error': 'Use the local app address.'}, 403)
            route = urlsplit(self.path).path
            if route == '/':
                page = (ROOT/'index.html').read_text(encoding='utf-8').replace('__TOKEN__', TOKEN)
                self.respond(page, mime='text/html; charset=utf-8')
            elif route in {'/studio.js', '/style.css'}:
                self.respond((ROOT/route[1:]).read_bytes(), mime='text/javascript; charset=utf-8' if route.endswith('.js') else 'text/css; charset=utf-8')
            elif route in {'/favicon.ico', '/favicon.png'}:
                self.respond((ROOT/route[1:]).read_bytes(), mime='image/png' if route.endswith('.png') else 'image/x-icon')
            elif route == '/api/state':
                projects = list_projects()
                visible = {p['id'] for p in projects}
                self.respond({'app_version':APP_VERSION,'projects': projects, 'jobs': [j for j in QUEUE.recent() if j['project_id'] in visible]})
            elif route == '/api/trash':
                self.respond({'projects': list_projects(deleted=True)})
            elif route == '/api/diagnostics':
                self.respond(DIAGNOSTICS or diagnostics())
            elif route.startswith('/api/project/'):
                project = load_project(route.rsplit('/', 1)[-1])
                project['busy'] = QUEUE.busy(project['id'])
                self.respond(present_project(project))
            elif route.startswith('/selection-trace/'):
                from selection_trace import create_bundle
                pid=identifier(route.rsplit('/',1)[-1])
                if QUEUE.busy(pid):
                    raise ValueError('Finish this project\'s job before downloading its selection trace.')
                project=load_project(pid)
                self.respond(create_bundle(project),mime='application/zip',download='ArabicClipStudio_SelectionTrace.zip')
            elif route.startswith('/media/'):
                pid = identifier(route.rsplit('/', 1)[-1])
                project = load_project(pid)
                preview = DATA/'previews'/(pid+'.mp4')
                if not project.get('source'):
                    raise FileNotFoundError('The YouTube recording is not downloaded yet.')
                self.send_file(preview if project.get('preview') and preview.is_file() else Path(project['source']))
            elif route.startswith('/export/'):
                _, _, pid, filename = route.split('/')
                pid = identifier(pid)
                eid, extension = filename.rsplit('.', 1)
                identifier(eid)
                if extension not in {'mp4', 'ass', 'srt'}:
                    raise ValueError('Unsupported export format.')
                project = load_project(pid)
                record = next((e for e in project.get('exports', []) if e['id'] == eid), None)
                if not record:
                    raise FileNotFoundError('Export not found.')
                title = re.sub(r'[\\/:*?"<>|\x00-\x1f]', '', record['title'])[:80] or 'clip'
                self.send_file(DATA/'exports'/pid/filename, title+'.'+extension)
            elif route.startswith('/transcript/'):
                pid = identifier(route.rsplit('/', 1)[-1])
                project = load_project(pid)
                transcript = srt_text(subtitle_events(project['segments'], 0, project.get('meta', {}).get('duration', 0)))
                self.respond(transcript, mime='application/x-subrip; charset=utf-8', download='transcript.srt')
            else:
                self.respond({'error': 'Not found.'}, 404)
        except CLIENT_DISCONNECT:
            self.close_connection = True
        except FileNotFoundError as exc:
            self.request_error(str(exc), 404)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            self.request_error(str(exc), 400)
        except Exception:
            LOGGER.exception('Request failed')
            self.request_error('The request failed. Check data/logs/server.log.', 500)

    def send_file(self, path, download=None):
        if not path.is_file():
            raise FileNotFoundError('The file is no longer at its saved location.')
        # Open before sending headers: a moved or locked file can still get a
        # normal error response, rather than a second response inside a video.
        with path.open('rb') as src:
            self.stream_file(path, src, os.fstat(src.fileno()).st_size, download)

    def stream_file(self, path, src, size, download):
        start, end, partial = 0, size-1, False
        requested = self.headers.get('Range') if self.command == 'GET' else None
        if requested and not requested.startswith('bytes='):
            requested = None
        if requested:
            match = re.fullmatch(r'bytes=(\d*)-(\d*)', requested)
            if not match or not any(match.groups()):
                return self.unsatisfied_range(size)
            a, b = match.groups()
            if a:
                start = int(a)
                end = min(size-1, int(b)) if b else size-1
            else:
                start = max(0, size-int(b))
            if start > end or start >= size:
                return self.unsatisfied_range(size)
            partial = True
        self.send_response(206 if partial else 200)
        mime = {'.srt': 'application/x-subrip', '.ass': 'text/plain; charset=utf-8', '.mkv': 'video/x-matroska'}.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
        self.send_header('Content-Type', mime)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(max(0, end-start+1)))
        if partial:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        if download:
            self.send_header('Content-Disposition', "attachment; filename*=UTF-8''"+quote(download))
        self.end_headers()
        if self.command == 'HEAD':
            return
        src.seek(start)
        left = end-start+1
        while left > 0:
            chunk = src.read(min(1024*1024, left))
            if not chunk:
                self.close_connection = True
                break
            self.wfile.write(chunk)
            left -= len(chunk)

    def unsatisfied_range(self, size):
        self.send_response(416)
        self.send_header('Content-Range', f'bytes */{size}')
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_POST(self):
        try:
            if not self.trusted_host() or not secrets.compare_digest(self.headers.get('X-Studio-Token', ''), TOKEN):
                self.close_connection = True
                return self.respond({'error': 'Reload the app page before trying again.'}, 403)
            origin = self.headers.get('Origin')
            if origin and origin not in {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}:
                self.close_connection = True
                return self.respond({'error': 'Request origin rejected.'}, 403)
            route = urlsplit(self.path).path
            if route == '/api/upload':
                return self.upload()
            raw = self.body()
            if route == '/api/diagnostic-bundle' or route.startswith('/api/diagnostic-bundle/'):
                project = None
                if route != '/api/diagnostic-bundle':
                    pid = identifier(route.rsplit('/', 1)[-1])
                    with QUEUE.lock:
                        project = load_project(pid)
                        if QUEUE.busy(pid):
                            raise ValueError('Wait for this project to finish processing before downloading diagnostics.')
                        if type(raw.get('revision')) is not int or raw['revision'] != project['revision']:
                            raise ValueError('Reload the project before downloading diagnostics.')
                if project is not None:
                    project = present_project(project)
                from diagnostic_bundle import create_bundle
                return self.respond(create_bundle(project, system=DIAGNOSTICS or diagnostics(), client=raw.get('client')),
                    mime='application/zip', download='ArabicClipStudio_Diagnostics.zip')
            if route.startswith('/api/timing-diagnostics/'):
                pid = identifier(route.rsplit('/', 1)[-1])
                with QUEUE.lock:
                    project = load_project(pid)
                    if QUEUE.busy(pid):
                        raise ValueError('Wait for processing to finish before downloading timing samples.')
                    if type(raw.get('revision')) is not int or raw['revision'] != project['revision']:
                        raise ValueError('Reload the project before downloading timing samples.')
                from timing_diagnostics import create_bundle
                return self.respond(create_bundle(project), mime='application/zip', download='ArabicClipStudio_TimingSamples.zip')
            if route.startswith('/api/reviewed-clips/'):
                from reviewed_plan import checked_project
                from recording_identity import assert_source_unchanged
                pid=identifier(route.rsplit('/',1)[-1])
                with QUEUE.lock:
                    snapshot=load_project(pid)
                    if QUEUE.busy(pid):
                        raise ValueError('Finish or cancel processing before importing reviewed clips.')
                    if type(raw.get('revision')) is not int or raw['revision']!=snapshot['revision']:
                        return self.respond({'error':'This project changed. Reopen it before importing.'},409)
                # The short media checks do not hold the queue lock. Recheck
                # both the revision and recording before the atomic save.
                updated,result=checked_project(snapshot,raw.get('plan'))
                with QUEUE.lock:
                    latest=load_project(pid)
                    if QUEUE.busy(pid) or latest['revision']!=snapshot['revision']:
                        return self.respond({'error':'This project changed during the checks. Reopen it and import again.'},409)
                    assert_source_unchanged(latest)
                    if result['added'] or result['refreshed']:
                        save_project(updated)
                return self.respond(result)
            with QUEUE.lock:
                if route == '/api/local-ai':
                    model = settings({'ollama': raw.get('model', '')})['ollama']
                    try:
                        names = prepare_ollama(model)
                    except LocalAIError as exc:
                        return self.respond({'error': str(exc)}, 503)
                    self.respond({'ollama_models': names})
                elif route == '/api/create':
                    opts = settings(raw.get('settings'))
                    pid = uuid.uuid4().hex
                    url = normalise_url(raw['url']) if raw.get('url') else ''
                    if url and raw.get('path'):
                        raise ValueError('Choose either a YouTube link or a local recording.')
                    path = None if url else source_file(raw.get('path'))
                    project = {'id': pid, 'name': str(raw.get('name') or (path.name if path else 'YouTube recording'))[:180],
                               'source': str(path) if path else '',
                               'settings': opts, 'segments': [], 'clips': [], 'exports': [], 'state': 'queued', 'revision': 0}
                    if url:
                        project.update({'youtube_url': url, 'youtube_height': download_height(raw.get('download_height', 1080)),
                                        'name_from_youtube': not bool(raw.get('name'))})
                    if raw.get('srt'):
                        from media import probe, parse_srt
                        text = str(raw['srt'])
                        if len(text.encode('utf-8')) > 10 * 1024**2:
                            raise ValueError('The SRT file is too large.')
                        if url:
                            parse_srt(text, 86400)
                            project['pending_srt'] = text
                        else:
                            project['meta'] = probe(path)
                            project['segments'] = parse_srt(text, project['meta']['duration'])
                            project['device'] = 'imported SRT'
                            project['imported'] = True
                    save_project(project)
                    job = QUEUE.submit(pid, 'youtube' if url else 'select' if project.get('imported') else 'transcribe')
                    self.respond({'project': project, 'job': job})
                elif route.startswith('/api/open-timing-review/'):
                    from passages import transcript_key
                    pid = identifier(route.rsplit('/', 1)[-1])
                    if QUEUE.busy(pid):
                        raise ValueError('Finish or cancel this project’s job before opening a passage.')
                    p = load_project(pid)
                    if raw.get('revision') != p.get('revision'):
                        return self.respond({'error':'This project changed. Reopen it before reviewing.'},409)
                    if p.get('timing_review_key') != transcript_key(p['segments'],p['meta']['duration']):
                        raise ValueError('The transcript changed since these passages were reviewed. Rebuild suggestions first.')
                    candidates = p.get('timing_review_candidates',[])
                    candidate = next((c for c in candidates if c['id']==raw.get('candidate_id')),None)
                    if candidate is None:
                        raise ValueError('Choose an available timing-review passage.')
                    if len(p.get('clips',[])) >= 100:
                        raise ValueError('This project has 100 clips. Remove a clip before opening another passage.')
                    if any(c['id']==candidate['id'] for c in p.get('clips',[])):
                        raise ValueError('This passage is already in the clip list. Reopen the project.')
                    # Only saved candidates can be opened. No client-supplied
                    # times, titles or approval flags are accepted here.
                    clip = validate_clip(candidate,p['meta']['duration'])
                    clip.update(id=candidate['id'],method='manual',user_edited=True,from_timing_review=True,
                                selected=False,context_reviewed=False,single_point_reviewed=False,
                                cut_audited=False,boundary_reviewed=False,audio_edges_checked=False,
                                needs_context=True,timing_review=True,reason=candidate.get('reason',''))
                    p.setdefault('clips',[]).append(clip)
                    p['timing_review_candidates'] = [c for c in candidates if c['id']!=candidate['id']]
                    save_project(p)
                    self.respond({'clip_id':clip['id'],'clip':clip,'revision':p['revision'],'updated':p['updated']})
                elif route.startswith('/api/repair-cut/'):
                    from passages import repair_question_anchor, question_turn_end, passage_choice, make_clip
                    from media import refine_audio_edges
                    from clip_layout import units_for_clip
                    pid = identifier(route.rsplit('/', 1)[-1])
                    if QUEUE.busy(pid):
                        raise ValueError('Finish or cancel this project’s job before repairing a passage.')
                    p = load_project(pid)
                    if raw.get('revision') != p.get('revision'):
                        return self.respond({'error': 'This project changed. Reopen it before repairing.'}, 409)
                    clip = next((c for c in p.get('clips', []) if c['id'] == raw.get('clip_id')), None)
                    if clip is None:
                        raise ValueError('Choose an existing clip.')
                    from recording_identity import assert_source_unchanged
                    assert_source_unchanged(p)
                    units = units_for_clip(p, clip)
                    owner = repair_question_anchor(units, clip)
                    last = question_turn_end(units, owner) if owner is not None else None
                    choice = passage_choice(units, owner, last, 0, MAX_CLIP_SECONDS) if last is not None else None
                    if choice is None:
                        raise ValueError('A complete single question and answer could not be identified safely. Use the audio and nearby words to trim manually.')
                    try:
                        draft = make_clip(units, choice, p['meta']['duration'], MAX_CLIP_SECONDS)
                        proposal = refine_audio_edges(p['source'], units, draft, MAX_CLIP_SECONDS)
                    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                        raise ValueError('The cut could not be repaired safely: '+str(exc)[:350]) from exc
                    self.respond({'clip_id': clip['id'], 'revision': p['revision'],
                                  'start': proposal['start'], 'end': proposal['end']})
                elif route.startswith('/api/save/'):
                    pid = identifier(route.rsplit('/', 1)[-1])
                    if QUEUE.busy(pid):
                        raise ValueError('Wait for this project’s current job or cancel it before editing.')
                    p = load_project(pid)
                    if raw.get('revision') != p.get('revision'):
                        return self.respond({'error': 'This project changed in another window. Reopen it before saving.'}, 409)
                    edited = raw.get('segments', [])
                    if len(edited) != len(p['segments']):
                        raise ValueError('Transcript length changed; reopen the project.')
                    transcript_changed = False
                    for old, change in zip(p['segments'], edited):
                        text = str(change['text']).strip()
                        if len(text) > 6000:
                            raise ValueError('A transcript entry is too long.')
                        transcript_changed = transcript_changed or text != old['text']
                        old['text'] = text
                    if not isinstance(raw.get('clips'), list) or len(raw['clips']) > 100:
                        raise ValueError('A project supports up to 100 clips.')
                    old = {c['id']: c for c in p.get('clips', [])}
                    clips = [validate_clip(c, p['meta']['duration'], old.get(c.get('id'))) for c in raw['clips']]
                    if len({c['id'] for c in clips}) != len(clips):
                        raise ValueError('Duplicate clip identifiers.')
                    p['dismissed_suggestions'] = remember_removed(p, clips)
                    p['clips'] = clips
                    if transcript_changed:
                        invalidate_source_reviews(p)
                    from clip_layout import prune_layouts
                    prune_layouts(p)
                    save_project(p)
                    self.respond(present_project(p))
                elif route.startswith('/api/job/'):
                    pid = identifier(route.rsplit('/', 1)[-1])
                    p = load_project(pid)
                    kind = raw.get('kind')
                    if kind == 'render':
                        ids = raw.get('clip_ids', [])
                        available = {c['id'] for c in p.get('clips', [])}
                        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)) or not set(ids) <= available:
                            raise ValueError('Choose existing clips to render.')
                        self.respond(QUEUE.submit(pid, kind, clip_ids=ids, options=export_settings(raw.get('options'))))
                    elif kind == 'reviewed':
                        from reviewed_plan import source_choices
                        if type(raw.get('revision')) is not int or raw['revision']!=p['revision']:
                            return self.respond({'error':'This project changed. Reopen it before importing.'},409)
                        source_file(p.get('source',''))
                        plan=raw.get('plan')
                        source_choices(p,plan)
                        self.respond(QUEUE.submit(pid,kind,plan=plan,revision=p['revision']))
                    elif kind == 'select':
                        if not p.get('segments'):
                            raise ValueError('No transcript is available yet.')
                        if type(raw.get('rebuild', False)) is not bool:
                            raise ValueError('Rebuild should be true or false.')
                        if type(raw.get('replay', False)) is not bool:
                            raise ValueError('Saved audio retry should be true or false.')
                        if not raw.get('rebuild') and len(p.get('clips', [])) >= 100:
                            raise ValueError('This project has 100 clips. Remove a clip before requesting more suggestions.')
                        source_file(p.get('source', ''))
                        if raw.get('replay'):
                            from selection_replay import Replay
                            if raw.get('rebuild'):
                                raise ValueError('Retry saved audio checks keeps existing clips. Choose one action.')
                            if type(raw.get('revision')) is not int or raw['revision'] != p.get('revision'):
                                return self.respond({'error':'This project changed. Reopen it before retrying audio.'},409)
                            saved = Replay.load(p, recover_checked=True)
                            self.respond(QUEUE.submit(pid, kind, options=saved.options, rebuild=False,
                                                      replay=True, replay_source_run=saved.data['job_id'],
                                                      replay_recover_checked=bool(saved.recovery_targets)))
                        else:
                            self.respond(QUEUE.submit(pid, kind, options=settings(raw.get('options', p['settings'])),
                                                      rebuild=raw.get('rebuild', False)))
                    elif kind == 'preview':
                        source_file(p.get('source'))
                        self.respond(QUEUE.submit(pid, kind))
                    elif kind == 'youtube':
                        if not p.get('youtube_url') or p.get('segments'):
                            raise ValueError('Only unfinished YouTube imports can be retried.')
                        normalise_url(p['youtube_url'])
                        retry_options = ({'options': settings(raw['options'])} if 'options' in raw else {})
                        self.respond(QUEUE.submit(pid, kind, **retry_options))
                    elif kind == 'transcribe':
                        if type(raw.get('restart', False)) is not bool:
                            raise ValueError('Restart should be true or false.')
                        if p.get('imported'):
                            raise ValueError('This project uses imported subtitles. Create a new project to recognise its audio.')
                        if p.get('pending_srt'):
                            raise ValueError('Retry the YouTube import to finish importing your subtitles.')
                        source_file(p.get('source'))
                        if p.get('segments') and p.get('state') not in {'partial', 'error'} and not raw.get('restart'):
                            raise ValueError('This recording already has a transcript.')
                        transcription_options = ({'options': settings(raw['options'])}
                                                 if 'options' in raw else {})
                        if raw.get('restart'):
                            transcription_options['rebuild'] = True
                        self.respond(QUEUE.submit(pid, kind, **transcription_options))
                    else:
                        raise ValueError('Unknown task.')
                elif route.startswith('/api/cancel/'):
                    self.respond(QUEUE.cancel(route.rsplit('/', 1)[-1]))
                elif route.startswith('/api/trash/'):
                    pid = identifier(route.rsplit('/', 1)[-1])
                    move_to_trash(QUEUE, pid)
                    SUMMARY_CACHE.pop(pid, None)
                    self.respond({'id': pid})
                elif route.startswith('/api/restore/'):
                    pid = identifier(route.rsplit('/', 1)[-1])
                    self.respond(present_project(restore_project(pid)))
                    SUMMARY_CACHE.pop(pid, None)
                elif route.startswith('/api/purge/'):
                    pid = identifier(route.rsplit('/', 1)[-1])
                    if raw.get('confirm') != pid:
                        raise ValueError('Confirm the project before deleting its files.')
                    self.respond(purge_project(QUEUE, pid))
                    SUMMARY_CACHE.pop(pid, None)
                elif route.startswith('/api/rename/'):
                    pid = identifier(route.rsplit('/', 1)[-1])
                    p = load_project(pid)
                    if QUEUE.busy(pid):
                        raise ValueError('Finish or cancel this project’s job before renaming it.')
                    if raw.get('revision') != p['revision']:
                        return self.respond({'error': 'This project changed. Reopen it before renaming.'}, 409)
                    name = raw.get('name')
                    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 180:
                        raise ValueError('Enter a project name between 1 and 180 characters.')
                    p['name'] = name.strip()
                    p['name_from_youtube'] = False
                    save_project(p)
                    self.respond(present_project(p))
                elif route == '/api/diagnostics':
                    self.respond(diagnostics())
                elif route.startswith('/api/relink/'):
                    pid = identifier(route.rsplit('/', 1)[-1])
                    if QUEUE.busy(pid):
                        raise ValueError('Cancel or finish this project’s job before changing its recording.')
                    p = load_project(pid)
                    path = source_file(raw.get('path'))
                    from media import probe
                    meta = probe(path)
                    if p.get('meta') and abs(meta['duration'] - p['meta']['duration']) > .5:
                        raise ValueError('The replacement recording has a different duration.')
                    if any(s['end'] > meta['duration'] for s in p.get('segments', [])) or any(c['end'] > meta['duration'] for c in p.get('clips', [])):
                        raise ValueError('The replacement ends before saved speech or a clip. Choose the complete original recording.')
                    p['source'] = str(path)
                    p['meta'] = meta
                    p['preview'] = False
                    p['media_revision'] = int(p.get('media_revision', 0)) + 1
                    invalidate_source_reviews(p)
                    save_project(p)
                    self.respond(present_project(p))
                else:
                    self.respond({'error': 'Not found.'}, 404)
        except CLIENT_DISCONNECT:
            self.close_connection = True
        except FileNotFoundError as exc:
            self.request_error(str(exc), 404)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.request_error(str(exc), 400)
        except OSError as exc:
            LOGGER.exception('Action could not update app files')
            if urlsplit(self.path).path.startswith('/api/purge/'):
                self.request_error('Some app files could not be deleted. The project is still in Trash. '
                                   'Close any playing videos or open exports and try again. '+str(exc), 500)
            else:
                self.request_error('The app could not update its files. '+str(exc), 500)
        except Exception:
            LOGGER.exception('Action failed')
            self.request_error('The action failed. Check data/logs/server.log.', 500)

    def upload(self):
        size = int(self.headers.get('Content-Length', 0))
        if not 0 < size <= MAX_UPLOAD:
            self.close_connection = True
            raise ValueError('Choose a file smaller than 32 GB, or use its local path.')
        if shutil.disk_usage(DATA).free < size + 512*1024*1024:
            self.close_connection = True
            raise ValueError('There is not enough free disk space for this upload.')
        name = Path(unquote(self.headers.get('X-Filename', 'recording.mp4')).replace('\\', '/')).name
        extension = Path(name).suffix.lower()
        if extension not in MEDIA_EXTENSIONS:
            self.close_connection = True
            raise ValueError('Unsupported recording format.')
        path = DATA/'uploads'/(uuid.uuid4().hex + extension)
        try:
            self.connection.settimeout(120)
            with path.open('wb') as out:
                left = size
                while left:
                    chunk = self.rfile.read(min(left, 1024*1024))
                    if not chunk:
                        raise ValueError('The upload stopped early.')
                    out.write(chunk)
                    left -= len(chunk)
            self.respond({'path': str(path), 'name': name})
        except Exception:
            path.unlink(missing_ok=True)
            raise


def startup_local_ai():
    """Start the installed service without delaying the page or loading a model."""
    try:
        names = prepare_ollama(progress=lambda message, *_: LOGGER.info('%s', message))
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.warning('Ollama startup: %s', exc)
        print('Ollama could not start automatically: '+str(exc)+
              ' The editor is still available.', flush=True)
        return False
    LOGGER.info('Ollama ready at startup; %d installed models', len(names))
    print(f'Ollama ready: {len(names)} installed model(s).', flush=True)
    return True


def main():
    global QUEUE
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    initialise()
    # Prevent two app processes from writing the same queue and project folder.
    instance_lock = (DATA/'studio.lock').open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            if instance_lock.tell() == 0:
                instance_lock.write(b'0')
                instance_lock.flush()
            instance_lock.seek(0)
            msvcrt.locking(instance_lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(instance_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('Arabic Clip Studio is already using this data folder. If you have updated, let processing finish, stop the other app terminal with Ctrl+C, then start again.')
        instance_lock.close()
        return
    logging.basicConfig(filename=DATA/'logs'/'server.log', level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s', encoding='utf-8')
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    except OSError:
        print(f'Port {args.port} is in use. Close the other app window or run with --port 8766.')
        return
    QUEUE = JobQueue()
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'Arabic Clip Studio {APP_VERSION} · '+url, flush=True)
    print('Keep this terminal open. Press Ctrl+C to stop.', flush=True)
    threading.Thread(target=startup_local_ai, name='ollama-startup', daemon=True).start()
    if not args.no_browser:
        threading.Timer(.7, lambda:webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        QUEUE.close()
        server.server_close()
        instance_lock.close()


def start():
    if os.name == 'nt':
        try:
            from repair_storage import prepare_startup
            repaired = prepare_startup(report=lambda message: print(message, flush=True))
            if repaired:
                # Fresh imports resolve the committed data-folder setting in
                # every module and worker; no stale module-level DATA paths.
                return os.execv(sys.executable, [sys.executable, *sys.argv])
        except (OSError, ValueError, RuntimeError) as exc:
            print('The app could not repair saving: '+str(exc), flush=True)
            raise SystemExit(1)
    return main()


if __name__ == '__main__':
    start()
