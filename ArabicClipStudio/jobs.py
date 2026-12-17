"""Durable sequential work queue. Only one heavy process runs at a time."""
import os
import logging
import math
import signal
import shutil
import subprocess
import sys
import threading
import time
import uuid
from common import DATA, ROOT, atomic_json, read_json, identifier, load_project, save_project

LOGGER = logging.getLogger('studio')
ACTIVE = {'queued', 'running'}


def worker_failure(job, code):
    path = DATA/'logs'/(job['id']+'.log')
    display = str(code)
    if code < 0 or code > 255:
        display += f' (0x{code & 0xffffffff:08X})'
    message = f'Worker stopped with exit code {display}. Check {path}.'
    if job['kind'] == 'select':
        message += ' Rebuild suggestions to reuse the saved transcript. Existing clips were kept.'
    else:
        message += ' Saved progress and completed exports were kept.'
    try:
        with path.open('rb') as log:
            log.seek(max(0, path.stat().st_size-2400))
            tail = log.read().decode('utf-8', errors='replace').strip()
        if tail:
            message += '\n'+tail
    except OSError:
        pass
    return message


class JobQueue:
    def __init__(self):
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.stopping = False
        self.process = None
        self.active = None
        self._memory_jobs = {}
        for job in self.all():
            if job['state'] in ACTIVE:
                job.update({'state': 'interrupted', 'updated': time.time(),
                            'message': 'The app closed before this job finished. Saved transcript progress is available.'})
                self.save_status(job)
                self.recover_project(job)
                self.clean_temporary(job['project_id'])
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def save_status(self, job):
        try:
            atomic_json(DATA/'jobs'/(job['id']+'.json'), job)
        except OSError as exc:
            LOGGER.exception('Could not save job status %s', job['id'])
            displayed = dict(job)
            displayed['message'] += '\nThis status could not be saved: ' + str(exc)
            # A locked status file must not leave the interface permanently busy.
            # Keep the terminal state visible until the app closes.
            self._memory_jobs[job['id']] = displayed
        else:
            self._memory_jobs.pop(job['id'], None)

    def all(self):
        result = []
        with self.lock:
            for path in (DATA/'jobs').glob('*.json'):
                if path.name.startswith('storage-check-'):
                    continue
                try:
                    job = read_json(path)
                    if identifier(job['id']) != path.stem:
                        raise ValueError('Job filename does not match its identifier.')
                    identifier(job['project_id'])
                    if job['kind'] not in {'youtube', 'transcribe', 'select', 'render', 'preview', 'reviewed'} or job['state'] not in ACTIVE | {'done', 'error', 'cancelled', 'interrupted'}:
                        raise ValueError('Unknown job kind or state.')
                    if not math.isfinite(float(job['created'])) or not math.isfinite(float(job['updated'])):
                        raise ValueError('Invalid job timestamp.')
                    job['created'], job['updated'] = float(job['created']), float(job['updated'])
                    result.append(self._memory_jobs.get(job['id'], job))
                except OSError:
                    if path.stem in self._memory_jobs:
                        result.append(self._memory_jobs[path.stem])
                    else:
                        # A sharing/permission error does not imply damaged JSON.
                        # Report it and retry later rather than move a live job.
                        LOGGER.exception('Could not read job file %s', path)
                        raise
                except (ValueError, KeyError, TypeError):
                    LOGGER.exception('Unreadable job; preserving it in data/jobs/unreadable: %s', path)
                    quarantine = DATA/'jobs'/'unreadable'
                    quarantine.mkdir(exist_ok=True)
                    if path.exists():
                        path.replace(quarantine/(path.stem+'-'+uuid.uuid4().hex+'.json'))
        return sorted(result, key=lambda x: float(x['created']), reverse=True)

    def recent(self, limit=60):
        jobs = self.all()
        return [j for j in jobs if j['state'] in ACTIVE] + [j for j in jobs if j['state'] not in ACTIVE][:limit]

    def recover_project(self, job):
        if job['kind'] in {'youtube', 'transcribe', 'select'}:
            try:
                project = load_project(job['project_id'])
                complete = job['kind'] == 'select' or project.get('state') == 'selecting'
                project['state'] = ('ready' if complete else 'partial') if project.get('segments') else 'error'
                save_project(project)
            except FileNotFoundError:
                # A removed project has no recovery stage to restart.
                return
            except (OSError, ValueError, KeyError):
                LOGGER.exception('Could not recover project %s', job['project_id'])

    def clean_temporary(self, pid):
        export_dir = DATA/'exports'/pid
        if export_dir.is_dir():
            for temporary in export_dir.glob('render-*'):
                if temporary.is_dir():
                    shutil.rmtree(temporary, ignore_errors=True)
        (DATA/'previews'/(pid+'.partial.mp4')).unlink(missing_ok=True)
        shutil.rmtree(DATA/'downloads'/pid/'.partial', ignore_errors=True)

    def busy(self, pid):
        return any(j['project_id'] == pid and j['state'] in ACTIVE for j in self.all())

    def submit(self, pid, kind, **extra):
        with self.lock:
            if self.busy(pid):
                raise ValueError('This project already has a queued or running job.')
            jid = uuid.uuid4().hex
            job = {'id': jid, 'project_id': pid, 'kind': kind, 'state': 'queued', 'progress': 0,
                   'message': 'Waiting for the current job…', 'created': time.time(), 'updated': time.time(), **extra}
            atomic_json(DATA/'jobs'/(jid+'.json'), job)
            self.wake.set()
            return job

    def terminate(self):
        if self.process and self.process.poll() is None:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(self.process.pid), '/T', '/F'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name != 'nt':
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    self.process.kill()
                self.process.wait()

    def cancel(self, jid):
        with self.lock:
            path = DATA/'jobs'/(identifier(jid)+'.json')
            job = read_json(path)
            if job['state'] not in {'queued', 'running'}:
                return job
            if self.active == jid:
                self.terminate()
                self.release_selection_model(job)
            job = read_json(path)
            if job['state'] not in ACTIVE:
                return job
            job.update({'state': 'cancelled', 'message': 'Cancelled. Completed exports and saved transcript progress were kept.', 'updated': time.time()})
            self.save_status(job)
            # Only discarded working files are removed; finished exports stay intact.
            self.clean_temporary(job['project_id'])
            self.recover_project(job)
            return job

    def release_selection_model(self, job):
        if job.get('replay') or job['kind'] not in {'select', 'transcribe', 'youtube'}:
            return
        try:
            project = load_project(job['project_id'])
            if project.get('state') != 'selecting':
                return
            model = job.get('options', project.get('settings', {})).get('ollama')
            if model:
                from selection import request_ollama
                request_ollama('/api/generate', {'model': model, 'keep_alive': 0}, timeout=3)
        except (OSError, ValueError, KeyError, RuntimeError):
            LOGGER.warning('Could not release the cancelled selection model', exc_info=True)

    def loop(self):
        while not self.stopping:
            try:
                self.run_loop()
            except OSError:
                LOGGER.exception('Storage is unavailable; the queue will retry')
                self.wake.wait(1)
                self.wake.clear()

    def run_loop(self):
        while not self.stopping:
            with self.lock:
                pending = sorted((j for j in self.all() if j['state'] == 'queued'), key=lambda j:j['created'])
                if pending:
                    job = pending[0]
                    try:
                        load_project(job['project_id'])
                    except FileNotFoundError:
                        job.update({'state': 'cancelled', 'updated': time.time(),
                                    'message': 'The project was removed. This job will not restart.'})
                        self.save_status(job)
                        continue
                    self.active = job['id']
                    job.update({'state': 'running', 'message': 'Starting…'})
                    log = None
                    try:
                        atomic_json(DATA/'jobs'/(job['id']+'.json'), job)
                        log = (DATA/'logs'/(job['id']+'.log')).open('w', encoding='utf-8')
                        kwargs = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt' else {'start_new_session': True}
                        self.process = subprocess.Popen([sys.executable, '-u', str(ROOT/'worker.py'), job['id']], cwd=ROOT,
                                                        stdout=log, stderr=subprocess.STDOUT, **kwargs)
                    except Exception as exc:
                        job.update({'state': 'error', 'message': str(exc), 'updated': time.time()})
                        self.save_status(job)
                        self.recover_project(job)
                        self.process = None
                    finally:
                        if log is not None:
                            log.close()
                else:
                    self.active = None
                    self.process = None
            if self.process:
                code = self.process.wait()
                with self.lock:
                    path = DATA/'jobs'/(self.active+'.json')
                    final = self._memory_jobs.get(self.active) or read_json(path)
                    if final['state'] == 'running':
                        final.update({'state': 'error', 'updated': time.time(), 'message': worker_failure(final, code)})
                        self.save_status(final)
                        self.release_selection_model(final)
                        self.recover_project(final)
                        self.clean_temporary(final['project_id'])
                    self.active = None
                    self.process = None
            else:
                self.wake.wait(1)
                self.wake.clear()

    def close(self):
        self.stopping = True
        with self.lock:
            if self.active:
                self.cancel(self.active)
        self.wake.set()
        self.thread.join(timeout=6)
