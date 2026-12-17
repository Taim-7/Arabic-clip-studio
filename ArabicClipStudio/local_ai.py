"""Recover an installed local service without changing or downloading models."""
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import urllib.error
import re
from common import DATA

_START_LOCK = threading.Lock()


class LocalAIError(ConnectionError):
    pass


def refused(exc):
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return (isinstance(reason, ConnectionRefusedError) or
            getattr(reason, 'errno', None) == errno.ECONNREFUSED or
            getattr(reason, 'winerror', None) == 10061)


def connection_message(exc):
    if isinstance(exc, LocalAIError):
        return str(exc)
    if refused(exc):
        return ('Local AI is not listening. Open Ollama, or use Check / start local AI in System check. '
                'Then Rebuild suggestions; the saved transcript can be reused.')
    return ('Local AI did not respond. Check that Ollama is running and inspect its server log, '
            'then Rebuild suggestions. The saved transcript can be reused. '+str(exc)[:250])


def runtime_version(request):
    try:
        info = request('/api/version', timeout=2)
        value = info.get('version') if isinstance(info, dict) else None
        return value[:80] if isinstance(value, str) else ''
    except (OSError, ValueError, RuntimeError):
        return ''


def check_mapping_runtime(model, request):
    version = runtime_version(request)
    numbers = re.match(r'^(\d+)\.(\d+)\.(\d+)(?:$|[-+])', version)
    if model.lower().startswith('qwen3.5') and numbers and tuple(map(int, numbers.groups())) < (0, 32, 0):
        raise LocalAIError('This Ollama version can ignore Qwen3.5 output constraints when thinking is off. '
                           'Update Ollama to 0.32.0 or newer, reopen it, then Rebuild suggestions. '
                           'The installed model, transcript and existing clips were kept.')
    return version


def executable():
    found = shutil.which('ollama')
    if found:
        return found
    profile = os.environ.get('LOCALAPPDATA')
    if profile:
        candidate = Path(profile)/'Programs'/'Ollama'/'ollama.exe'
        if candidate.is_file():
            return str(candidate)
    return None


def _process_options():
    return {'creationflags': 0x8 | 0x200} if os.name == 'nt' else {'start_new_session': True}


@contextmanager
def _service_start_lock(deadline):
    # The editor and job worker are separate processes. Thread locks alone
    # cannot keep them from launching two servers while health is still down.
    with (DATA/'ollama-startup.lock').open('a+b') as lock:
        while True:
            try:
                if os.name == 'nt':
                    import msvcrt
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise LocalAIError('Another app process is already starting local AI. '
                                       'Wait for startup, then try again.') from exc
                time.sleep(.1)
        try:
            yield
        finally:
            if os.name == 'nt':
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def _start_installed(exe, request, progress, wait_seconds):
    deadline = time.monotonic()+wait_seconds
    with _service_start_lock(deadline):
        # Another process may have finished startup while we waited.
        try:
            return request('/api/tags', timeout=2)
        except (OSError, urllib.error.URLError) as exc:
            if not refused(exc):
                raise LocalAIError(connection_message(exc)) from exc
        if progress:
            progress('Starting installed local AI…', 0)
        log_path = DATA/'logs'/'ollama-startup.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if log_path.exists() and log_path.stat().st_size > 1024*1024:
                log_path.replace(log_path.with_name('ollama-startup.previous.log'))
            with log_path.open('ab') as log:
                process = subprocess.Popen([exe, 'serve'], cwd=Path(exe).resolve().parent,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, 'OLLAMA_HOST': '127.0.0.1:11434', 'OLLAMA_NO_CLOUD': '1'}, **_process_options())
        except OSError as launch_error:
            raise LocalAIError('Local AI could not start: '+str(launch_error)) from launch_error
        while True:
            try:
                return request('/api/tags', timeout=1)
            except (OSError, urllib.error.URLError) as health_error:
                code = process.poll()
                if code is not None:
                    raise LocalAIError(f'Local AI exited with code {code}. Check {log_path}. '
                                       'Open Ollama and Rebuild suggestions.') from health_error
                if time.monotonic() >= deadline:
                    raise LocalAIError(f'Local AI did not start within {wait_seconds:g} seconds. '
                                       f'Check {log_path}, open Ollama and Rebuild suggestions.') from health_error
                time.sleep(.25)


def prepare_ollama(model='', progress=None, request=None, wait_seconds=30):
    # Startup and the System button can run together in the app process.
    # Recheck health under this lock before deciding to launch a server.
    with _START_LOCK:
        return _prepare_ollama(model, progress, request, wait_seconds)


def _ready_tags(request, progress, wait_seconds):
    """A slow existing server gets a bounded read retry, never another launch."""
    deadline=time.monotonic()+max(0,wait_seconds)
    try:
        return request('/api/tags',timeout=2)
    except (OSError,urllib.error.URLError) as error:
        reason=getattr(error,'reason',error)
        if not isinstance(reason,TimeoutError):
            raise
        last=error
    for budget in (5,10):
        remaining=deadline-time.monotonic()
        if remaining<=0:
            break
        if progress:
            progress('Local AI is busy · waiting for its model list…',0)
        try:
            return request('/api/tags',timeout=min(budget,remaining))
        except (OSError,urllib.error.URLError) as error:
            if not isinstance(getattr(error,'reason',error),TimeoutError):
                raise
            last=error
    raise last


def _prepare_ollama(model='', progress=None, request=None, wait_seconds=30):
    if request is None:
        from selection import request_ollama
        request = request_ollama
    try:
        tags = _ready_tags(request,progress,wait_seconds)
    except (OSError, urllib.error.URLError) as exc:
        if not refused(exc):
            raise LocalAIError(connection_message(exc)) from exc
        exe = executable()
        if not exe:
            raise LocalAIError('Ollama could not be found. Install or open Ollama, then Rebuild suggestions. '
                               'Existing clips and the transcript were kept.') from exc
        tags = _start_installed(exe, request, progress, wait_seconds)
    except (ValueError, RuntimeError) as exc:
        raise LocalAIError('The local AI health check failed: '+str(exc)[:500]) from exc
    if not isinstance(tags, dict) or not isinstance(tags.get('models'), list):
        raise LocalAIError('The local AI health check returned an invalid model list.')
    from common import remote_model
    entries = [m for m in tags['models'] if isinstance(m,dict) and isinstance(m.get('name'),str)]
    if model and (remote_model(model) or any(m['name'] in {model,model+':latest'}
                                         and remote_model(m['name'],m) for m in entries)):
        raise LocalAIError('This is a remote model. Select one installed on this PC; no transcript was sent.')
    names = [m['name'] for m in entries if not remote_model(m['name'],m)]
    if model and model not in names and model+':latest' not in names:
        raise LocalAIError(f'Local AI is running, but {model} is not installed. Choose an installed model '
                           'or run Setup Local AI.bat, then Rebuild suggestions.')
    return names
