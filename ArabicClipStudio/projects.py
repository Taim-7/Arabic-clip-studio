"""Project removal, with recoverable metadata and confined file cleanup."""
from pathlib import Path
import re
import shutil
import time
from common import (DATA, MEDIA_EXTENSIONS, _retry_file_operation, identifier,
                    load_project, project_path, read_json, save_project)


def move_to_trash(queue, pid):
    # The caller holds the same lock used to launch and finish workers.
    project = load_project(pid)
    for job in queue.all():
        if job['project_id'] == pid and job['state'] in {'queued', 'running'}:
            queue.cancel(job['id'])
    project = load_project(pid)
    project['deleted_at'] = time.time()
    save_project(project)
    return project


def restore_project(pid):
    project = load_project(pid, include_deleted=True)
    if project.pop('deleted_at', None):
        save_project(project)
    return project


def _references(pid):
    references = []
    for path in (DATA/'projects').glob('*.json'):
        if path.stem == pid:
            continue
        # If another project cannot be read, keep its potential recordings.
        project = read_json(path)
        if project.get('source'):
            references.append(Path(project['source']).resolve())
    return references


def _remove(path):
    def remove():
        if path.is_symlink():
            path.unlink(missing_ok=True)
        elif path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    _retry_file_operation(remove)


def purge_project(queue, pid):
    project = load_project(pid, include_deleted=True)
    if not project.get('deleted_at'):
        raise ValueError('Move this project to Trash before deleting it permanently.')
    jobs = [j for j in queue.all() if j['project_id'] == pid]
    if any(j['state'] in {'queued', 'running'} or j['id'] == queue.active for j in jobs):
        raise ValueError('Cancellation is finishing. Try deleting the project again in a moment.')
    references = _references(pid)
    candidates = [DATA/'downloads'/pid, DATA/'exports'/pid,
                  DATA/'previews'/(pid+'.mp4'), DATA/'previews'/(pid+'.partial.mp4'),
                  DATA/'selection-traces'/(pid+'.json')]
    if project.get('source'):
        source = Path(project['source'])
        if (source.parent == DATA/'uploads' and source.suffix.lower() in MEDIA_EXTENSIONS
                and re.fullmatch(r'[a-f0-9]{32}', source.stem)):
            candidates.append(source)
    kept = []
    for path in candidates:
        # Never follow a replaced/symlinked app folder into another location.
        if path.parent.resolve() != path.parent.absolute() or (
                not path.is_symlink() and not path.resolve().is_relative_to(DATA.resolve())):
            raise ValueError('An app media folder points outside its saved location. Check it before deleting.')
        resolved = path.resolve()
        if any(ref == resolved or ref.is_relative_to(resolved) for ref in references):
            kept.append(str(path))
            continue
        _remove(path)
    for job in jobs:
        jid = identifier(job['id'])
        _remove(DATA/'logs'/(jid+'.log'))
        _remove(DATA/'jobs'/(jid+'.json'))
        queue._memory_jobs.pop(jid, None)
    # Keep the recovery record until every requested removal has succeeded.
    _remove(project_path(pid))
    return {'id': pid, 'kept_shared': kept}
