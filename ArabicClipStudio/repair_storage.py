"""Copy saved work to writable storage; keep the original folder intact."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import stat
import time
import uuid
from common import DATA, ROOT, atomic_json, check_storage, read_json, storage_config

PATH_FIELDS = {'source', 'path', 'output', 'data_folder'}


def rebase(value, old, new, field=None):
    if isinstance(value, dict):
        return {k: rebase(v, old, new, k) for k, v in value.items()}
    if isinstance(value, list):
        return [rebase(v, old, new, field) for v in value]
    if field in PATH_FIELDS and isinstance(value, str):
        path = Path(value)
        if path.is_absolute():
            try:
                return str(new/path.relative_to(old))
            except ValueError:
                pass
    return value


@contextmanager
def source_lock(source):
    lock_path = source/'studio.lock'
    if not lock_path.exists():
        yield False
        return
    with lock_path.open('rb') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Close Arabic Clip Studio and its workers before repairing storage.') from exc
        try:
            yield True
        finally:
            if os.name == 'nt':
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def migrate(destination, source=DATA, root=ROOT):
    if os.environ.get('ACS_DATA_DIR'):
        raise ValueError('ACS_DATA_DIR overrides saved storage settings. Remove that override before running this repair.')
    pointer = storage_config(root)
    if pointer is None:
        raise ValueError('LOCALAPPDATA is missing. Run this repair from your Windows user account.')
    source, destination = Path(source).resolve(), Path(destination).expanduser().resolve()
    if not source.is_dir():
        raise ValueError('The saved data folder does not exist: '+str(source))
    if destination.exists():
        raise ValueError('Choose a new destination folder; existing folders are kept untouched.')
    if destination == source or source in destination.parents or destination in source.parents:
        raise ValueError('Choose a separate destination outside the original data folder.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    required = sum(p.stat().st_size for p in source.rglob('*') if p.is_file())+256*1024*1024
    if shutil.disk_usage(destination.parent).free < required:
        raise ValueError('There is not enough free space to copy all saved work.')
    staging = destination.with_name(destination.name+'.copy-'+uuid.uuid4().hex)
    installed = False
    with source_lock(source) as had_lock:
        jobs = [read_json(p) for p in (source/'jobs').glob('*.json') if not p.name.startswith('storage-check-')]
        if any(not isinstance(j, dict) for j in jobs):
            raise ValueError('A saved job record is damaged; the original data folder was kept.')
        if not had_lock and any(j.get('state') in {'queued', 'running'} for j in jobs):
            raise RuntimeError('Close the app before repairing. Active jobs were found without an app lock.')
        try:
            # Reject a blocked destination before copying large recordings and
            # model caches. The completed copy is checked again below.
            staging.mkdir()
            check_storage(staging)
            shutil.copytree(source, staging, symlinks=False,
                            dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('studio.lock', 'storage-check-*', '*.partial.mp4'))
            # copy2 also copies Windows read-only flags; change only new copies.
            for path in [staging, *staging.rglob('*')]:
                path.chmod(path.stat().st_mode | stat.S_IRUSR | stat.S_IWUSR |
                           (stat.S_IXUSR if path.is_dir() else 0))
            interrupted = {}
            for folder in ('jobs', 'projects'):
                for path in (staging/folder).glob('*.json'):
                    value = read_json(path)
                    if not isinstance(value, dict):
                        raise ValueError('A saved record is damaged: '+path.name)
                    value = rebase(value, source, destination)
                    if folder == 'jobs' and value.get('state') in {'queued', 'running'}:
                        interrupted[value.get('project_id')] = value.get('kind')
                        value.update(state='interrupted', updated=time.time(),
                                     message='Storage was repaired after the app closed. Saved work was kept; restart this task when ready.')
                    if folder == 'projects' and value.get('id') in interrupted:
                        complete = interrupted[value['id']] == 'select' or value.get('state') == 'selecting'
                        value['state'] = ('ready' if complete else 'partial') if value.get('segments') else 'error'
                        value['updated'] = time.time()
                        value['revision'] = int(value.get('revision', 0))+1
                    atomic_json(path, value)
            check_storage(staging)
            staging.rename(destination)
            installed = True
            atomic_json(pointer, {'data_folder': str(destination), 'previous_folder': str(source)})
        finally:
            if not installed:
                shutil.rmtree(staging, ignore_errors=True)
    return destination


def prepare_startup(source=DATA, root=ROOT, report=print):
    """Test before opening the queue; restart against a checked copy if needed."""
    try:
        check_storage(source)
        return None
    except OSError as exc:
        if os.environ.get('ACS_DATA_DIR'):
            raise RuntimeError('Saving is blocked in ACS_DATA_DIR. Choose a writable data folder or remove that override. '+str(exc)) from exc
        profile = os.environ.get('LOCALAPPDATA')
        if not profile:
            raise RuntimeError('Saving is blocked. Run Repair Storage.bat from your Windows account. '+str(exc)) from exc
        report('Saving is blocked in '+str(source)+'. Checking local storage before copying saved work. Original files stay intact.')
        destination = Path(profile)/'ArabicClipStudio'/'saved-work'/('data-'+uuid.uuid4().hex[:8])
        copied = migrate(destination, source, root)
        report('Storage repair passed. Restarting with saved work in '+str(copied))
        return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination')
    args = parser.parse_args()
    profile = os.environ.get('LOCALAPPDATA')
    if not args.destination and not profile:
        print('LOCALAPPDATA is missing. Run this repair from your Windows user account.')
        return 1
    target = args.destination or str(Path(profile)/'ArabicClipStudio'/'saved-work'/('data-'+uuid.uuid4().hex[:8]))
    print('Close the app before continuing. This copies saved work and keeps the original folder.')
    try:
        result = migrate(target)
    except (OSError, ValueError, RuntimeError) as exc:
        print('Storage repair failed: '+str(exc))
        return 1
    print('Saved work copied to '+str(result))
    print('Open Arabic Clip Studio.bat to use the repaired folder. The original folder was kept.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
