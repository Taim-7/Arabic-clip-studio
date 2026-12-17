"""Publish an export's files together, rolling back handled save failures."""
import logging
from pathlib import Path
import shutil
import tempfile


def publish_files(entries, commit=None):
    entries=[(Path(source),Path(target)) for source,target in entries]
    targets=[target for _,target in entries]
    if (not entries or len(set(targets))!=len(targets) or len({p.parent for p in targets})!=1 or
            any(not source.is_file() or source==target for source,target in entries)):
        raise ValueError('The complete staged export files are required before publishing.')
    previous={};published=[];recovery=None
    def cleanup():
        if recovery is not None:
            try:shutil.rmtree(recovery)
            except OSError:
                logging.getLogger('studio').warning('Export recovery files could not be removed: %s',recovery,exc_info=True)
    try:
        if any(target.exists() or target.is_symlink() for target in targets):
            recovery=Path(tempfile.mkdtemp(prefix='.acs-export-recovery-',dir=targets[0].parent))
        for number,target in enumerate(targets):
            if target.exists() or target.is_symlink():
                backup=recovery/(str(number)+target.suffix)
                target.replace(backup)
                previous[target]=backup
        for source,target in entries:
            source.replace(target)
            published.append(target)
        if commit is not None:commit()
    except Exception as error:
        problems=[]
        for target in reversed(targets):
            try:
                if target in previous:
                    previous[target].replace(target)
                elif target in published:
                    target.unlink(missing_ok=True)
            except OSError as restore_error:
                problems.append(f'{target}: {restore_error}')
        if problems:
            retained=any(path.exists() or path.is_symlink() for path in previous.values())
            note=f' Earlier files remain in "{recovery}".' if retained else ''
            raise RuntimeError('The export rollback could not finish.'+note+' '+ '; '.join(problems)) from error
        cleanup()
        raise
    cleanup()
