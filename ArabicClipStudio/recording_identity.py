"""Cheap recording identity checks around long-running media operations."""
from pathlib import Path


def file_identity(path):
    stat = Path(path).stat()
    # Keep nanoseconds as text so browser JSON cannot round a large integer.
    return {'source_stamp':':'.join(str(value) for value in
            (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)),'bytes':stat.st_size}


def source_stamp(path):
    return file_identity(path)['source_stamp']


def assert_source_unchanged(project, current=None):
    expected = project.get('meta') or {}
    stamp = expected.get('source_stamp')
    size = expected.get('bytes')
    if not (isinstance(stamp, str) and stamp) and not (type(size) is int and size > 0):
        # Older projects can lack any saved file identity. It
        # cannot be reconstructed from duration or transcript words alone.
        return
    from common import source_file
    if isinstance(stamp, str) and stamp:
        actual = current.get('source_stamp') if current is not None else source_stamp(source_file(project.get('source','')))
        changed = actual != stamp
    else:
        actual = current.get('bytes') if current is not None else source_file(project.get('source','')).stat().st_size
        changed = actual != size
    if changed:
        raise ValueError('The recording changed outside the app. Saved words and audio checks belong to the earlier file. '
                         'Restore that recording, or relink/re-transcribe the replacement before making new clips or exports.')
