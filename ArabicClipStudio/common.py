"""Local storage and validation shared by the web server and workers."""
from __future__ import annotations
import json
import hashlib
import logging
import math
import os
from pathlib import Path
import re
import shutil
import site
import tempfile
import time
import uuid

# Set this before the audio libraries can initialise an ONNX session.
os.environ['ORT_DISABLE_TELEMETRY'] = '1'

ROOT = Path(__file__).resolve().parent
APP_VERSION = '3.27'
MAX_CLIP_SECONDS = 15 * 60


def storage_config(root=ROOT):
    profile = os.environ.get('LOCALAPPDATA')
    if not profile:
        return None
    digest = hashlib.sha256(str(Path(root).resolve()).casefold().encode()).hexdigest()[:24]
    return Path(profile)/'ArabicClipStudio'/'storage'/(digest+'.json')


def data_location(root=ROOT):
    if os.environ.get('ACS_DATA_DIR'):
        return Path(os.environ['ACS_DATA_DIR']).expanduser().resolve()
    pointer = storage_config(root)
    if pointer and pointer.exists():
        with pointer.open(encoding='utf-8') as source:
            target = json.load(source)['data_folder']
        if not isinstance(target, str) or not target.strip():
            raise ValueError('The saved data folder setting is damaged.')
        return Path(target).expanduser().resolve()
    return (Path(root)/'data').resolve()


DATA = data_location()
MEDIA_EXTENSIONS = {'.mp4', '.mkv', '.mov', '.webm', '.mp3', '.m4a', '.wav', '.ogg', '.flac', '.avi', '.m4v'}
MODELS = {'large-v3', 'large-v3-turbo', 'medium', 'small'}
_DLL_HANDLES = []
_DLL_PATHS = set()
_FILE_RETRY_SECONDS = 5.0


class StateWriteError(OSError):
    """A saved project or job could not be updated safely."""


class StorageCheckError(StateWriteError):
    """A disposable probe failed at a named storage operation."""


def _retry_file_operation(operation):
    """Give readers and virus scanners time to release a Windows file lock."""
    deadline = time.monotonic() + _FILE_RETRY_SECONDS
    delay = .025
    while True:
        try:
            return operation()
        except OSError as exc:
            retryable = isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in {5, 32, 33}
            remaining = deadline - time.monotonic()
            if not retryable or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, .25)


def _open_json(path):
    if os.name != 'nt':
        return Path(path).open('r', encoding='utf-8')
    # Share read/write/delete access, and keep reads brief. Sharing deletion
    # does not guarantee that MoveFileEx can overwrite an open destination.
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    handle = create(str(path), 0x80000000, 0x7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        exc = ctypes.WinError(ctypes.get_last_error())
        exc.filename = str(path)
        raise exc
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        close(handle)
        raise
    # open_osfhandle transfers ownership of the native handle to the descriptor.
    try:
        return os.fdopen(fd, 'r', encoding='utf-8')
    except BaseException:
        os.close(fd)
        raise


def initialise():
    for name in ('projects', 'uploads', 'downloads', 'exports', 'jobs', 'previews', 'models', 'logs'):
        (DATA / name).mkdir(parents=True, exist_ok=True)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-f0-9]{32}', value):
        raise ValueError('Invalid identifier.')
    return value


def project_path(pid):
    return DATA / 'projects' / (identifier(pid) + '.json')


def read_json(path):
    def read():
        with _open_json(path) as source:
            return source.read()
    return json.loads(_retry_file_operation(read))


def atomic_json(path, value):
    path = Path(path)
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=path.stem + '-', suffix='.tmp', dir=path.parent)
        with os.fdopen(fd, 'w', encoding='utf-8') as out:
            json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        _retry_file_operation(lambda: os.replace(temporary, path))
    except OSError as exc:
        raise StateWriteError(f'Could not save "{path}". {exc} '
                              'Existing saved files were kept. Check that the folder is writable '
                              'and another program is not holding the file open.') from exc
    finally:
        if temporary is not None:
            try:
                Path(temporary).unlink(missing_ok=True)
            except OSError:
                logging.getLogger('studio').warning('Could not remove temporary save file %s', temporary, exc_info=True)


class JobProgress:
    """Persist at most one routine progress update per second."""
    def __init__(self, path, job):
        self.path = path
        self.job = job
        self.last_saved = None

    def __call__(self, message, percent=0):
        percent = round(percent)
        now = time.monotonic()
        force = (self.last_saved is None or percent >= 100 or
                 percent < self.job.get('progress', 0) or
                 (percent <= 2 and message != self.job.get('message')))
        self.job.update({'message': message, 'progress': percent, 'updated': time.time()})
        if force or now - self.last_saved >= 1:
            atomic_json(self.path, self.job)
            self.last_saved = time.monotonic()


def check_storage(data=None):
    """Check create/replace/read/delete using disposable files, not user jobs."""
    for name in ('projects', 'jobs'):
        folder = (Path(data) if data is not None else DATA) / name
        folder.mkdir(parents=True, exist_ok=True)
        # Use the actual JSON write path; a pre-created empty .tmp target can
        # itself be locked by scanners. Reserve this prefix in live scanners.
        path = folder/('storage-check-'+uuid.uuid4().hex+'.json')
        operation = 'creating a new record'
        try:
            atomic_json(path, {'check': 1})
            operation = 'reading the new record'
            if read_json(path) != {'check': 1}:
                raise OSError('The new record did not contain the saved value.')
            # read_json closes its handle before returning. Holding a reader
            # here can make Windows reject a perfectly writable folder.
            operation = 'replacing an existing record'
            atomic_json(path, {'check': 2})
            operation = 'reading the replaced record'
            if read_json(path) != {'check': 2}:
                raise OSError('The replacement record did not contain the saved value.')
            operation = 'deleting the test record'
            _retry_file_operation(lambda: path.unlink())
        except OSError as exc:
            raise StorageCheckError(f'Saving check failed while {operation} in "{folder}". {exc}') from exc
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logging.getLogger('studio').warning('Could not remove storage check file %s', path, exc_info=True)


def load_project(pid, include_deleted=False):
    project = read_json(project_path(pid))
    if project.get('deleted_at') and not include_deleted:
        raise FileNotFoundError('This project is in Trash. Restore it to continue editing.')
    # v1 project folders can be copied into v2 without losing transcript edits.
    if 'settings' not in project:
        project['settings'] = settings({'model': project.get('model', 'large-v3'), 'ollama': project.get('ollama', '')})
    project.setdefault('state', 'ready')
    project.setdefault('revision', 0)
    project.setdefault('exports', [])
    from passages import localise_generated
    for clip in project.get('clips', []):
        localise_generated(clip, project.get('segments', []))
    for export in project['exports']:
        localise_generated(export, project.get('segments', []))
    return project


def save_project(project):
    project['updated'] = time.time()
    project['revision'] = int(project.get('revision', 0)) + 1
    atomic_json(project_path(project['id']), project)


def invalidate_source_reviews(project):
    """Keep saved cuts, but retire checks tied to changed speech or recording."""
    flags = ('context_reviewed', 'single_point_reviewed', 'cut_audited',
             'boundary_reviewed', 'audio_edges_checked')
    for clip in project.get('clips', []):
        reviewed = (clip.get('method') == 'ollama' or any(clip.get(f) for f in flags) or
                    clip.get('audio_alignment') is not None or clip.get('caption_timing') is not None)
        if reviewed:
            clip.update({f: False for f in flags})
            clip.update(timing_review=True, needs_context=True)
            for field in ('selection_text', 'opening_review', 'ending_review', 'boundary_review_method',
                          'question_start', 'answer_end', 'focus_conflict', 'editorial_review',
                          'boundary_context_review', 'boundary_review_failure', 'ending_words',
                          'ending_closure_reading'):
                clip.pop(field, None)
        for field in ('audio_alignment', 'audio_edge_methods', 'caption_timing', 'caption_events'):
            clip.pop(field, None)
        clip.pop('reviewed_plan', None)
        clip.pop('publication_review', None)
        clip.pop('source_layout', None)
    for field in ('selection_structure', 'selection_run_structure', 'selection_report', 'selection_explanations',
                  'timing_review_candidates', 'timing_review_key', 'selection_warning_run',
                  'selection_layouts', 'selection_trace_run'):
        project.pop(field, None)
    project.pop('selection_decisions', None)
    project.pop('selection_decisions_key', None)
    obsolete = project.pop('selection_warnings', [])
    if 'warnings' in project:
        project['warnings'] = [w for w in project['warnings'] if w not in obsolete]


def finite(value, name, minimum, maximum):
    if isinstance(value, bool):
        raise ValueError(f'{name} should be a number.')
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} should be a number.') from None
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError(f'{name} should be between {minimum} and {maximum}.')
    return number


def remote_model(name, details=None):
    # Also recognise local aliases of a remote model reported by Ollama.
    details = details if isinstance(details,dict) else {}
    nested = details.get('details',{})
    return bool(re.search(r'(?:^|[-:/])cloud(?:$|[-:/])',str(name).casefold()) or
                details.get('remote_model') or details.get('remote_host') or
                isinstance(nested, dict) and (nested.get('remote_model') or nested.get('remote_host')))


def settings(raw=None):
    raw = raw or {}
    minimum = finite(raw.get('min_length', 5), 'Minimum clip length', 5, 300)
    maximum = finite(raw.get('max_length', 180), 'Maximum clip length', minimum, MAX_CLIP_SECONDS)
    model = raw.get('model', 'large-v3')
    if model not in MODELS:
        raise ValueError('Unknown transcription model.')
    device = raw.get('device', 'auto')
    if device not in {'auto', 'cuda', 'cpu'}:
        raise ValueError('Unknown processing device.')
    language = raw.get('language', 'auto')
    if language not in {'auto', 'ar', 'en'}:
        raise ValueError('Choose automatic, Arabic or English speech recognition.')
    ollama = str(raw.get('ollama', '')).strip()
    if ollama and not re.fullmatch(r'[\w./:-]{1,120}', ollama):
        raise ValueError('Invalid Ollama model name.')
    if remote_model(ollama):
        raise ValueError('Choose a model stored on this PC. Remote Ollama models are not used for transcripts.')
    upper = finite(raw.get('automatic_limit', MAX_CLIP_SECONDS), 'Automatic clip limit', 5, MAX_CLIP_SECONDS)
    if not float(upper).is_integer():
        raise ValueError('Enter a whole number of seconds for the automatic clip limit.')
    if upper < minimum:
        raise ValueError('The automatic clip limit must not be shorter than your minimum.')
    return {'model': model, 'device': device, 'ollama': ollama, 'language': language,
            **({'automatic_limit':upper} if upper < MAX_CLIP_SECONDS else {}),
            'min_length': minimum, 'max_length': maximum,
            'clip_count': int(finite(raw.get('clip_count', 8), 'Clip count', 1, 100)),
            'vocabulary': str(raw.get('vocabulary', ''))[:1000]}


def suggestion_estimate(duration):
    """A rough guide, never an acceptance target or search limit."""
    seconds = finite(duration, 'Recording duration', .1, 86400)
    return {'estimated_min': max(1, math.ceil(seconds/300)),
            'estimated_max': max(1, math.ceil(seconds/180)),
            'estimated': max(1, math.ceil(seconds/240)), 'automatic_count': True}


def export_settings(raw=None):
    raw = raw or {}
    mode = raw.get('mode', 'crop')
    encoder = raw.get('encoder', 'auto')
    if mode not in {'fit', 'crop', 'original'} or encoder not in {'auto', 'cpu', 'nvenc'}:
        raise ValueError('Invalid export settings.')
    height = int(finite(raw.get('height', 1280), 'Output height', 720, 1920))
    if height not in {1280, 1920}:
        raise ValueError('Choose 720p or 1080p.')
    font = raw.get('font', 'Tahoma')
    if font not in {'Tahoma', 'Arial', 'DejaVu Sans'}:
        raise ValueError('Choose an available caption font.')
    position = finite(raw.get('caption_position', 2), 'Caption position', 1, 9)
    if position != int(position):
        raise ValueError('Choose a caption position from 1 to 9.')
    colours = {}
    for field, default in [('text_colour', '#FFFFFF'), ('outline_colour', '#101010'), ('background_colour', '#000000')]:
        colour = raw.get(field, default)
        if not isinstance(colour, str) or not re.fullmatch(r'#[a-fA-F0-9]{6}', colour):
            raise ValueError('Caption colours should use #RRGGBB.')
        colours[field] = colour.upper()
    return {'mode': mode, 'encoder': encoder, 'height': height,
            'captions': bool(raw.get('captions', True)),
            'font_size': int(finite(raw.get('font_size', 56), 'Caption size', 20, 100)),
            'margin': int(finite(raw.get('margin', 210), 'Caption edge spacing', 0, 600)),
            'font': font, 'caption_position': int(position), **colours,
            'bold': bool(raw.get('bold', False)), 'caption_box': bool(raw.get('caption_box', False)),
            'outline_width': finite(raw.get('outline_width', 3), 'Caption outline', 0, 6),
            'shadow': finite(raw.get('shadow', 1), 'Caption shadow', 0, 5),
            'background_opacity': int(finite(raw.get('background_opacity', 50), 'Caption background opacity', 0, 100)),
            'crop_x': finite(raw.get('crop_x', 50), 'Crop position', 0, 100)}


def validate_clip(raw, duration, old=None):
    start = finite(raw.get('start'), 'Clip start', 0, duration)
    end = finite(raw.get('end'), 'Clip end', 0, duration)
    last_millisecond = math.floor(duration * 1000)/1000
    start, end = min(round(start, 3), last_millisecond), min(round(end, 3), last_millisecond)
    if not .2 <= round(end - start, 3) <= MAX_CLIP_SECONDS:
        raise ValueError('A clip should last between 0.2 seconds and 15 minutes.')
    clip = dict(old or {})
    clip.update({'id': identifier(raw['id']) if raw.get('id') else uuid.uuid4().hex,
                 'start': round(start, 3), 'end': round(end, 3),
                 'title': str(raw.get('title', 'Clip')).strip()[:150] or 'Clip',
                 'selected': bool(raw.get('selected', False))})
    clip.setdefault('method', 'manual')
    clip.setdefault('reason', 'Manually selected passage.')
    if old and any(clip[field] != old.get(field) for field in ('start', 'end', 'title')):
        clip['user_edited'] = True
        clip['context_reviewed'] = False
        clip['single_point_reviewed'] = False
        clip['cut_audited'] = False
        clip['boundary_reviewed'] = False
        if any(clip[field] != old.get(field) for field in ('start', 'end')):
            clip['timing_review'] = True
            clip['audio_edges_checked'] = False
            clip.pop('audio_alignment', None)
            clip.pop('caption_timing', None)
        clip['needs_context'] = True
        clip.pop('selection_text', None)
        clip.pop('editorial_review', None)
        clip.pop('boundary_context_review', None)
        clip.pop('boundary_review_failure', None)
        clip.pop('ending_words', None)
        clip.pop('ending_closure_reading', None)
        clip.pop('reviewed_plan', None)
        clip.pop('publication_review', None)
    return clip


def tool(name):
    exe = name + ('.exe' if os.name == 'nt' else '')
    for path in (ROOT / 'tools' / exe, ROOT / 'tools' / 'bin' / exe):
        if path.is_file():
            return str(path)
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f'{name} is missing. Run Setup Windows.bat, or place {exe} in the tools folder.')
    return found


def configure_cuda():
    """Make pip-installed NVIDIA DLLs discoverable before importing CTranslate2."""
    if os.name != 'nt':
        return
    paths = []
    for base in site.getsitepackages() + [site.getusersitepackages()]:
        root = Path(base) / 'nvidia'
        if root.is_dir():
            paths.extend(p for p in root.glob('*/bin') if p.is_dir())
    paths.extend(p for p in (ROOT / 'tools' / 'cuda',) if p.is_dir())
    for path in paths:
        if str(path) in _DLL_PATHS:
            continue
        handle = os.add_dll_directory(str(path))
        os.environ['PATH'] = str(path) + os.pathsep + os.environ.get('PATH', '')
        _DLL_HANDLES.append(handle)
        _DLL_PATHS.add(str(path))


def disable_audio_telemetry():
    """Also opt out through the API used by legacy Windows runtimes."""
    try:
        import onnxruntime
    except ImportError:
        return
    onnxruntime.disable_telemetry_events()


def source_file(value):
    path = Path(str(value).strip().strip('"')).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in MEDIA_EXTENSIONS:
        raise ValueError('Choose an existing video or audio recording.')
    return path
