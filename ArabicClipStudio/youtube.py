"""Single-video YouTube import into a project's private recording folder."""
import importlib.metadata
import logging
import math
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.parse import parse_qs, urlsplit
from common import DATA, MEDIA_EXTENSIONS, atomic_json, identifier, read_json, tool

MAX_BYTES = 32 * 1024**3
RESERVE_BYTES = 512 * 1024**2
LOGGER = logging.getLogger('studio.youtube')


def normalise_url(value):
    if not isinstance(value, str) or len(value) > 2048:
        raise ValueError('Paste a link to one YouTube video.')
    value = value.strip()
    if '://' not in value:
        value = 'https://' + value
    try:
        parts = urlsplit(value)
        if parts.scheme not in {'https', 'http'} or parts.username or parts.password or parts.port:
            raise ValueError()
    except ValueError:
        raise ValueError('Paste a normal YouTube video link.') from None
    host = (parts.hostname or '').lower()
    path = parts.path.rstrip('/')
    video = ''
    if host in {'youtu.be', 'www.youtu.be'}:
        video = path.lstrip('/')
    elif host in {'youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com'}:
        if path == '/watch':
            values = parse_qs(parts.query).get('v', [])
            video = values[0] if len(values) == 1 else ''
        elif re.fullmatch(r'/(shorts|live|embed)/[^/]+', path):
            video = path.rsplit('/', 1)[-1]
    if not re.fullmatch(r'[A-Za-z0-9_-]{11}', video):
        raise ValueError('Use a YouTube video or Shorts link, rather than a playlist or channel link.')
    # Remove playlist and tracking parameters; imports always start at the beginning.
    return 'https://www.youtube.com/watch?v=' + video


def download_height(value=1080):
    if isinstance(value, bool) or value not in {720, 1080}:
        raise ValueError('Choose 720p or 1080p for the YouTube download.')
    return value


def deno_runtime():
    # Setup installs the official Deno binary inside the app's Python environment.
    try:
        import deno
        path = deno.find_deno_bin()
    except (ImportError, RuntimeError, FileNotFoundError):
        try:
            path = tool('deno')
        except RuntimeError:
            raise RuntimeError('YouTube support is missing. Run Setup Windows.bat, then restart the app.') from None
    result = subprocess.run([str(path), '--version'], capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=10)
    match = re.search(r'deno (\d+)\.(\d+)\.(\d+)', result.stdout)
    if result.returncode or not match or tuple(map(int, match.groups())) < (2, 6, 6):
        raise RuntimeError('The YouTube JavaScript runtime is too old or cannot run. Run Update YouTube Support.bat.')
    return str(path), match[0]


def support_info():
    result = {'youtube': '', 'youtube_runtime': ''}
    try:
        result['youtube'] = importlib.metadata.version('yt-dlp')
        result['youtube_runtime'] = deno_runtime()[1]
        importlib.metadata.version('yt-dlp-ejs')
    except Exception as exc:
        result['youtube_note'] = 'YouTube: ' + str(exc)[:250]
    return result


def client_class():
    try:
        from yt_dlp import YoutubeDL
        importlib.metadata.version('yt-dlp-ejs')
        return YoutubeDL
    except (ImportError, importlib.metadata.PackageNotFoundError):
        raise RuntimeError('YouTube support is missing. Run Setup Windows.bat, then restart the app.') from None


def check_video(info, video_id):
    if not isinstance(info, dict) or info.get('_type', 'video') != 'video' or info.get('id') != video_id:
        raise ValueError('YouTube did not return the requested individual video.')
    if info.get('is_live') or info.get('live_status') in {'is_live', 'is_upcoming', 'post_live'}:
        raise ValueError('Wait until the live stream has ended and YouTube has finished processing it.')
    duration = info.get('duration')
    if isinstance(duration, bool) or not isinstance(duration, (float, int)) or not math.isfinite(duration) or not 0 < duration <= 86400:
        raise ValueError('Choose a finished YouTube video with a known duration of up to 24 hours.')
    if info.get('availability') not in {None, 'public', 'unlisted'}:
        raise ValueError('This video needs account access. Choose an accessible video or import your local recording.')
    return duration


def estimated_size(info):
    formats = info.get('requested_formats') or [info]
    sizes = [f.get('filesize') or f.get('filesize_approx') or 0 for f in formats]
    return sum(s for s in sizes if isinstance(s, (int, float)) and math.isfinite(s) and s > 0)


def limit_formats(info, height):
    """1080p means a 1080-pixel short edge for portrait recordings too."""
    if not info.get('formats'):
        return info
    formats = []
    for item in info['formats']:
        if item.get('vcodec') == 'none':
            formats.append(item)
            continue
        dimensions = [n for n in (item.get('width'), item.get('height'))
                      if isinstance(n, (int, float)) and math.isfinite(n) and n > 0]
        if dimensions and min(dimensions) <= height:
            formats.append(item)
    if not any(item.get('vcodec') not in {None, 'none'} for item in formats):
        raise ValueError('This video has no recording at the chosen resolution. Try a 1080p download or a local file.')
    # Remove the earlier unbounded selection before selecting the permitted formats.
    info = dict(info)
    info['formats'] = formats
    for field in ('requested_formats', 'requested_downloads', 'url', 'format', 'format_id'):
        info.pop(field, None)
    return info


def download(pid, url, height, progress):
    pid, url, height = identifier(pid), normalise_url(url), download_height(height)
    folder = DATA/'downloads'/pid
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder/'download.json'
    # A finished recording survives cancellation, failed transcription and restarts.
    if receipt_path.is_file():
        try:
            receipt = read_json(receipt_path)
            source = Path(receipt['source'])
            if (receipt.get('url') == url and source.parent == folder and source.is_file()
                    and source.suffix.lower() in MEDIA_EXTENSIONS and source.stat().st_size > 0):
                progress('Using the recording already downloaded.', 100)
                return receipt
        except (ValueError, KeyError, OSError, TypeError):
            pass
    YoutubeDL = client_class()
    runtime = deno_runtime()[0]
    ffmpeg = tool('ffmpeg')
    tool('ffprobe')
    staging = folder/'.partial'
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    previous = [0.0]

    def hook(status):
        downloaded = status.get('downloaded_bytes') or 0
        expected = status.get('total_bytes') or status.get('total_bytes_estimate') or 0
        if downloaded > MAX_BYTES or expected > MAX_BYTES:
            raise ValueError('This download exceeds the 32 GB recording limit.')
        now = time.monotonic()
        if status.get('status') == 'downloading' and now - previous[0] >= 1:
            previous[0] = now
            if shutil.disk_usage(folder).free < RESERVE_BYTES:
                raise ValueError('Disk space is running low. Free space before retrying the import.')
            percent = min(99, downloaded / expected * 100) if expected else 0
            text = f'Downloading stream · {downloaded / 1024**2:.1f} MB'
            if expected:
                text += f' of {expected / 1024**2:.1f} MB'
            if status.get('eta') is not None:
                text += f' · about {max(0, int(status["eta"]))} seconds left in this stream'
            progress(text, percent)
        elif status.get('status') == 'finished':
            progress('Stream downloaded. Preparing the recording…', 99)

    def post_hook(status):
        if status.get('status') == 'started':
            progress('Joining the video and audio streams…', 99)

    options = {
        'format': 'bv*[vcodec^=avc1]+ba[acodec^=mp4a]/b[ext=mp4]/bv*+ba/b',
        'outtmpl': str(staging/'recording.%(ext)s'),
        'merge_output_format': 'mp4/mkv', 'ffmpeg_location': str(Path(ffmpeg).parent),
        'js_runtimes': {'deno': {'path': runtime}}, 'allowed_extractors': ['youtube'],
        'noplaylist': True, 'quiet': True, 'noprogress': True, 'logger': LOGGER,
        'socket_timeout': 20, 'retries': 3, 'fragment_retries': 3, 'extractor_retries': 3,
        'skip_unavailable_fragments': False, 'max_filesize': MAX_BYTES,
        'progress_hooks': [hook], 'postprocessor_hooks': [post_hook],
        'overwrites': True, 'updatetime': False,
    }
    try:
        progress('Checking the YouTube video…', 0)
        with YoutubeDL(options) as client:
            info = client.extract_info(url, download=False)
            check_video(info, url.rsplit('=', 1)[-1])
            info = client.process_ie_result(limit_formats(info, height), download=False)
            expected = estimated_size(info)
            if expected > MAX_BYTES:
                raise ValueError('This video exceeds the 32 GB recording limit. Try a 720p download.')
            # Merging temporarily needs both streams and the combined recording.
            if shutil.disk_usage(folder).free < max(expected * 2, 1024**3) + RESERVE_BYTES:
                raise ValueError('Not enough free disk space for this download and its temporary files.')
            client.process_ie_result(info, download=True)
        media = [p for p in staging.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS]
        if len(media) != 1 or media[0].stat().st_size == 0:
            raise RuntimeError('The download did not produce one complete recording. Run Update YouTube Support.bat and retry.')
        if media[0].stat().st_size > MAX_BYTES:
            raise ValueError('The downloaded recording exceeds the 32 GB limit.')
        from media import probe
        probe(media[0])
        output = folder/('recording' + media[0].suffix.lower())
        media[0].replace(output)
        receipt = {'source': str(output), 'url': url, 'video_id': info['id'],
                   'title': str(info.get('title') or 'YouTube recording')[:180],
                   'height_limit': height, 'downloaded': time.time()}
        atomic_json(receipt_path, receipt)
        progress('YouTube recording downloaded.', 100)
        return receipt
    except Exception as exc:
        message = re.sub(r'\x1b\[[0-9;]*m', '', str(exc))[-1700:]
        if 'CERTIFICATE_VERIFY_FAILED' in message or 'certificate verify failed' in message.lower():
            raise RuntimeError('YouTube import failed: the network HTTPS certificate could not be verified. '
                               'Check the Windows/network certificate configuration, or import a local recording. '
                               'Full error details are in the job log.') from exc
        raise RuntimeError('YouTube import failed: ' + message + '\nIf YouTube support has changed, close the app, run Update YouTube Support.bat and retry. You can also import a local file.') from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)
