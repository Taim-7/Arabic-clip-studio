"""Open the local app, running setup first when its environment needs repair."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def installation_errors():
    errors = []
    if sys.maxsize < 2**32 or not (3, 11) <= sys.version_info[:2] <= (3, 13):
        errors.append('Use standard 64-bit Python 3.11, 3.12 or 3.13.')
    for name, version in [('faster-whisper', '1.2.1'), ('ctranslate2', '4.8.2'), ('av', '18.1.1'),
                          ('onnxruntime', '1.30.0'), ('huggingface-hub', '1.33.0'), ('tokenizers', '0.23.2')]:
        try:
            installed = importlib.metadata.version(name)
            if installed != version:
                errors.append(f'{name}: expected {version}, found {installed}.')
        except importlib.metadata.PackageNotFoundError:
            errors.append(f'{name} is not installed.')
    from common import tool
    from setup_windows import suitable_ffmpeg
    try:
        if not suitable_ffmpeg(tool('ffmpeg'), tool('ffprobe')):
            errors.append('FFmpeg is incomplete or lacks subtitle/video support.')
    except RuntimeError as exc:
        errors.append(str(exc))
    from youtube import support_info
    info = support_info()
    if info.get('youtube_note'):
        errors.append(info['youtube_note'])
    return errors


def ready_environment(python):
    if not python.is_file():
        return False
    try:
        result = subprocess.run([str(python), str(ROOT/'launch_windows.py'), '--check-environment'],
                                cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45)
        if result.returncode:
            print(result.stdout[-1800:] or result.stderr[-1800:], flush=True)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        print('The app environment could not start: ' + str(exc), flush=True)
        return False


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--setup', action='store_true', help='Run installation without opening the app.')
    parser.add_argument('--cpu', action='store_true', help='Skip NVIDIA package installation during setup.')
    parser.add_argument('--check-environment', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args(argv)
    if args.check_environment:
        errors = installation_errors()
        for error in errors:
            print(error)
        return 1 if errors else 0
    if os.name != 'nt':
        print('Use this launcher on Windows. On other systems run app.py directly.')
        return 1
    python = ROOT/'.venv'/'Scripts'/'python.exe'
    if args.setup or not ready_environment(python):
        print('Running app setup. Keep this window open until it finishes.', flush=True)
        command = [sys.executable, str(ROOT/'setup_windows.py')]
        if args.cpu:
            command.append('--cpu')
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode:
            print('Setup did not finish. Keep the error text above and run Setup Windows.bat to retry.', flush=True)
            return result.returncode
        if args.setup:
            return 0
        if not ready_environment(python):
            print('The installation is still incomplete. Check the messages above before retrying.', flush=True)
            return 1
    command = [str(python), str(ROOT/'app.py'), '--port', str(args.port)]
    if args.no_browser:
        command.append('--no-browser')
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
    except Exception as exc:
        print('The app could not open: ' + str(exc), flush=True)
        raise SystemExit(1)
