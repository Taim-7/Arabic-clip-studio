"""Install the app into its own folder; no administrator shell required."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import venv
import zipfile

ROOT = Path(__file__).resolve().parent
FFMPEG_URL = 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip'


def suitable_ffmpeg(ffmpeg, ffprobe):
    if not ffmpeg or not ffprobe:
        return False
    try:
        filters = subprocess.run([str(ffmpeg), '-hide_banner', '-filters'], capture_output=True, text=True,
                                 encoding='utf-8', errors='replace', timeout=30)
        encoders = subprocess.run([str(ffmpeg), '-hide_banner', '-encoders'], capture_output=True, text=True,
                                  encoding='utf-8', errors='replace', timeout=30)
        probe = subprocess.run([str(ffprobe), '-version'], capture_output=True, timeout=30)
        return (filters.returncode == encoders.returncode == probe.returncode == 0 and
                ' ass ' in filters.stdout and 'libx264' in encoders.stdout and ' aac ' in encoders.stdout)
    except (OSError, subprocess.TimeoutExpired):
        return False


def install_ffmpeg():
    tools = ROOT/'tools'
    private = any((tools/name).exists() or (tools/'bin'/name).exists() for name in ('ffmpeg.exe', 'ffprobe.exe'))
    if private:
        ffmpeg = next((p for p in (tools/'ffmpeg.exe', tools/'bin'/'ffmpeg.exe') if p.is_file()), None)
        ffprobe = next((p for p in (tools/'ffprobe.exe', tools/'bin'/'ffprobe.exe') if p.is_file()), None)
        if suitable_ffmpeg(ffmpeg, ffprobe):
            return
    elif suitable_ffmpeg(shutil.which('ffmpeg'), shutil.which('ffprobe')):
        return
    if private or shutil.which('ffmpeg'):
        print('The existing FFmpeg is incomplete or lacks required features; installing a private copy.')
    print('Downloading FFmpeg from gyan.dev. This can take a few minutes.', flush=True)
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory)/'ffmpeg.zip'
        with urllib.request.urlopen(FFMPEG_URL+'.sha256', timeout=45) as response:
            checksum = response.read(4096).decode('utf-8').strip()
        match = re.search(r'\b[a-fA-F0-9]{64}\b', checksum)
        if not match:
            raise RuntimeError('FFmpeg checksum was not available. Install FFmpeg manually using the README.')
        digest = hashlib.sha256()
        with urllib.request.urlopen(FFMPEG_URL, timeout=90) as response, archive.open('wb') as output:
            total = 0
            while True:
                chunk = response.read(1024*1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > 600*1024*1024:
                    raise RuntimeError('The FFmpeg download was larger than expected.')
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest().lower() != match[0].lower():
            raise RuntimeError('FFmpeg checksum did not match. Run setup again; no downloaded executable was installed.')
        tools.mkdir(exist_ok=True)
        staged = Path(directory)/'bin'
        staged.mkdir()
        with zipfile.ZipFile(archive) as package:
            for name in ('ffmpeg.exe', 'ffprobe.exe'):
                candidates = [n for n in package.namelist() if n.endswith('/bin/'+name)]
                if len(candidates) != 1:
                    raise RuntimeError('Unexpected FFmpeg archive layout.')
                with package.open(candidates[0]) as source, (staged/name).open('wb') as output:
                    shutil.copyfileobj(source, output)
            for entry in package.namelist():
                if Path(entry).name.lower() in {'license', 'license.txt'}:
                    (tools/'FFmpeg-LICENSE.txt').write_bytes(package.read(entry))
                    break
        if not suitable_ffmpeg(staged/'ffmpeg.exe', staged/'ffprobe.exe'):
            raise RuntimeError('The downloaded FFmpeg could not run or lacks required features. No executable was replaced.')
        for name in ('ffmpeg.exe', 'ffprobe.exe'):
            os.replace(staged/name, tools/name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', action='store_true', help='Skip NVIDIA runtime packages.')
    args = parser.parse_args()
    if os.name != 'nt' or sys.maxsize < 2**32:
        raise RuntimeError('Use 64-bit Python on Windows for this setup script.')
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise RuntimeError('Install 64-bit Python 3.11, 3.12 or 3.13 and run setup again.')
    python = ROOT/'.venv'/'Scripts'/'python.exe'
    if not python.is_file():
        print('Creating a private Python environment…', flush=True)
        venv.create(ROOT/'.venv', with_pip=True)
    subprocess.run([str(python), '-m', 'pip', 'install', '--upgrade', 'pip'], check=True)
    subprocess.run([str(python), '-m', 'pip', 'install', '-r', str(ROOT/'requirements.txt')], check=True)
    if not args.cpu:
        print('Installing NVIDIA CUDA runtime libraries for this app. Downloads can exceed 1 GB.', flush=True)
        result = subprocess.run([str(python), '-m', 'pip', 'install', '-r', str(ROOT/'requirements-gpu.txt')])
        if result.returncode:
            print('NVIDIA library installation failed. The CPU option is still available; rerun setup to retry GPU support.')
    install_ffmpeg()
    subprocess.run([str(python), '-c', 'from youtube import deno_runtime; print("YouTube runtime:", deno_runtime()[1])'],
                   cwd=ROOT, check=True)
    print('\nSetup finished. Open Arabic Clip Studio.bat opens the app.', flush=True)
    print('Whisper model weights download when you first transcribe. Ollama is optional and installed separately.')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print('\nSetup failed: '+str(error), flush=True)
        sys.exit(1)
