"""Hardware and installation information without loading a speech model."""
import importlib.metadata
import os
import subprocess
from common import DATA, check_storage, configure_cuda, tool
from selection import request_ollama
from youtube import support_info
from local_ai import connection_message, runtime_version


def inspect():
    result = {'ffmpeg': False, 'ffprobe': False, 'subtitles': False, 'nvenc_build': False, 'gpu': [],
              'cuda_devices': 0, 'compute_types': [], 'whisper': '', 'ollama_models': [], 'ollama_version': '', 'notes': [],
              'data_folder': str(DATA), 'storage_writable': False}
    try:
        check_storage()
        result['storage_writable'] = True
    except OSError as exc:
        result['notes'].append('Storage check failed: ' + str(exc) +
                              ' Close the app and run Repair Storage.bat to copy saved work to local storage. The original folder is kept.')
    result.update(support_info())
    if result.get('youtube_note'):
        result['notes'].append(result['youtube_note'])
    for name in ('ffmpeg', 'ffprobe'):
        try:
            result[name] = tool(name)
        except RuntimeError as exc:
            result['notes'].append(str(exc))
    if result['ffmpeg']:
        try:
            filters = subprocess.run([tool('ffmpeg'), '-hide_banner', '-filters'], capture_output=True, text=True, timeout=10).stdout
            encoders = subprocess.run([tool('ffmpeg'), '-hide_banner', '-encoders'], capture_output=True, text=True, timeout=10).stdout
            result['subtitles'] = ' ass ' in filters
            result['nvenc_build'] = 'h264_nvenc' in encoders
        except Exception as exc:
            result['notes'].append(str(exc))
    try:
        result['whisper'] = importlib.metadata.version('faster-whisper')
        configure_cuda()
        import ctranslate2
        result['cuda_devices'] = ctranslate2.get_cuda_device_count()
        if result['cuda_devices']:
            result['compute_types'] = sorted(ctranslate2.get_supported_compute_types('cuda'))
    except Exception as exc:
        result['notes'].append('Whisper/CUDA: ' + str(exc)[:200])
    try:
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.free,driver_version', '--format=csv,noheader'], text=True, timeout=10)
        result['gpu'] = output.strip().splitlines()
    except Exception:
        pass
    try:
        from common import remote_model
        result['ollama_models'] = [m['name'] for m in request_ollama('/api/tags', timeout=2).get('models', [])
                                   if isinstance(m,dict) and isinstance(m.get('name'),str) and not remote_model(m['name'],m)]
        result['ollama_version'] = runtime_version(request_ollama)
    except Exception as exc:
        result['notes'].append(connection_message(exc))
    result['notes'].append('Detection does not prove model inference works. The processing status reports the device actually used.')
    return result


if __name__ == '__main__':
    import json
    print(json.dumps(inspect(), ensure_ascii=False, indent=2))
