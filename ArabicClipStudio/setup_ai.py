"""Download an optional local clip-selection model through an installed Ollama."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from local_ai import executable, prepare_ollama, LocalAIError

ollama = executable()
if not ollama:
    print('Install Ollama from https://ollama.com/download/windows, open it, then run this file again.')
    sys.exit(1)
model = sys.argv[1] if len(sys.argv) > 1 else 'qwen3.5:9b'
try:
    prepare_ollama()
except LocalAIError as exc:
    print(str(exc))
    sys.exit(1)
print(f'Downloading {model} for local Arabic clip selection.')
print('For Qwen3.5, update Ollama to 0.32.0 or newer first. The default 9B model downloads about 6.6 GB.')
print('On an 8 GB GPU, context buffers may also use CPU memory.')
result = subprocess.run([ollama, 'pull', model])
if result.returncode:
    print('Open Ollama and run this setup again.')
else:
    print(f'Ready. Choose {model} in the app’s Local AI model field.')
sys.exit(result.returncode)
