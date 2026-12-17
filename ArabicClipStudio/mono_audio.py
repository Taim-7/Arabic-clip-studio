"""Preserve real stereo speech when ordinary mono mixing cancels it.

Decode clocks and sample count stay unchanged. Ordinary mixing retains both
channels; only severely cancelling windows use the real left channel, whose
power is necessarily close to the right channel in that case.
"""
from pathlib import Path
import wave

SAMPLE_RATE = 16000
WINDOW = 160
FADE = 32


def prepare_stereo(raw_source, destination, progress=None):
    import numpy as np
    raw_source, destination = Path(raw_source), Path(destination)
    size = raw_source.stat().st_size
    if not size or size % 4:
        raise ValueError('The decoded stereo audio did not contain complete samples.')
    total = size//4
    samples = repaired = 0
    previous = 0.
    with raw_source.open('rb') as source, wave.open(str(destination), 'wb') as output:
        output.setnchannels(1); output.setsampwidth(2); output.setframerate(SAMPLE_RATE)
        while True:
            payload = source.read(WINDOW*4)
            if not payload:
                break
            if len(payload) % 4:
                raise ValueError('The stereo audio changed while it was being prepared.')
            stereo = np.frombuffer(payload, dtype='<i2').reshape(-1, 2).astype('float64')
            mixed = stereo.mean(axis=1)
            strongest = float(np.max(np.mean(stereo*stereo, axis=0)))
            cancelled = strongest >= 64 and float(np.mean(mixed*mixed)) < strongest*.01
            target = 1. if cancelled else 0.
            blend = np.full(len(mixed), target)
            if previous != target:
                fade = min(FADE, len(mixed))
                blend[:fade] = np.linspace(previous, target, fade+1)[1:]
            mono = mixed+(stereo[:, 0]-mixed)*blend
            output.writeframesraw(np.clip(np.rint(mono), -32768, 32767).astype('<i2').tobytes())
            previous = target
            samples += len(mixed)
            if cancelled: repaired += len(mixed)
            if progress and samples % (SAMPLE_RATE*2) < WINDOW:
                progress(min(100, samples/total*100))
    if samples != total:
        raise ValueError('The stereo audio changed length while it was being prepared.')
    if progress:progress(100)
    return {'samples': samples, 'repaired_samples': repaired, 'sample_rate': SAMPLE_RATE}
