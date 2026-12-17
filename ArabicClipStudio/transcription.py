"""Sequential Whisper inference sized for an 8 GB laptop GPU."""
import gc
import logging
import os
import time
import math
from common import (DATA, JobProgress, configure_cuda, disable_audio_telemetry,
                    invalidate_source_reviews, save_project, settings)
from media import timeline_audio
from timing import reliable_word_times


class _InferenceFailure(Exception):
    def __init__(self, error):
        self.error = error


def _inference_call(function, *args, **kwargs):
    # Only failures inside the recogniser can trigger a device restart. Progress
    # callbacks and transcript saves run outside this wrapper.
    try:
        return function(*args, **kwargs)
    except (RuntimeError, OSError) as exc:
        raise _InferenceFailure(exc) from exc


def _cuda_failure(error):
    if not isinstance(error, RuntimeError):
        return False
    return any(term in str(error).lower() for term in
               ('cuda', 'cudnn', 'cublas', 'gpu', 'out of memory',
                'compute capability', 'compute type', 'float16', 'nvidia driver'))


def transcribe(path, options, duration, progress, checkpoint):
    progress('Preparing audio on the recording timeline', 1)
    with timeline_audio(path, duration, lambda pct: progress('Preparing audio on the recording timeline', 1+min(1, pct/100))) as audio:
        return _transcribe_audio(audio, options, duration, progress, checkpoint)


def pack_segment(segment, duration):
    text = segment.text.strip()
    a, b = float(segment.start), float(segment.end)
    if not text or not math.isfinite(a+b):
        return None
    a, b = max(0., a), min(duration, b)
    if b <= a:
        return None
    words = []
    for word in segment.words or []:
        start, end = float(word.start), float(word.end)
        if not math.isfinite(start+end):
            continue
        start, end = max(0., start), min(duration, end)
        if word.word.strip() and end >= start:
            words.append({'start': start, 'end': end, 'text': word.word.strip(),
                          'probability': round(float(word.probability), 3)})
    if words:
        a = min(a, min(w['start'] for w in words))
        b = max(b, max(w['end'] for w in words))
    uncertain = bool(words) and not reliable_word_times(words, duration)
    return {'start': round(a, 6), 'end': round(b, 6), 'text': text, 'original_text': text, 'words': words,
            'review': bool(uncertain or segment.avg_logprob < -.7 or
                           (words and sum(w['probability'] for w in words)/len(words) < .65))}


def _transcribe_audio(path, options, duration, progress, checkpoint):
    configure_cuda()
    disable_audio_telemetry()
    from faster_whisper import WhisperModel
    import ctranslate2
    requested = options['device']
    try:
        gpu = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        gpu = False
    if requested == 'cuda' and not gpu:
        raise RuntimeError('CUDA was requested but no usable CUDA device was found. Run GPU diagnostics or choose Automatic.')
    use_gpu = requested != 'cpu' and gpu
    attempts = [('cuda', 'int8_float16'), ('cpu', 'int8')] if use_gpu and requested == 'auto' else [('cuda', 'int8_float16')] if use_gpu else [('cpu', 'int8')]
    warnings = []
    for device, compute in attempts:
        model = None
        stream = None
        try:
            progress(f'Loading {options["model"]} on {device.upper()}. The first run downloads model files.', 2)
            model = _inference_call(WhisperModel, options['model'], device=device, compute_type=compute,
                                 cpu_threads=min(8, os.cpu_count() or 4), num_workers=1,
                                 download_root=str(DATA/'models'))
            language = options.get('language', 'auto')
            # An Arabic prompt/language can turn English speech into Arabic
            # paraphrases that cannot be aligned to the spoken words.
            prompt = options.get('vocabulary') or None
            stream, _ = _inference_call(model.transcribe, str(path),
                                         language=None if language == 'auto' else language,
                                         multilingual=language == 'auto', task='transcribe', beam_size=5,
                                         vad_filter=True, vad_parameters={'min_silence_duration_ms': 800},
                                         word_timestamps=True, condition_on_previous_text=False,
                                         hallucination_silence_threshold=2.0, initial_prompt=prompt)
            segments = []
            last_checkpoint = time.monotonic()
            stream = iter(stream)
            while True:
                try:
                    segment = _inference_call(next, stream)
                except StopIteration:
                    break
                packed = pack_segment(segment, duration)
                if packed is None:
                    continue
                segments.append(packed)
                b = packed['end']
                now = time.monotonic()
                if len(segments) == 1 or len(segments) % 10 == 0 or now - last_checkpoint >= 15:
                    checkpoint(segments, device, compute, warnings)
                    last_checkpoint = now
                progress(f'Transcribing on {device.upper()} · {int(b//60)}:{int(b%60):02} processed', min(95, 5+int(90*b/duration)))
            if not segments:
                raise ValueError('No speech was detected. Check the audio track and volume.')
            checkpoint(segments, device, compute, warnings)
            return segments, device, compute, warnings
        except _InferenceFailure as failure:
            if device != 'cuda' or requested == 'cuda' or not _cuda_failure(failure.error):
                raise failure.error from None
            warnings.append('CUDA failed; transcription restarted on CPU: ' + str(failure.error)[:250])
            progress(warnings[-1], 1)
        finally:
            if stream is not None and hasattr(stream, 'close'):
                try:
                    stream.close()
                except Exception:
                    logging.getLogger('studio').warning('Could not close transcription stream', exc_info=True)
            stream = None
            if model is not None:
                del model
            gc.collect()
    raise RuntimeError('Transcription could not start.')


def checkpoint_project(project, segments, device, compute, warnings):
    invalidate_source_reviews(project)
    project.update({'segments': segments, 'device': device, 'compute': compute, 'warnings': warnings,
                    'transcription_warnings': warnings, 'selection_warnings': [],
                    'audio_timeline_version': 1, 'audio_timeline_method': 'decoded_timeline'})
    save_project(project)


if __name__ == '__main__':
    import sys
    import time
    from common import read_json, load_project, save_project
    job_path = DATA/'jobs'/(sys.argv[1]+'.json')
    job = read_json(job_path)
    project = load_project(job['project_id'])

    progress = JobProgress(job_path, job)

    def checkpoint(segments, device, compute, warnings):
        checkpoint_project(project, segments, device, compute, warnings)

    project['settings'] = settings(job.get('options', project['settings']))
    project['transcription_settings'] = {name: project['settings'][name]
                                        for name in ('model', 'language', 'vocabulary')}
    project['transcription_settings']['protocol'] = 'spoken-language-v1'
    transcribe(project['source'], project['settings'], project['meta']['duration'], progress, checkpoint)
