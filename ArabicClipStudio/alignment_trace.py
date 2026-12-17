"""Optional cached-model diagnostics and offline CTC replay; no cut approvals."""
import io
import json
import math
from pathlib import Path
import unicodedata
import zipfile

from alignment import ArabicAligner, AlignmentError, MODEL_FILES, MODEL_REVISION, _verified, ctc_align
from common import DATA
from passages import apply_structure, speech_units, transcript_key

MAX_FRAMES = 2300
MAX_TRACE_BYTES = 4 * 1024**2


def cached_model(directory):
    return all(_verified(directory/name, size, digest) for name, (size, digest) in MODEL_FILES.items())


def encode_record(record, filename):
    import numpy as np
    frames = np.ascontiguousarray(record['logits'], dtype=np.float32)
    vocab, words = record['vocab'], record['words']
    if (frames.ndim != 2 or not 0 < len(frames) <= MAX_FRAMES or not 1 <= frames.shape[1] <= 256 or
            not np.isfinite(frames).all() or not isinstance(vocab, dict) or len(vocab) != frames.shape[1] or
            not all(isinstance(c, str) and type(i) is int for c, i in vocab.items()) or
            sorted(vocab.values()) != list(range(len(vocab))) or
            not isinstance(words, list) or not 1 <= len(words) <= 64 or
            not all(isinstance(w, str) and 0 < len(w) <= 700 for w in words)):
        raise ValueError('Invalid alignment trace.')
    a, b = record['window_start'], record['window_end']
    channel = record['channel']
    if (type(a) not in (int, float) or type(b) not in (int, float) or not math.isfinite(a+b) or
            not 0 <= a < b <= 86400 or b-a > 45 or type(channel) is not int or not 0 <= channel < 8):
        raise ValueError('Invalid alignment trace clock or channel.')
    buffer = io.BytesIO()
    np.savez_compressed(buffer, logits=frames)
    payload = buffer.getvalue()
    if len(payload) > MAX_TRACE_BYTES:
        raise ValueError('Alignment trace exceeded its size limit.')
    # This is an unconstrained model reading, not an approved transcription.
    probs = np.exp(frames-frames.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    ignored = [i for c, i in vocab.items() if len(c) == 1 and (unicodedata.combining(c) or c == 'ـ')]
    if ignored:
        probs[:, 0] += probs[:, ignored].sum(axis=1)
        probs[:, ignored] = 0
    reverse = {i: c for c, i in vocab.items()}
    reading, previous = [], None
    for label in probs.argmax(axis=1):
        label = int(label)
        if label != previous and label != 0:
            reading.append(' ' if reverse[label] == '|' else reverse[label])
        previous = label
    return ({'file': filename, 'window_start': a, 'window_end': b, 'channel': channel,
             'words': list(words), 'vocab': dict(vocab), 'shape': list(frames.shape),
             'greedy_reading': ''.join(reading)}, payload)


class TraceCollector:
    def __init__(self, project, source, meta):
        self.source, self.meta = source, meta
        self.units, self.aligner = None, None
        self.status = 'source_map_missing'
        # Prefer the failed run's exact packing. Keeping existing clips keeps
        # their older ownership map too; it is not the new failure's clock.
        structure = project.get('selection_run_structure') if 'selection_run_structure' in project else project.get('selection_structure')
        if not isinstance(structure, dict) or structure.get('key') != transcript_key(project.get('segments', []), meta['duration']):
            return
        try:
            # A verified previous-version map is used for diagnosis only. It
            # cannot replace the current selection map or approve any clip.
            self.units = apply_structure(speech_units(project['segments'], meta['duration'], atomic=True), structure)
        except (ValueError, KeyError, TypeError):
            self.status = 'source_map_invalid'
            return
        directory = DATA/'models'/'arabic-alignment'/MODEL_REVISION
        try:
            available = cached_model(directory)
        except OSError:
            available = False
        if not available:
            self.status = 'model_not_cached'
            return
        self.aligner = ArabicAligner(directory=directory, allow_download=False)
        self.status = 'available'

    def collect(self, sample):
        if not sample.get('checked_by_alignment'):
            return {'status': 'edge_not_checked'}, []
        if self.aligner is None:
            return {'status': self.status}, []
        observation = sample.get('observation') or {}
        target, source_clock = observation.get('target_unit'), observation.get('source_clock')
        opening = sample['edge'] == 'opening'
        if (type(target) is not int or not 0 <= target < len(self.units) or
                type(source_clock) not in (int, float) or not math.isfinite(source_clock) or
                abs(self.units[target]['start' if opening else 'end']-source_clock) > .002):
            return {'status': 'source_clock_changed'}, []
        files, records = [], []
        def capture(record):
            if len(records) >= 2:
                return
            filename = Path(sample['file']).stem+f'.trace-{len(records)+1:02d}.npz'
            metadata, payload = encode_record(record, filename)
            records.append(metadata)
            files.append((filename, payload))
        self.aligner.trace = capture
        reply = {'status': 'rejected', 'model_revision': MODEL_REVISION, 'target_unit': target,
                 'source_clock': source_clock, 'edge': sample['edge'], 'records': records}
        try:
            result = self.aligner.edge(self.source, self.units, target, opening, self.meta)
            reply.update(status='matched', matched_join=result['cut'], word_start=result['word_start'], word_end=result['word_end'])
        except AlignmentError as exc:
            from selection import ALIGNMENT_FAILURE_LABELS, AUDIO_CHECK_LABELS
            if exc.check in AUDIO_CHECK_LABELS:
                reply['check'] = exc.check
            if exc.detail in ALIGNMENT_FAILURE_LABELS:
                reply['detail'] = exc.detail
        except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError):
            reply['status'] = 'trace_unavailable'
        finally:
            self.aligner.trace = None
        # A matched diagnostic edge changes no saved clock, clip or approval.
        return reply, files


def load_frames(payload):
    import numpy as np
    if len(payload) > MAX_TRACE_BYTES:
        raise ValueError('Alignment trace is too large.')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.namelist() != ['logits.npy'] or archive.getinfo('logits.npy').file_size > MAX_TRACE_BYTES:
            raise ValueError('Invalid alignment trace array.')
        with archive.open('logits.npy') as source:
            version = np.lib.format.read_magic(source)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(source)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(source)
            else:
                raise ValueError('Unsupported alignment trace header.')
            if (len(shape) != 2 or not 0 < shape[0] <= MAX_FRAMES or not 1 <= shape[1] <= 256 or
                    dtype != np.dtype('float32') or fortran):
                raise ValueError('Invalid alignment trace shape or type.')
    with np.load(io.BytesIO(payload), allow_pickle=False) as stored:
        frames = stored['logits'].copy()
    if not np.isfinite(frames).all():
        raise ValueError('Invalid alignment trace values.')
    return frames


def replay_bundle(path):
    results = []
    with zipfile.ZipFile(path) as archive:
        if archive.getinfo('timing-details.json').file_size > 4*1024**2:
            raise ValueError('Timing details are too large.')
        manifest = json.loads(archive.read('timing-details.json'))
        for sample in manifest['samples'][:8]:
            trace = sample.get('model_trace') or {}
            for record in trace.get('records', [])[:2]:
                filename = record['file']
                if ((Path(filename).name != filename and filename != 'alignment/'+Path(filename).name) or
                        not filename.endswith('.npz')):
                    raise ValueError('Invalid trace filename.')
                if archive.getinfo(filename).file_size > MAX_TRACE_BYTES:
                    raise ValueError('Alignment trace is too large.')
                frames = load_frames(archive.read(filename))
                found = ctc_align(frames, record['words'], record['vocab'])
                results.append({'edge': sample['edge'], 'file': filename,
                    'greedy_reading': record['greedy_reading'], 'window_start': record['window_start'],
                    'words': [{'text': text, 'start': record['window_start']+a, 'end': record['window_start']+b,
                        'score': score, 'match': match, 'character_scores': letters}
                        for text, (a, b), score, match, letters in zip(record['words'], found['spans'],
                            found['scores'], found['matches'], found['character_scores'])]})
    return results


if __name__ == '__main__':
    import sys
    print(json.dumps(replay_bundle(sys.argv[1]), ensure_ascii=False, indent=2))
