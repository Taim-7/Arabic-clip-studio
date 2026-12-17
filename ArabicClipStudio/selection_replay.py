"""Recheck saved source decisions with fresh audio, without model inference.

Only exact captured requests can return a reply. Their ordinary source,
meaning and final-cut validators still run. An interrupted run can only
recover cuts that reached final approval. Neither mode calls a text model
or fabricates a reply. Saved clips remain protected.
"""
import copy
import hashlib
import json
from collections import defaultdict, deque

from common import identifier, settings
from passages import SELECTION_VERSION, transcript_key
import selection_trace


class ReplayRequestError(Exception):
    """Abort selection instead of treating a cache miss as a model verdict."""


def request_key(model, prompt, schema, tokens):
    data = [model, prompt, schema, tokens]
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def cut_key(row):
    return row['unit_start'], row['unit_end'], row['selection_text']


class Replay:
    _availability_cache = {}

    def __init__(self, project, data, expected_run=None, *, recover_checked=False):
        from common import finite
        duration = project.get('meta', {}).get('duration')
        # Validate without changing the JSON number representation used by the
        # original transcript hash (100 and 100.0 have different encodings).
        finite(duration, 'Saved recording duration', .1, 86400)
        current = transcript_key(project.get('segments', []), duration)
        stored_segments = data.get('segments') if isinstance(data, dict) else None
        if (not isinstance(stored_segments, list) or any(not isinstance(row, dict) or
                row.get('words') is not None and (not isinstance(row['words'], list) or
                    any(not isinstance(word, dict) for word in row['words'])) for row in stored_segments)):
            raise ValueError('The saved selection source is invalid. Use Find clips for a new review.')
        interrupted = data.get('complete') is False
        if (data.get('format') != 'acs-selection-trace-v1' or
                data.get('project_id') != project['id'] or data.get('selection_version') != SELECTION_VERSION or
                (data.get('complete') is not True and not (recover_checked and interrupted and
                    data.get('checked_recovery') is not True and
                    project.get('selection_trace_run') in (None, data.get('job_id')))) or
                data.get('limited') is not False or
                data.get('duration') != duration or data.get('transcript_key') != current or
                not isinstance(data.get('segments'), list) or
                transcript_key(data['segments'], duration) != current or
                data.get('media_revision', 0) != project.get('media_revision', 0) or
                expected_run is not None and data.get('job_id') != expected_run):
            raise ValueError('This saved run is incomplete or no longer matches the source. Use Find clips for a new review.')
        identifier(data.get('job_id'))
        self.recovery_targets = set()
        self.recovery_audio_rejections = {}
        if interrupted:
            rows = data.get('diagnostic_decisions')
            if not isinstance(rows, list) or len(rows) > 2048:
                raise ValueError('This interrupted run has no final clip decisions to recover.')
            for row in rows:
                if (not isinstance(row, dict) or type(row.get('unit_start')) is not int or
                        type(row.get('unit_end')) is not int or not 0 <= row['unit_start'] <= row['unit_end'] or
                        not isinstance(row.get('selection_text'), str) or not row['selection_text'].strip()):
                    continue
                if row.get('status') == 'accepted_in_run' and row.get('stage') == 'final':
                    methods = row.get('audio_edge_methods')
                    if (isinstance(methods, dict) and set(methods) == {'opening', 'ending'} and
                            all(isinstance(value, str) and value for value in methods.values()) and
                            finite(row.get('start'), 'Saved checked start', 0, duration) <
                            finite(row.get('end'), 'Saved checked end', 0, duration)):
                        self.recovery_targets.add(cut_key(row))
                elif row.get('status') == 'rejected_audio' and isinstance(row.get('reason'), str):
                    self.recovery_audio_rejections[cut_key(row)] = {field: copy.deepcopy(row[field])
                        for field in ('start', 'end', 'reason', 'checks', 'alignment', 'speech') if field in row}
            if not 1 <= len(self.recovery_targets) <= 100:
                raise ValueError('This interrupted run has no final clip decisions to recover.')
        self.capabilities = selection_trace.checked_capabilities(data.get('capabilities'))
        self.boundary_seeds = selection_trace.checked_boundary_seeds(data.get('boundary_seeds',[]))
        report = data.get('report', {})
        if not isinstance(report, dict):
            raise ValueError('The saved selection report is invalid.')
        options = data.get('options')
        if (not isinstance(options, dict) or not all(k in options for k in
                ('ollama', 'min_length', 'max_length', 'clip_count')) or
                not isinstance(options['ollama'], str) or not options['ollama']):
            raise ValueError('This saved run has no complete local-AI selection settings.')
        # Absence in an older trace means that run used the full 15-minute ceiling.
        self.options = settings({**project.get('settings', {}), 'automatic_limit':900, **options})
        if self.options['max_length'] > 600 and not self.supports('whole_source_passage_inventory'):
            raise ValueError('The earlier selection format did not support cuts longer than ten minutes.')
        self.runtime_version = report.get('ollama_version', '')
        if not isinstance(self.runtime_version, str):
            raise ValueError('The saved local-model runtime is invalid.')
        self.excluded = copy.deepcopy(data.get('excluded'))
        if self.excluded is None:
            # Older captures did not store the initial exclusion list. Their
            # zero-exclusion runs can still replay; strict request matching
            # aborts if a later repair needs an unavailable earlier request.
            if report.get('excluded') != 0:
                raise ValueError('This older saved run lacks its exclusions. Use Find clips for a new review.')
            self.excluded = []
        if not isinstance(self.excluded, list) or len(self.excluded) > 2100:
            raise ValueError('The saved exclusion list is invalid.')
        for row in self.excluded:
            if not isinstance(row, dict) or not isinstance(row.get('selection_text', ''), str):
                raise ValueError('The saved exclusion list is invalid.')
            a = finite(row.get('start'), 'Saved excluded start', 0, duration)
            b = finite(row.get('end'), 'Saved excluded end', a, duration)
            if a >= b: raise ValueError('The saved exclusion list is invalid.')
        calls = data.get('calls')
        if not isinstance(calls, list) or not 1 <= len(calls) <= selection_trace.MAX_CALLS:
            raise ValueError('This saved run has no complete model replies to reuse.')
        self.pending = defaultdict(deque)
        for call in calls:
            if (not isinstance(call, dict) or
                    call.get('model') != options['ollama'] or not isinstance(call.get('prompt'), str) or
                    not isinstance(call.get('schema'), dict) or
                    type(call.get('tokens')) is not int or not 1 <= call['tokens'] <= 2400):
                raise ValueError('This saved run contains an unavailable or invalid model response.')
            if not (call.get('status') == 'returned' and isinstance(call.get('reply'), dict) or
                    call.get('status') == 'error' and call.get('error_type') == 'ValueError'):
                raise ValueError('This saved run contains an unavailable or invalid model response.')
            key = request_key(call['model'], call['prompt'], call['schema'], call['tokens'])
            self.pending[key].append({k: copy.deepcopy(call[k]) for k in
                                     ('status', 'reply', 'error_type') if k in call})
        self.data = copy.deepcopy(data)
        self.used = 0
        self.failed_replayed = 0

    @classmethod
    def load(cls, project, expected_run=None, *, recover_checked=False):
        path = selection_trace.DATA/'selection-traces'/(identifier(project['id'])+'.json')
        try:
            if path.stat().st_size > selection_trace.MAX_BYTES:
                raise ValueError('The saved selection trace exceeds its size limit.')
            payload = path.read_bytes()
            if len(payload) > selection_trace.MAX_BYTES:
                raise ValueError('The saved selection trace exceeds its size limit.')
            return cls(project, json.loads(payload), expected_run, recover_checked=recover_checked)
        except (OSError, TypeError, KeyError) as exc:
            raise ValueError('No usable saved selection trace is available. Use Find clips for a new review.') from exc

    def has_request(self, model, prompt, schema, tokens=1200):
        """Optional newer reads may replay only when this exact reply exists."""
        return bool(self.pending.get(request_key(model, prompt, schema, tokens)))

    def invoke(self, model, prompt, schema, tokens=1200):
        key = request_key(model, prompt, schema, tokens)
        if not self.pending.get(key):
            raise ReplayRequestError('The saved replies do not contain this exact source review. '
                                     'Saved clips were kept. Use Find clips for a new review.')
        call = self.pending[key].popleft()
        if call['status'] == 'error':
            self.failed_replayed += 1
            # Preserve the ordinary invalid-response path, never invent a
            # successful answer or repeat an arbitrary saved exception text.
            raise ValueError('The saved model response could not be validated.')
        self.used += 1
        return call['reply']

    @classmethod
    def available(cls, project):
        return cls.retry_mode(project) is not None

    @classmethod
    def retry_mode(cls, project):
        """A diagnostic download alone does not prove that replies can replay."""
        try:
            path = selection_trace.DATA/'selection-traces'/(identifier(project['id'])+'.json')
            stat = path.stat()
            cache_key = (str(path), stat.st_mtime_ns, stat.st_size, project.get('revision'),
                         project.get('media_revision', 0), project.get('selection_trace_run'), SELECTION_VERSION,
                         transcript_key(project.get('segments', []), project.get('meta', {}).get('duration')))
            if cache_key in cls._availability_cache:
                return cls._availability_cache[cache_key]
            replay = cls.load(project, recover_checked=True)
            mode = 'recover_checked' if replay.recovery_targets else 'audio'
            if len(cls._availability_cache) >= 16:
                cls._availability_cache.clear()
            cls._availability_cache[cache_key] = mode
            return mode
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def check_source(self, project):
        duration = project.get('meta', {}).get('duration')
        if (duration != self.data['duration'] or
                transcript_key(project.get('segments', []), duration) != self.data['transcript_key'] or
                project.get('media_revision', 0) != self.data.get('media_revision', 0)):
            raise ReplayRequestError('The source changed during the audio retry. '
                                     'Saved clips were kept. Use Find clips for a new review.')

    def supports(self, name):
        return self.capabilities.get(name) == selection_trace.CAPABILITIES.get(name) and name in self.capabilities

    def save(self, project, job_id, analysis):
        # Save only after a completed recheck. A failed replay never overwrites
        # the earlier complete requests/replies with a partial cache.
        recorder = selection_trace.Recorder(project, job_id, self.options, excluded=self.excluded,
            capabilities=self.capabilities if 'capabilities' in self.data else None,
            boundary_seeds=self.boundary_seeds)
        recorder.data['calls'] = copy.deepcopy(self.data['calls'])
        recorder.data['replayed_from'] = self.data['job_id']
        recorder.data['replayed_responses'] = self.used
        recorder.data['replayed_invalid_responses'] = self.failed_replayed
        recorder.data['fresh_text_model_calls'] = 0
        if self.recovery_targets:
            recorder.data['checked_recovery'] = True
        # Recovery rechecks a bounded part of an interrupted run. Do not
        # advertise that capture as a complete search on the next retry.
        return recorder.finish(analysis, complete=not self.recovery_targets)
