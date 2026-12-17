"""Record exact local-model requests and replies for offline diagnosis.

One bounded latest-run file per project. No recording bytes, file paths,
model download or additional inference; capture never grants clip approval.
"""
import copy
import io
import json
import logging
import time
import zipfile

from common import APP_VERSION, DATA, atomic_json, identifier
from passages import SELECTION_VERSION, transcript_key

MAX_BYTES = 64 * 1024**2
MAX_CALLS = 1536
RESPONSE_CODES=frozenset({'duplicate_fields','non_finite_number','envelope_shape','output_limit',
    'incomplete_reply','response_shape','nested_json','invalid_json','not_object','invalid_unicode'})
PRIOR_CAPABILITIES = {'focused_equal_score': 1, 'audio_source_repair': 1,
                'audio_source_feedback': 1, 'audited_titles': 1,
                'distributed_source_repairs': 1, 'editorial_references': 1,
                'editorial_semantic_recheck': 1, 'source_edge_context_repair': 1,
                'source_edge_content': 1, 'source_edge_references': 1,
                'source_edge_context_crosscheck': 1, 'duration_recovery': 1,
                'source_edge_cut_actions': 1, 'blocked_source_recovery': 1,
                'owned_audio_source_repair': 1, 'owned_source_repair': 1,
                'native_source_edges': 1, 'source_edge_intents': 1, 'selected_evidence_correction': 1,
                'source_gate_coverage': 1, 'owned_question_edge_limits': 1,'source_event_boundaries':1,
                'source_ending_closure':1,'source_passage_context':1,'source_passage_recovery':1,
                'source_literal_passages':1,'source_scene_search':1,'source_scene_drafts':1,'source_scene_recovery':1,
                'source_scene_edge_menus':1,'editorial_verdict_rows':1,'source_scene_final_repairs':1,
                'source_scene_native_clause_choices':1,'source_scene_coverage_gaps':1,'source_scene_text_review':1,
                'source_scene_dependency_review':1, 'grounded_scene_review':1, 'source_scene_audience_context':1}
CAPABILITIES = {**PRIOR_CAPABILITIES, 'whole_source_read': 1, 'whole_source_final_review': 1,
                'whole_source_boundary_repairs': 1, 'whole_source_dependency_repairs': 1,
                'whole_source_review_recovery': 1, 'whole_source_passage_edges': 1,
                'whole_source_qa_repairs': 1, 'whole_source_end_pause': 1,
                'whole_source_coverage_pass': 1, 'whole_source_settled_ending': 1,
                'whole_source_discovery_recovery': 1, 'whole_source_ordered_windows': 1,
                'whole_source_context_audit': 1, 'whole_source_cut_scope': 1,
                'whole_source_scope_recovery': 1, 'whole_source_context_correction': 1,
                'whole_source_ending_review': 1, 'whole_source_range_recovery': 1,
                'whole_source_ending_conflict_review': 1, 'whole_source_constrained_endings': 1,
                'whole_source_audio_coverage': 1, 'whole_source_question_coverage': 1,
                'whole_source_passage_inventory': 1,'whole_source_quality_checks': 1, 'whole_source_continuity': 1}


def checked_capabilities(value=None):
    if value is None:
        return {}
    if (not isinstance(value, dict) or any(k not in CAPABILITIES or type(v) is not int or
            v != CAPABILITIES[k] for k, v in value.items())):
        raise ValueError('The saved run uses unsupported selection behaviour. Use Find clips for a new review.')
    return dict(value)


def checked_boundary_seeds(value):
    if (not isinstance(value,list) or len(value)>100 or any(
            not isinstance(row,dict) or set(row)!={'first','last','source_sha256'} or
            type(row['first']) is not int or type(row['last']) is not int or
            not 0<=row['first']<row['last'] or
            not isinstance(row['source_sha256'],str) or len(row['source_sha256'])!=64 or
            any(c not in '0123456789abcdef' for c in row['source_sha256']) for row in value)):
        raise ValueError('The saved cut-repair source references are invalid.')
    return copy.deepcopy(value)


class Recorder:
    def __init__(self, project, job_id, options, excluded=None, capabilities=None, boundary_seeds=None):
        self.path=DATA/'selection-traces'/(identifier(project['id'])+'.json')
        self.saved=False
        segments=[{name:copy.deepcopy(row[name]) for name in
            ('start','end','text','original_text','words','review') if name in row}
            for row in project.get('segments',[])]
        duration=project['meta']['duration']
        self.data={'format':'acs-selection-trace-v1','app_version':APP_VERSION,
            'selection_version':SELECTION_VERSION,'project_id':project['id'],
            'job_id':identifier(job_id),'transcript_key':transcript_key(segments,duration),
            'duration':duration,'segments':segments,
            'options':{name:copy.deepcopy(options[name]) for name in
                ('ollama','min_length','max_length','clip_count','language','automatic_limit') if name in options},
            'calls':[],'complete':False,'limited':False,
            'media_revision':project.get('media_revision',0)}
        if capabilities is not None:
            self.data['capabilities'] = checked_capabilities(capabilities)
        if excluded is not None:
            self.data['excluded']=[{name:copy.deepcopy(row[name]) for name in
                ('start','end','selection_text') if name in row} for row in excluded]
        if boundary_seeds:
            self.data['boundary_seeds'] = checked_boundary_seeds(boundary_seeds)
        self.bytes=len(json.dumps(self.data,ensure_ascii=False,indent=2).encode('utf-8'))

    def _save(self):
        try:
            if len(json.dumps(self.data,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8'))>MAX_BYTES:
                self.saved=False
                return
            atomic_json(self.path,self.data)
            self.saved=True
        except (OSError,ValueError,TypeError):
            self.saved=False
            logging.getLogger('studio').warning('Selection trace could not be saved; clip checks continue normally.')

    def invoke(self, generate, model, prompt, schema, tokens=1200):
        entry={'model':model,'prompt':prompt,'schema':copy.deepcopy(schema),'tokens':tokens}
        started = time.perf_counter()
        try:
            reply=generate(model,prompt,schema,tokens)
        except Exception as exc:
            entry.update(status='error',error_type=type(exc).__name__,
                         elapsed_seconds=round(time.perf_counter()-started,3))
            if isinstance(exc,ValueError) and getattr(exc,'response_code',None) in RESPONSE_CODES:
                entry['response_code']=exc.response_code
            self.record(entry)
            raise
        entry.update(status='returned',reply=copy.deepcopy(reply),
                     elapsed_seconds=round(time.perf_counter()-started,3))
        self.record(entry)
        return reply

    def record(self, entry):
        try:
            encoded=json.dumps(entry,ensure_ascii=False,indent=2,allow_nan=False)
            size=len(encoded.encode('utf-8'))+4*(encoded.count('\n')+1)+2
            if len(self.data['calls'])>=MAX_CALLS or self.bytes+size>MAX_BYTES-1024**2:
                self.data['limited']=True
            else:
                self.data['calls'].append(entry)
                self.bytes+=size
            self._save()
        except (OSError,ValueError,TypeError):
            self.saved=False
            logging.getLogger('studio').warning('Selection trace capture failed; clip checks continue normally.')

    def finish(self, analysis, complete=True):
        timing = {}
        for call in self.data['calls']:
            stage = call['prompt'].partition('\n')[0]
            if not stage.startswith('STAGE: ') or 'elapsed_seconds' not in call:
                continue
            entry = timing.setdefault(stage.removeprefix('STAGE: '),{'calls':0,'seconds':0})
            entry['calls'] += 1
            entry['seconds'] += call['elapsed_seconds']
        if timing:
            for entry in timing.values():
                entry['seconds'] = round(entry['seconds'],3)
            analysis.setdefault('report',{})['model_stage_timing'] = timing
        for field in ('report','structure','diagnostics','diagnostic_decisions'):
            if field in analysis:self.data[field]=copy.deepcopy(analysis[field])
        self.data['complete']=bool(complete)
        self._save()
        return self.saved


def create_bundle(project):
    path=DATA/'selection-traces'/(identifier(project['id'])+'.json')
    if not path.is_file() or path.stat().st_size>MAX_BYTES:
        raise ValueError('No saved selection trace is available for this project.')
    payload=path.read_bytes()
    stored=json.loads(payload)
    latest = project.get('selection_trace_run') or project.get('selection_warning_run')
    if (latest is not None and
            (not isinstance(stored,dict) or stored.get('job_id')!=latest)):
        raise ValueError('No saved trace is available for the latest selection run. An earlier run cannot describe its result.')
    duration=project.get('meta',{}).get('duration')
    if (not isinstance(stored,dict) or stored.get('format')!='acs-selection-trace-v1' or
            stored.get('project_id')!=project['id'] or
            stored.get('transcript_key')!=transcript_key(project.get('segments',[]),duration)):
        raise ValueError('The transcript changed since this trace. Its earlier replies cannot describe the edited source.')
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('selection-trace.json',payload)
        archive.writestr('README.txt',
            'This diagnostic download contains the saved transcript, native word clocks, source maps, '
            'and exact local-model requests and decoded replies from the latest selection run.\n'
            'It contains no recording media or recording file path. Review it before sharing.\n'
            'complete=false means the run ended early. limited=true means not every call could be retained.\n'
            'replayed_from identifies a later audio recheck using the exact saved text-model replies; '
            'it does not represent fresh text-model inference.\n'
            'checked_recovery=true means the later job rechecked previously finished cuts only. '
            'The original search remains incomplete.\n'
            'These replies may be mistaken. Downloading this file changes no transcript, clip, approval or export.\n')
    return buffer.getvalue()
