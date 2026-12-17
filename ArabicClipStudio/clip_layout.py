"""Keep a saved clip's source row IDs stable across later searches.

Layouts describe source ownership and packing, never clip approval. They
retain the exact text/clock key and share one copy per project and layout.
"""
import copy
import hashlib
import json

from passages import SELECTION_VERSION, apply_structure, speech_units, transcript_key

FIELDS = ('version', 'key', 'spans', 'packing_edges')


def _digest(layout):
    return hashlib.sha256(json.dumps(layout, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _units(project, layout):
    duration = project['meta']['duration']
    if (not isinstance(layout, dict) or layout.get('version') != SELECTION_VERSION or
            layout.get('key') != transcript_key(project.get('segments', []), duration)):
        raise ValueError('The saved clip source layout no longer matches the transcript.')
    # Validate explicitly. speech_units falls back to ordinary source rows for
    # an invalid global map, which cannot describe an existing proof's IDs.
    return apply_structure(speech_units(project['segments'], duration, atomic=True), layout)


def bind_layout(project, clips, structure, *, method='ollama'):
    """Attach matching existing row IDs; grant no new checks or alignment."""
    if not any(c.get('method') == method and 'source_layout' not in c for c in clips):
        return
    if not isinstance(structure, dict):
        return
    layout = {field: copy.deepcopy(structure[field]) for field in FIELDS if field in structure}
    try:
        units = _units(project, layout)
        identity = _digest(layout)
    except (ValueError, TypeError, KeyError, IndexError):
        return
    matched = []
    for clip in clips:
        first, last = clip.get('unit_start'), clip.get('unit_end')
        if (clip.get('method') == method and 'source_layout' not in clip and
                clip.get('selection_version') == SELECTION_VERSION and
                type(first) is int and type(last) is int and 0 <= first <= last < len(units) and
                clip.get('selection_text') == ' '.join(u['text'] for u in units[first:last+1])):
            matched.append(clip)
    if matched:
        project.setdefault('selection_layouts', {})[identity] = layout
        for clip in matched:
            clip['source_layout'] = identity


def units_for_clip(project, clip, cache=None):
    """Resolve this clip's original layout, refusing a missing or stale one."""
    cache = {} if cache is None else cache
    reference = clip.get('source_layout')
    identity = ('saved', reference) if isinstance(reference, str) else ('global', None)
    if 'source_layout' in clip:
        layouts = project.get('selection_layouts', {})
        layout = layouts.get(reference) if isinstance(reference, str) and isinstance(layouts, dict) else None
        if (not isinstance(reference, str) or len(reference) != 64 or not isinstance(layout, dict) or
                _digest(layout) != reference):
            raise ValueError('The saved source layout for this clip is missing or has changed. Recheck the cut.')
        if identity not in cache:
            cache[identity] = _units(project, layout)
    elif identity not in cache:
        duration = (project.get('meta') or {}).get('duration') or max(
            (s['end'] for s in project.get('segments', [])), default=0)
        cache[identity] = speech_units(project.get('segments', []), duration, project.get('selection_structure'))
    return cache[identity]


def prune_layouts(project):
    """Retain only layouts still used by saved clips."""
    used = {c['source_layout'] for c in project.get('clips', []) if isinstance(c.get('source_layout'), str)}
    layouts = project.get('selection_layouts', {})
    kept = {name: layout for name, layout in layouts.items() if name in used} if isinstance(layouts, dict) else {}
    if kept:
        project['selection_layouts'] = kept
    else:
        project.pop('selection_layouts', None)
