"""Import human-reviewed ranges tied to one unchanged transcript.

The plan supplies editorial choices only. It cannot supply audio approval,
new timestamps, transcript edits, a path or project settings.
"""
import copy
import hashlib
import re
import subprocess

import media
from clip_layout import bind_layout, prune_layouts
from common import MAX_CLIP_SECONDS
from passages import SELECTION_VERSION, apply_structure, make_clip, normalise, passage_choice, speech_units, transcript_key
from recording_identity import assert_source_unchanged
from section_recovery import packing_edges
import ending_closure
from editorial_review import mixed_script_errors
import passage_context
from timing import aligned_caption_timing, aligned_source_coverage, valid_caption_timing

FORMAT = 'acs-reviewed-passages-v1'
MAX_CUTS = 12
AUDIO_ERRORS = (ImportError,OSError,ValueError,RuntimeError,subprocess.TimeoutExpired)


def source_digest(units, first, last):
    return hashlib.sha256(' '.join(u['text'] for u in units[first:last+1]).encode('utf-8')).hexdigest()


def source_choices(project, plan):
    if (not isinstance(plan,dict) or set(plan)!={'format','transcript_key','duration','passages'} or
            plan['format']!=FORMAT or not isinstance(plan['passages'],list) or
            not 1<=len(plan['passages'])<=MAX_CUTS):
        raise ValueError('Choose a valid reviewed clips file.')
    segments=project.get('segments',[])
    duration=project.get('meta',{}).get('duration')
    if (not segments or type(duration) not in (int,float) or type(plan['duration']) not in (int,float) or
            duration!=plan['duration'] or plan['transcript_key']!=transcript_key(segments,duration)):
        raise ValueError('These reviewed clips are for a different transcript or recording. Open the matching project.')
    atomic=speech_units(segments,duration,atomic=True)
    entries=[]
    for entry in plan['passages']:
        if (not isinstance(entry,dict) or set(entry)!={'first','last','text_sha256','title','reason'} or
                type(entry['first']) is not int or type(entry['last']) is not int or
                not 0<=entry['first']<=entry['last']<len(atomic) or
                not isinstance(entry['text_sha256'],str) or not re.fullmatch('[0-9a-f]{64}',entry['text_sha256']) or
                not isinstance(entry['title'],str) or not 1<=len(entry['title'].strip())<=150 or
                not isinstance(entry['reason'],str) or not 1<=len(entry['reason'].strip())<=500):
            raise ValueError('A reviewed passage has invalid source rows or a missing description.')
        a,b=entry['first'],entry['last']
        if entry['text_sha256']!=source_digest(atomic,a,b):
            raise ValueError('The words for a reviewed passage no longer match the plan.')
        if mixed_script_errors(' '.join(u['text'] for u in atomic[a:b+1])):
            raise ValueError('A reviewed passage contains corrupted subtitle words. Correct the saved transcript first.')
        if (passage_context.opening_dependent(atomic,a,b) or ending_closure.fragment(atomic,a,b) or
                ending_closure.topic_stub(atomic,a,b)):
            raise ValueError('A reviewed passage has an incomplete source boundary.')
        entries.append(entry)
    entries.sort(key=lambda r:r['first'])
    if any(a['last']>=b['first'] for a,b in zip(entries,entries[1:])):
        raise ValueError('The reviewed passages overlap.')
    spans=[{'first':r['first'],'last':r['last'],'kind':'statement','question_end':-1} for r in entries]
    edges=set(packing_edges(atomic))
    for span in spans:
        edges.update((span['first'],span['last']+1))
    layout={'version':SELECTION_VERSION,'key':plan['transcript_key'],'spans':spans,'packing_edges':sorted(edges)}
    units=apply_structure(atomic,layout)
    starts={u['_source_first']:i for i,u in enumerate(units)}
    ends={u['_source_last']:i for i,u in enumerate(units)}
    candidates=[]
    for entry in entries:
        a,b=starts[entry['first']],ends[entry['last']]
        choice=passage_choice(units,a,b,.2,MAX_CLIP_SECONDS)
        if choice is None:
            raise ValueError('A reviewed passage no longer has a complete continuous source range.')
        clip=make_clip(units,choice,duration,MAX_CLIP_SECONDS,'manual')
        clip.update(title=entry['title'].strip(),reason=entry['reason'].strip())
        candidates.append(clip)
    return units,layout,candidates


class AudioChecker:
    def __init__(self, project, progress=None):
        self.progress=progress
        self.project=project
        self.aligner=self.reader=None

    def check(self, source, units, clip, meta):
        try:
            return media.refine_audio_edges(source,units,clip,MAX_CLIP_SECONDS,meta)
        except AUDIO_ERRORS as native:
            if self.progress is None:
                raise
            from alignment import ArabicAligner
            from speech_edges import Reader
            saved=getattr(native,'verified_edges',{})
            segments=self.project['segments']
            try:
                if self.aligner is None:
                    self.aligner=ArabicAligner(self.progress)
                cut=self.aligner.repair(source,units,clip,MAX_CLIP_SECONDS,meta,**({'verified_edges':saved} if saved else {}))
                if not aligned_source_coverage(cut,units):
                    raise ValueError('The Arabic reading does not cover the exact selected words.')
                cut['caption_timing']=aligned_caption_timing(cut,units,segments,cut.pop('_caption_anchors',()))
                return cut
            except AUDIO_ERRORS as alignment_error:
                options=self.project.get('settings',{})
                if self.reader is None:
                    self.reader=Reader(options.get('model','large-v3'),self.progress,
                        language=options.get('language','auto'),compact_phrases=True,
                        context_consensus=True,corroborated_context=True)
                saved={**getattr(alignment_error,'verified_edges',{}),**saved}
                return self.reader.repair(source,units,clip,MAX_CLIP_SECONDS,meta,segments,
                    **({'verified_edges':saved} if saved else {}))


def checked_project(project, plan, progress=None):
    """Check the recording first; return a new state without saving it."""
    units,layout,candidates=source_choices(project,plan)
    meta=media.selection_source(project)
    source=project['source'];segments=project['segments']
    checked=[];failed=[];held=[]
    checker=AudioChecker(project,progress)
    for index,clip in enumerate(candidates):
        if progress is not None:
            progress(f'Checking both audio edges · clip {index+1}/{len(candidates)}',5+int(90*index/len(candidates)))
        try:
            cut=checker.check(source,units,clip,meta)
            a,b=clip['unit_start'],clip['unit_end']
            aligned=cut.get('audio_alignment') is not None
            if (cut.get('audio_edges_checked') is not True or
                    not 0<=cut['start']<cut['end']<=project['meta']['duration'] or
                    not .2<=round(cut['end']-cut['start'],3)<=MAX_CLIP_SECONDS or
                    (not aligned and (cut['start']>units[a]['start'] or cut['end']<units[b]['end'])) or
                    (aligned and (not aligned_source_coverage(cut,units) or not valid_caption_timing(cut,segments))) or
                    (cut['unit_start'],cut['unit_end'])!=(a,b) or cut['selection_text']!=clip['selection_text']):
                raise ValueError('The audio join does not cover the exact reviewed source.')
            captions=media.clip_subtitle_events(segments,cut)
            if normalise(' '.join(text for _,_,text in captions))!=normalise(cut['selection_text']):
                raise ValueError('Caption words do not match the reviewed passage at these cut times.')
            cut.update(method='manual',reviewed_plan=True,user_edited=True,selected=True,
                       timing_review=False,needs_context=False,context_reviewed=False,
                       single_point_reviewed=False,cut_audited=False,boundary_reviewed=False)
            checked.append(cut)
        except AUDIO_ERRORS as exc:
            failed.append({'title':clip['title'],'reason':str(exc)[:240]})
            held.append({**clip,'selected':False,'timing_review':True,'needs_context':True,
                'audio_edges_checked':False,'audio_failure_reason':'both'})
    assert_source_unchanged(project)
    updated=copy.deepcopy(project)
    clips=updated.setdefault('clips',[])
    added=already=refreshed=0
    stored=[]
    for cut in checked:
        duplicate=next((c for c in clips if abs(c['start']-cut['start'])<=.001 and abs(c['end']-cut['end'])<=.001),None)
        if duplicate is not None:
            already+=1
            # The user chose to recheck this range. Refresh an older automatic
            # review in place only when its exact words and times match. Keep
            # the identifier, title and export selection.
            if (duplicate.get('method')=='ollama' and not duplicate.get('user_edited') and
                    normalise(duplicate.get('selection_text',''))==normalise(cut['selection_text'])):
                cut.update(id=duplicate['id'],title=duplicate['title'],selected=duplicate['selected'])
                clips[clips.index(duplicate)]=cut
                stored.append(cut);refreshed+=1
            continue
        if len(clips)>=100:
            failed.append({'title':cut['title'],'reason':'This project already has 100 saved clips.'})
            continue
        clips.append(cut);stored.append(cut);added+=1
    if stored:
        bind_layout(updated,stored,layout,method='manual')
        prune_layouts(updated)
    if progress is not None:
        existing=(updated.get('timing_review_candidates',[]) if updated.get('timing_review_key')==layout['key'] else [])
        successful={(c['start'],c['end']) for c in candidates if c['id'] not in {h['id'] for h in held}}
        combined={}
        for c in held+[r for r in existing if (r['start'],r['end']) not in successful]:
            combined.setdefault((c['start'],c['end']),c)
        updated['timing_review_candidates']=list(combined.values())[:30]
        updated['timing_review_key']=layout['key']
    return updated,{'added':added,'already_saved':already,'refreshed':refreshed,'failed':failed,'needs_listening':len(held),
                    'clip_id':stored[0]['id'] if stored else None}
