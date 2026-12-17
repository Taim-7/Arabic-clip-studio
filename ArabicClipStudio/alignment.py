"""Bounded Arabic CTC alignment for automatic repair of uncertain cut clocks.

Only edge windows are decoded; the recording and transcript stay local. The
quantised ONNX network runs on CPU, separately from Whisper/Ollama GPU memory.
Source text is an alignment target, never evidence by itself that it was spoken.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import unicodedata
import urllib.request
import uuid

from common import DATA, APP_VERSION, tool
from alignment_observations import public_observation

MODEL_REPO = 'parseh/aligner-ar'
MODEL_REVISION = '088bb8afed49b11e2a29a7a9b947b479e9ef3eaa'
MODEL_FILES = {
    'model.int8.onnx': (356303343, 'b9829586625dca46c28eaf6654c7e4d6956738eb3b128c77fcb3ef9df31e5b75'),
    'vocab.json': (507, '96a92ff9bd106f825c878f502fe341f9f0488ace92d3c76dc40a6b30296efedd'),
    'LICENSE': (11358, 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'),
    'NOTICE': (605, '5e1341f75bd7eb203f1434dc866a7b9ee514d11ba237d56bdb7a9e3ed654674f'),
}
SAMPLE_RATE = 16000
FRAME_SECONDS = .02
MAX_DRIFT = 6.0


class AlignmentError(ValueError):
    def __init__(self, check, message, detail=None, observation=None):
        super().__init__(message)
        self.check = check
        self.detail = detail
        self.observation = public_observation(observation)


def alignment_text(text):
    """Keep Arabic letter distinctions; ignore marks and punctuation, not words."""
    text = unicodedata.normalize('NFKC', str(text)).replace('ـ', '')
    return ''.join(c for c in text if c.isalnum() and not unicodedata.combining(c))


def _verified(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest() == digest


def model_files(progress=None, directory=None):
    directory = Path(directory) if directory else DATA/'models'/'arabic-alignment'/MODEL_REVISION
    directory.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in MODEL_FILES.items():
        target = directory/name
        if _verified(target, size, digest):
            continue
        temporary = directory/(name+'.'+uuid.uuid4().hex+'.download')
        started = last_notice = time.monotonic()
        try:
            if progress:
                progress('Downloading Arabic audio alignment · first use only · 356 MB', 96)
            url = f'https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{name}'
            request = urllib.request.Request(url, headers={'User-Agent': f'ArabicClipStudio/{APP_VERSION}'})
            with urllib.request.urlopen(request, timeout=30) as response, temporary.open('wb') as out:
                total, actual = 0, hashlib.sha256()
                while chunk := response.read(1024*1024):
                    total += len(chunk)
                    if total > size or time.monotonic()-started > 900:
                        raise ValueError('Alignment model download exceeded its size or time limit.')
                    out.write(chunk); actual.update(chunk)
                    if progress and time.monotonic()-last_notice >= 3:
                        progress(f'Downloading Arabic audio alignment · {int(100*total/size)}% of {name}', 96)
                        last_notice = time.monotonic()
            if total != size or actual.hexdigest() != digest:
                raise ValueError('Alignment model checksum did not match.')
            temporary.replace(target)
        except Exception as exc:
            raise AlignmentError('alignment_model_unavailable', str(exc)[:250]) from exc
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return directory


def ctc_align(logits, words, vocab):
    """Viterbi path with free outer audio, strict target letters and repeated labels.

    Confidence comes from emissions AND an unconstrained CTC transcription.
    A forced path alone cannot approve arbitrary text or a missing final word.
    """
    import numpy as np
    y = np.asarray(logits, dtype=np.float32)
    if y.ndim != 2 or y.shape[1] != len(vocab) or not len(y) or not np.isfinite(y).all():
        raise AlignmentError('alignment_failed', 'Invalid alignment emissions.')
    clean = [alignment_text(w) for w in words]
    if not clean or any(not w or any(c not in vocab for c in w) for w in clean):
        raise AlignmentError('alignment_text_unsupported', 'The audio edge contains unsupported or empty words.')
    labels, owners, separators = [], [], []
    for i, word in enumerate(clean):
        if i:
            separators.append(len(labels)); labels.append(vocab['|']); owners.append(-1)
        labels.extend(vocab[c] for c in word); owners.extend([i]*len(word))
    if len(labels) > 700 or len(y) > 2300 or len(y) < len(labels)+sum(a==b for a,b in zip(labels,labels[1:])):
        raise AlignmentError('alignment_window_limit', 'This edge cannot fit the bounded alignment window.')
    y -= y.max(axis=1, keepdims=True)
    p = np.exp(y); p /= p.sum(axis=1, keepdims=True)
    # Unvowelled transcripts must not treat emitted Arabic vowel marks as speech
    # that needs a fabricated extra source character.
    ignored = [i for c,i in vocab.items() if len(c)==1 and (unicodedata.combining(c) or c=='ـ')]
    if ignored:
        p[:,0] += p[:,ignored].sum(axis=1); p[:,ignored] = 0
    logp = np.log(np.maximum(p, 1e-30))
    states = np.zeros(2*len(labels)+1, dtype=np.int32); states[1::2] = labels
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:]!=0) & (states[2:]!=states[:-2])
    previous = np.full(len(states), -np.inf, dtype=np.float32); previous[0] = 0
    trace = np.zeros((len(y),len(states)), dtype=np.uint8)
    best, finish, final_state = -math.inf, None, None
    for t in range(len(y)):
        one = np.concatenate(([-np.inf], previous[:-1]))
        two = np.concatenate(([-np.inf,-np.inf], previous[:-2])); two[~skip] = -np.inf
        choices = np.stack((previous,one,two))
        moves = choices.argmax(axis=0)
        current = choices[moves,np.arange(len(states))]+logp[t,states]
        current[0] = 0  # omitted leading audio is not forced into the first word
        trace[t] = moves
        # The last letter, not a trailing blank, determines completion.
        if current[-2] > best:
            best,finish,final_state = float(current[-2]),t,len(states)-2
        previous = current
    if finish is None or not math.isfinite(best):
        raise AlignmentError('alignment_low_confidence','The source text could not be matched to the audio.', 'source_path')
    frames = [[] for _ in labels]
    state = final_state
    for t in range(finish,-1,-1):
        if state % 2:
            frames[state//2].append(t)
        state -= int(trace[t,state])
    if any(not f for f in frames):
        raise AlignmentError('alignment_low_confidence','The audio did not cover every source character.', 'source_characters')
    spans, scores, character_scores = [], [], []
    for i,word in enumerate(clean):
        ids = [j for j,owner in enumerate(owners) if owner==i]
        maxima = [float(p[frames[j],labels[j]].max()) for j in ids]
        score = math.exp(sum(math.log(max(s,1e-30)) for s in maxima)/len(maxima))
        spans.append((min(frames[ids[0]])*FRAME_SECONDS,(max(frames[ids[-1]])+1)*FRAME_SECONDS))
        scores.append(score)
        character_scores.append(maxima)
    # A greedy reading independent of the supplied transcript guards against
    # a plausible forced path through silence, wrong text or the next question.
    greedy, old = [], None
    for t,label in enumerate(p.argmax(axis=1)):
        if label!=old and label!=0:
            greedy.append((int(label),t))
        old=label
    joins=[]
    for j in separators:
        occupied=frames[j]
        peak=max(occupied,key=lambda t:float(p[t,labels[j]]))
        joins.append(((peak+.5)*FRAME_SECONDS,float(p[peak,labels[j]])))
    from difflib import SequenceMatcher
    matches = []
    for i,word in enumerate(clean):
        a,b=spans[i]
        low=joins[i-1][0] if i else a-.04
        high=joins[i][0] if i<len(joins) else b+.04
        observed = [label for label,t in greedy if low <= (t+.5)*FRAME_SECONDS < high and label!=vocab['|']]
        target=[vocab[c] for c in word]
        matches.append(SequenceMatcher(None,target,observed,autojunk=False).ratio())
    from acoustic_boundaries import independent_words
    from quiet_alignment import observed_pairs
    return {'spans':spans,'scores':scores,'matches':matches,'joins':joins,'words':clean,
            'character_scores':character_scores,
            'observed_pairs':observed_pairs(p,clean,spans,vocab,FRAME_SECONDS),
            'independent_words':independent_words(p,clean,spans,vocab,FRAME_SECONDS)}


class ArabicAligner:
    def __init__(self, progress=None, directory=None, trace=None, allow_download=True):
        self.progress,self.directory = progress,directory
        self.session=self.vocab=None
        self.unavailable=None
        self.cache={}
        self.context_retries=0
        self.consensus_recovered=0
        self._boundary_trials=[]
        self.trace=trace
        self.allow_download=allow_download

    def _load(self):
        if self.unavailable:
            raise AlignmentError('alignment_model_unavailable',self.unavailable)
        if self.session is not None:
            return
        try:
            import onnxruntime as ort
            ort.disable_telemetry_events()
            if self.allow_download:
                directory=model_files(self.progress,self.directory)
            else:
                directory=Path(self.directory) if self.directory else DATA/'models'/'arabic-alignment'/MODEL_REVISION
                if not all(_verified(directory/name,size,digest) for name,(size,digest) in MODEL_FILES.items()):
                    raise ValueError('The cached alignment model is unavailable.')
            with (directory/'vocab.json').open(encoding='utf-8') as source:
                vocab=json.load(source)
            if (len(vocab)!=51 or vocab.get('<pad>')!=0 or vocab.get('|')!=4 or
                    sorted(vocab.values())!=list(range(51))):
                raise ValueError('Unexpected alignment vocabulary.')
            options=ort.SessionOptions()
            options.intra_op_num_threads=min(8,os.cpu_count() or 4)
            options.inter_op_num_threads=1
            self.session=ort.InferenceSession(str(directory/'model.int8.onnx'),sess_options=options,
                                             providers=['CPUExecutionProvider'])
            self.vocab=vocab
        except Exception as exc:
            self.unavailable=str(exc)[:250]
            raise AlignmentError('alignment_model_unavailable',self.unavailable) from exc

    def window(self,source,words,a,b,meta):
        import numpy as np
        self._load()
        cache_key=(str(source),tuple(words),round(a,3),round(b,3))
        if cache_key in self.cache:
            if self.trace and '_trace' in self.cache[cache_key]:
                self.trace(self.cache[cache_key]['_trace'])
            return self.cache[cache_key]
        if b-a > 45 or b-a < .2:
            raise AlignmentError('alignment_window_limit','Audio alignment needs a bounded edge window.')
        if self.progress:
            self.progress('Automatically aligning Arabic words at the clip edges',97)
        channels=meta.get('audio_channels',1)
        if type(channels) is not int or not 1<=channels<=8:
            raise AlignmentError('unsupported_channels','Unsupported recording channel count.')
        if type(meta.get('audio_index')) is not int:
            raise AlignmentError('audio_decode_failed','The alignment source has no verified audio stream.')
        proc=subprocess.run([tool('ffmpeg'),'-v','error','-nostdin','-copyts','-ss',str(a),
            '-i',str(Path(source).resolve()),'-map',f"0:{meta['audio_index']}",'-vn','-t',str(b-a),
            '-af',f"asetpts=PTS-({meta.get('timeline_origin',0)+a})/TB,aresample=16000:async=1:first_pts=0",
            '-ar',str(SAMPLE_RATE),'-ac',str(channels),'-f','f32le','pipe:1'],capture_output=True,timeout=30)
        if proc.returncode or not proc.stdout or len(proc.stdout)%(4*channels):
            raise AlignmentError('audio_decode_failed','Could not read the alignment audio window.')
        audio=np.frombuffer(proc.stdout,dtype='<f4').reshape(-1,channels)
        if len(audio)>math.ceil((b-a)*SAMPLE_RATE)+512 or not np.isfinite(audio).all():
            raise AlignmentError('invalid_audio_samples','Invalid alignment sample clock.')
        # Select an actual channel, avoiding opposite-phase cancellation.
        power=(audio*audio).mean(axis=0)
        if float(power.max()) < 1e-9:
            raise AlignmentError('alignment_low_confidence','There is no audible source speech at this edge.', 'speech_absent')
        # The loudest track can be music or noise. Try actual channels in
        # energy order and prefer one whose words match the source, retaining
        # opposite-phase speech instead of mixing the tracks together.
        result, best_quality, channel_error, captured = None, -1, None, None
        for channel_id in np.argsort(power)[::-1]:
            if float(power[channel_id]) < 1e-9:
                continue
            channel=audio[:,int(channel_id)].copy()
            channel=(channel-channel.mean())/np.sqrt(channel.var()+1e-7)
            try:
                logits=self.session.run(['logits'],{'input_values':channel[None]})[0]
                found=ctc_align(logits[0],words,self.vocab)
            except AlignmentError as exc:
                if exc.check != 'alignment_low_confidence':
                    raise
                channel_error = exc
                continue
            except Exception as exc:
                raise AlignmentError('alignment_failed',str(exc)[:250]) from exc
            quality=sum(s*m for s,m in zip(found['scores'],found['matches']))/len(words)
            if quality > best_quality:
                result, best_quality = found, quality
                if self.trace:
                    captured = {'logits':logits[0].copy(), 'words':list(words), 'vocab':dict(self.vocab),
                                'window_start':a, 'window_end':b, 'channel':int(channel_id)}
            if (min(found['scores']) >= .3 and min(found['matches']) >= .8 and
                    min(min(row) for row in found['character_scores']) >= .2):
                break
        if result is None:
            if channel_error:
                raise channel_error
            raise AlignmentError('alignment_low_confidence','No recording channel supplied readable source speech.', 'source_reading')
        result={**result,'spans':[(a+x,a+y) for x,y in result['spans']],
                'joins':[(a+x,score) for x,score in result['joins']]}
        result['independent_words'] = [None if row is None else {
            **row, 'start':a+row['start'], 'end':a+row['end'],
            **{edge:None if row[edge] is None else {**row[edge],
                **{k:a+row[edge][k] for k in ('cut','low','high')}} for edge in ('opening','ending')}
            } for row in result.get('independent_words',[])]
        result['observed_pairs']=[None if row is None else {**row,
            **{k:a+row[k] for k in ('left_start','left_end','right_start','right_end')}}
            for row in result.get('observed_pairs',[])]
        if captured is not None:
            result['_trace'] = captured
            self.trace(captured)
        if len(self.cache)<128:self.cache[cache_key]=result
        return result

    def edge(self,source,units,index,opening,meta):
        """Match both sides of the semantic edge, including neighbour words."""
        words=[]
        for i in range(max(0,index-8),min(len(units),index+9)):
            tokens=units[i]['text'].split()
            saved = units[i].get('_word_times')
            native = (units[i].get('precise') is True and isinstance(saved,list) and len(saved)==len(tokens) and
                all(isinstance(w,dict) and w.get('text')==text and
                    type(w.get('start')) in (int,float) and type(w.get('end')) in (int,float) and
                    math.isfinite(w['start']+w['end']) and
                    units[i]['start']-.002 <= w['start'] < w['end'] <= units[i]['end']+.002
                    for w,text in zip(saved,tokens)))
            native = native and all(b['start'] >= a['end']-.05 for a,b in zip(saved,saved[1:]))
            for n,text in enumerate(tokens):
                if not alignment_text(text):continue
                words.append({'text':text,'unit':i,
                    'position':n,
                    'start':saved[n]['start'] if native else units[i]['start']+(units[i]['end']-units[i]['start'])*n/max(1,len(tokens)),
                    'end':saved[n]['end'] if native else units[i]['start']+(units[i]['end']-units[i]['start'])*(n+1)/max(1,len(tokens)),
                    'source_timing':'native' if native else 'estimated'})
        target=[i for i,w in enumerate(words) if w['unit']==index]
        if not target:
            raise AlignmentError('alignment_text_unsupported','The source edge has no alignable words.')
        selected=target[0] if opening else target[-1]
        left,right=max(0,selected-8),min(len(words),selected+9)
        self._load()
        def supported(word):
            clean=alignment_text(word['text'])
            return bool(clean) and all(c in self.vocab for c in clean)
        if not supported(words[selected]):
            raise AlignmentError('alignment_text_unsupported','The selected boundary word is outside the Arabic vocabulary.')
        # A distant Latin word/number need not invalidate an otherwise Arabic
        # edge. Stop at it; never skip it or invent its spoken pronunciation.
        for i in range(selected-1,left-1,-1):
            if not supported(words[i]):
                left=i+1;break
        for i in range(selected+1,right):
            if not supported(words[i]):
                right=i;break
        ranges = [(left,right)]
        compact = (max(left,selected-3),min(right,selected+4))
        if compact != ranges[0]:
            ranges.append(compact)
        self._boundary_trials=[]
        for attempt,(a,b) in enumerate(ranges):
            if attempt:
                self.context_retries += 1
            try:
                return self._edge_window(source,units,index,opening,meta,words,selected,a,b)
            except AlignmentError as exc:
                exc.observation['context_attempt'] = attempt+1
                retryable = exc.check == 'alignment_window_limit' or (
                    exc.check == 'alignment_low_confidence' and exc.detail in {
                        'text_match','boundary_word_match','source_path','source_characters'} or
                    exc.check == 'alignment_low_confidence' and exc.detail == 'neighbour_letters' and
                    bool(self._boundary_trials))
                if attempt+1 == len(ranges) or not retryable:
                    if exc.check == 'alignment_low_confidence' and exc.detail in {'text_match','neighbour_letters'}:
                        from acoustic_boundaries import agree
                        agreed = agree(self._boundary_trials,units,index,opening)
                        if agreed is not None:
                            # Only exact independently decoded context words
                            # anchor captions; weak forced neighbours stay out.
                            proved = agreed['consensus']['anchors']
                            clocks = agreed['consensus']['readings'][-1]['anchors']
                            ids = {(w['unit'],w['word']) for w in proved}
                            caption = [{**w,'start':t['start'],'end':t['end']}
                                for w in words for t in clocks if (w['unit'],w['position']) in ids and
                                (w['unit'],w['position']) == (t['unit'],t['word'])]
                            chosen = words[selected]
                            caption.append({**chosen,'start':agreed['word_start'],'end':agreed['word_end']})
                            agreed['caption_anchors']=caption
                            self.consensus_recovered+=1
                            return agreed
                    raise

    def _edge_window(self,source,units,index,opening,meta,words,selected,left,right):
        # A compact retry retains the same selected word, immediate neighbour
        # and all three anchor words on each side. It never lowers confidence.
        group=words[left:right];selected-=left
        # The window includes surrounding speech; approximate subtitle times
        # only choose the window. They do not constrain the acoustic join.
        clock=units[index]['start' if opening else 'end']
        a=max(0,group[0]['start']-MAX_DRIFT)
        b=min(meta['duration'],group[-1]['end']+MAX_DRIFT)
        if b-a>45:
            raise AlignmentError('alignment_window_limit','Surrounding captions need a shorter timing window.')
        observation = {'window_start': a, 'window_end': b, 'source_clock': clock,
                       'target_unit': index, 'target_word': group[selected]['position']}
        try:
            result=self.window(source,[w['text'] for w in group],a,b,meta)
        except AlignmentError as exc:
            exc.observation = public_observation({**observation, **exc.observation})
            raise
        neighbour=selected-1 if opening else selected+1
        anchor_ids=list(range(max(0,selected-3),min(len(group),selected+4)))
        from acoustic_boundaries import proposal
        proposed=proposal(result,group,selected,opening,a,b,clock)
        if proposed is not None:
            self._boundary_trials.append(proposed)
        from quiet_alignment import inspect
        quiet=inspect(source,units,index,opening,group,selected,result,meta)
        if quiet is not None:
            return quiet
        observation['average_match'] = sum(result['matches'][i] for i in anchor_ids)/len(anchor_ids)
        observation['anchors'] = [
            {'unit': group[i]['unit'], 'word': group[i]['position'],
             'source_timing':group[i]['source_timing'],
             'role': 'selected' if i == selected else 'neighbour' if i == neighbour else 'anchor',
             'score': result['scores'][i], 'match': result['matches'][i],
             'minimum_letter': min(result['character_scores'][i]),
             'first_letters': min(result['character_scores'][i][:2]),
             'last_letters': min(result['character_scores'][i][-2:])} for i in anchor_ids]
        def reject(detail, message):
            raise AlignmentError('alignment_low_confidence', message, detail, observation)
        if result['matches'][selected]<.8:
            reject('boundary_word_match', 'The selected boundary word did not match the independent audio reading.')
        if (any(result['scores'][i]<.18 or result['matches'][i]<.55 for i in anchor_ids) or
                sum(result['matches'][i] for i in anchor_ids)/len(anchor_ids)<.72):
            reject('text_match', 'The source words and their neighbours did not match the audio reliably.')
        word_start,word_end=result['spans'][selected]
        edge=word_start if opening else word_end
        observation.update(word_start=word_start, word_end=word_end, clock_delta=edge-clock)
        if abs(edge-clock)>MAX_DRIFT:
            reject('clock_drift', 'The matched word is too far from the saved source clock.')
        boundary_letters=result['character_scores'][selected][:2] if opening else result['character_scores'][selected][-2:]
        if min(boundary_letters)<.2 or min(result['character_scores'][selected])<.08:
            reject('boundary_letters', 'The first or last spoken letters were not covered reliably.')
        if result['matches'][selected]<.8:
            reject('boundary_word_match', 'The selected boundary word did not match the independent audio reading.')
        if 0<=neighbour<len(group):
            neighbour_letters=(result['character_scores'][neighbour][-2:] if opening else
                               result['character_scores'][neighbour][:2])
            if min(neighbour_letters)<.2:
                reject('neighbour_letters', 'The neighbouring word did not have a reliable acoustic edge.')
            previous,next_word=sorted((selected,neighbour))
            low,high=result['spans'][previous][1],result['spans'][next_word][0]
            join,confidence=result['joins'][previous]
            observation.update(join=join, join_confidence=confidence)
            if high<low or confidence<.2 or not low-.001<=join<=high+.001:
                reject('word_divider', 'The between-word join could not be located reliably.')
            # Word-divider frames are an acoustic boundary, even without silence.
            cut=max(low,min(high,join))
        elif opening and index==0 and selected==0:
            cut=max(0,min(clock,word_start-.18))
        elif not opening and index==len(units)-1 and selected==len(group)-1:
            # A truncated recording is not an automatically complete ending.
            if meta['duration']-word_end<.12:
                reject('recording_tail', 'The last word may be truncated by the recording.')
            from media import quiet_intervals, speech_pauses
            a,b=max(0,word_end-.3),min(meta['duration'],word_end+2)
            gaps=quiet_intervals(source,a,b,meta)
            if not gaps:
                gaps=speech_pauses(source,a,b,meta,max(a,word_start),word_end,compact=True)
            joins=[max(word_end,x+.03) for x,y in gaps if
                   max(word_end,x+.03)<=y-.025 and x-word_end<1.5]
            if not joins:
                reject('trailing_join', 'The complete last word lacks a verified trailing join.')
            cut=min(joins)
        else:
            reject('neighbour_missing', 'The edge lacks neighbouring source speech.')
        return {'cut':round(cut,3),'word_start':word_start,'word_end':word_end,
                'confidence':min(result['scores'][i] for i in anchor_ids),
                'match':min(result['matches'][i] for i in anchor_ids),
                'caption_anchors':[{**group[i], 'start':result['spans'][i][0],
                                    'end':result['spans'][i][1]} for i in anchor_ids]}

    def repair(self,source,units,clip,maximum,meta,verified_edges=None):
        from timing import valid_pause_evidence, aligned_source_coverage
        saved = {name:dict(proof) for name,proof in (verified_edges or {}).items()
                 if name in ('opening','ending') and valid_pause_evidence(
                     proof,units,clip['unit_start' if name=='opening' else 'unit_end'],name=='opening')}
        if len(saved) != 1:
            saved = {}
        def inspect(index, opening):
            try:
                return self.edge(source,units,index,opening,meta)
            except AlignmentError as exc:
                exc.edge = 'opening' if opening else 'ending'
                raise
        results = {}
        for name,index,is_opening in (('opening',clip['unit_start'],True),('ending',clip['unit_end'],False)):
            if name in saved:
                proof = saved[name]
                results[name] = {'cut':proof['cut'],'word_start':units[index]['start'],
                                 'word_end':units[index]['end'],'caption_anchors':[]}
            else:
                try:
                    results[name] = inspect(index,is_opening)
                except AlignmentError as exc:
                    # Report only failed/uninspected edges; a successful first
                    # edge never approves a passage whose second edge fails.
                    exc.verified_edge_names = tuple(edge for edge in ('opening','ending')
                                                    if edge in results or edge in saved)
                    from verified_audio import ctc_evidence
                    exc.verified_edges = dict(saved)
                    for edge, completed in results.items():
                        if edge in saved:
                            continue
                        try:
                            exc.verified_edges[edge] = ctc_evidence(completed, units,
                                clip['unit_start' if edge == 'opening' else 'unit_end'], edge == 'opening')
                        except (ValueError, KeyError, TypeError, IndexError):
                            pass
                    raise
        opening,ending = results['opening'],results['ending']
        start,end=opening['cut'],ending['cut']
        if not .2 <= round(end-start,3) <= maximum:
            raise AlignmentError('alignment_window_limit','The aligned complete passage exceeds the selected length limit.')
        text=' '.join(u['text'] for u in units[clip['unit_start']:clip['unit_end']+1])
        consensus=any('consensus' in result for result in results.values())
        quiet=any('quiet_gap' in result for result in results.values())
        proof={'version':4 if quiet else 3 if consensus else 2 if saved else 1,'model_revision':MODEL_REVISION,
               'unit_start':clip['unit_start'],'unit_end':clip['unit_end'],
               'text_sha256':hashlib.sha256(text.encode()).hexdigest(),
               'start':start,'end':end,'first_word_start':opening['word_start'],
               'last_word_end':ending['word_end']}
        if saved or consensus or quiet:
            proof['edges'] = {name:saved[name] if name in saved else
                {'method':'arabic_alignment_quiet' if 'quiet_gap' in results[name] else
                          'arabic_alignment_consensus' if 'consensus' in results[name] else 'arabic_alignment',
                 **{k:results[name][k] for k in ('cut','word_start','word_end','confidence','match')},
                 **({'consensus':results[name]['consensus']} if 'consensus' in results[name] else {})}
                 | ({'quiet_gap':results[name]['quiet_gap']} if 'quiet_gap' in results[name] else {})
                for name in ('opening','ending')}
        else:
            proof.update(opening_confidence=opening['confidence'],ending_confidence=ending['confidence'],
                         opening_match=opening['match'],ending_match=ending['match'])
        repaired = {**clip,'start':start,'end':end,'audio_alignment':proof,'audio_edges_checked':True,
                '_caption_anchors':opening['caption_anchors']+ending['caption_anchors'],
                'audio_edge_methods':{name:saved[name]['method'] if name in saved else
                    'arabic_alignment_quiet' if 'quiet_gap' in results[name] else
                    'arabic_alignment_consensus' if 'consensus' in results[name] else 'arabic_alignment'
                                      for name in ('opening','ending')},'timing_review':False}
        if not aligned_source_coverage(repaired,units):
            raise AlignmentError('alignment_failed','The repaired edges do not cover the exact selected source.')
        return repaired
