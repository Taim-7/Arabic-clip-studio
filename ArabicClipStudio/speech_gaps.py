"""Corroborate a noisy pause in two bounded, all-channel speech readings.

This is not an amplitude silence measurement. It is available only after
two exact, confident ASR phrases agree. Every channel is checked; a voice
in either channel prevents a gap. The existing quieter path stays first.
"""
import functools
import hashlib
import math
from pathlib import Path
import subprocess

MODEL_SHA256='4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2'
DETECTOR='silero-v6-two-contexts-v1'
OPTIONS={'threshold':.5,'neg_threshold':.35,'min_speech_duration_ms':0,
         'min_silence_duration_ms':100,'speech_pad_ms':50}


def number(value):
    return type(value) in (int,float) and math.isfinite(value)


@functools.lru_cache(maxsize=1)
def detector():
    from common import configure_cuda, disable_audio_telemetry
    configure_cuda()
    disable_audio_telemetry()
    from faster_whisper.utils import get_assets_path
    from faster_whisper.vad import VadOptions,get_speech_timestamps
    path=Path(get_assets_path())/'silero_vad_v6.onnx'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=MODEL_SHA256:
        raise ValueError('The bundled speech-pause model does not match this check.')
    return VadOptions,get_speech_timestamps


def decode(source,start,end,meta):
    import numpy as np
    from common import tool
    channels=meta.get('audio_channels')
    if (type(channels) is not int or not 1<=channels<=8 or not .2<end-start<=16.002 or
            type(meta.get('audio_index')) is not int):
        raise ValueError('Invalid speech-pause audio window.')
    proc=subprocess.run([tool('ffmpeg'),'-v','error','-nostdin','-copyts','-ss',str(start),
        '-i',str(Path(source).resolve()),'-map',f"0:{meta['audio_index']}",'-vn','-t',str(end-start),
        '-af',f"asetpts=PTS-({meta.get('timeline_origin',0)+start})/TB,aresample=16000:async=1:first_pts=0",
        '-ar','16000','-ac',str(channels),'-f','f32le','pipe:1'],capture_output=True,timeout=20)
    if proc.returncode or not proc.stdout or len(proc.stdout)%(4*channels):
        raise ValueError('The speech-pause audio could not be decoded.')
    audio=np.frombuffer(proc.stdout,dtype='<f4').reshape(-1,channels)
    if (not len(audio) or len(audio)>math.ceil((end-start)*16000)+512 or
            not np.isfinite(audio).all()):
        raise ValueError('Invalid speech-pause audio samples.')
    return audio


def measure(source,clock,meta):
    """Use the already bundled CPU model; never download speech weights."""
    import numpy as np
    duration=meta.get('duration');channels=meta.get('audio_channels')
    if (not number(clock) or not number(duration) or not 0<=clock<=duration or
            type(channels) is not int or not 1<=channels<=8):
        raise ValueError('Invalid speech-pause source clock.')
    options,timestamps=detector()
    result={'version':1,'detector':DETECTOR,'model_sha256':MODEL_SHA256,
            'options':dict(OPTIONS),'source_clock':clock,'duration':duration,
            'audio_channels':channels,'windows':[]}
    for margin in (8,6):
        start,end=max(0,clock-margin),min(duration,clock+margin)
        audio=decode(source,start,end,meta)
        actual_end=min(end,start+len(audio)/16000)
        if actual_end<end-.002:
            raise ValueError('The speech-pause recording ended before the requested window.')
        voiced=[]
        for channel in range(channels):
            spans=timestamps(np.ascontiguousarray(audio[:,channel]),options(**OPTIONS),sampling_rate=16000)
            rows=[];previous=-1
            if not isinstance(spans,list) or len(spans)>128:
                raise ValueError('Invalid speech-pause intervals.')
            for span in spans:
                if not isinstance(span,dict):raise ValueError('Invalid speech-pause intervals.')
                a,b=span.get('start'),span.get('end')
                if type(a) is not int or type(b) is not int or not 0<=a<b<=len(audio) or a<previous:
                    raise ValueError('Invalid speech-pause intervals.')
                rows.append([start+a/16000,start+b/16000]);previous=b
            voiced.append(rows)
        result['windows'].append({'start':start,'end':end,'speech':voiced})
    if not valid_measurement(result):
        raise ValueError('The speech-pause readings do not cover two different contexts.')
    return result


def valid_measurement(p):
    if (not isinstance(p,dict) or type(p.get('version')) is not int or p.get('version')!=1 or p.get('detector')!=DETECTOR or
            p.get('model_sha256')!=MODEL_SHA256 or p.get('options')!=OPTIONS or
            any(type(p['options'].get(k)) is not type(value) for k,value in OPTIONS.items()) or
            not number(p.get('source_clock')) or not number(p.get('duration')) or
            not 0<=p['source_clock']<=p['duration'] or type(p.get('audio_channels')) is not int or
            not 1<=p['audio_channels']<=8 or not isinstance(p.get('windows'),list) or len(p['windows'])!=2):
        return False
    for margin,w in zip((8,6),p['windows']):
        if (not isinstance(w,dict) or any(not number(w.get(k)) for k in ('start','end')) or
                abs(w['start']-max(0,p['source_clock']-margin))>.001 or
                abs(w['end']-min(p['duration'],p['source_clock']+margin))>.001 or
                not .2<w['end']-w['start']<=16.002 or not isinstance(w.get('speech'),list) or
                len(w['speech'])!=p['audio_channels']):
            return False
        for channel in w['speech']:
            if not isinstance(channel,list) or len(channel)>128:return False
            previous=w['start']
            for pair in channel:
                if (not isinstance(pair,(list,tuple)) or len(pair)!=2 or not all(number(x) for x in pair) or
                        not previous<=pair[0]<pair[1]<=w['end']+.002):return False
                previous=pair[1]
    return max(abs(p['windows'][0][k]-p['windows'][1][k]) for k in ('start','end'))>=1


def gaps(window):
    """Complement the union of speech across every real channel."""
    merged=[]
    for a,b in sorted(pair for channel in window['speech'] for pair in channel):
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(merged[-1][1],b))
        else:merged.append((a,b))
    result=[];cursor=window['start']
    for a,b in merged:
        if a>cursor:result.append((cursor,a))
        cursor=max(cursor,b)
    if cursor<window['end']:result.append((cursor,window['end']))
    return result


def candidates(p,readings,opening,low,high):
    from isolated_speech import good_words,sides,text
    if (not valid_measurement(p) or not number(low) or not number(high) or not .12<=high-low<=2 or
            not isinstance(readings,list) or len(readings)!=2):return []
    anchors=[]
    for r in readings:
        if not isinstance(r,dict):return []
        try:
            left,right=sides(r,opening)
            if (len(r.get('outside',[]))<3 or min(len(text(left)),len(text(right)))<10 or
                    r['outside'][-1 if opening else 0]!=r['neighbour'] or
                    not all(good_words(rows,r['window_start'],r['window_end'],current=True) for rows in (left,right))):
                return []
            anchors.append((left,right))
        except (KeyError,TypeError,IndexError,AttributeError):return []
    if any(text(anchors[0][side])!=text(anchors[1][side]) for side in (0,1)):return []
    for w in p['windows']:
        voiced=[pair for channel in w['speech'] for pair in channel]
        # Empty/noisy audio alone cannot supply a pause: both flanking
        # phrases need actual detected speech in both context windows.
        for r in anchors:
            for words in r:
                if not any(min(b,words[-1]['end'])-max(a,words[0]['start'])>=.08 for a,b in voiced):return []
    found=[(max(low,a,c),min(high,b,d)) for a,b in gaps(p['windows'][0])
           for c,d in gaps(p['windows'][1]) if min(high,b,d)-max(low,a,c)>=.12-1e-6]
    return found if len(found)==1 else []


def valid(edge):
    if not isinstance(edge,dict) or edge.get('version')!=4 or edge.get('join_method') not in (
            'speech_pause','isolated_speech_pause'):return False
    p=edge.get('pause_evidence');readings=edge.get('readings')
    if not valid_measurement(p) or p['source_clock']!=edge.get('source_clock'):return False
    try:
        if edge['join_method']=='isolated_speech_pause':
            from isolated_speech import search_span
            low,high=search_span(readings,edge['opening'])
        else:
            left=[r['neighbour'] if edge['opening'] else r['phrase'][-1] for r in readings]
            right=[r['phrase'][0] if edge['opening'] else r['neighbour'] for r in readings]
            low,high=max(w['end'] for w in left)+.02,min(w['start'] for w in right)-.02
        found=candidates(p,readings,edge['opening'],low,high)
        return (len(found)==1 and all(number(edge.get(k)) for k in ('quiet_start','quiet_end','cut')) and
            abs(edge['quiet_start']-found[0][0])<.000001 and abs(edge['quiet_end']-found[0][1])<.000001 and
            edge['quiet_start']+.02<=edge['cut']<=edge['quiet_end']-.02)
    except (KeyError,TypeError,IndexError,ValueError):return False
