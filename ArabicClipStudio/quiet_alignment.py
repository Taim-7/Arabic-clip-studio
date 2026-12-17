"""Exact independently decoded adjacent words plus a measured quiet join.

Some CTC readings omit the space token between two complete words. Blank
frames alone are not silence. Only an exact entire observed two-word chunk,
strong letters on both sides and an actual all-channel quiet interval can
use this alternative. No partial-word or approximate spelling is accepted.
"""
import hashlib
import math


def observed_pairs(probabilities, words, spans, vocab, step=.02):
    events=[];previous=None
    for frame,label in enumerate(probabilities.argmax(axis=1)):
        label=int(label)
        if label==previous and label and events:
            events[-1]['end']=frame+1
            events[-1]['score']=max(events[-1]['score'],float(probabilities[frame,label]))
        elif label:
            events.append({'label':label,'start':frame,'end':frame+1,'score':float(probabilities[frame,label])})
        previous=label
    chunks=[];group=[]
    for event in events:
        if event['label']==vocab['|']:
            if group:chunks.append(group);group=[]
        else:group.append(event)
    if group:chunks.append(group)
    pairs=[]
    for i in range(len(words)-1):
        left=[vocab[c] for c in words[i]];right=[vocab[c] for c in words[i+1]]
        found=[]
        for chunk in chunks:
            if [e['label'] for e in chunk]!=left+right:continue
            a,b=chunk[:len(left)],chunk[len(left):]
            clocks=(a[0]['start']*step,a[-1]['end']*step,b[0]['start']*step,b[-1]['end']*step)
            if any(abs(x-y)>.041 for x,y in zip(clocks,(*spans[i],*spans[i+1]))):continue
            scores=[e['score'] for e in chunk]
            if min(scores)<.5:continue
            score=math.exp(sum(math.log(max(s,1e-30)) for s in scores)/len(scores))
            if score<.8:continue
            found.append({'left_start':clocks[0],'left_end':clocks[1],
                'right_start':clocks[2],'right_end':clocks[3],
                'score':score,'minimum_letter':min(scores)})
        pairs.append(found[0] if len(found)==1 else None)
    return pairs


def inspect(source, units, index, opening, group, selected, result, meta):
    neighbour=selected-1 if opening else selected+1
    if not 0<=neighbour<len(group):return None
    left,right=sorted((selected,neighbour))
    pairs=result.get('observed_pairs',[])
    if left>=len(pairs) or not pairs[left]:return None
    pair=pairs[left]
    clock=units[index]['start' if opening else 'end']
    edge=pair['right_start' if opening else 'left_end']
    if abs(edge-clock)>6:return None
    # Space/blank confidence is deliberately not used as acoustic silence.
    # Leave room around both observed letter spans and inspect the actual WAV.
    low,high=pair['left_end']+.08,pair['right_start']-.08
    if not .12<=high-low<=3:return None
    for i in (left,right):
        if (result['matches'][i]!=1 or result['scores'][i]<.8 or
                min(result['character_scores'][i])<.5):return None
    from media import quiet_intervals
    gaps=quiet_intervals(source,low,high,meta)
    gaps=[(max(low,a),min(high,b)) for a,b in gaps if min(high,b)-max(low,a)>=.12]
    if not gaps:return None
    a,b=max(gaps,key=lambda g:g[1]) if opening else min(gaps,key=lambda g:g[0])
    cut=round(b-.04 if opening else a+.04,3)
    from acoustic_boundaries import source_key
    evidence={'version':1,'opening':opening,'source_clock':clock,'source_sha256':source_key(units,index),
        **pair,'quiet_start':a,'quiet_end':b,'cut':cut,
        'words':[{'unit':group[i]['unit'],'word':group[i]['position'],
                  'text_sha256':hashlib.sha256(group[i]['text'].encode()).hexdigest()} for i in (left,right)]}
    if not valid(evidence):return None
    return {'cut':cut,'word_start':pair['right_start' if opening else 'left_start'],
        'word_end':pair['right_end' if opening else 'left_end'],
        'confidence':min(pair['score'],result['scores'][left],result['scores'][right]),'match':1.,
        'quiet_gap':evidence,'caption_anchors':[
            {**group[i],'start':pair['left_start' if i==left else 'right_start'],
             'end':pair['left_end' if i==left else 'right_end']} for i in (left,right)]}


def valid(evidence):
    if not isinstance(evidence,dict) or evidence.get('version')!=1 or type(evidence.get('opening')) is not bool:return False
    fields=('source_clock','left_start','left_end','right_start','right_end','score','minimum_letter',
            'quiet_start','quiet_end','cut')
    if any(type(evidence.get(f)) not in (int,float) or not math.isfinite(evidence[f]) for f in fields):return False
    e=evidence;digest=e.get('source_sha256')
    if (not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest) or
        not 0<=e['left_start']<e['left_end']<e['right_start']<e['right_end'] or
        not e['left_end']+.079<=e['quiet_start']<e['quiet_end']<=e['right_start']-.079 or
        not .12-.001<=e['quiet_end']-e['quiet_start']<=3 or
        not e['quiet_start']+.029<=e['cut']<=e['quiet_end']-.029 or
        not .8<=e['score']<=1 or not .5<=e['minimum_letter']<=1 or
        abs(e['right_start' if e['opening'] else 'left_end']-e['source_clock'])>6):return False
    words=e.get('words')
    if not isinstance(words,list) or len(words)!=2:return False
    for word in words:
        if (not isinstance(word,dict) or type(word.get('unit')) is not int or word['unit']<0 or
            type(word.get('word')) is not int or word['word']<0 or
            not isinstance(word.get('text_sha256'),str) or len(word['text_sha256'])!=64 or
            any(c not in '0123456789abcdef' for c in word['text_sha256'])):return False
    return (words[0]['unit'],words[0]['word'])<(words[1]['unit'],words[1]['word'])
