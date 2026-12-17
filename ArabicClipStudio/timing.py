"""Shared checks before using recogniser word times for cuts or captions."""
import math
import hashlib
import json
from bisect import bisect_right

ALIGNMENT_REVISION = '088bb8afed49b11e2a29a7a9b947b479e9ef3eaa'
PAUSE_METHODS = frozenset({'quiet','quiet_extended','speech_pause','speech_pause_extended'})


def pause_edge_evidence(units, index, cut, opening, method):
    """Bind an already inspected pause to its exact source and neighbours."""
    if method not in PAUSE_METHODS or type(index) is not int or not 0 <= index < len(units):
        raise ValueError('Invalid pause edge.')
    unit = units[index]
    clock = unit['start' if opening else 'end']
    neighbour = units[index-1]['end'] if opening and index else 0 if opening else (
        units[index+1]['start'] if index+1 < len(units) else None)
    if (type(cut) not in (int,float) or not math.isfinite(cut) or cut < 0 or
            opening and not neighbour-.002 <= cut <= clock+.002 or
            not opening and (cut < clock-.002 or neighbour is not None and cut > neighbour+.002)):
        raise ValueError('The inspected pause does not cover the source edge.')
    source = [index, unit['start'], unit['end'], unit['text'], neighbour]
    return {'method':method,'cut':cut,'unit':index,'source_clock':clock,'neighbour_clock':neighbour,
            'source_sha256':hashlib.sha256(json.dumps(source,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()}


def valid_pause_evidence(proof, units, index, opening):
    if not isinstance(proof,dict):
        return False
    try:
        return proof == pause_edge_evidence(units,index,proof.get('cut'),opening,proof.get('method'))
    except (ValueError,TypeError,KeyError,IndexError):
        return False


def valid_alignment_proof(clip):
    """Check acoustic and pause evidence without inventing pause confidence."""
    proof = clip.get('audio_alignment')
    if isinstance(proof, dict) and proof.get('version') in (5, 6, 7, 8, 9, 10, 11, 12, 13):
        from speech_edges import valid_proof
        return valid_proof(clip)
    if (not isinstance(proof,dict) or proof.get('version') not in (1,2,3,4) or
            not clip.get('audio_edges_checked') or proof.get('model_revision') != ALIGNMENT_REVISION):
        return False
    fields = ('start','end','first_word_start','last_word_end')
    if (any(type(proof.get(k)) not in (int,float) or not math.isfinite(proof[k]) for k in fields) or
            any(type(clip.get(k)) not in (int,float) or not math.isfinite(clip[k]) for k in ('start','end'))):
        return False
    if (abs(clip['start']-proof['start']) >= .001 or abs(clip['end']-proof['end']) >= .001 or
            not 0 <= clip['start'] <= proof['first_word_start']+.002 or
            not proof['first_word_start'] < proof['last_word_end'] <= clip['end']+.002):
        return False
    if proof['version'] == 1:
        fields = ('opening_confidence','ending_confidence','opening_match','ending_match')
        return (all(type(proof.get(k)) in (int,float) and math.isfinite(proof[k]) for k in fields) and
                all(.18 <= proof[k] <= 1 for k in fields[:2]) and all(.55 <= proof[k] <= 1 for k in fields[2:]))
    edges = proof.get('edges')
    if not isinstance(edges,dict) or set(edges) != {'opening','ending'}:
        return False
    acoustic = consensus = quiet = 0
    for name, endpoint, word in (('opening','start','first_word_start'),('ending','end','last_word_end')):
        edge = edges[name]
        if (not isinstance(edge,dict) or type(edge.get('cut')) not in (int,float) or
                not math.isfinite(edge['cut']) or abs(edge['cut']-proof[endpoint]) >= .001 or
                not isinstance(edge.get('method'),str)):
            return False
        if edge.get('method') in {'arabic_alignment','arabic_alignment_consensus','arabic_alignment_quiet'}:
            acoustic += 1
            fields = ('word_start','word_end','confidence','match')
            if (any(type(edge.get(k)) not in (int,float) or not math.isfinite(edge[k]) for k in fields) or
                    not 0 <= edge['word_start'] < edge['word_end'] or
                    not .18 <= edge['confidence'] <= 1 or not .55 <= edge['match'] <= 1 or
                    abs(edge['word_start' if name=='opening' else 'word_end']-proof[word]) >= .002):
                return False
            if edge['method'] == 'arabic_alignment_consensus':
                from acoustic_boundaries import valid_consensus
                evidence = edge.get('consensus')
                if (proof['version'] not in (3,4) or not valid_consensus(evidence) or
                        evidence['opening'] != (name == 'opening') or
                        abs(edge['cut']-round(sum(r['cut'] for r in evidence['readings'])/2,3)) >= .001 or
                        any(abs(edge[k]-evidence['readings'][-1][k]) >= .002 for k in ('word_start','word_end')) or
                        edge['match'] != 1 or edge['confidence'] < .6):
                    return False
                consensus += 1
            if edge['method'] == 'arabic_alignment_quiet':
                from quiet_alignment import valid
                evidence=edge.get('quiet_gap')
                if (proof['version']!=4 or not valid(evidence) or evidence['opening']!=(name=='opening') or
                    edge['match']!=1 or edge['confidence']<.8 or abs(edge['cut']-evidence['cut'])>=.001 or
                    abs(edge['word_start']-evidence['right_start' if name=='opening' else 'left_start'])>=.002 or
                    abs(edge['word_end']-evidence['right_end' if name=='opening' else 'left_end'])>=.002):return False
                quiet+=1
        elif edge.get('method') in PAUSE_METHODS:
            clock, neighbour, digest = edge.get('source_clock'),edge.get('neighbour_clock'),edge.get('source_sha256')
            if (type(clock) not in (int,float) or not math.isfinite(clock) or
                    type(edge.get('unit')) is not int or edge['unit'] != clip.get('unit_start' if name=='opening' else 'unit_end') or
                    abs(clock-proof[word]) >= .002 or not isinstance(digest,str) or len(digest)!=64 or
                    any(c not in '0123456789abcdef' for c in digest) or
                    neighbour is not None and (type(neighbour) not in (int,float) or not math.isfinite(neighbour))):
                return False
            if name=='opening' and (neighbour is None or not neighbour-.002 <= edge['cut'] <= clock+.002):
                return False
            if name=='ending' and (edge['cut'] < clock-.002 or neighbour is not None and edge['cut'] > neighbour+.002):
                return False
        else:
            return False
    return (acoustic>=1 and quiet>=1 if proof['version']==4 else
            acoustic == 1 if proof['version'] == 2 else acoustic >= 1 and consensus >= 1)


def aligned_source_coverage(clip, units):
    """A trusted alignment remains valid only for the same text, rows and cut.

    Raw recogniser clocks may be wrong. Use acoustic coverage when present,
    while retaining ordinary clock checks for every unaligned/manual cut.
    """
    proof = clip.get('audio_alignment')
    if isinstance(proof, dict) and proof.get('version') in (5, 6, 7, 8, 9, 10, 11, 12, 13):
        from speech_edges import valid_proof
        return valid_proof(clip, units)
    if not valid_alignment_proof(clip):
        return False
    first, last = clip.get('unit_start'), clip.get('unit_end')
    if (type(first) is not int or type(last) is not int or not 0 <= first <= last < len(units) or
            proof.get('unit_start') != first or proof.get('unit_end') != last or
            proof.get('model_revision') != ALIGNMENT_REVISION):
        return False
    text = ' '.join(u['text'] for u in units[first:last+1])
    if proof.get('text_sha256') != hashlib.sha256(text.encode()).hexdigest():
        return False
    if proof['version'] in (2,3,4):
        for name,index,opening in (('opening',first,True),('ending',last,False)):
            edge = proof['edges'][name]
            if edge['method'] in PAUSE_METHODS and not valid_pause_evidence(edge,units,index,opening):
                return False
            if edge['method'] == 'arabic_alignment_consensus':
                from acoustic_boundaries import source_key
                evidence = edge['consensus']
                if (evidence.get('source_sha256') != source_key(units,index) or
                        evidence['source_clock'] != units[index]['start' if opening else 'end']):
                    return False
                for anchor in evidence['anchors']:
                    i,n = anchor['unit'],anchor['word']
                    if not 0 <= i < len(units) or not 0 <= n < len(units[i]['text'].split()):
                        return False
                    text = units[i]['text'].split()[n]
                    if hashlib.sha256(text.encode()).hexdigest() != anchor['text_sha256']:
                        return False
            if edge['method']=='arabic_alignment_quiet':
                from acoustic_boundaries import source_key
                import unicodedata
                evidence=edge['quiet_gap']
                if (evidence['source_sha256']!=source_key(units,index) or
                    evidence['source_clock']!=units[index]['start' if opening else 'end']):return False
                chosen=evidence['words'][1 if opening else 0]
                if chosen['unit']!=index or chosen['word']!=(0 if opening else len(units[index]['text'].split())-1):return False
                references=[(i,n) for i in range(max(0,index-8),min(len(units),index+9))
                    for n,word in enumerate(units[i]['text'].split())
                    if any(c.isalnum() for c in unicodedata.normalize('NFKC',word).replace('ـ',''))]
                target=(chosen['unit'],chosen['word'])
                if target not in references:return False
                position=references.index(target)
                expected=references[position-1:position+1] if opening else references[position:position+2]
                if [(w['unit'],w['word']) for w in evidence['words']]!=expected:return False
                for anchor in evidence['words']:
                    i,n=anchor['unit'],anchor['word']
                    if not 0<=i<len(units) or not 0<=n<len(units[i]['text'].split()):return False
                    if hashlib.sha256(units[i]['text'].split()[n].encode()).hexdigest()!=anchor['text_sha256']:return False
    return (abs(clip['start']-proof['start'])<.001 and abs(clip['end']-proof['end'])<.001 and
            0 <= clip['start'] <= proof['first_word_start']+.002 and
            proof['first_word_start'] < proof['last_word_end'] <= clip['end']+.002 and
            abs(proof['first_word_start']-units[first]['start'])<=6 and
            abs(proof['last_word_end']-units[last]['end'])<=6)


def reliable_word_times(words, duration=math.inf):
    if not isinstance(words, (list, tuple)) or not words:
        return False
    previous_start = previous_end = -1
    for word in words:
        if not isinstance(word, dict) or not isinstance(word.get('text'), str) or not word['text'].strip():
            return False
        start, end = word.get('start'), word.get('end')
        if (type(start) not in (int, float) or type(end) not in (int, float) or
                not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= duration or
                start < previous_start or end < previous_end):
            return False
        previous_start, previous_end = start, end
    return True


def caption_source_key(segments):
    rows = [[s.get('start'), s.get('end'), s.get('text'), s.get('original_text'),
             [[w.get('start'), w.get('end'), w.get('text')] for w in s.get('words') or []]]
            for s in segments]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def aligned_caption_timing(clip, units, segments, anchors=()):
    """Use saved word clocks, or retain an untimed row as a whole cue."""
    if not aligned_source_coverage(clip, units):
        raise ValueError('Caption timing needs verified coverage of the selected source.')
    proof = clip['audio_alignment']
    captions, lookup = [], {}
    for i in range(clip['unit_start'], clip['unit_end']+1):
        unit = units[i]
        clocks = unit.get('_word_times', [])
        if unit.get('precise') and reliable_word_times(clocks) and ' '.join(w['text'] for w in clocks) == unit['text']:
            captions.extend((word, True) for word in clocks)
            lookup.update({(i, position): word for position, word in enumerate(clocks)})
        else:
            captions.append(({name: unit[name] for name in ('start', 'end', 'text')}, False))
    if not captions or captions[-1][0]['end'] <= captions[0][0]['start']:
        raise ValueError('The selected source has no usable caption clock.')
    left, right = proof['first_word_start'], proof['last_word_end']
    first, last = captions[0][0]['start'], captions[-1][0]['end']
    pairs = [(first, left), (last, right)]
    for anchor in anchors:
        word = lookup.get((anchor.get('unit'), anchor.get('position')))
        if word and anchor.get('text') == word['text'] and left <= anchor['start'] < anchor['end'] <= right:
            pairs.extend([(word['start'], anchor['start']), (word['end'], anchor['end'])])
    pairs.sort()
    unique = []
    for pair in pairs:
        if unique and abs(pair[0]-unique[-1][0]) < 1e-7 and abs(pair[1]-unique[-1][1]) < .002:
            continue
        unique.append(pair)
    pairs = unique
    # Overlapping subtitle clocks or two inconsistent windows cannot provide
    # additional anchors. The independently proved outer words still can.
    if any(b[0]-a[0] < 1e-7 or b[1] < a[1] for a, b in zip(pairs, pairs[1:])):
        pairs = [(first, left), (last, right)]
    clocks = [p[0] for p in pairs]
    def corrected(value):
        i = max(0, min(len(pairs)-2, bisect_right(clocks, value)-1))
        a, b = pairs[i], pairs[i+1]
        return max(left, min(right, a[1]+(value-a[0])*(b[1]-a[1])/(b[0]-a[0])))
    cues, word_group = [], []
    def flush_words():
        if word_group:
            cues.append({'start': word_group[0]['start'], 'end': word_group[-1]['end'],
                         'text': ' '.join(w['text'] for w in word_group), 'words': list(word_group)})
            word_group.clear()
    for word, native in captions:
        timed = {'text': word['text'], 'start': corrected(word['start']), 'end': corrected(word['end'])}
        if native:
            word_group.append(timed)
        else:
            flush_words()
            cues.append(timed)
    flush_words()
    if not _valid_caption_cues(cues):
        # Preserve valid outer clocks when overlapping ASR rows cannot be
        # displayed in their original order as separate events.
        cues = [{'start': left, 'end': right, 'text': clip['selection_text']}]
    result = {'version': 2, 'source_key': caption_source_key(segments), 'text_sha256': proof['text_sha256'],
              'text': clip['selection_text'], 'start': clip['start'], 'end': clip['end'], 'cues': cues}
    if proof['version'] != 1:
        result['audio_proof_sha256'] = _caption_proof_digest(proof)
    return result


def _caption_proof_digest(proof):
    return hashlib.sha256(json.dumps(proof,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _valid_caption_cues(cues):
    return reliable_word_times(cues) and all('words' not in cue or (
        reliable_word_times(cue['words']) and cue['words'][0]['start'] == cue['start'] and
        cue['words'][-1]['end'] == cue['end'] and cue['text'] == ' '.join(w['text'] for w in cue['words']))
        for cue in cues)


def valid_caption_timing(clip, segments):
    timing, proof = clip.get('caption_timing'), clip.get('audio_alignment')
    if not isinstance(timing, dict) or not isinstance(proof, dict) or timing.get('version') not in (1, 2):
        return False
    if (not valid_alignment_proof(clip) or
            timing.get('source_key') != caption_source_key(segments) or
            any(timing.get(k) != clip.get(k) or proof.get(k) != clip.get(k) for k in ('start', 'end'))):
        return False
    if proof['version'] != 1 and timing.get('audio_proof_sha256') != _caption_proof_digest(proof):
        return False
    cue_based = timing['version'] == 2
    rows = timing.get('cues' if cue_based else 'words')
    valid = _valid_caption_cues(rows) if cue_based else reliable_word_times(rows)
    if not valid or rows[0]['start'] < clip['start']-.002 or rows[-1]['end'] > clip['end']+.002:
        return False
    text = timing.get('text')
    if clip.get('selection_text') is not None and clip['selection_text'] != text:
        return False
    if not isinstance(text, str) or text.split() != ' '.join(row['text'] for row in rows).split():
        return False
    digest = hashlib.sha256(text.encode()).hexdigest()
    return (digest == timing.get('text_sha256') == proof.get('text_sha256') and
            abs(rows[0]['start']-proof['first_word_start']) < .002 and
            abs(rows[-1]['end']-proof['last_word_end']) < .002)
