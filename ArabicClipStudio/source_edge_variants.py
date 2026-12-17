"""Unapproved literal preface/farewell cuts using existing source clocks."""
import re
from passages import END,normalise,QUESTION_TURN,TOPIC_BEGIN

PROTOCOL='literal_source_edges_v1'
FILLERS={'اه','اا','امم'}
ORDINALS={'الاول','اول','الثاني','ثاني','الثالث','ثالث','الرابع','رابع'}
DEPENDENT={'حتي','كي','لكي','لان','لانه','لانها','اذا','لو','بسبب','لكن','ولكن','والدليل'}
PATTERNS=[('عندي','مجموعة','من','الاسئلة','الفقهية'),('عندي','سؤال'),('لدي','سؤال'),
          ('يا','شيخ'),('شيخ',),('تفضل',)]
FAREWELL=re.compile(r'^(?:[او]?جزاك(?:م)?|[ا]?تزاكم) الله خير(?:ا)?(?: يا شيخ| شيخ)?$')

def _tokens(units,first,last):
    words=[];bounds={0:first}
    for i in range(first,last+1):
        words.extend(normalise(units[i]['text']).split());bounds[len(words)]=i+1
    return words,bounds

def prefix_lengths(words):
    at=0;found=[]
    while at<min(len(words),24):
        start=at
        if words[at] in FILLERS:at+=1
        elif words[at] in {'السؤال','سؤال'} and at+1<len(words) and words[at+1] in ORDINALS:at+=2
        else:
            match=next((p for p in PATTERNS if words[at:at+len(p)]==list(p)),None)
            if match is None:break
            at+=len(match)
            if match in [('عندي','سؤال'),('لدي','سؤال')]:
                if at<len(words) and words[at] in {'سؤالين','سوالين'}:at+=1
                if at<len(words) and words[at]=='عفوا':at+=1
        if at==start:break
        found.append(at)
    return found

def permitted_edges(units,first,last):
    words,bounds=_tokens(units,first,last);starts={first};ends={last}
    for count in prefix_lengths(words):
        if count in bounds and bounds[count]<=last:starts.add(bounds[count])
    for count in range(max(0,len(words)-7),len(words)-2):
        if count in bounds and bounds[count]>first and FAREWELL.fullmatch(' '.join(words[count:])):
            boundary=bounds[count]-1
            if END.search(units[boundary]['text']):ends.add(boundary)
    if words[-2:]==['ايوة','طيب']:
        count=len(words)-2
        if count in bounds and bounds[count]>first and END.search(units[bounds[count]-1]['text']):ends.add(bounds[count]-1)
    return sorted(starts),sorted(ends)

def dangling_end(units,first,last):
    words=normalise(' '.join(u['text'] for u in units[first:last+1])).split()
    return bool(words and not END.search(units[last]['text']) and words[-1] in DEPENDENT)

def _span(original,first,last):
    query=original['question_end']
    return {'first':first,'last':last,'kind':original['kind'],
            'question_end':min(last,max(first,query)) if query>=0 else -1}

def continuation_end(units,first,last):
    for b in range(last+1,min(len(units),last+25)):
        head=normalise(' '.join(u['text'] for u in units[b:b+3]))
        if (units[b]['start']-units[b-1]['end']>8 or units[b]['end']-units[last]['end']>15 or
                QUESTION_TURN.match(head) or TOPIC_BEGIN.match(head)):break
        if (END.search(units[b]['text']) or b==len(units)-1 or
                units[b+1]['segment_start']!=units[b]['segment_end'] or units[b+1]['start']-units[b]['end']>=.5):
            if not dangling_end(units,first,b):return b
    return None

def candidates(atomic,originals,minimum,maximum):
    result=[];seen={(s['first'],s['last']) for s in originals}
    def add(original,a,b,kind):
        if a>b or (a,b) in seen or not minimum<=atomic[b]['end']-atomic[a]['start']<=maximum:return
        seen.add((a,b));result.append((_span(original,a,b),kind))
    for original in originals:
        first,last=original['first'],original['last']
        if original['kind']=='question_answer':
            starts,ends=permitted_edges(atomic,first,last);moved=starts[1:]
            if len(moved)>3:moved=[moved[0],moved[len(moved)//2],moved[-1]]
            for a in [first]+moved:
                for b in ends:add(original,a,b,'literal_preface_or_farewell')
        if dangling_end(atomic,first,last):
            b=continuation_end(atomic,first,last)
            if b is not None:add(original,first,b,'connector_continuation')
    return result
