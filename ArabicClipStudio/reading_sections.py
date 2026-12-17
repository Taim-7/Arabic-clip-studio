"""Literal book-reading sections, preserving complete source cues and clocks."""
import re

from passages import normalise


POINT_GUIDANCE=(
    'حدد الدعوى أو السؤال. الحكم ودليله ومثاله والاعتراض والرد عليه قد تكون نقطة واحدة؛ '
    'ليست عناوين مستقلة. ارفض سؤالا آخر ذا غرض مستقل. ')

EDITORIAL_GUIDANCE=('\nمعيار التحرير: '+POINT_GUIDANCE+
    'اشترط وضوح الدعوى ومراجعها داخل القطع '
    'وتمام الجملة والجواب والقيد. لا تطلب كل خلفية الدرس ولا لفظ ختام خاص، ولا ترفض لمجرد طيب '
    'أو كثرة الأدلة. faithful يقيس حفظ كلام المتحدث ونسبة الأقوال، لا صحة رأيه. '
    'لا تضف معرفة ولا تصلح التفريغ؛ قيّم الفكرة لا طولها.\n')


def openings(units, visible):
    """Recognise short, explicit فصل cues in an actual repeated reading.

    Quoted markers, inline untimed words and "فصل الشتاء" are not section
    starts. At least two markers with nearby reading headings establish the
    pattern. This identifies search scopes; it approves no point or clip.
    """
    heading=re.compile(r'^(?:(?:قال )?(?:صاحب|الدرج[ةه])\b|(?:و)?من منازل\b)')
    markers=[];i=0
    while i<len(units):
        first=i;segment=units[i]['segment_start']
        while i+1<len(units) and units[i+1]['segment_start']==segment:
            i+=1
        text=normalise(' '.join(visible[first:i+1]))
        if (units[first]['segment_start']==units[first]['segment_end'] and
                text in {'فصل','فصل قال'}):
            after=[]
            for j in range(i+1,len(units)):
                if units[j]['start']-units[i]['end']>14 or len(' '.join(after).split())>=24:
                    break
                after.append(visible[j])
            markers.append((first,normalise(' '.join(after))))
        i+=1
    # Exported captions wrap at a display limit and need not match recogniser
    # chunks. Use actual timed words for a heading inside a longer chunk too;
    # never invent an edge inside a whole, untimed cue.
    known={first for first,_ in markers}
    for first,u in enumerate(units):
        if first in known or not u['precise'] or normalise(visible[first])!='فصل':
            continue
        before=normalise(visible[first-1]) if first else ''
        if before in {'لا','لم','لن','ما','ولا','فلا','لفظ','كلمة','عنوان','نشرح','عن','في'}:
            continue
        after=[]
        for j in range(first+1,len(units)):
            if units[j]['start']-u['end']>14 or len(' '.join(after).split())>=24:break
            after.append(visible[j])
        text=normalise(' '.join(after))
        if heading.match(text) or re.match(r'^(?:و)?الثاني علي ثلاث[هة]\b',text):
            markers.append((first,text))
    if sum(bool(heading.match(text)) for _,text in markers)<2:
        return {}
    return {first:' '.join(text.split()[:12]) for first,text in sorted(markers)}
