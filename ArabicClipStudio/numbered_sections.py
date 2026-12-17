"""Literal numbered lecture introductions, with a separate opening agenda.

An introduction locates source to read; it never approves a clip. A short
announced preview followed by a restart at point one is not six teaching cuts.
Quoted headings and words inside an unbroken native cue are not new sections.
"""
import re

from passages import END, normalise


ORDINALS = ('الاولي', 'الثانيه', 'الثالثه', 'الرابعه', 'الخامسه', 'السادسه',
            'السابعه', 'الثامنه', 'التاسعه', 'العاشره')
INTRO = re.compile(r'^(?:(?:و|ف)?(?:ايضا|ثم|كذلك|الان|طيب) ){0,3}'
    r'(?:(?:و|ف)?(?:ناتي|ننتقل|نبدا) (?:الان )?(?:الي|ب) )?'
    r'(?:و|ف)?(?P<noun>الفائد[ةه]|النقط[ةه]|المسال[ةه]) '
    r'(?P<number>الاولي|الثاني[ةه]|الثالث[ةه]|الرابع[ةه]|الخامس[ةه]|'
    r'السادس[ةه]|السابع[ةه]|الثامن[ةه]|التاسع[ةه]|العاشر[ةه])\b')
NOUN = re.compile(r'\b(?:و|ف)?(?:الفائد[ةه]|النقط[ةه]|المسال[ةه])\b')
TRANSITION = re.compile(r'\b(?:و|ف)?(?:ناتي|ننتقل|نبدا)\b')
PREVIEW = re.compile(r'\b(?:نلخص|سنلخص|نوجز|نستعرض|سنستعرض)'
    r'(?: \w+){0,4} (?:فوائد|الفوائد|نقاط|النقاط|مسائل|المسائل)\b|'
    r'\bنذكر(?: \w+){0,4} (?:فوائد|الفوائد|نقاط|النقاط|مسائل|المسائل)'
    r'(?: \w+){0,5} (?:باختصار|للتشويق|ثم نفصلها|قبل التفصيل|حتى نشوق)\b')
ATTRIBUTION = re.compile(r'\b(?:و|ف)?(?:قال|يقول|ذكر|كتب|نقل)(?: \w+){1,4}'
                         r'(?: في كتاب(?:ه)?(?: \w+){0,6})?$')
NEGATIONS = {'لا','لم','لن','ما','ليس','ليست','مو','مش'}


def plan(units, visible, source_head=normalise):
    events, seen = [], set()
    for i, unit in enumerate(units):
        if not visible[i].strip(): continue
        pieces, count = [], 0
        for j in range(i, min(len(units), i+20)):
            if pieces and (count >= 24 or units[j]['start']-unit['start'] > 12): break
            pieces.append(visible[j]); count += len(visible[j].split())
        head = source_head(' '.join(pieces))
        match = INTRO.match(head)
        if match is None: continue
        prior_words=normalise(units[i-1]['text']).split() if i else []
        negative=bool(prior_words and (prior_words[-1] in NEGATIONS or
            prior_words[-1][:1] in {'و','ف'} and prior_words[-1][1:] in NEGATIONS))
        if (negative and
                unit['start']-units[i-1]['end']<.5 and not END.search(units[i-1]['text'])): continue
        # Do not turn a reference inside a sentence into a section merely
        # because the recogniser gave each word a clock.
        if (unit['precise'] and i and units[i-1]['segment_end'] == unit['segment_start'] and
                unit['start']-units[i-1]['end'] < .5 and not END.search(units[i-1]['text']) and
                not TRANSITION.search(match.group())): continue
        before = normalise(' '.join(visible[j] for j in range(max(0,i-40),i)
                                   if unit['start']-units[j]['start'] <= 12))
        if not (i and END.search(units[i-1]['text'])) and ATTRIBUTION.search(before): continue
        if not TRANSITION.search(match.group()) and re.search(
                r'\b(?:تتوافق|يتوافق|تتفق|يتفق|متوافق[ةه]?|متفق[ةه]?) مع$',before): continue
        title_row = next((j for j in range(i,i+len(pieces)) if NOUN.search(normalise(visible[j]))),None)
        if title_row is None: continue
        if title_row in seen: continue
        seen.add(title_row)
        number = ORDINALS.index(match['number'].replace('ة','ه'))+1
        events.append({'first':i, 'number':number, 'noun':match['noun'].replace('ة','ه'),
                       'title':match.group()})
    # An isolated mention of a numbered point is a search hint, not a hard
    # lecture section. Confirm a series in that same literal numbering.
    families = {e['noun'] for e in events if
                len({p['number'] for p in events if p['noun']==e['noun']}) >= 2}
    events = [e for e in events if e['noun'] in families]
    agenda_end, previews = None, []
    for pos, restart in enumerate(events):
        if restart['number'] != 1 or pos < 3: continue
        cluster = events[:pos]
        first = cluster[0]['first']
        intent = normalise(' '.join(visible[j] for j in range(first)
                                   if units[first]['start']-units[j]['start'] <= 20))
        if (units[first]['start'] > 180 or not PREVIEW.search(intent) or
                units[restart['first']]['start']-units[first]['start'] > 240 or
                any(e['noun'] != restart['noun'] or e['number'] != n+1 for n,e in enumerate(cluster)) or
                any(units[b['first']]['start']-units[a['first']]['start'] > 50
                    for a,b in zip(cluster,cluster[1:])) or
                units[restart['first']]['start']-units[cluster[-1]['first']]['start'] > 120): continue
        previews = cluster; agenda_end = restart['first']; break
    return {'openings':{e['first']:e['title'] for e in events if e not in previews},
            'agenda_end':agenda_end, 'preview_points':len(previews)}
