"""Find an explicit terminal sign-off using the unchanged source words."""
import re
from passages import normalise, speech_units

PHRASE = r'الي هنا (?:وصلنا|نصل|نكون (?:قد )?وصلنا) (?:ل|الي )?(?:نهاي[هة]|ختام)\b'
CLOSE = re.compile('^'+PHRASE)
IN_CUT = re.compile(r'(?<!\w)'+PHRASE)
SIGN_OFF = re.compile(r'\b(?:[وف]?(?:نشوفكم|اشوفكم|نراكم|سنراكم|نلتقي بكم)|'
                      r'(?:تابعونا|خلوكم قريبين)|السلام عليكم ورحم[هة] الله)\b')
SESSION_CLOSE = r'(?:(?:طيب|اه) ){0,2}[وف]?(?:نكتفي|اكتفي|نختم) (?:بهذا القدر|الي هنا)(?: لليوم)?\b'
SESSION_CLOSE_AT_START = re.compile('^'+SESSION_CLOSE)
SESSION_CLOSE_IN_CUT = re.compile(r'(?<!\w)'+SESSION_CLOSE)
GREETING = re.compile(r'[وف]?(?:السلام عليكم|عليكم السلام)(?: ورحم[هة] الله(?: وبركاته)?)?')
SESSION_FAREWELL = re.compile(
    r'(?:سبحانك اللهم وبحمدك (?:(?:اشهد|نشهد) ان لا اله الا انت )?'
    r'(?:(?:استغفرك|نستغفرك) و[ان]?[تط]وب (?:اليك|عليك) )?)?'
    + GREETING.pattern)
REASON = 'The cut includes the recording’s sign-off or next-episode announcement.'


def greeting_only(text):
    return GREETING.fullmatch(normalise(text)) is not None


def session_close(units):
    """Require an explicit close followed by a terminal farewell or prayer.

    The exact whole rows still belong to the source. A greeting in the
    middle of a call or a quoted close followed by discussion cannot fence it.
    """
    last = units[-1]['end']
    for i in range(len(units)-1,-1,-1):
        if last-units[i]['start']>45:
            break
        tail = normalise(' '.join(row['text'] for row in units[i:]))
        match = SESSION_CLOSE_AT_START.match(tail)
        if match is None or not SESSION_FAREWELL.fullmatch(tail[match.end():].strip()):
            continue
        # The marker can start in the middle of a timed cue, just after a
        # spoken "okay". Include that word only when it is part of the close.
        while i and (units[i]['start']-units[i-1]['end'] <= 1.0 and
                     normalise(units[i-1]['text']) in {'طيب','اه'}):
            i -= 1
        return i
    return None


def find(units, *, include_session_close=False):
    """A close and a nearby address to the audience, near the last speech."""
    if not units:
        return None
    if include_session_close:
        end = session_close(units)
        if end is not None:
            return end
    last=units[-1]['end']
    for i in range(len(units)-1,-1,-1):
        start=units[i]['start']
        if last-start>75:
            break
        head=normalise(' '.join(u['text'] for u in units[i:i+12] if u['start']<=start+8))
        match=CLOSE.match(head)
        if not match:
            continue
        tail=normalise(' '.join(u['text'] for u in units[i:] if u['start']<=start+35))
        if SIGN_OFF.search(tail,match.end()):
            return i
    return None


def clock(segments, duration, *, include_session_close=False):
    if not duration or not segments:
        return None
    try:
        tail=speech_units([r for r in segments if r['end']>=segments[-1]['end']-85],duration,atomic=True)
    except (TypeError,ValueError,KeyError,IndexError):
        return None
    i=find(tail,include_session_close=include_session_close)
    return None if i is None else tail[i]['start']


def affected(clip, cutoff, *, include_session_close=False):
    if (cutoff is None or clip.get('method')!='ollama' or clip.get('user_edited') or
            clip['end']<=cutoff+.05):
        return False
    text=normalise(clip.get('selection_text',''))
    return bool(clip['start']>=cutoff or IN_CUT.search(text) or
                include_session_close and SESSION_CLOSE_IN_CUT.search(text) or
                not text and clip['end']>cutoff+1)


def flag(clip, cutoff, *, include_session_close=False):
    if not affected(clip,cutoff,include_session_close=include_session_close):
        return False
    changed=not clip.get('needs_context') or any(clip.get(k) for k in (
        'context_reviewed','single_point_reviewed','cut_audited','boundary_reviewed'))
    clip.update(context_reviewed=False,single_point_reviewed=False,cut_audited=False,
                boundary_reviewed=False,needs_context=True,
                boundary_review_failure={'protocol':'terminal_sign_off_v1','reasons':['complete_end'],
                                         'explanation':REASON})
    clip.pop('editorial_review',None)
    clip.pop('boundary_context_review',None)
    return changed
