"""Use the recording's word clocks when a new command starts inside a cue."""
import re

from ending_closure import BINDERS
from passages import normalise

COMMAND = {'امر', 'وامر', 'فامر', 'امره', 'وامره', 'فامره', 'امرها', 'وامرها', 'فامرها'}
SUBJECTS = (('النبي',), ('رسول', 'الله'))
HONORIFICS = (('صلي', 'الله', 'عليه', 'وسلم'), ('عليه', 'الصلاة', 'والسلام'))
COMPLEMENT = {'ان', 'انه', 'انها', 'انهم', 'انك', 'اني', 'بان', 'بانه', 'بانها', 'بانهم'}
PATRONYMIC = {'بن', 'ابن', 'بنت'}
DEPENDENT = BINDERS | {'لا', 'لم', 'لن', 'ما', 'مش', 'مو', 'اللي', 'انه', 'انها', 'ثم', 'و', 'ف'}
ARABIC_WORD = re.compile(r'[\u0621-\u064a]+\Z')


def _complement(words, start):
    j = start + 1
    subject = next((s for s in SUBJECTS if tuple(words[j:j+len(s)]) == s), ())
    if not subject:
        return None
    j += len(subject)
    j += next((len(s) for s in HONORIFICS if tuple(words[j:j+len(s)]) == s), 0)
    for k in range(j, min(j+6, len(words)-1)):
        if words[k] not in COMPLEMENT or not ARABIC_WORD.fullmatch(words[k+1]):
            continue
        recipient = words[j:k]
        # Normalisation makes the given name علي look like the preposition على.
        # A following patronymic resolves that ambiguity here.
        if (not recipient or 3 <= len(recipient) <= 5 and recipient[1] in PATRONYMIC and
                all(ARABIC_WORD.fullmatch(w) and (w not in DEPENDENT|COMPLEMENT or i==0 and w=='علي')
                    for i,w in enumerate(recipient))):
            return k
    return None


def find(atomic):
    """Return (starts inside timed cues, last rows that would sever a command).

    Require the expressed subject and the start of its complement in nearby
    source words. A start is only an extra choice, never evidence of closure.
    Untimed cues stay whole, although their ending can still split a sentence.
    """
    words, owners = [], []
    for i, row in enumerate(atomic):
        tokens = normalise(row['text']).split()
        words.extend(tokens)
        owners.extend([i]*len(tokens))
    starts, incomplete = set(), set()
    for pos, word in enumerate(words):
        if word not in COMMAND:
            continue
        complement = _complement(words, pos)
        if complement is None:
            continue
        i, following = owners[pos], owners[complement+1]
        if (atomic[following]['start']-atomic[i]['start'] > 12 or
                any(atomic[k+1]['start']-atomic[k]['end'] > 1.5 for k in range(i, following))):
            continue
        incomplete.update(range(i, following))
        if word not in {'وامر','فامر'} or i < 2 or pos < 2 or owners[pos-1] == i or words[pos-1] in DEPENDENT:
            continue
        cue = atomic[i]['segment_start']
        if (all(row['precise'] and row['segment_start'] == cue for row in atomic[i-2:i+1]) and
                atomic[i-1]['end'] <= atomic[i]['start']+.002):
            starts.add(i)
    return starts, incomplete


def mark_pending(units, incomplete):
    for unit in units:
        if unit['_source_last'] in incomplete:
            unit['_scene_pending_command'] = True
