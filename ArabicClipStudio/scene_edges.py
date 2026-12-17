"""Offer source openings and endings, keeping read limits out of edit choices."""
import ending_closure
import passage_context
from passage_recovery import INTRO
from passages import END, normalise

PROTOCOL = 'literal_scene_boundaries_v1'
MAX_EDGES = 128
MARGIN = 6


def _strength(left, right, heading):
    if left is None or right is None:
        return 4
    gap=max(0,right['start']-left['end'])
    cue=not (left.get('precise') and right.get('precise')) or left['segment_end']!=right['segment_start']
    sentence=bool(END.search(left['text']))
    if not (cue or sentence or heading or gap>=.12):
        return 0
    return .4*cue+.8*sentence+1.5*heading+min(1.5,gap)*2


def _shortlist(rows, preferred):
    if len(rows)<=MAX_EDGES:
        return sorted(i for i,_ in rows)
    # Keep choices spread across the source even if one section has most of
    # the pauses. The score is only a search hint, never semantic evidence.
    result={i for i,_ in rows if i==preferred}
    spread=MAX_EDGES//2
    for k in range(spread):
        group=rows[k*len(rows)//spread:(k+1)*len(rows)//spread]
        result.add(max(group,key=lambda p:(p[1],-p[0]))[0])
    for i,_ in sorted(rows,key=lambda p:(-p[1],p[0])):
        if len(result)>=MAX_EDGES:
            break
        result.add(i)
    return sorted(result)


def options(units, view, limits, minimum, maximum, clause_edge, repair=None, turn_starts=None):
    """Open/close IDs supported by native cues, clauses or source transitions.

    Require room to read outside a cut when more source exists. At a genuine
    source fence, the edge remains eligible. No clocks are inferred here.
    """
    origin,last=view['first'],view['last']
    low,high=max(origin,limits[0]),min(last,limits[1])
    if low>high:
        return [],[]
    native=turn_starts or ()
    heads={i:((i<len(units) and units[i].get('_source_first') in native) or
              bool(INTRO.match(normalise(' '.join(u['text'] for u in units[i:i+3])))))
           for i in range(low,high+2)}
    old_a,old_b=repair['range'] if repair else (None,None)
    change_open=bool(repair and repair.get('change_opening'))
    change_end=bool(repair and repair.get('change_ending'))
    edits=(repair or {}).get('edits',{})
    def fits_edit(i,edge,previous):
        if edge not in edits:
            return True
        edit=edits[edge]
        if edit['direction']=='extend':
            return i<=edit['row'] if edge=='opening' else i>=edit['row']
        return i>previous if edge=='opening' else i<previous
    starts,ends=[],[]
    for i in range(low,high+1):
        unit=units[i]
        before=units[i-1] if i>low else None
        after=units[i+1] if i<high else None
        room_before=(not view['limited_before'] or i>=origin+2 and
                     unit['start']-units[origin]['start']>=MARGIN)
        room_after=(not view['limited_after'] or i<=last-2 and
                    units[last]['end']-unit['end']>=MARGIN)
        if (room_before and not (change_open and i==old_a) and fits_edit(i,'opening',old_a) and clause_edge(units,i,True) and
                not passage_context.opening_dependent(units,i,min(high,i+3))):
            strength=_strength(before,unit,heads[i])
            if strength:
                starts.append((i,strength))
        if (room_after and not (change_end and i==old_b) and fits_edit(i,'ending',old_b) and clause_edge(units,i,False) and
                not ending_closure.fragment(units,max(low,i-1),i)):
            strength=_strength(unit,after,heads[i+1])
            if strength:
                ends.append((i,strength))
    starts,ends=_shortlist(starts,old_a),_shortlist(ends,old_b)
    # Remove orphans that cannot form even one range of the requested length.
    # Still check the actual returned pair in the ordinary passage decoder.
    possible_start,possible_end=set(),set()
    for a in starts:
        start=units[a]['start']
        for b in ends:
            if a<=b and (a,b)!=(old_a,old_b) and minimum<=units[b]['end']-start<=maximum:
                possible_start.add(a);possible_end.add(b)
    return sorted(possible_start),sorted(possible_end)
