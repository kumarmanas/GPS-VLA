"""Reference (oracle) memory streams from the RoboMME solver's subgoal annotations.

Reference facts are a diagnostic condition: every record carries `source="reference"` evidence, so
`MemoryState` rejects them unless reference memory is explicitly allowed. They are dated causally:
a goal and the locations it names enter memory when the solver starts that subgoal; a confirmed
event enters when the solver detects the subgoal is achieved (the online annotation switches).
Demonstration and execution records stay separate (`phase`).
"""

from collections import Counter

from mme_vla_suite.shared.causal_memory import EvidenceRef, MemoryRecord
from mme_vla_suite.shared.robomme_annotations import ParsedSubgoal, Segment


def _predicate(s: ParsedSubgoal) -> str:
    # Qualifiers change what has to be done (which end, which side, which direction), so they are
    # part of the predicate; ordinals are counts and go into event values.
    return f"{s.predicate} ({s.qualifier})" if s.qualifier else s.predicate


def _evidence(episode: str, frame: int, phase: str, point) -> EvidenceRef:
    if point is None:
        return EvidenceRef(episode, frame, phase, "robot_state", "reference")
    return EvidenceRef(episode, frame, phase, "front", "reference", point.box())


def reference_updates(episode: str, segments: list[Segment]) -> list[dict]:
    """Chronological recognizer-style updates: [{"frame": t, "records": [MemoryRecord dict, ...]}]."""
    by_frame: dict[int, list[MemoryRecord]] = {}
    counts: Counter = Counter()
    for seg in segments:
        s, tag = seg.subgoal, f"{seg.phase[0]}{seg.index}"
        predicate = _predicate(s)
        anchor = s.subject_point or s.object_point
        start_evidence = (_evidence(episode, seg.start, seg.phase, anchor),)
        records = [MemoryRecord(f"goal-{tag}", "goal", predicate, s.subject, s.object, "active", seg.phase,
                                seg.start, 1.0, start_evidence)]
        for role, name, point in (("s", s.subject, s.subject_point), ("o", s.object, s.object_point)):
            if point is not None:
                records.append(MemoryRecord(f"loc-{tag}{role}", "grounding", "located at", name, None,
                                            f"row {point.row} col {point.col}", seg.phase, seg.start, 1.0,
                                            (_evidence(episode, seg.start, seg.phase, point),)))
        by_frame.setdefault(seg.start, []).extend(records)
        if seg.end is None:
            continue
        key = (seg.phase, predicate, s.subject, s.object)
        counts[key] += 1
        count = s.ordinal if s.ordinal is not None else counts[key]
        end_evidence = (_evidence(episode, seg.end, seg.phase, s.object_point or s.subject_point),)
        by_frame.setdefault(seg.end, []).extend([
            MemoryRecord(f"event-{tag}", "event", predicate, s.subject, s.object, count, seg.phase,
                         seg.end, 1.0, end_evidence, confirmed=True),
            MemoryRecord(f"goal-{tag}", "goal", predicate, s.subject, s.object, "done", seg.phase,
                         seg.end, 1.0, end_evidence),
        ])
    from dataclasses import asdict

    return [{"frame": t, "records": [asdict(r) for r in by_frame[t]]} for t in sorted(by_frame)]


def active_entities(segments: list[Segment], frame: int) -> tuple[str, ...]:
    """Referents of the subgoal active at `frame` (used to prioritise records within the budget)."""
    for seg in segments:
        if seg.start <= frame and (seg.end is None or frame < seg.end):
            return tuple(x for x in (seg.subgoal.subject, seg.subgoal.object) if x)
    return ()
