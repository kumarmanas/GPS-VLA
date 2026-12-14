"""Causal evidence and memory contracts for RoboMME fact conditioning.

This module consumes recognizer outputs. It does not infer facts from pixels or
claim that confidence supplied by a recognizer is calibrated.
"""

from dataclasses import asdict, dataclass
import math
from typing import Literal


Phase = Literal["demonstration", "execution"]
Source = Literal["predicted", "reference"]


@dataclass(frozen=True)
class EvidenceRef:
    episode: str
    frame: int
    phase: Phase
    camera: Literal["front", "wrist", "robot_state"]
    source: Source = "predicted"
    crop_xyxy: tuple[float, float, float, float] | None = None

    def __post_init__(self):
        if not isinstance(self.episode, str) or not self.episode or type(self.frame) is not int or self.frame < 0:
            raise ValueError("Evidence needs an episode and nonnegative integer frame")
        if self.phase not in ("demonstration", "execution"):
            raise ValueError("Unknown evidence phase")
        if self.source not in ("predicted", "reference"):
            raise ValueError("Unknown evidence source")
        if self.camera not in ("front", "wrist", "robot_state"):
            raise ValueError("Unknown camera/source")
        if self.crop_xyxy is not None:
            object.__setattr__(self, "crop_xyxy", tuple(self.crop_xyxy))
            x1, y1, x2, y2 = self.crop_xyxy
            if not all(math.isfinite(x) for x in self.crop_xyxy) or not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError("Crop coordinates must be normalized nonempty xyxy boxes")


@dataclass(frozen=True)
class MemoryRecord:
    record_id: str
    kind: Literal["belief", "event", "goal", "grounding"]
    predicate: str
    subject: str
    object: str | None
    value: str | int | float | bool | None
    phase: Phase
    observed_at: int
    confidence: float
    evidence: tuple[EvidenceRef, ...]
    confirmed: bool = False

    def __post_init__(self):
        object.__setattr__(self, "evidence", tuple(self.evidence))
        if any(not isinstance(value, str) or not value for value in (self.record_id, self.predicate, self.subject)):
            raise ValueError("Records require stable IDs, predicates and physical referents")
        if self.object is not None and (not isinstance(self.object, str) or not self.object):
            raise ValueError("The object must be a physical-referent string or None")
        if self.kind not in ("belief", "event", "goal", "grounding"):
            raise ValueError("Unknown record kind")
        if self.phase not in ("demonstration", "execution"):
            raise ValueError("Unknown record phase")
        if type(self.observed_at) is not int or self.observed_at < 0:
            raise ValueError("Invalid observation timestamp")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be finite in [0, 1]")
        if type(self.confirmed) is not bool:
            raise ValueError("Confirmation must be Boolean")
        if self.value is not None and type(self.value) not in (str, int, float, bool):
            raise ValueError("Record values must be JSON scalars")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise ValueError("Nonfinite record value")
        if not self.evidence:
            raise ValueError("Every record needs supporting evidence")
        if any(e.frame > self.observed_at or e.phase != self.phase for e in self.evidence):
            raise ValueError("Evidence is from the future or the wrong phase")

    @classmethod
    def from_dict(cls, row):
        value = dict(row)
        value["evidence"] = tuple(EvidenceRef(**e) for e in value["evidence"])
        return cls(**value)


@dataclass(frozen=True)
class Subgoal:
    predicate: str
    subject: str
    object: str | None = None
    required_count: int = 1

    def __post_init__(self):
        if not self.predicate or not self.subject or type(self.required_count) is not int or self.required_count < 1:
            raise ValueError("Invalid subgoal")


class MemoryState:
    def __init__(self, episode: str, *, allow_reference: bool = False):
        if not isinstance(episode, str) or not episode:
            raise ValueError("Episode identity required")
        self.episode = episode
        self.allow_reference = allow_reference
        self.frame = -1
        self.records: dict[str, MemoryRecord] = {}

    def update(self, frame: int, records: list[MemoryRecord]) -> None:
        if type(frame) is not int or frame < self.frame or frame < 0:
            raise ValueError("Updates must follow the observation timeline")
        pending = dict(self.records)
        for record in records:
            if record.observed_at > frame:
                raise ValueError("Future record cannot enter memory")
            if any(e.episode != self.episode for e in record.evidence):
                raise ValueError("Cross-episode evidence")
            if not self.allow_reference and any(e.source == "reference" for e in record.evidence):
                raise ValueError("Reference facts are forbidden in deployed memory")
            previous = pending.get(record.record_id)
            if previous is not None:
                # An event ID denotes one completion, not one observation of it.
                stable = ("kind", "predicate", "subject", "object", "phase")
                if any(getattr(previous, k) != getattr(record, k) for k in stable):
                    raise ValueError("A record ID cannot change its semantic binding")
                if record.observed_at < previous.observed_at:
                    raise ValueError("A record cannot move backwards in time")
                if previous.kind == "event" and (record.value != previous.value or
                                                  (previous.confirmed and not record.confirmed)):
                    raise ValueError("A completed event cannot be rewritten")
            pending[record.record_id] = record
        self.records = pending
        self.frame = frame

    def completed_count(self, subgoal: Subgoal) -> int:
        return sum(r.kind == "event" and r.confirmed and r.phase == "execution"
                   and r.predicate == subgoal.predicate and r.subject == subgoal.subject
                   and r.object == subgoal.object for r in self.records.values())

    def select(self, active_entities: tuple[str, ...] = (), limit: int = 128) -> dict:
        if limit < 1:
            raise ValueError("Positive record budget required")
        active = set(active_entities)
        def priority(r):
            relevant = r.subject in active or r.object in active
            return (not relevant, r.kind != "goal", r.confirmed, -r.observed_at, r.record_id)
        records = sorted(self.records.values(), key=priority)
        kept = records[:limit]
        # Report overflow explicitly. Full persistent state is retained.
        return {"schema_version": 1, "episode": self.episode, "prefix_frame": self.frame,
                "reference_assisted": any(e.source == "reference" for r in kept for e in r.evidence),
                "records": [asdict(r) for r in kept],
                "omitted_record_ids": [r.record_id for r in records[limit:]]}


def replay_prefix(episode: str, updates: list[dict], prefix_frame: int, *, allow_reference=False) -> MemoryState:
    """Same transition function for cached training prefixes and online inference."""
    state = MemoryState(episode, allow_reference=allow_reference)
    previous = -1
    for update in updates:
        frame = update["frame"]
        if type(frame) is not int or frame < previous:
            raise ValueError("Recognizer stream is not chronological")
        previous = frame
        if frame <= prefix_frame:
            state.update(frame, [MemoryRecord.from_dict(r) for r in update["records"]])
    state.update(prefix_frame, [])
    return state
