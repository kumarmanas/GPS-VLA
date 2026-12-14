"""The record interface: eleven integer fields per record.

Field              encoding
type               1 goal, 2 belief, 3 event, 4 grounding, 5 geometry; 0 padding
relation           shared ids for state relations, transition events, entity roles and categorical attributes
entity, target     episode-local entity slots 1..MAX_ENTITIES; 0 unspecified
value              1 true, 2 false, 3 unknown; 0 inapplicable
state              1 tentative, 2 confirmed, 3 stale; 0 inapplicable
score              round(9 p)
recency            0 for nonpositive age, else min(15, 1 + floor(log2 d)), d = frames since the record timestamp
marks              bits: 1 satisfied, 2 executable frontier, 4 blocked, 8 derived exclusion
cell_y, cell_x     cells 1..32 of a 32 x 32 image grid; 0 unspecified

Rows are serialized goals, beliefs, events, groundings, geometry, keeping their within-type order.
"""

from dataclasses import dataclass
import math

import numpy as np

GRID = 32
IMAGE_SIZE = 256  # writer locations are pixel rows/columns of the 256 x 256 front image
MAX_ENTITIES = 31
MAX_RECORDS = 64

TYPES = ("goal", "belief", "event", "grounding", "geometry")
VALUES = {"true": 1, "false": 2, "unknown": 3}
RECORD_STATES = {"tentative": 1, "confirmed": 2, "stale": 3}
SATISFIED, FRONTIER, BLOCKED, EXCLUSION = 1, 2, 4, 8

ROLES = ("role:cube", "role:container", "role:object", "role:region", "role:robot")
STATES = ("gripper_contact", "attached", "holding", "lifted", "object_motion", "inside", "visible", "activated",
          "inserted", "release", "occupies_region", "highlighted")
EVENTS = ("CONTACT_ACQUIRED", "CONTACT_RELEASED", "ATTACHMENT_ESTABLISHED", "ATTACHMENT_CLEARED",
          "HOLDING_ESTABLISHED", "HOLDING_CLEARED", "TRANSPORT_STARTED", "TRANSPORT_ENDED",
          "CONTAINMENT_ESTABLISHED", "CONTAINMENT_CLEARED", "CONTROL_ACTIVATED", "INSERTION_ESTABLISHED",
          "INSERTION_CLEARED", "REGION_ENTERED", "REGION_EXITED", "RELEASE_CONFIRMED", "VISIBILITY_ACQUIRED",
          "VISIBILITY_LOST", "MOTION_CYCLE_COMPLETED", "PROCEDURE_MILESTONE_COMPLETED")
CATEGORICAL = ("side:left", "side:right", "manner:peg_push", "manner:gripper_push", "manner:grasp_putdown",
               "route:left_clockwise", "route:left_counterclockwise", "route:right_clockwise",
               "route:right_counterclockwise", "motion_cycle_complete", "procedure_milestone_complete",
               "endpoint:near", "endpoint:far", "color:red", "color:green", "color:blue", "color:cyan")
RELATIONS = ROLES + STATES + EVENTS + CATEGORICAL
RELATION_ID = {name: i + 2 for i, name in enumerate(RELATIONS)}  # 0 padding, 1 unknown

FIELDS = ("type", "relation", "entity", "target", "value", "state", "score", "recency", "marks", "cell_y", "cell_x")
FIELD_SIZES = (len(TYPES) + 1, len(RELATIONS) + 2, MAX_ENTITIES + 1, MAX_ENTITIES + 1, 4, 4, 10, 16, 16,
               GRID + 1, GRID + 1)
ENTITY, TARGET, RECENCY = FIELDS.index("entity"), FIELDS.index("target"), FIELDS.index("recency")


@dataclass(frozen=True)
class Row:
    """One record before age quantization: `timestamp` is the frame of its last supporting update."""
    type: str
    relation: str
    entity: int = 0
    target: int = 0
    value: str | None = None
    state: str | None = None
    score: float = 1.0
    timestamp: int = 0
    marks: int = 0
    cell: tuple[int, int] | None = None  # (row, column) grid cells, 1-based

    def encode(self, frame: int) -> np.ndarray:
        row, col = self.cell or (0, 0)
        return np.asarray((TYPES.index(self.type) + 1, RELATION_ID.get(self.relation, 1), self.entity, self.target,
                           VALUES[self.value] if self.value else 0, RECORD_STATES[self.state] if self.state else 0,
                           int(round(9 * self.score)), recency_bucket(frame - self.timestamp), self.marks, row, col),
                          np.int32)


def recency_bucket(d: int) -> int:
    return 0 if d <= 0 else min(15, 1 + int(math.floor(math.log2(d))))


def cell(row_px: float, col_px: float) -> tuple[int, int]:
    """Pixel position -> 1-based 32 x 32 grid cell."""
    to = lambda v: int(min(GRID - 1, max(0, v * GRID // IMAGE_SIZE))) + 1  # noqa: E731
    return to(row_px), to(col_px)


def serialize(rows: list[Row], frame: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows -> ([MAX_RECORDS, 11] int32 fields, [MAX_RECORDS] bool mask), ordered by type (stable)."""
    ordered = sorted(rows, key=lambda r: TYPES.index(r.type))
    if len(ordered) > MAX_RECORDS:
        raise ValueError(f"{len(ordered)} records exceed MAX_RECORDS; the Writer must trim first")
    out = np.zeros((MAX_RECORDS, len(FIELDS)), np.int32)
    for i, r in enumerate(ordered):
        out[i] = r.encode(frame)
    mask = np.zeros(MAX_RECORDS, bool)
    mask[:len(ordered)] = True
    return out, mask
