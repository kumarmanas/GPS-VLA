"""Test-time record substitutions: the images, the Writer and the policy are
unchanged; only the rows served to the Reader are edited at every query. Selected by the serving yaml
`structured_memory.records_mode` (default "full" = bit-identical to the plain path).

  full          the Writer's rows (default)
  frontier      only the executable frontier goal row(s): the current goal without any history
  goals         the goal plan (satisfied / frontier / blocked goals), no beliefs, events or groundings
  wrongtarget   the frontier goal's entity (else target) re-bound to another entity of the same type, with the
                goal cell moved to that entity; beliefs, events and groundings untouched (they still tell the truth)
  shuffle       entity slots permuted consistently across all rows (in-distribution control: the Reader was
                trained with permuted slots, so this should not change success)
"""

import random

import numpy as np

from mme_vla_suite.symbolic_memory.interface import RECENCY, FRONTIER, MAX_ENTITIES, Row, cell, serialize

MODES = ("full", "frontier", "goals", "wrongtarget", "shuffle")
KIND_ORDER = ("goal", "belief", "event", "grounding", "geometry")


def snapshot_rows(rows: list[Row], frame: int) -> np.ndarray:
    """Same as cache.snapshot but from rows: [MAX_RECORDS, 11] with timestamps in the recency column."""
    ids, mask = serialize(rows, frame)
    stamps = [r.timestamp for r in sorted(rows, key=lambda r: KIND_ORDER.index(r.type))]
    ids[:len(stamps), RECENCY] = stamps
    ids[~mask] = 0
    return ids


def _describe(r: Row) -> list:
    return [r.relation, r.entity, r.target, list(r.cell) if r.cell else None]


def _other_entity(writer, slot: int):
    """Another placed entity of the same type as `slot`'s entity, the farthest from it (None if there is none)."""
    mine = next((e for e in writer.entities if e.slot == slot), None)
    if mine is None:
        return None
    same = [e for e in writer.entities if e.slot != slot and e.type == mine.type and e.pos is not None]
    if not same:
        return None
    if mine.pos is None:
        return same[0]
    return max(same, key=lambda e: (e.pos[0] - mine.pos[0]) ** 2 + (e.pos[1] - mine.pos[1]) ** 2)


def apply(mode: str, writer, rows: list[Row], episode) -> tuple[list[Row], dict]:
    if mode not in MODES:
        raise ValueError(f"records_mode must be one of {MODES}, got {mode!r}")
    info = {"mode": mode}
    if mode == "full":
        return rows, info
    if mode == "frontier":
        out = [r for r in rows if r.type == "goal" and r.marks & FRONTIER]
        info["kept"] = len(out)
        return out, info
    if mode == "goals":
        out = [r for r in rows if r.type == "goal"]
        info["kept"] = len(out)
        return out, info
    if mode == "shuffle":
        rng = random.Random(f"shuffle-{episode}")
        perm = list(range(1, MAX_ENTITIES + 1))
        rng.shuffle(perm)
        table = {0: 0, **{i + 1: perm[i] for i in range(MAX_ENTITIES)}}
        out = [Row(r.type, r.relation, table[r.entity], table[r.target], r.value, r.state, r.score,
                   r.timestamp, r.marks, r.cell) for r in rows]
        return out, info
    # wrongtarget
    out, changed = list(rows), []
    for i, r in enumerate(rows):
        if r.type != "goal" or not r.marks & FRONTIER:
            continue
        other, field = None, None
        for field in ("entity", "target"):
            slot = getattr(r, field)
            other = _other_entity(writer, slot) if slot else None
            if other is not None:
                break
        if other is None:
            continue
        new_cell = cell(*other.pos) if r.cell is not None and other.pos is not None else r.cell
        kw = {"entity": r.entity, "target": r.target}
        kw[field] = other.slot
        out[i] = Row(r.type, r.relation, kw["entity"], kw["target"], r.value, r.state, r.score, r.timestamp,
                     r.marks, new_cell)
        changed.append({"field": field, "writer": _describe(r), "served": _describe(out[i])})
    info["changed"] = changed
    return out, info
