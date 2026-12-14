"""Causal symbolic memory for training samples, built offline with the same Writer that runs online.

The Writer runs over each episode's recognizer stream exactly as at execution. A snapshot is taken after
every frame with recognizer output and at the first execution frame; the memory of decision frame t is the
latest snapshot at or before t, with ages quantized at t. Snapshots store record timestamps in the recency column
(`interface.RECENCY`), so ages are computed at load time.

  build(writer_jsonl, episodes_json, output_npz)   # offline, once
  SymbolicMemoryCache(output_npz).get(epis_idx, step_idx)   # -> (ids [64, 11] int32, mask [64] bool)
"""

import json
from pathlib import Path

import numpy as np

from mme_vla_suite.symbolic_memory.interface import RECENCY, FIELDS, MAX_RECORDS, recency_bucket, serialize
from mme_vla_suite.symbolic_memory.writer import ConceptMemoryWriter


def snapshot(writer: ConceptMemoryWriter, frame: int) -> np.ndarray:
    """[MAX_RECORDS, 11] with timestamps in the recency column; padding rows are all zero."""
    rows = writer.rows(frame)
    ids, mask = serialize(rows, frame)
    stamps = [r.timestamp for r in sorted(rows, key=lambda r: ("goal", "belief", "event", "grounding",
                                                                "geometry").index(r.type))]
    ids[:len(stamps), RECENCY] = stamps
    ids[~mask] = 0
    return ids


def with_ages(stamped: np.ndarray, frame: int) -> tuple[np.ndarray, np.ndarray]:
    mask = stamped[:, 0] > 0
    ids = stamped.copy()
    ids[mask, RECENCY] = [recency_bucket(frame - int(s)) for s in stamped[mask, RECENCY]]
    return ids, mask


def episode_snapshots(updates: list[dict], instruction: str, exec_start: int) -> tuple[np.ndarray, np.ndarray]:
    writer = ConceptMemoryWriter(instruction, exec_start)
    frames = sorted({u["frame"] for u in updates} | {exec_start})
    by_frame = {u["frame"]: u["records"] for u in updates}
    out_frames, out_rows = [], []
    for f in frames:
        if f in by_frame:
            writer.update(f, by_frame[f])
        out_frames.append(f)
        out_rows.append(snapshot(writer, f))
    return np.asarray(out_frames, np.int32), np.stack(out_rows).astype(np.int32)


def build(writer_jsonl: Path, episodes_json: Path, output: Path) -> dict:
    meta = {f"episode_{e['episode']}": e for e in json.loads(Path(episodes_json).read_text())}
    episodes, offsets, frames, rows = [], [0], [], []
    for line in Path(writer_jsonl).open():
        ep = json.loads(line)
        m = meta[ep["episode"]]
        f, r = episode_snapshots(ep["updates"], m["prompt"], m["exec_start"])
        episodes.append(int(m["episode"]))
        frames.append(f)
        rows.append(r)
        offsets.append(offsets[-1] + len(f))
    order = np.argsort(episodes)
    episodes_arr = np.asarray(episodes, np.int32)
    np.savez(output, episodes=episodes_arr, offsets=np.asarray(offsets, np.int64), frames=np.concatenate(frames),
             rows=np.concatenate(rows), fields=np.asarray(FIELDS), max_records=MAX_RECORDS, order=order)
    return {"episodes": len(episodes), "snapshots": int(offsets[-1])}


class SymbolicMemoryCache:
    def __init__(self, path: Path):
        data = np.load(path)
        self.frames, self.rows, offsets = data["frames"], data["rows"], data["offsets"]
        self.index = {int(e): (int(offsets[i]), int(offsets[i + 1])) for i, e in enumerate(data["episodes"])}

    def get(self, epis_idx: int, step_idx: int) -> tuple[np.ndarray, np.ndarray]:
        if epis_idx not in self.index:
            raise ValueError(f"No symbolic memory for episode {epis_idx}")
        lo, hi = self.index[epis_idx]
        k = int(np.searchsorted(self.frames[lo:hi], step_idx, side="right")) - 1
        if k < 0:
            return np.zeros((MAX_RECORDS, len(FIELDS)), np.int32), np.zeros(MAX_RECORDS, bool)
        return with_ages(self.rows[lo + k], step_idx)
