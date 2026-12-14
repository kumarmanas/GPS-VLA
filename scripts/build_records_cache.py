"""Build the record cache used in training: the Writer's memory at every step of every training episode
(mme_vla_suite.symbolic_memory.cache).

  python scripts/build_records_cache.py --writer <root>/records/writer_stream.jsonl \
      --episodes <root>/meta/episodes.json --output <root>/records/memory.npz

The writer stream comes from scripts/write_records_stream.py --scene (observation-only recognizers).
scripts/build_records.sh runs the whole chain, also over several data roots. Verifies that every training
sample's episode has memory and reports record statistics next to the cache (<output stem>.json).
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from mme_vla_suite.symbolic_memory.cache import SymbolicMemoryCache, build


def provenance(writer: Path) -> dict:
    """Which Writer stream and which source produced the cache (nothing checks this at load time; it is for the
    record, since changing the Writer invalidates the cache)."""
    root = Path(__file__).resolve().parents[1]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"writer_stream": str(writer), "writer_stream_sha256": hashlib.sha256(writer.read_bytes()).hexdigest(),
            "source_commit": git("rev-parse", "HEAD"), "source_dirty": bool(git("status", "--short", "--", "src"))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("writer", "episodes", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    report = build(a.writer, a.episodes, a.output)
    cache = SymbolicMemoryCache(a.output)
    counts = []
    for e in json.loads(a.episodes.read_text()):
        for step in range(e["exec_start"], e["num_frames"], 25):
            ids, mask = cache.get(int(e["episode"]), step)
            counts.append(int(mask.sum()))
    report.update(records_mean=float(np.mean(counts)), records_max=int(np.max(counts)),
                  empty_fraction=float(np.mean(np.asarray(counts) == 0)), output=str(a.output),
                  **provenance(a.writer))
    (a.output.parent / (a.output.stem + ".json")).write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
