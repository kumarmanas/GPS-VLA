"""Extract the solver annotation timeline of every raw RoboMME episode and validate its parse.

Writes <output>/<Task>.json with, per raw episode: seed, difficulty, task goal, and the per-timestep
online grounded subgoal, demonstration flag, segment-boundary flag and completion flag (run-length
encoded), plus the parsed segments. Fails on any unknown subgoal template or impossible timeline.

  python scripts/extract_annotations.py --raw data/robomme_data_h5 --output data/robomme_preprocessed_data/annotations
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path

import h5py

from mme_vla_suite.shared.robomme_annotations import segments


def _rle(values):
    out = []
    for v in values:
        if out and out[-1][0] == v:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


def extract_task(path: Path, lenient: bool = False) -> tuple[str, dict]:
    task = path.stem.removeprefix("record_dataset_")
    episodes = {}
    with h5py.File(path, "r") as f:
        for name in sorted(f.keys(), key=lambda n: int(n.split("_")[1])):
            ep = f[name]
            n = sum(k.startswith("timestep_") for k in ep.keys())
            online, demo, boundary, completed = [], [], [], []
            for t in range(n):
                info = ep[f"timestep_{t}/info"]
                online.append(info["grounded_subgoal_online"][()].decode())
                demo.append(bool(info["is_video_demo"][()]))
                boundary.append(bool(info["is_subgoal_boundary"][()]))
                completed.append(bool(info["is_completed"][()]))
            setup = ep["setup"]
            try:
                parsed, error = segments(online, demo), None
            except ValueError as e:  # e.g. RoboMME-Plus subgoal phrasings the parser does not know
                if not lenient:
                    raise
                parsed, error = [], str(e)
            episodes[name] = {
                "num_frames": n, "seed": int(setup["seed"][()]), "difficulty": setup["difficulty"][()].decode(),
                "task_goal": setup["task_goal"][()][0].decode(),
                "exec_start": demo.index(False) if False in demo else n,
                "online": _rle(online), "is_demo": _rle(demo), "boundary": [t for t, b in enumerate(boundary) if b],
                "completed_at": completed.index(True) if True in completed else None,
                "segments": [asdict(s) for s in parsed],
                **({"segment_error": error} if error else {}),
            }
    return task, episodes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--allow-partial", action="store_true",
                   help="accept a directory with fewer than the 16 benchmark task files (e.g. correction data)")
    p.add_argument("--lenient-subgoals", action="store_true",
                   help="keep episodes whose subgoal stream does not parse (empty segments, 'segment_error' set); the "
                        "timeline fields the writer stream needs are still written. For RoboMME-Plus data.")
    a = p.parse_args()
    files = sorted(a.raw.glob("record_dataset_*.h5"))
    if len(files) != 16 and not (a.allow_partial and files):
        raise SystemExit(f"Expected 16 task files, found {len(files)}")
    a.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for task, episodes in pool.map(partial(extract_task, lenient=a.lenient_subgoals), files):
            (a.output / f"{task}.json").write_text(json.dumps(episodes))
            segs = [s for e in episodes.values() for s in e["segments"]]
            summary[task] = {"episodes": len(episodes), "segments": len(segs),
                             "demonstration_segments": sum(s["phase"] == "demonstration" for s in segs),
                             "unfinished_final_segments": sum(e["segments"][-1]["end"] is None for e in episodes.values()
                                                              if e["segments"]),
                             "episodes_without_completion": sum(e["completed_at"] is None for e in episodes.values()),
                             "episodes_without_segments": sum("segment_error" in e for e in episodes.values())}
            print(task, summary[task], flush=True)
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
