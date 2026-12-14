"""Merge correction rounds into one raw directory for scripts/build_dataset.py.

  python scripts/merge_correction_rounds.py --rounds <round_dir> [<round_dir> ...] --output <raw_dir> [--tasks A,B]

Every round directory holds the record_dataset_<Task>.h5 files written by scripts/collect_corrections.py
(episodes `episode_0..` in collection order). Per task the episodes of all rounds are copied in round order and
renumbered from 0, so the dataset builder sees one file per task exactly as for the original data.
<output>/sources.json records, for every merged episode, the round, raw episode, seed and hand-off metadata.
Refuses to overwrite an existing output directory.
"""
import argparse
import json
from pathlib import Path

import h5py

from mme_vla_suite.corrections.h5_writer import timesteps, validate_episode


def merge_rounds(rounds: list[Path], output: Path, tasks: set[str] | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for round_dir in rounds:
        for path in sorted(round_dir.glob("record_dataset_*.h5")):
            task = path.stem.removeprefix("record_dataset_")
            if tasks is None or task in tasks:
                files.setdefault(task, []).append(path)
    sources = {}
    for task, paths in sorted(files.items()):
        destination = output / f"record_dataset_{task}.h5"
        with h5py.File(destination, "x") as dst:
            index = 0
            for path in paths:
                with h5py.File(path, "r") as src:
                    for name in sorted((n for n in src if n.startswith("episode_")), key=lambda n: int(n.split("_")[1])):
                        validate_episode(src[name])
                        new = f"episode_{index}"
                        dst.copy(src[name], new)
                        setup = src[name]["setup"]
                        sources[f"{task}/{new}"] = {
                            "round": str(path.parent), "raw_episode": name, "frames": len(timesteps(src[name])),
                            "seed": int(setup["seed"][()]),
                            **{k.removeprefix("handoff_"): _text(setup[k][()]) for k in setup if k.startswith("handoff_")},
                        }
                        index += 1
        print(f"{task}: {index} episodes from {len(paths)} rounds -> {destination}", flush=True)
    (output / "sources.json").write_text(json.dumps(sources, indent=1))
    return sources


def _text(value):
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value.item() if hasattr(value, "item") else value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tasks", default="", help="comma-separated task subset (default: every task found)")
    a = p.parse_args()
    tasks = set(filter(None, a.tasks.split(","))) or None
    sources = merge_rounds(a.rounds, a.output, tasks)
    per_task = {}
    for key in sources:
        per_task[key.split("/")[0]] = per_task.get(key.split("/")[0], 0) + 1
    print(json.dumps({"episodes": len(sources), "per_task": per_task, "output": str(a.output)}))


if __name__ == "__main__":
    main()
