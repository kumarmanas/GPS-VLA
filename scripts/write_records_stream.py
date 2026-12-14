"""Run the causal predicted-memory writer over recorded RoboMME episodes.

Each processed episode (episodes.json) is replayed frame by frame through `MemoryWriter`, which sees
only front RGB, end-effector pose, gripper opening, camera extrinsic, the instruction and the first
execution frame -- the same inputs the evaluation client has. Output: one JSON line per episode with
its chronological updates and instruction-derived active entities.

  python scripts/write_records_stream.py --episodes <root>/meta/episodes.json --annotations <root>/annotations \
      --raw data/robomme_data_h5 --scene --output <root>/records/writer_stream.jsonl [--tasks A,B] [--per-task N]
"""
import argparse
from collections import defaultdict
import json
from multiprocessing import Pool
from pathlib import Path

import h5py

from mme_vla_suite.memory_writer.writer import MemoryWriter, frame_from_h5


def run_task(job):
    task, entries, raw_dir, goals, scene = job
    lines = []
    with h5py.File(Path(raw_dir) / f"record_dataset_{task}.h5", "r") as f:
        for entry in entries:
            group = f[entry["raw_episode"]]
            name = f"episode_{entry['episode']}"
            writer = MemoryWriter(name, entry["task_goal"], entry["exec_start"], goals=goals, scene=scene)
            for t in range(entry["num_frames"]):
                writer.observe(t, frame_from_h5(group, t))
            lines.append(json.dumps({"episode": name, "task": task, "raw_episode": entry["raw_episode"],
                                     "active_entities": list(writer.active_entities), "updates": writer.updates},
                                    sort_keys=True))
    return task, lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("episodes", "annotations", "raw", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--tasks", default="")
    p.add_argument("--per-task", type=int, default=0, help="limit episodes per task (0 = all)")
    p.add_argument("--split", choices=("train", "diagnostic"))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--goals", action="store_true", help="add observation-only subgoal/progress records")
    p.add_argument("--scene", action="store_true", help="add reset-scene groundings (input of the symbolic-memory Writer)")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    wanted = set(filter(None, a.tasks.split(",")))
    by_task = defaultdict(list)
    goals = {}
    for entry in json.loads(a.episodes.read_text()):
        task = entry["task"]
        if wanted and task not in wanted:
            continue
        if a.split and (entry["episode"] % 100 < 90) != (a.split == "train"):
            continue
        if a.per_task and len(by_task[task]) >= a.per_task:
            continue
        if task not in goals:
            goals[task] = json.loads((a.annotations / f"{task}.json").read_text())
        raw = goals[task][entry["raw_episode"]]
        if raw["exec_start"] != entry["exec_start"] or raw["num_frames"] != entry["num_frames"]:
            raise ValueError(f"Annotation timeline does not match processed episode {entry['episode']}")
        by_task[task].append({**entry, "task_goal": raw["task_goal"]})
    # Split large tasks into chunks so all workers stay busy.
    jobs = []
    for task, entries in sorted(by_task.items()):
        for i in range(0, len(entries), 10):
            jobs.append((task, entries[i:i + 10], str(a.raw), a.goals, a.scene))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with a.output.open("x") as out, Pool(a.workers) as pool:
        for task, lines in pool.imap_unordered(run_task, jobs):
            for line in lines:
                out.write(line + "\n")
            count += len(lines)
    print(json.dumps({"episodes": count, "output": str(a.output)}))


if __name__ == "__main__":
    main()
