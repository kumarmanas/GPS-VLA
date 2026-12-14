"""Success rates from the progress.json files of scripts/eval.sh.

    python scripts/summarize_results.py --results runs/evaluation --ckpt 109999 --seeds 7,17,27 [--name gps_vla]

Merges every <results>/<run>/ckpt<ckpt>/seed<seed>/progress.json (shards of one evaluation; --name keeps only
runs whose label starts with it), then prints per-task and per-suite success for each seed and the mean and
sample standard deviation over seeds. An episode counts once per seed; "error" entries are ignored.
IN case your GPU and compute cluster is better you can skip the sharding and run one after another, however it took
us slightly longer to evaluate.
"""
import argparse
import json
from pathlib import Path
import statistics

SUITES = {
    "Counting": ("BinFill", "PickXtimes", "SwingXtimes", "StopCube"),
    "Permanence": ("VideoUnmask", "ButtonUnmask", "VideoUnmaskSwap", "ButtonUnmaskSwap"),
    "Reference": ("PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder"),
    "Imitation": ("MoveCube", "InsertPeg", "PatternLock", "RouteStick"),
}
TASKS = tuple(task for tasks in SUITES.values() for task in tasks)


def load(results: Path, ckpt: str, seed: str, name: str) -> dict[str, dict[str, bool]]:
    merged = {task: {} for task in TASKS}
    for path in sorted(results.glob(f"{name}*/ckpt{ckpt}/seed{seed}/progress.json")):
        for task, episodes in json.loads(path.read_text()).items():
            if task not in merged:
                raise ValueError(f"Unknown task {task} in {path}")
            for episode, outcome in episodes.items():
                if outcome == "error":
                    continue
                if merged[task].get(episode, outcome) != outcome:
                    raise ValueError(f"{task} episode {episode} has two different outcomes for seed {seed}")
                merged[task][episode] = bool(outcome)
    return merged


def rate(outcomes: list[bool]) -> float:
    return 100.0 * sum(outcomes) / len(outcomes) if outcomes else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--ckpt", required=True, help="checkpoint step, e.g. 109999")
    parser.add_argument("--seeds", default="7,17,27")
    parser.add_argument("--name", default="", help="keep only runs whose label starts with this")
    parser.add_argument("--episodes", type=int, default=50, help="expected episodes per task")
    args = parser.parse_args()
    seeds = args.seeds.split(",")
    rows = {}  # row label -> one value per seed
    for seed in seeds:
        merged = load(args.results, args.ckpt, seed, args.name)
        for task in TASKS:
            if len(merged[task]) != args.episodes:
                print(f"warning: seed {seed} {task}: {len(merged[task])} of {args.episodes} episodes")
            rows.setdefault(task, []).append(rate(list(merged[task].values())))
        for suite, tasks in SUITES.items():
            rows.setdefault(suite, []).append(rate([o for task in tasks for o in merged[task].values()]))
        rows.setdefault("Overall", []).append(rate([o for task in TASKS for o in merged[task].values()]))
    print(f"{'':18s}" + "".join(f"{'seed ' + seed:>10s}" for seed in seeds) + f"{'mean':>10s}{'std':>8s}")
    for label in (*TASKS, *SUITES, "Overall"):
        values = rows[label]
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        if label in ("Counting", "Overall"):
            print()
        print(f"{label:18s}" + "".join(f"{v:10.2f}" for v in values) + f"{statistics.mean(values):10.2f}{std:8.2f}")


if __name__ == "__main__":
    main()
