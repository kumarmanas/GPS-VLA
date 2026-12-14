"""How many correction episodes per task, and scene seeds that collide with no benchmark split."""
import json
from pathlib import Path

# Failure counts of the first policy on the execution tasks (one evaluation seed); they set the per-task shares.
TEST_FAILURES = {"InsertPeg": 44, "PatternLock": 22, "StopCube": 16, "RouteStick": 13, "BinFill": 9}
# Benchmark seed layout: train base TASK_ID * 1000 (+100 per episode, small retry offsets), val 1_000_000 +
# TASK_ID * 10_000, test 500_000 + TASK_ID * 10_000 (verified in env_metadata/*/record_dataset_<Task>_metadata.json).
TASK_IDS = {"StopCube": 2, "BinFill": 4, "InsertPeg": 13, "PatternLock": 15, "RouteStick": 16,
            # record-dependent tasks
            "VideoRepick": 9, "VideoPlaceButton": 10, "VideoPlaceOrder": 11, "PickHighlight": 12}
SPLIT_SEED_RANGES = {
    "InsertPeg": {"train": (13000, 22999), "val": (1130000, 1134999), "test": (630000, 634999)},
    "RouteStick": {"train": (16000, 25999), "val": (1160000, 1164999), "test": (660000, 664999)},
    "StopCube": {"train": (2000, 11999), "val": (1020000, 1025199), "test": (520000, 524999)},
    "PatternLock": {"train": (15000, 24999), "val": (1150000, 1154999), "test": (650000, 654999)},
    "BinFill": {"train": (4000, 13999), "val": (1040000, 1044999), "test": (540000, 544999)},
    "VideoRepick": {"train": (9000, 18999), "val": (1090000, 1094999), "test": (590000, 594999)},
    "VideoPlaceButton": {"train": (10000, 19999), "val": (1100000, 1105099), "test": (600000, 604999)},
    "VideoPlaceOrder": {"train": (11000, 20999), "val": (1110000, 1114999), "test": (610000, 614999)},
    "PickHighlight": {"train": (12000, 21999), "val": (1120000, 1124999), "test": (620000, 624999)},
}
# Failure counts of a later policy on the record-dependent tasks (one evaluation seed).
ROUND5_FAILURES = {"VideoRepick": 19, "PickHighlight": 19, "BinFill": 16, "StopCube": 14, "VideoPlaceButton": 9,
                   "VideoPlaceOrder": 7}
NEW_SCENE_BASE = 2_000_000
DIFFICULTY_CYCLE = ("easy", "easy", "medium", "hard")  # the training split's 50/25/25 mix


def allocate(total: int, failures: dict[str, int], floor: int = 0) -> dict[str, int]:
    """Largest-remainder split of `total` episodes proportional to failure counts, each task at least `floor`."""
    if total < floor * len(failures):
        raise ValueError("total is smaller than the per-task floor")
    remaining = total - floor * len(failures)
    weight = sum(failures.values())
    shares = {t: remaining * n / weight for t, n in failures.items()}
    counts = {t: int(s) for t, s in shares.items()}
    for t in sorted(failures, key=lambda t: shares[t] - counts[t], reverse=True)[: remaining - sum(counts.values())]:
        counts[t] += 1
    return {t: floor + counts[t] for t in failures}


def new_scene_seed(task: str, k: int) -> int:
    """k-th new scene of a task (stride 100 leaves room for the benchmark's +1..+29 seed retries)."""
    return NEW_SCENE_BASE + TASK_IDS[task] * 10_000 + 100 * k


def write_scene_metadata(directory: Path, task: str, count: int, offsets: dict[int, int] | None = None) -> Path:
    """Metadata file for new scenes in the benchmark's format, read via BenchmarkEnvBuilder(override_metadata_path).
    `offsets[k]` retries scene k with the benchmark generator's seed offset (+1, +2, ... after a failed demonstration)."""
    records = [{"task": task, "episode": k, "seed": new_scene_seed(task, k) + (offsets or {}).get(k, 0),
                "difficulty": DIFFICULTY_CYCLE[k % len(DIFFICULTY_CYCLE)], "attempt": (offsets or {}).get(k, 0)}
               for k in range(count)]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"record_dataset_{task}_metadata.json"
    path.write_text(json.dumps({"env_id": task, "records": records}, indent=1))
    return path
