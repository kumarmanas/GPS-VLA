import json
from pathlib import Path
import random

import h5py
import numpy as np
import pytest

from mme_vla_suite.corrections.allocation import (SPLIT_SEED_RANGES, TASK_IDS, TEST_FAILURES, allocate,
                                                  new_scene_seed, write_scene_metadata)
from mme_vla_suite.corrections.h5_writer import merge_episode, validate_episode, validate_file
from mme_vla_suite.corrections.handoff import HandoffPolicy, StallDetector, stopcube_deadline


def test_stall_detector_reasons_in_priority_order():
    d = StallDetector(HandoffPolicy(stall_queries=3, policy_budget=1000))
    assert d.update(task_index=0, policy_steps=16, status="ongoing") is None
    assert d.update(task_index=0, policy_steps=32, status="ongoing") is None
    assert d.update(task_index=0, policy_steps=48, status="ongoing") is None
    assert d.update(task_index=0, policy_steps=64, status="ongoing") == "stall"
    d = StallDetector(HandoffPolicy(stall_queries=3, policy_budget=1000))
    for k in range(1, 6):  # progress resets the counter
        assert d.update(task_index=k, policy_steps=16 * k, status="ongoing") is None
    assert d.update(task_index=5, policy_steps=96, status="ongoing", transient_fail=True) == "transient_fail"
    assert d.update(task_index=5, policy_steps=96, status="ongoing", sticky_fail=True, transient_fail=True) == "unrecoverable"
    assert d.update(task_index=5, policy_steps=96, status="success", sticky_fail=True) == "success"
    assert d.update(task_index=5, policy_steps=96, status="error") == "error"
    assert d.update(task_index=5, policy_steps=96, status="ongoing", deadline=True) == "deadline"
    assert StallDetector(HandoffPolicy(policy_budget=100)).update(task_index=0, policy_steps=112, status="ongoing") == "budget"
    d = StallDetector(HandoffPolicy(random_rate=1.0), rng=random.Random(1))
    assert d.update(task_index=0, policy_steps=16, status="ongoing") == "random"


def test_stopcube_deadline_fires_before_the_window_closes():
    steps_press, interval = 120 * 3 - 60, 30  # move_interval 120, stop_time 3
    assert not stopcube_deadline(200, steps_press, interval)
    assert stopcube_deadline(steps_press - interval - 40, steps_press, interval)


def test_allocation_sums_and_respects_the_floor():
    counts = allocate(300, TEST_FAILURES, floor=20)
    assert sum(counts.values()) == 300 and min(counts.values()) >= 20
    assert counts["InsertPeg"] > counts["PatternLock"] > counts["StopCube"] >= counts["RouteStick"] >= counts["BinFill"]
    assert sum(allocate(7, {"a": 1, "b": 1, "c": 1}).values()) == 7
    with pytest.raises(ValueError):
        allocate(10, TEST_FAILURES, floor=20)


def test_new_scene_seeds_collide_with_no_split():
    for task in TASK_IDS:
        for k in range(0, 400):
            seed = new_scene_seed(task, k)
            for lo, hi in SPLIT_SEED_RANGES[task].values():  # [seed, seed + 29] (retry offsets) misses every split
                assert seed + 29 < lo or seed > hi, (task, k, seed)


def test_scene_metadata_matches_the_benchmark_format(tmp_path):
    path = write_scene_metadata(tmp_path, "InsertPeg", 6)
    meta = json.loads(path.read_text())
    assert meta["env_id"] == "InsertPeg" and [r["episode"] for r in meta["records"]] == list(range(6))
    assert [r["difficulty"] for r in meta["records"]] == ["easy", "easy", "medium", "hard", "easy", "easy"]
    assert meta["records"][1]["seed"] - meta["records"][0]["seed"] == 100


def synthetic_episode(h5, name, demo, policy, solver, rng):
    g = h5.create_group(name)
    g.create_dataset("setup/task_goal", data=np.array([b"insert the peg into the box"]))
    g.create_dataset("setup/seed", data=13000)
    total = demo + 1 + policy + solver  # one reset frame opens the execution phase
    for t in range(total):
        ts = g.create_group(f"timestep_{t}")
        ts.create_dataset("obs/front_rgb", data=rng.integers(0, 255, (256, 256, 3), dtype=np.uint8))
        ts.create_dataset("obs/wrist_rgb", data=rng.integers(0, 255, (256, 256, 3), dtype=np.uint8))
        ts.create_dataset("obs/joint_state", data=np.zeros(7, np.float32))
        ts.create_dataset("obs/gripper_state", data=np.full(2, 0.04, np.float32))
        ts.create_dataset("obs/eef_state", data=np.zeros(6, np.float32))
        ts.create_dataset("obs/front_camera_extrinsic", data=np.zeros((3, 4), np.float32))
        ts.create_dataset("action/joint_action", data=np.zeros(8, np.float32))
        for key in ("simple_subgoal", "grounded_subgoal", "simple_subgoal_online", "grounded_subgoal_online"):
            ts.create_dataset(f"info/{key}", data=np.bytes_(b"insert the peg at <10, 20>"))
        ts.create_dataset("info/is_video_demo", data=t < demo)
        ts.create_dataset("info/is_subgoal_boundary", data=t == demo)
        ts.create_dataset("info/is_completed", data=False)
    return g, total


def test_merge_adds_policy_flags_and_validates(tmp_path):
    rng = np.random.default_rng(0)
    with h5py.File(tmp_path / "InsertPeg_ep3_seed13000.h5", "w") as src:
        g, total = synthetic_episode(src, "episode_3", demo=4, policy=5, solver=6, rng=rng)
        mask = np.zeros(total, bool)
        mask[4:4 + 1 + 5] = True  # the reset frame and the policy frames; solver frames stay False
        name = merge_episode(tmp_path / "record_dataset_InsertPeg.h5", g, 0, mask,
                             {"reason": "stall", "task_index": 1, "source": {"split": "train", "episode": 3}})
    assert name == "episode_0"
    report = validate_file(tmp_path / "record_dataset_InsertPeg.h5")
    assert report == {"episode_0": {"frames": 16, "exec_start": 4, "policy_steps": 6, "solver_steps": 6}}
    with h5py.File(tmp_path / "record_dataset_InsertPeg.h5", "r") as f:
        assert f["episode_0/setup/handoff_reason"][()].decode() == "stall"
        assert json.loads(f["episode_0/setup/handoff_source"][()].decode()) == {"split": "train", "episode": 3}
        assert f["episode_0/timestep_0/obs/front_rgb"].compression == "gzip"
    with h5py.File(tmp_path / "InsertPeg_ep3_seed13000.h5", "r") as src, pytest.raises(FileExistsError):
        merge_episode(tmp_path / "record_dataset_InsertPeg.h5", src["episode_3"], 0, np.zeros(16, bool), {})


def test_validation_rejects_policy_flags_on_demo_frames(tmp_path):
    rng = np.random.default_rng(1)
    with h5py.File(tmp_path / "bad.h5", "w") as f:
        g, total = synthetic_episode(f, "episode_0", demo=2, policy=2, solver=2, rng=rng)
        for t in range(total):
            g[f"timestep_{t}/info"].create_dataset("is_policy_step", data=True)
        with pytest.raises(ValueError):
            validate_episode(g)


def test_merge_rounds_renumbers_per_task_and_records_sources(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    from merge_correction_rounds import merge_rounds

    rng = np.random.default_rng(2)
    for round_name, episodes in (("r0", 2), ("r1", 1)):
        with h5py.File(_mk(tmp_path / round_name) / "src.h5", "w") as src:
            for k in range(episodes):
                g, total = synthetic_episode(src, f"episode_{k}", demo=2, policy=2, solver=3, rng=rng)
                mask = np.zeros(total, bool)
                mask[2:5] = True
                merge_episode(tmp_path / round_name / "record_dataset_InsertPeg.h5", g, k, mask,
                              {"reason": "stall", "source": {"split": "new", "episode": k}})
    sources = merge_rounds([tmp_path / "r0", tmp_path / "r1"], tmp_path / "raw")
    assert sorted(sources) == ["InsertPeg/episode_0", "InsertPeg/episode_1", "InsertPeg/episode_2"]
    assert sources["InsertPeg/episode_2"]["round"].endswith("r1") and sources["InsertPeg/episode_2"]["raw_episode"] == "episode_0"
    assert sources["InsertPeg/episode_2"]["source"] == {"split": "new", "episode": 0}
    report = validate_file(tmp_path / "raw" / "record_dataset_InsertPeg.h5")
    assert set(report) == {"episode_0", "episode_1", "episode_2"} and report["episode_2"]["policy_steps"] == 3
    with pytest.raises(FileExistsError):
        merge_rounds([tmp_path / "r0"], tmp_path / "raw")


def _mk(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_scene_metadata_retry_offsets_shift_only_the_retried_scene(tmp_path):
    path = write_scene_metadata(tmp_path, "InsertPeg", 3, offsets={1: 2})
    meta = json.loads(path.read_text())
    seeds = [r["seed"] for r in meta["records"]]
    assert seeds[1] - seeds[0] == 102 and seeds[2] - seeds[0] == 200
    assert [r["attempt"] for r in meta["records"]] == [0, 2, 0]
