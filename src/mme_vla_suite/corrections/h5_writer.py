"""Merge RecordWrapper episodes into one record_dataset_<Task>.h5 per task and validate the builder's contract."""
import json
from pathlib import Path

import h5py
import numpy as np

REQUIRED_OBS = {"front_rgb": ((256, 256, 3), np.uint8), "wrist_rgb": ((256, 256, 3), np.uint8),
                "joint_state": ((7,), None), "gripper_state": ((2,), None), "eef_state": ((6,), None),
                "front_camera_extrinsic": ((3, 4), None)}
REQUIRED_INFO = ("simple_subgoal", "grounded_subgoal", "simple_subgoal_online", "grounded_subgoal_online",
                 "is_video_demo", "is_subgoal_boundary", "is_completed")


def timesteps(group: h5py.Group) -> list[int]:
    return sorted(int(k.split("_")[1]) for k in group if k.startswith("timestep_"))


def merge_episode(destination: Path, source: h5py.Group, episode_index: int, is_policy_step: np.ndarray,
                  handoff: dict, compression: str | None = "gzip") -> str:
    """Copy `source` (an `episode_<k>` group written by RobommeRecordWrapper) into `destination` as
    `episode_<episode_index>`, adding info/is_policy_step per timestep and the hand-off metadata under setup/."""
    steps = timesteps(source)
    if len(is_policy_step) != len(steps):
        raise ValueError(f"is_policy_step has {len(is_policy_step)} entries for {len(steps)} timesteps")
    with h5py.File(destination, "a") as dst:
        name = f"episode_{episode_index}"
        if name in dst:
            raise FileExistsError(f"{destination} already holds {name}")
        group = dst.create_group(name)

        def copy(src_group, dst_group):
            for key, item in src_group.items():
                if isinstance(item, h5py.Group):
                    copy(item, dst_group.create_group(key))
                elif item.shape == () or item.size <= 64:
                    dst_group.create_dataset(key, data=item[()])
                else:
                    dst_group.create_dataset(key, data=item[()], compression=compression)

        copy(source, group)
        for t, flag in zip(steps, is_policy_step):
            group[f"timestep_{t}/info"].create_dataset("is_policy_step", data=bool(flag))
        for key, value in handoff.items():
            group["setup"].create_dataset(f"handoff_{key}", data=json.dumps(value) if isinstance(value, (dict, list))
                                          else value)
        return name


def validate_episode(group: h5py.Group) -> dict:
    """Replay the reads of dataset_builder.build_robomme_dataset on one episode; raise on any violation."""
    steps = timesteps(group)
    if not steps or steps != list(range(len(steps))):
        raise ValueError("timesteps must be contiguous from 0")
    goal = group["setup/task_goal"][()]
    (goal[0] if hasattr(goal, "__len__") and not isinstance(goal, (bytes, str)) else goal).decode()
    exec_start = 0
    while bool(group[f"timestep_{exec_start}/info/is_video_demo"][()]):
        exec_start += 1
    policy = []
    for t in steps:
        ts = group[f"timestep_{t}"]
        for key, (shape, dtype) in REQUIRED_OBS.items():
            value = ts[f"obs/{key}"]
            if tuple(value.shape) != shape or (dtype is not None and value.dtype != dtype):
                raise ValueError(f"timestep {t} obs/{key}: shape {value.shape} dtype {value.dtype}")
        if tuple(ts["action/joint_action"].shape) != (8,):
            raise ValueError(f"timestep {t} action/joint_action has shape {ts['action/joint_action'].shape}")
        for key in REQUIRED_INFO:
            if key not in ts["info"]:
                raise ValueError(f"timestep {t} lacks info/{key}")
        if bool(ts["info/is_video_demo"][()]) != (t < exec_start):
            raise ValueError(f"timestep {t}: is_video_demo does not match the first execution step {exec_start}")
        if not bool(ts["info/is_completed"][()]):
            for key in REQUIRED_INFO[:4]:
                ts[f"info/{key}"][()].decode()
        policy.append(bool(ts["info/is_policy_step"][()]) if "is_policy_step" in ts["info"] else False)
    if bool(group["timestep_0/info/is_completed"][()]):
        raise ValueError("the first timestep must not be completed (the builder defines subgoals lazily)")
    if any(policy[:exec_start]):
        raise ValueError("demonstration frames cannot be policy steps")
    changes = sum(a != b for a, b in zip(policy, policy[1:]))
    if changes > 2 or (changes and not policy[exec_start]):
        raise ValueError("is_policy_step must be one contiguous block starting at the first execution step")
    solver_steps = sum(1 for t, p in zip(steps, policy) if t >= exec_start and not p)
    return {"frames": len(steps), "exec_start": exec_start, "policy_steps": int(sum(policy)),
            "solver_steps": solver_steps}


def validate_file(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        return {name: validate_episode(f[name]) for name in sorted(f) if name.startswith("episode_")}
