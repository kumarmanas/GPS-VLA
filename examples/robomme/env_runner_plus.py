"""
RoboMME-Plus environment runner with the same interface as env_runner.EnvRunner (selected in eval.py by
ROBOMME_BENCHMARK=plus). Differences from the original benchmark that matter for the client:
- builder: robomme_plus.BenchmarkEnvBuilder(env_id, dataset="test"|"train", action_space="joint_angle"); no max_steps
  argument, the step budget ceil(1.5 * oracle steps) + 200 is enforced inside the env (status "timeout");
- action errors no longer end an episode: the env charges 100 penalty steps and continues (status stays "ongoing");
- MoveCube ball/cue episodes get a second trial: the env resets the scene itself and reports info["trial_reset"];
- difficulty comes from the episode metadata (env.unwrapped.difficulty is missing or misleading).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from robomme_plus import BenchmarkEnvBuilder

from utils import TASK_NAME_LIST


def pack_state(joint_state: np.ndarray, gripper_state: np.ndarray) -> np.ndarray:
    """8-dim state as the joint action space (as env_runner.pack_state, which imports the original benchmark)."""
    return np.concatenate([joint_state, gripper_state[:1]], axis=0, dtype=np.float32)


class PlusEnvRunner:
    def __init__(self, env_id: str, video_save_dir: str, max_steps: int = 0, dataset: str = "test",
                 geometry: bool = False) -> None:
        del max_steps  # the RoboMME-Plus env enforces its own per-episode budget
        if env_id not in TASK_NAME_LIST:
            raise ValueError(f"Environment ID {env_id} not in {TASK_NAME_LIST}")
        if dataset not in ("test", "train"):
            raise ValueError("RoboMME-Plus has only the train and test splits")
        self.env_id = env_id
        self.video_save_dir = video_save_dir
        self.geometry = geometry
        self.latest_geometry: dict[str, np.ndarray] | None = None
        self.latest_frame_geometry: dict[str, np.ndarray] | None = None
        self.env_builder = BenchmarkEnvBuilder(env_id, dataset=dataset, action_space="joint_angle", gui_render=False)
        self.env: Any = None
        self.episode_id: int | None = None
        self.task_goal: str = ""
        self.info: dict = {}

    @property
    def num_episodes(self) -> int:
        return self.env_builder.get_episode_num()

    def make_env(self, episode_id: int) -> None:
        flags = {}
        if self.geometry:
            flags = {f"include_{view}_{kind}": True for view in ("front", "wrist")
                     for kind in ("depth", "camera_extrinsic", "camera_intrinsic")}
        self.env = self.env_builder.make_env_for_episode(episode_id, **flags)
        self.episode_id = episode_id
        metadata = self.env_builder.get_episode_metadata(episode_id) or {}
        self.difficulty = metadata.get("difficulty") or metadata.get("variant") or "unknown"
        self.max_steps = self.env_builder.episode_max_steps(episode_id)

    def get_init_obs(self) -> dict[str, Any]:
        obs, self.info = self.env.reset()
        goal = self.info["task_goal"]
        self.task_goal = goal[0] if isinstance(goal, (list, tuple)) else goal
        images = obs["front_rgb_list"]
        states = [pack_state(j, g) for j, g in zip(obs["joint_state_list"], obs["gripper_state_list"])]
        self.latest_geometry = self._geometry(obs) if self.geometry else None
        self.latest_frame_geometry = self._frame_geometry(obs, -1) if self.geometry else None
        return {
            "images": images,
            "wrist_images": obs["wrist_rgb_list"],
            "states": states,
            "task_goal": self.task_goal,
            "geometry": ([self._frame_geometry(obs, i) for i in range(len(images))] if self.geometry else None),
        }

    def step(self, action: np.ndarray):
        """Returns ((img, wrist_img, state), stop, status) with status in success / fail / timeout / ongoing."""
        obs, _, terminated, truncated, self.info = self.env.step(action)
        img = obs["front_rgb_list"][-1]
        state = pack_state(obs["joint_state_list"][-1], obs["gripper_state_list"][-1])
        self.latest_geometry = self._geometry(obs) if self.geometry else None
        self.latest_frame_geometry = self._frame_geometry(obs, -1) if self.geometry else None
        status = self.info.get("status", "unknown")
        stop = bool(terminated or truncated) or status in ("success", "fail", "timeout")
        return (img, obs["wrist_rgb_list"][-1], state), stop, status

    @property
    def trial_reset(self) -> bool:
        return bool(self.info.get("trial_reset", False))

    def episode_summary(self) -> dict:
        keys = ("status", "execution_control_steps", "execution_penalty_steps", "execution_total_control_steps",
                "oracle_policy_step", "max_steps", "trial_index", "failure_reason")
        out = {k: self.info.get(k) for k in keys if k in self.info}
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in out.items()}

    def _geometry(self, obs) -> dict[str, np.ndarray]:
        """Latest-frame geometry in the policy's raw key layout (as env_runner.EnvRunner._geometry)."""
        out = {"observation/eef_state": np.asarray(obs["eef_state_list"][-1], dtype=np.float32).reshape(6)}
        for view in ("front", "wrist"):
            depth = np.asarray(obs[f"{view}_depth_list"][-1])
            if depth.ndim == 3:
                depth = depth[..., 0]
            out[f"observation/{view}_depth"] = np.clip(depth[::2, ::2], 0, None).astype(np.uint16)
            out[f"observation/{view}_extrinsic"] = np.asarray(
                obs[f"{view}_camera_extrinsic_list"][-1], dtype=np.float32).reshape(3, 4)
            out[f"observation/{view}_intrinsic"] = np.asarray(
                self.info[f"{view}_camera_intrinsic"], dtype=np.float32).reshape(-1, 3, 3)[-1]
        return out

    @staticmethod
    def _frame_geometry(obs, index: int) -> dict[str, np.ndarray]:
        depth = np.asarray(obs["front_depth_list"][index])
        if depth.ndim == 3:
            depth = depth[..., 0]
        return {
            "front_depth": np.clip(depth[::2, ::2], 0, None).astype(np.uint16),
            "front_extrinsic": np.asarray(obs["front_camera_extrinsic_list"][index], dtype=np.float32).reshape(3, 4),
            "eef": np.asarray(obs["eef_state_list"][index], dtype=np.float32).reshape(6),
            "gripper": np.asarray(obs["gripper_state_list"][index], dtype=np.float32).reshape(2),
        }

    @property
    def simple_subgoal_oracle(self) -> str:
        return self.info.get("simple_subgoal_online", "")

    @property
    def grounded_subgoal_oracle(self) -> str:
        return self.info.get("grounded_subgoal_online", "")

    def close_env(self) -> None:
        if self.env is not None:
            self.env.close()
            del self.env
            self.env = None
            self.episode_id = None
            self.task_goal = None

