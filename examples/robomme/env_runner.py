"""
RoboMME environment runing wrapper: build envs, get observations, and step with a uniform API.
"""
from __future__ import annotations
from typing import Any
import numpy as np

from robomme.robomme_env import *  # noqa: F401, F403 - env registration
from robomme.env_record_wrapper import BenchmarkEnvBuilder

from utils import TASK_NAME_LIST

np.set_printoptions(precision=4, suppress=True)


def pack_state(joint_state: np.ndarray, gripper_state: np.ndarray) -> np.ndarray:
    # pack into 8-dim state, same as the joint action space
    return np.concatenate([joint_state, gripper_state[:1]], axis=0, dtype=np.float32)

class EnvRunner:
    """
    Wraps RoboMME BenchmarkEnvBuilder for a single task: create env per episode,
    expose initial observation and step API, and optional subgoal oracles.
    """

    def __init__(self, env_id: str, video_save_dir: str, max_steps: int = 1300, dataset: str = "test",
                 geometry: bool = False) -> None:
        if env_id not in TASK_NAME_LIST:
            raise ValueError(f"Environment ID {env_id} not in {TASK_NAME_LIST}")
        self.env_id = env_id
        self.video_save_dir = video_save_dir
        # Opt-in RoboMME depth / camera parameters (RGB-D policies). Rendering is unchanged: the env always
        # uses obs_mode="rgb+depth+segmentation"; the flags only expose the fields.
        self.geometry = geometry
        self.latest_geometry: dict[str, np.ndarray] | None = None
        self.latest_frame_geometry: dict[str, np.ndarray] | None = None

        self.env_builder = BenchmarkEnvBuilder(
            env_id=env_id,
            dataset=dataset,
            action_space="joint_angle",
            gui_render=False,
            max_steps=max_steps,
        )

        # Set after make_env()
        self.env: Any = None
        self.episode_id: int | None = None
        self.task_goal: str = ""

    @property
    def num_episodes(self) -> int:
        return self.env_builder.get_episode_num()

    def make_env(self, episode_id: int) -> None:
        """Build and set the active env for the given episode."""
        flags = {}
        if self.geometry:
            flags = {f"include_{view}_{kind}": True for view in ("front", "wrist")
                     for kind in ("depth", "camera_extrinsic", "camera_intrinsic")}
        self.env = self.env_builder.make_env_for_episode(episode_id, **flags)
        self.episode_id = episode_id
        self.difficulty = self.env.unwrapped.difficulty

    def get_init_obs(self) -> dict[str, Any]:
        """Reset env and return initial observation dict (images, wrist_images, states, task_goal)."""
        obs, self.info = self.env.reset()
        if isinstance(self.info["task_goal"], list):
            self.task_goal = self.info["task_goal"][0]
        else:
            self.task_goal = self.info["task_goal"]
        images = obs["front_rgb_list"]
        wrist_images = obs["wrist_rgb_list"]
        states = [pack_state(joint_state, gripper_state) for joint_state, gripper_state in 
                  zip(obs["joint_state_list"], obs["gripper_state_list"])]
        self.latest_geometry = self._geometry(obs) if self.geometry else None
        self.latest_frame_geometry = self._frame_geometry(obs, -1) if self.geometry else None

        return {
            "images": images,
            "wrist_images": wrist_images,
            "states": states,
            "task_goal": self.task_goal,
            "geometry": ([self._frame_geometry(obs, i) for i in range(len(images))] if self.geometry else None),
        }

    def step(self, action: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], bool, str]:
        """
        Execute one step.
        Returns ( (img, wrist_img, state), stop_flag, success_flag ).
        success_flag is one of "success", "fail", "timeout", "unknown".
        """
        try:
            obs, _, terminated, truncated, self.info = self.env.step(action)
        except Exception as e:
            print(f"Error: {e}")
            return (None, None, None), True, "error"

        img = obs["front_rgb_list"][-1]
        wrist_img = obs["wrist_rgb_list"][-1]
        joint_state = obs["joint_state_list"][-1]
        gripper_state = obs["gripper_state_list"][-1]
        state = pack_state(joint_state, gripper_state)
        self.latest_geometry = self._geometry(obs) if self.geometry else None
        self.latest_frame_geometry = self._frame_geometry(obs, -1) if self.geometry else None

        outcome = self.info.get("status", "unknown")
        stop = terminated or truncated
                
        return (img, wrist_img, state), stop, outcome
    
    def _geometry(self, obs) -> dict[str, np.ndarray]:
        """Latest-frame geometry in the policy's raw key layout (depth at stride 2, uint16 mm)."""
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
        """Per-frame memory geometry: front depth (stride 2), front extrinsic, EE pose and gripper."""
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
        return self.info["simple_subgoal_online"]
    
    @property
    def grounded_subgoal_oracle(self) -> str:
        return self.info["grounded_subgoal_online"]
    
    def close_env(self) -> None:
        """Close and clear the current env."""
        if self.env is not None:
            self.env.close()
            del self.env
            self.env = None
            self.episode_id = None
            self.task_goal = None
