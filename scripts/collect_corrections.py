"""Collect correction episodes: the policy drives a RoboMME training scene until it stalls or fails, the
benchmark's scripted solver finishes the task in the same live environment, and the episode is written in the
official raw H5 layout with info/is_policy_step marking the policy-driven prefix.

Runs next to a policy server (scripts/serve_policy.py, same protocol as examples/robomme/eval.py):

  python scripts/collect_corrections.py --port 26123 --out <dir> --round r1 --task InsertPeg --episodes 20 \
      --source train [--stall-queries 12 --policy-budget 800 --random-rate 0.0]

Resumable: progress.json keeps one outcome per (task, source, episode). Writes <out>/record_dataset_<Task>.h5
(gzip, merged), <out>/handoffs.jsonl (one diagnostic record per episode), <out>/hdf5_files/ (RecordWrapper
per-episode files, removed after a successful merge) and <out>/videos/. `--validate <dir>` checks merged files.
"""
import argparse
import dataclasses
import json
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples" / "robomme"))  # eval.py and friends import each other by bare name

from mme_vla_suite.corrections.allocation import write_scene_metadata  # noqa: E402
from mme_vla_suite.corrections.h5_writer import merge_episode, validate_file  # noqa: E402
from mme_vla_suite.corrections.handoff import HandoffPolicy, StallDetector, stopcube_deadline  # noqa: E402

TASKS = ("InsertPeg", "PatternLock", "StopCube", "RouteStick", "BinFill",
         "VideoRepick", "PickHighlight", "VideoPlaceButton", "VideoPlaceOrder")
# Record-dependent tasks: a wrong pick or placement sets the env's failureflag for good ("once failed,
# always failed"), so the solver can only take over before the mistake: short policy budget + DAgger mixing.
RECORD_TASKS = ("VideoRepick", "PickHighlight", "VideoPlaceButton", "VideoPlaceOrder")
STICK_TASKS = ("PatternLock", "RouteStick")
FAILSAFE_STEPS = 2000  # RobommeRecordWrapper raises FailsafeTimeout at this many env steps (demo included)
SOLVER_RESERVE = 700  # env steps kept for the solver suffix (including InsertPeg's re-grasp fallback)
# Per-task hand-off presets (CLI values override). RouteStick's direction verdict latches after the first wrong
# hop (policy failures at 48-160 steps), so its corrections must start before: early, randomised hand-offs.
TASK_PRESETS = {"RouteStick": {"policy_budget": 48, "random_rate": 0.3}, "InsertPeg": {"policy_budget": 500},
                **{t: {"policy_budget": 200, "random_rate": 0.3} for t in RECORD_TASKS}}


def _flag(value) -> bool:
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return bool(value.detach().cpu().bool().any().item())
    except ImportError:
        pass
    if isinstance(value, np.ndarray):
        return bool(np.any(value))
    return bool(value)


def sticky_failure(task: str, env, status: str) -> bool:
    """A failure the solver cannot undo (the episode is skipped, nothing is written)."""
    if task == "StopCube":
        return bool(getattr(env, "_task_failed_persistent", False)) or (bool(getattr(env, "stop", False))
                                                                         and status != "success")
    if task == "BinFill":
        return bool(getattr(env, "current_task_failure", False))
    if task == "RouteStick" or task in RECORD_TASKS:
        return _flag(getattr(env, "failureflag", False))
    return False


def transient_failure(task: str, env) -> bool:
    return task in ("InsertPeg", "PatternLock") and _flag(getattr(env, "failureflag", False))


def deadline(task: str, env) -> bool:
    if task != "StopCube":
        return False
    return stopcube_deadline(int(env.elapsed_steps), float(env.steps_press), int(env.interval))


def runner_class():
    """EnvRunner subclass whose env chain records every raw step:
    gym.make -> RobommeRecordWrapper -> DemonstrationWrapper -> FailAwareWrapper. Built lazily so that
    `--validate` works without the simulator installed."""
    import importlib

    import gymnasium as gym
    from env_runner import EnvRunner  # examples/robomme on sys.path
    from robomme.env_record_wrapper import BenchmarkEnvBuilder
    from robomme.env_record_wrapper.DemonstrationWrapper import DemonstrationWrapper
    from robomme.env_record_wrapper.FailAwareWrapper import FailAwareWrapper
    from robomme.env_record_wrapper.RecordWrapper import RobommeRecordWrapper

    importlib.import_module("robomme.robomme_env")  # registers the task envs

    class CorrectionEnvRunner(EnvRunner):
        def __init__(self, task: str, record_dir: Path, source: str, scenes_dir: Path | None, max_steps: int = 2000):
            # EnvRunner's fields without its builder (new scenes need override_metadata_path).
            self.env_id, self.video_save_dir, self.geometry = task, None, True
            self.latest_geometry = self.latest_frame_geometry = None
            self.record_dir, self.max_steps = record_dir, max_steps
            self._builder_kwargs = dict(env_id=task, dataset="train", action_space="joint_angle", gui_render=False,
                                        max_steps=max_steps,
                                        override_metadata_path=str(scenes_dir) if source == "new" else None)
            self.env_builder = BenchmarkEnvBuilder(**self._builder_kwargs)
            self.env, self.episode_id, self.task_goal = None, None, ""

        def reload_scenes(self) -> None:
            """Re-read the scene metadata (the builder caches it at construction; retried scenes change their seed)."""
            self.env_builder = BenchmarkEnvBuilder(**self._builder_kwargs)

        def make_env(self, episode_id: int, record_episode: int) -> None:
            seed, difficulty = self.env_builder.resolve_episode(episode_id)
            kwargs = dict(obs_mode="rgb+depth+segmentation", control_mode="pd_joint_pos", render_mode="rgb_array",
                          reward_mode="dense")
            if seed is not None:
                kwargs["seed"] = seed
            if difficulty:
                kwargs["difficulty"] = difficulty
            env = gym.make(self.env_id, **kwargs)
            # The recorder needs the raw ManiSkill observation, so it sits directly on the task env. It buffers a
            # step only when save_video is set; the video itself is suppressed (an eval-style MP4 is written instead).
            recorder = RobommeRecordWrapper(env, dataset=str(self.record_dir), env_id=self.env_id,
                                            episode=record_episode, seed=seed, save_video=True)
            recorder._video_append_step_frame = lambda frame, flag: None
            recorder._video_flush_episode_files = lambda **kw: None
            demo = DemonstrationWrapper(recorder, max_steps_without_demonstration=self.max_steps + 2, gui_render=False,
                                        include_maniskill_obs=False, include_front_depth=True, include_wrist_depth=True,
                                        include_front_camera_extrinsic=True, include_wrist_camera_extrinsic=True,
                                        include_available_multi_choices=False, include_front_camera_intrinsic=True,
                                        include_wrist_camera_intrinsic=True)
            self.env = FailAwareWrapper(demo)
            self.recorder, self.demo_wrapper, self.task_env = recorder, demo, env.unwrapped
            self.episode_id = episode_id
            self.seed, self.difficulty = seed, env.unwrapped.difficulty

    return CorrectionEnvRunner


def build_planner(task: str, demo_wrapper):
    """The benchmark's fail-aware motion planner on the DemonstrationWrapper (so solver steps pass through the
    recorder), with the dataset generator's screw -> RRT* retry that returns -1 instead of raising."""
    from robomme.robomme_env.utils.planner_fail_safe import (FailAwarePandaArmMotionPlanningSolver,
                                                             FailAwarePandaStickMotionPlanningSolver,
                                                             ScrewPlanFailure)

    kwargs = dict(debug=False, vis=False, base_pose=demo_wrapper.unwrapped.agent.robot.pose,
                  visualize_target_grasp_pose=False, print_env_info=False)
    if task in STICK_TASKS:
        planner = FailAwarePandaStickMotionPlanningSolver(demo_wrapper, joint_vel_limits=0.3, **kwargs)
    else:
        planner = FailAwarePandaArmMotionPlanningSolver(demo_wrapper, **kwargs)
    screw, rrt = planner.move_to_pose_with_screw, planner.move_to_pose_with_RRTStar
    retries = {"screw": 0, "rrt": 0}

    def move_screw_then_rrt(*args, **kw):
        for _ in range(3):
            try:
                result = screw(*args, **kw)
            except ScrewPlanFailure:
                retries["screw"] += 1
                continue
            if isinstance(result, int) and result == -1:
                retries["screw"] += 1
                continue
            return result
        for _ in range(3):
            try:
                result = rrt(*args, **kw)
            except Exception:
                retries["rrt"] += 1
                continue
            if isinstance(result, int) and result == -1:
                retries["rrt"] += 1
                continue
            return result
        return -1

    planner.move_to_pose_with_screw = move_screw_then_rrt
    planner.retry_counts = retries
    return planner


def run_solver_suffix(task: str, runner, planner, gripper_closed: bool) -> dict:
    """Finish the episode with the solver from the current subgoal; returns a diagnostic dict."""
    from robomme.robomme_env.utils import planner_denseStep
    from robomme.robomme_env.utils.planner_fail_safe import ScrewPlanFailure
    from robomme.robomme_env.utils import subgoal_planner_func as solvers

    env, demo = runner.task_env, runner.demo_wrapper
    if hasattr(planner, "gripper_state"):
        planner.gripper_state = planner.CLOSED if gripper_closed else planner.OPEN
    log = {"solves": [], "pre": None}
    tasks = list(env.task_list)
    start = int(env.timestep)
    exec_entries = [i for i, e in enumerate(tasks) if not e.get("demonstration")]
    ignore_fail = False
    if task == "PatternLock":
        # The execution entries are relative moves; success needs the last len(pattern) touched buttons to equal
        # the pattern. Go to the pattern's first button, then retrace every move; the "wrong button" flag fires
        # meanwhile because the task index still expects a later button, so its ignored until the end.
        start, ignore_fail = exec_entries[0], True
    if task == "RouteStick":
        env._gripper_xy_trace = []  # the direction verdict should reflect the solver's own arcs
        log["pre"] = "cleared gripper trace"

    def solve_without_hard_fail(fn):
        try:
            result = fn()
        except ScrewPlanFailure as exc:
            return ("screw_failure", str(exc))
        except Exception as exc:  # planner / IK / scene errors: keep the collected steps, report
            return ("exception", f"{type(exc).__name__}: {exc}")
        return ("returned", result)

    def run(name, fn):
        env.demonstration_record_traj = True  # offline subgoal fixed during one solver segment, as in the official data
        t0 = time.monotonic()
        outcome = {"name": name}
        steps = planner_denseStep._collect_dense_steps(planner, lambda: solve_without_hard_fail(fn))
        env.demonstration_record_traj = False
        outcome["steps"] = -1 if steps == -1 else len(steps)
        outcome["seconds"] = round(time.monotonic() - t0, 1)
        return outcome

    if task == "StopCube" and start >= 1:
        log["pre"] = run("solve_button_ready", lambda: solvers.solve_button_ready(demo, planner, env.button))
    if task == "PatternLock":
        first = env.selected_buttons[0]
        log["pre"] = run("solve_swingonto first button", lambda: solvers.solve_swingonto(demo, planner, target=first))
    env.evaluate(solve_complete_eval=True)
    for index in range(start, len(tasks)):
        entry = tasks[index]
        if entry.get("demonstration") or not callable(entry.get("solve")):
            continue
        status = {"index": index}
        result_holder = {}

        def fn(entry=entry):
            kind, value = solve_without_hard_fail(lambda: entry["solve"](demo, planner))
            result_holder["kind"], result_holder["value"] = kind, value
            return None if kind != "returned" else value

        status.update(run(entry.get("name", f"task {index}"), fn))
        status.update(result_holder)
        evaluation = env.evaluate(solve_complete_eval=True)
        status["success"], status["fail"] = _flag(evaluation.get("success")), _flag(evaluation.get("fail"))
        status["timestep_after"] = int(env.timestep)
        log["solves"].append(status)
        if status["success"]:
            break
        if (status["fail"] and not ignore_fail) or status.get("kind") in ("screw_failure", "exception") \
                or status.get("value") == -1:
            break
    evaluation = env.evaluate(solve_complete_eval=True)
    if task == "PatternLock":
        label = lambda b: getattr(b, "name", str(b))  # noqa: E731
        log["achieved"] = [label(b) for b in getattr(env, "achieved_list", [])]
        log["selected"] = [label(b) for b in getattr(env, "selected_buttons", [])]
    if task == "InsertPeg" and not _flag(evaluation.get("success")) and not _flag(evaluation.get("fail")):
        # insert_peg plans from the current grasp; a peg held at the wrong end or awkwardly cannot be inserted.
        # Put it down, grasp it again the demonstrated way and insert (the task index never moves back, but the
        # insertion check only looks at the final state).
        insert = next((i for i in range(len(tasks) - 1, -1, -1) if not tasks[i].get("demonstration")
                       and "insert" in str(tasks[i].get("name", "")).lower()), None)
        grasp = next((i for i in range(insert - 1, -1, -1) if not tasks[i].get("demonstration")), None) if insert else None
        if grasp is not None:
            log["fallback"] = [run("solve_putdown_whenhold", lambda: solvers.solve_putdown_whenhold(demo, planner))]
            for index in (grasp, insert):
                entry = tasks[index]
                outcome = run(f"retry {entry.get('name', index)}", lambda entry=entry: entry["solve"](demo, planner))
                ev = env.evaluate(solve_complete_eval=True)
                outcome.update(index=index, success=_flag(ev.get("success")), fail=_flag(ev.get("fail")))
                log["fallback"].append(outcome)
                if outcome["fail"]:
                    break
            evaluation = env.evaluate(solve_complete_eval=True)
    log["success"] = _flag(evaluation.get("success"))
    log["retries"] = dict(planner.retry_counts)
    return log


class Collector:
    def __init__(self, args):
        import eval as evaluation  # examples/robomme/eval.py
        from utils import EpisodeState, RolloutRecorder, check_args  # noqa: F401

        self.args = args
        self.out = Path(args.out)
        (self.out / "videos").mkdir(parents=True, exist_ok=True)
        eval_args = evaluation.Args(host=args.host, port=args.port, obs_horizon=16, max_steps=args.max_steps,
                                    save_dir=str(self.out), dataset="train", structured_memory=True,
                                    symbolic_memory=True, use_history=True, policy_name=f"corrections-{args.round}",
                                    model_ckpt_id=args.ckpt_id)
        check_args(eval_args)
        self.evaluator = evaluation.EpisodeEvaluator(eval_args, self.out)
        preset = TASK_PRESETS.get(args.task, {})
        self.policy = HandoffPolicy(
            args.stall_queries if args.stall_queries is not None else preset.get("stall_queries", 12),
            args.policy_budget if args.policy_budget is not None else preset.get("policy_budget", 800),
            args.random_rate if args.random_rate is not None else preset.get("random_rate", 0.0))
        print("hand-off policy:", self.policy, flush=True)
        self.progress_path = self.out / "progress.json"
        self.progress = json.loads(self.progress_path.read_text()) if self.progress_path.exists() else {}
        self.rng = random.Random(args.seed)

    def key(self, task, source, episode):
        return f"{task}/{source}/{episode}"

    def save_progress(self):
        tmp = self.progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.progress, indent=1))
        tmp.replace(self.progress_path)

    def next_merged_index(self, task) -> int:
        import h5py

        path = self.out / f"record_dataset_{task}.h5"
        if not path.exists():
            return 0
        with h5py.File(path, "r") as f:
            return 1 + max((int(k.split("_")[1]) for k in f if k.startswith("episode_")), default=-1)

    def collect(self, task: str, source: str, episode: int, runner) -> dict:
        from openpi_client import websocket_client_policy
        from utils import EpisodeState

        record = {"task": task, "source": source, "episode": episode, "round": self.args.round,
                  "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        client = None
        if not self.args.solver_only:
            client = websocket_client_policy.MMEVLAWebsocketClientPolicy(self.args.host, self.args.port)
            response = client.reset()
            while not response.get("reset_finished", False):
                time.sleep(0.1)
        record_episode = episode if source == "train" else 1000 + episode
        runner.make_env(episode, record_episode)
        record.update(seed=runner.seed, difficulty=str(runner.difficulty))
        epstate = EpisodeState()
        task_goal, recorder = self.evaluator.init_episode(runner, epstate, self.out / "videos")
        record["task_goal"] = task_goal
        env = runner.task_env
        reset_frames = len(runner.recorder.buffer)  # demonstration frames + the reset step that opens execution
        first_exec = next((i for i, e in enumerate(env.task_list) if not e.get("demonstration")), 0)
        attempts = 0
        while int(env.timestep) < first_exec and source == "new" and attempts < self.args.demo_retries:
            # The scripted demonstration did not complete: retry the scene with the benchmark generator's seed
            # offset (+1, +2, ...), as the official data generation does.
            attempts += 1
            self.scene_offsets[episode] = attempts
            write_scene_metadata(self.scenes, task, self.scene_count, self.scene_offsets)
            runner.close_env()
            runner.reload_scenes()
            runner.make_env(episode, record_episode)
            epstate = EpisodeState()
            task_goal, recorder = self.evaluator.init_episode(runner, epstate, self.out / "videos")
            env = runner.task_env
            reset_frames = len(runner.recorder.buffer)
            first_exec = next((i for i, e in enumerate(env.task_list) if not e.get("demonstration")), 0)
        record.update(seed=runner.seed, difficulty=str(runner.difficulty), task_goal=task_goal, demo_attempts=attempts,
                      reset_frames=reset_frames, task_index_at_start=int(env.timestep))
        if int(env.timestep) < first_exec:
            # The scripted demonstration itself did not complete (its task entries are still pending): the policy
            # watched an incomplete video and the solver could not register progress afterwards.
            record.update(reason=None, outcome="invalid_demo")
            recorder.save_video(f"{task}_{source}{episode}_invalid_demo_{runner.difficulty}.mp4")
            runner.close_env()
            return record
        room = FAILSAFE_STEPS - reset_frames
        if room < SOLVER_RESERVE + 100:
            record.update(reason=None, outcome="no_room")
            runner.close_env()
            return record
        policy = dataclasses.replace(self.policy, policy_budget=min(self.policy.policy_budget, room - SOLVER_RESERVE))
        record["policy_budget"] = policy.policy_budget
        if self.args.solver_only:  # plain demonstration on a new scene: the solver acts from the first execution step
            reason, policy_steps, queries, action, t_policy = "solver_only", 0, 0, None, time.monotonic()
        else:
            detector = StallDetector(policy, self.rng)
            img, wrist, state = epstate.get_current_obs()
            policy_steps, queries, status, reason = 0, 0, "ongoing", None
            t_policy = time.monotonic()
            while reason is None:
                chunk = self.evaluator.get_action_chunk(client, epstate, img, wrist, state, task_goal, None,
                                                        exec_horizon=16, geometry=None)
                queries += 1
                epstate.clear_buffers()
                for action in chunk:
                    obs, stop, status = runner.step(action)
                    policy_steps += 1
                    if status == "error":
                        break
                    img, wrist, state = obs
                    epstate.add_observation(img, wrist, state)
                    self.evaluator.memory_client.add_frame(img, runner.latest_frame_geometry)
                    recorder.record(image=img.copy(), wrist_image=wrist.copy(), state=state.copy(), action=action.copy())
                    if status == "success":
                        break
                reason = detector.update(task_index=int(env.timestep), policy_steps=policy_steps, status=status,
                                         sticky_fail=sticky_failure(task, env, status),
                                         transient_fail=transient_failure(task, env), deadline=deadline(task, env))
        record.update(reason=reason, policy_steps=policy_steps, queries=queries, policy_seconds=round(time.monotonic() - t_policy, 1),
                      handoff_task_index=int(env.timestep), handoff_task=str(getattr(env, "current_task_name", "")),
                      handoff_elapsed=int(env.elapsed_steps), frames_before_solver=len(runner.recorder.buffer))
        if task == "StopCube":
            record["stopcube"] = {k: float(getattr(env, k)) for k in ("steps_press", "interval", "move_interval", "stop_time")}
        if task == "PatternLock":
            record["achieved"] = len(getattr(env, "achieved_list", []))
        success = False
        if reason in ("stall", "transient_fail", "deadline", "budget", "random", "solver_only"):
            gripper_closed = bool(action is not None and len(action) > 7 and action[7] < 0)
            record["gripper_closed_at_handoff"] = gripper_closed
            t_solver = time.monotonic()
            planner = build_planner(task, runner.demo_wrapper)
            try:
                record["solver"] = run_solver_suffix(task, runner, planner, gripper_closed)
                success = record["solver"]["success"]
            except Exception as exc:  # FailsafeTimeout, scene errors, ...
                record["solver"] = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}
            record["solver_seconds"] = round(time.monotonic() - t_solver, 1)
            record["frames_total"] = len(runner.recorder.buffer)
        if reason == "solver_only":
            record["outcome"] = "demo" if success else "demo_failed"
        else:
            record["outcome"] = "corrected" if success else ("policy_success" if reason == "success" else reason)
        runner.recorder.episode_success = success  # the recorder writes its H5 only for successes
        recorder.save_video(f"{task}_{source}{episode}_{record['outcome']}_{runner.difficulty}.mp4")
        runner.close_env()
        if success:
            import h5py

            per_episode = runner.recorder.dataset_path
            with h5py.File(per_episode, "r") as f:
                group = f[f"episode_{record_episode}"]
                total = sum(1 for k in group if k.startswith("timestep_"))
                mask = np.zeros(total, bool)
                mask[reset_frames - 1:record["frames_before_solver"]] = True  # reset step + policy frames
                name = merge_episode(self.out / f"record_dataset_{task}.h5", group, self.next_merged_index(task), mask,
                                     {"reason": reason, "task_index": record["handoff_task_index"],
                                      "source": {"split": source, "episode": episode, "seed": runner.seed},
                                      "policy_checkpoint": self.args.ckpt_id, "round": self.args.round})
            record["merged_as"] = name
            per_episode.unlink()
        return record

    def run(self, task: str, source: str, episodes: list[int]) -> int:
        """Collect the requested episodes; returns the number of episodes that ended in an error (retried on
        the next run, since progress.json keeps only non-error outcomes)."""
        scenes = None
        self.scenes, self.scene_count, self.scene_offsets = None, max(episodes) + 1, {}
        if source == "new":
            scenes = self.scenes = self.out / "scenes"
            write_scene_metadata(scenes, task, self.scene_count)
        runner = runner_class()(task, self.out, source, scenes, max_steps=self.args.max_steps)
        errors = 0
        for episode in episodes:
            key = self.key(task, source, episode)
            if key in self.progress and self.progress[key] != "error":
                continue
            try:
                record = self.collect(task, source, episode, runner)
            except Exception as exc:
                record = {"task": task, "source": source, "episode": episode, "outcome": "error",
                          "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-3000:]}
                try:
                    runner.close_env()
                except Exception:
                    pass
            with (self.out / "handoffs.jsonl").open("a") as f:
                f.write(json.dumps(record, default=str) + "\n")
            self.progress[key] = record["outcome"]
            self.save_progress()
            errors += record["outcome"] == "error"
            print(json.dumps({k: record.get(k) for k in ("task", "episode", "outcome", "reason", "policy_steps")}), flush=True)
        return errors


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--validate", type=Path, help="validate merged record_dataset_*.h5 files in this directory and exit")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--out", type=Path)
    p.add_argument("--round", default="r1")
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--source", choices=("train", "new"), default="train")
    p.add_argument("--episodes", type=int, default=20, help="number of scenes of this task to roll out")
    p.add_argument("--first-episode", type=int, default=0)
    p.add_argument("--ckpt-id", type=int, default=59999)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--stall-queries", type=int, default=None, help="default 12 (TASK_PRESETS may override)")
    p.add_argument("--policy-budget", type=int, default=None, help="default 800, bounded by the recorder's failsafe")
    p.add_argument("--random-rate", type=float, default=None, help="default 0.0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--solver-only", action="store_true",
                   help="no policy server: the benchmark solver acts from the first execution step (plain demonstrations)")
    p.add_argument("--demo-retries", type=int, default=0,
                   help="retry a scene whose scripted demonstration fails with seed offsets +1..+N (new scenes only)")
    args = p.parse_args()
    if args.validate:
        for path in sorted(args.validate.glob("record_dataset_*.h5")):
            report = validate_file(path)
            print(path.name, len(report), "episodes,", sum(r["solver_steps"] for r in report.values()), "solver steps,",
                  sum(r["policy_steps"] for r in report.values()), "policy steps")
        return
    if not (args.out and args.task):
        p.error("--out and --task are required")
    errors = Collector(args).run(args.task, args.source, list(range(args.first_episode, args.first_episode + args.episodes)))
    sys.exit(1 if errors else 0)  # the Slurm wrapper reruns the collector, which retries errored episodes


if __name__ == "__main__":
    main()
