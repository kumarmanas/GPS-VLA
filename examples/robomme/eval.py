import dataclasses
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Optional, Any, Tuple
from typing import Literal

import numpy as np

from openpi_client import websocket_client_policy as _websocket_client_policy

if os.environ.get("ROBOMME_RENDER_BACKEND"):
    # Containers without a GPU Vulkan driver render through ManiSkill's CPU backend (Mesa
    # lavapipe): the benchmark builder calls gym.make without a render_backend, so it is injected here.
    import functools
    import gymnasium as _gym

    _gym.make = functools.partial(_gym.make, render_backend=os.environ["ROBOMME_RENDER_BACKEND"])
from utils import (
    pack_buffer,
    check_args,
    TASK_NAME_LIST,
    TASK_WITH_VIDEO_DEMO,
    SUBGOAL_TYPES,
    EpisodeState,
)
from utils import RolloutRecorder

# ROBOMME_BENCHMARK=plus evaluates on RoboMME-Plus (robomme_plus package, env_runner_plus.PlusEnvRunner): the env
# enforces each episode's step budget, so the client's max_steps cut-off is not applied.
PLUS = os.environ.get("ROBOMME_BENCHMARK", "") == "plus"
if PLUS:
    from env_runner_plus import PlusEnvRunner as EnvRunner
else:
    from env_runner import EnvRunner
from typing import TYPE_CHECKING
from mme_vla_suite.shared import evaluation_audit as audit

if TYPE_CHECKING:
    from subgoal_predictor import SubgoalPredictorBase

# qwen3-vl environment variables
os.environ['IMAGE_MAX_TOKEN_NUM'] = '256'
os.environ['VIDEO_MAX_TOKEN_NUM'] = '64'
os.environ['FPS_MAX_FRAMES'] = '10'



@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8011

    obs_horizon: int = 16
    max_steps: int = 1300
    save_dir: str = "runs/evaluation"
    dataset: Literal["train", "val", "test", "ood_test"] = "test"  # ood_test: benchmark revision with the OOD split
    overwrite: bool = False
    # Explicit diagnostic serving only; defaults preserve normal evaluation.
    diagnostic_reader: bool = False
    # Architecture-independent provenance; use a fresh result directory when enabling.
    audit_identity: bool = False
    identity_only: bool = False
    reference_identity: str | None = None
    episode_ids: str = ""
    # Also send depth / camera parameters / end-effector pose to the policy server. GPS-VLA does not need this: the
    # symbolic-memory writer reads these values on the client side (see --structured_memory).
    geometry_inputs: bool = False
    # Symbolic memory: run the observation-only writer on every frame and send its
    # updates and evidence crops with each query. Uses the benchmark's EE pose, gripper and camera extrinsic.
    structured_memory: bool = False
    # Diagnostic only: reference memory from the solver's online subgoals (requires a reference-memory server
    # started with --allow-reference-memory). Never comparable with benchmark results.
    reference_memory: bool = False
    # With --structured_memory: also emit observation-only subgoal/progress records (memory_writer/goals.py).
    memory_goals: bool = False
    # With --structured_memory: symbolic-memory recognizer stream (reset-scene groundings, no evidence crops); the
    # server's symbolic-memory Writer builds the memory (mme_vla_suite.symbolic_memory).
    symbolic_memory: bool = False
    # Diagnostic: save, per policy query, the memory the server used (its memory_trace) and the solver's online
    # grounded subgoal to memory_traces/<task>_ep<id>.json. Policy inputs are unchanged.
    memory_trace_log: bool = False

    use_history: bool = True
    policy_name: str = "dummy_test"
    model_seed: int = 42
    model_ckpt_id: int = 80000

    # task control
    re_eval_tasks: str = "" # tasks split by comma
    only_tasks: str = "" # tasks split by comma
    exclude_tasks: str = "" # tasks split by comma

    # VLM subgoal predictor
    use_oracle: bool = False
    use_qwenvl: bool = False
    use_memer: bool = False
    use_gemini: bool = False
    subgoal_type: Optional[str] = None  # [simple_subgoal, grounded_subgoal]
    gemini_model_name: str = "gemini-2.5-pro"
    qwenvl_simpleSG_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/qwenvl/simple_subgoal/checkpoint-1400"
    qwenvl_groundSG_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/qwenvl/grounded_subgoal/checkpoint-1200"
    memer_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300"
    subgoal_keep_period: int = 1 # ever subgoal should be kept for this many steps
    # this can accelerate the evaluation process for symbolic memory
    # In our experiments, we just set this to 1



class EpisodeEvaluator:
    def __init__(self, args: Args, save_dir: Path):
        self.args = args
        self.save_dir = save_dir

    def eval_each_episode(
        self,
        env_runner: EnvRunner,
        subgoal_predictor: "SubgoalPredictorBase",
        video_save_dir: Path,
    ) -> str:
        client = _websocket_client_policy.MMEVLAWebsocketClientPolicy(
            self.args.host, self.args.port
        )
        if self.args.audit_identity:
            metadata = client.get_server_metadata()
            if "provenance" not in metadata:
                raise audit.ProvenanceError("Audited evaluation requires server checkpoint provenance")
            manifest = json.loads((self.save_dir / "run_manifest.json").read_text())
            audit.verify_server_provenance(metadata["provenance"], seed=self.args.model_seed,
                checkpoint_id=self.args.model_ckpt_id, source_digest=manifest["policy_source_sha256"])
            audit.immutable_json(self.save_dir / "server_provenance.json", metadata["provenance"])
        resp = client.reset()
        while not resp.get("reset_finished", False):
            time.sleep(0.1)

        epstate = EpisodeState()
        task_goal, recorder = self.init_episode(env_runner, epstate, video_save_dir)
        self.diagnostic_task = env_runner.env_id
        subgoal_predictor.start_episode(epstate, env_runner)        

        img, wrist_img, robot_state = epstate.get_current_obs()
        prompt = task_goal
        success_flag = "unknown"
        subgoal = None
        last_subgoal = None

        while True:
            subgoal_predictor.step(epstate)

            if not epstate.action_plan:
                if epstate.count % self.args.subgoal_keep_period == 0 or last_subgoal is None:
                    subgoal, has_api_error = subgoal_predictor.get_subgoal(
                        epstate.count,
                        subgoal,
                        last_subgoal,
                    )
                else:
                    subgoal = last_subgoal
                    has_api_error = False

                if has_api_error:
                    break

                action_chunk = self.get_action_chunk(
                    client, epstate, img, wrist_img, robot_state, prompt, subgoal, 
                    exec_horizon=self.args.obs_horizon,
                    geometry=env_runner.latest_geometry if self.args.geometry_inputs else None,
                )
                if self.args.memory_trace_log:
                    self.trace_rows.append({"step": epstate.count, "solver_subgoal": env_runner.grounded_subgoal_oracle,
                                            "memory_trace": self.last_memory_trace})

                epstate.action_plan.extend(action_chunk)
                epstate.clear_buffers()

                last_subgoal = subgoal

            action = epstate.action_plan.popleft()
            obs, stop_flag, success_flag = env_runner.step(action)
            epstate.count += 1
            if PLUS and env_runner.trial_reset:
                # MoveCube second trial: the env reset the scene; the rest of the old chunk was planned for the old one.
                epstate.action_plan.clear()

            if success_flag == "error":
                subgoal_predictor.end_episode(epstate, "error")
                return "error"

            if not PLUS and epstate.count > self.args.max_steps:
                success_flag = "timeout"
                break

            img, wrist_img, robot_state = obs

            epstate.add_observation(img, wrist_img, robot_state,
                                    geometry=env_runner.latest_frame_geometry if self.args.geometry_inputs else None)
            if self.args.structured_memory:
                self.memory_client.add_frame(img, env_runner.latest_frame_geometry)
            elif self.args.reference_memory:
                self.memory_client.add_frame(img, env_runner.grounded_subgoal_oracle)
            recorder.record(
                image=img.copy(),
                wrist_image=wrist_img.copy(),
                state=robot_state.copy(),
                action=action.copy(),
                subgoal=subgoal,
            )

            if stop_flag:
                break

        if success_flag == "unknown":
            return "unknown"

        video_filename = f"{env_runner.env_id}_ep{env_runner.episode_id}_{success_flag}_{task_goal}_{env_runner.difficulty}.mp4"
        recorder.save_video(video_filename)
        if self.args.memory_trace_log:
            out = self.save_dir / "memory_traces" / f"{env_runner.env_id}_ep{env_runner.episode_id}.json"
            out.parent.mkdir(exist_ok=True)
            audit.atomic_json(out, {"task": env_runner.env_id, "episode": env_runner.episode_id, "outcome": success_flag,
                                    "prompt": task_goal, "exec_start": epstate.exec_start_idx, "queries": self.trace_rows})

        if PLUS:
            out = self.save_dir / "plus_results" / f"{env_runner.env_id}_ep{env_runner.episode_id}.json"
            out.parent.mkdir(exist_ok=True)
            audit.atomic_json(out, {"task": env_runner.env_id, "episode": env_runner.episode_id, "outcome": success_flag,
                                    "client_steps": epstate.count, "difficulty": str(env_runner.difficulty),
                                    **env_runner.episode_summary()})
        subgoal_predictor.end_episode(epstate, success_flag)
        return success_flag


    def init_episode(
        self,
        env_runner: EnvRunner,
        epstate: EpisodeState,
        video_save_dir: Path,
    ) -> Tuple[str, RolloutRecorder]:
        pre_traj = env_runner.get_init_obs()
        task_goal = pre_traj["task_goal"]

        if self.args.audit_identity:
            self.record_reset(env_runner, pre_traj)
        elif self.args.diagnostic_reader:
            # Observable reset identity: current views, entire demonstration,
            # robot states and instruction. This is not a claim that every
            # hidden simulator variable has been serialized.
            identity = {"task": env_runner.env_id, "episode": env_runner.episode_id,
                        "dataset": self.args.dataset, "prompt": task_goal}
            for name in ("images", "wrist_images", "states"):
                values = np.ascontiguousarray(np.stack(pre_traj[name]))
                identity[name] = {"shape": list(values.shape), "dtype": str(values.dtype),
                                  "sha256": hashlib.sha256(values.tobytes()).hexdigest()}
            target = self.save_dir / "reset_identity.json"
            identities = json.loads(target.read_text()) if target.exists() else {}
            key = f"{env_runner.env_id}/{env_runner.episode_id}"
            if key in identities and identities[key] != identity:
                raise ValueError(f"Reset identity changed on retry: {key}")
            identities[key] = identity
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps(identities, indent=2))
            temporary.replace(target)

        recorder = RolloutRecorder(video_save_dir, task_goal, fps=30)

        print(f"task_goal: {task_goal}")

        epstate.image_buffer.extend(pre_traj["images"])
        epstate.wrist_image_buffer.extend(pre_traj["wrist_images"])
        epstate.state_buffer.extend(pre_traj["states"])
        if self.args.geometry_inputs:
            epstate.geometry_buffer.extend(pre_traj["geometry"])

        for i in range(len(pre_traj["images"])):
            recorder.record(
                image=pre_traj["images"][i].copy(),
                wrist_image=pre_traj["wrist_images"][i].copy(),
                state=pre_traj["states"][i].copy(),
                is_video_demo=env_runner.env_id in TASK_WITH_VIDEO_DEMO and i < len(pre_traj["images"]) - 1,
                subgoal=None if self.args.subgoal_type is None else "[initializing...]",
            )

        epstate.exec_start_idx = len(epstate.image_buffer) - 1
        print(f"exec_start_idx: {epstate.exec_start_idx}")
        self.memory_client = None
        self.trace_rows, self.last_memory_trace = [], None
        if self.args.structured_memory:
            from mme_vla_suite.memory_writer.online import OnlineMemoryClient

            self.memory_client = OnlineMemoryClient(f"{env_runner.env_id}/{env_runner.episode_id}", task_goal,
                                                    epstate.exec_start_idx, goals=self.args.memory_goals,
                                                    scene=self.args.symbolic_memory, crops=not self.args.symbolic_memory)
            for image, geometry in zip(pre_traj["images"], pre_traj["geometry"]):
                self.memory_client.add_frame(image, geometry)
        elif self.args.reference_memory:
            from mme_vla_suite.memory_writer.online import OnlineReferenceClient

            self.memory_client = OnlineReferenceClient(f"{env_runner.env_id}/{env_runner.episode_id}",
                                                       epstate.exec_start_idx)
            texts = env_runner.env.get_wrapper_attr("demonstration_data")[4]["grounded_subgoal_online"]
            if len(texts) != len(pre_traj["images"]):
                raise ValueError("Demonstration subgoals do not align with the reset frames")
            for image, text in zip(pre_traj["images"], texts):
                self.memory_client.add_frame(image, text)
        return task_goal, recorder

    def record_reset(self, env_runner, trajectory):
        metadata = env_runner.env_builder.metadata_index[(env_runner.env_id, env_runner.episode_id)]
        identity = audit.reset_identity(env_runner.env_id, env_runner.episode_id, self.args.dataset,
                                        trajectory, metadata)
        audit.record_identity(self.save_dir, identity,
                              Path(self.args.reference_identity) if self.args.reference_identity else None)

    def get_action_chunk(
        self,
        client,
        state: EpisodeState,
        img: np.ndarray,
        wrist_img: np.ndarray,
        robot_state: np.ndarray,
        prompt: str,
        subgoal: Optional[str],
        exec_horizon: int,
        geometry: Optional[dict] = None,
    ) -> list:
        if self.args.use_history:
            resp = client.add_buffer(pack_buffer(
                state.image_buffer,
                state.state_buffer,
                state.exec_start_idx,
                geometry_buffer=state.geometry_buffer if geometry is not None else None,
                front_intrinsic=None if geometry is None else geometry["observation/front_intrinsic"],
            ))
            while not resp.get("add_buffer_finished", False):
                time.sleep(0.1)

        element = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": robot_state,
            "prompt": prompt,
        }

        if geometry is not None:
            element.update(geometry)

        if subgoal is not None:
            element['simple_subgoal'] = subgoal
            element['grounded_subgoal'] = subgoal

        if self.args.diagnostic_reader:
            element["_diagnostic_task"] = self.diagnostic_task

        if self.memory_client is not None:
            element.update(self.memory_client.payload())

        response = client.infer(element)
        self.last_memory_trace = response.get("memory_trace")
        return response["actions"][:exec_horizon]


def setup_save_directory(args: Args) -> Path:
    """Set up and validate save directories."""
    save_dir = (
        (Path(args.save_dir) if args.dataset == "test" else Path(args.save_dir) / args.dataset)
        / args.policy_name
        / f"ckpt{args.model_ckpt_id}"
        / f"seed{args.model_seed}"
    )

    if args.subgoal_type in SUBGOAL_TYPES:
        if args.use_gemini:
            save_dir = save_dir / "gemini"
        elif args.use_qwenvl:
            save_dir = save_dir / "qwenvl"
        elif args.use_memer:
            save_dir = save_dir / "memer"
        else:
            save_dir = save_dir / "oracle"

    if save_dir.exists():
        if args.overwrite:
            shutil.rmtree(save_dir)
            print(f"we will overwrite the evaluation at {save_dir}")
        else:
            print("we will resume the evaluation")

    save_dir.mkdir(parents=True, exist_ok=True)
    config_path = save_dir / "evaluation_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        for key in ("dataset", "model_seed", "model_ckpt_id", "policy_name", "obs_horizon", "max_steps",
                    "diagnostic_reader", "geometry_inputs", "structured_memory", "reference_memory", "memory_goals", "symbolic_memory", "audit_identity", "identity_only", "episode_ids",
                    "use_history", "use_oracle", "use_qwenvl", "use_memer", "use_gemini", "subgoal_type",
                    "subgoal_keep_period", "only_tasks", "exclude_tasks", "reference_identity"):
            default = getattr(Args(), key)
            if previous.get(key, default) != getattr(args, key):
                raise ValueError(f"Existing evaluation has a different {key}; use a new output directory.")
    else:
        audit.atomic_json(config_path, dataclasses.asdict(args))
    return save_dir


def setup_log_dict(save_dir: Path, args: Args) -> dict:
    if os.path.exists(save_dir / "progress.json"):
        with open(save_dir / "progress.json", "r") as f:
            log_dict = json.load(f)

    elif os.path.exists(save_dir / "log.json"):
        with open(save_dir / "log.json", "r") as f:
            log_dict = json.load(f)
        if "complete" in log_dict or "episodes" in log_dict:
            raise audit.ProvenanceError("Final score exists but per-episode progress is missing; cannot resume safely")
        log_dict.pop("success_rate", None)
        log_dict.pop("total_success_rate", None)
    else:
        log_dict = {}

    for task_name in log_dict:
        error_list = []
        for k, v in log_dict[task_name].items():
            if v == "error":
                error_list.append(k)
        for k in error_list:
            log_dict[task_name].pop(k)

    if args.re_eval_tasks:
        for task_name in args.re_eval_tasks.split(","):
            if task_name in log_dict:
                del log_dict[task_name]
                for path in (save_dir / "videos").glob(f"{task_name}_ep*.mp4"):
                    path.unlink()

    audit.atomic_json(save_dir / "progress.json", log_dict)

    return log_dict


def evaluate(args: Args):
    """Evaluate exactly the requested episodes; unresolved errors cannot produce a final score."""
    check_args(args)
    if args.identity_only or args.reference_identity:
        args.audit_identity = True
    task_names = args.only_tasks.split(",") if args.only_tasks else list(TASK_NAME_LIST)
    excluded = set(args.exclude_tasks.split(",")) if args.exclude_tasks else set()
    if any(t not in TASK_NAME_LIST for t in task_names) or excluded - set(TASK_NAME_LIST):
        raise ValueError("Unknown benchmark task")
    if len(task_names) != len(set(task_names)):
        raise ValueError("Duplicate benchmark tasks")
    task_names = [t for t in task_names if t not in excluded]
    if not task_names:
        raise ValueError("No evaluation tasks selected")
    if args.re_eval_tasks and not set(args.re_eval_tasks.split(",")).issubset(task_names):
        raise ValueError("re_eval_tasks must be a subset of selected tasks")

    save_dir = setup_save_directory(args)
    video_save_dir = save_dir / "videos"
    if args.audit_identity:
        import robomme
        repo = Path(__file__).resolve().parents[2]
        benchmark = Path(robomme.__file__).resolve().parents[2]
        audit.immutable_json(save_dir / "run_manifest.json",
                             audit.build_manifest(repo, benchmark, dataclasses.asdict(args)))
    evaluator = EpisodeEvaluator(args, save_dir)
    expected = {}
    if args.identity_only:
        for task in task_names:
            runner = EnvRunner(task, video_save_dir, max_steps=args.max_steps,
                               dataset=args.dataset, geometry=args.geometry_inputs or args.structured_memory)
            ids = audit.parse_episode_ids(args.episode_ids, runner.num_episodes)
            expected[task] = ids
            for episode in ids:
                try:
                    runner.make_env(episode)
                    evaluator.record_reset(runner, runner.get_init_obs())
                finally:
                    runner.close_env()
        audit.atomic_json(save_dir / "identity_audit.json", {
            "complete": True, "episodes": sum(map(len, expected.values())),
            "expected": expected, "reference": args.reference_identity,
        })
        return

    from subgoal_predictor import build_subgoal_predictor
    log_dict = setup_log_dict(save_dir, args)
    # Any previous final score is superseded while checking completeness.
    (save_dir / "log.json").unlink(missing_ok=True)
    subgoal_predictor = build_subgoal_predictor(args, save_dir)
    for task_name in task_names:
        log_dict.setdefault(task_name, {})
        runner = EnvRunner(task_name, video_save_dir, max_steps=args.max_steps,
                           dataset=args.dataset, geometry=args.geometry_inputs or args.structured_memory)
        ids = audit.parse_episode_ids(args.episode_ids, runner.num_episodes)
        expected[task_name] = ids
        for episode_id in ids:
            key = str(episode_id)
            if type(log_dict[task_name].get(key)) is bool:
                if args.audit_identity:
                    identities = json.loads((save_dir / "reset_identity.json").read_text())
                    if f"{task_name}/{episode_id}" not in identities:
                        raise audit.ProvenanceError("Completed episode lacks reset identity")
                continue
            try:
                runner.make_env(episode_id)
                metadata_path = save_dir / "episode_metadata.json"
                metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
                metadata.setdefault(task_name, {})[key] = {"difficulty": str(runner.difficulty)}
                audit.atomic_json(metadata_path, metadata)
                status = evaluator.eval_each_episode(runner, subgoal_predictor, video_save_dir)
                log_dict[task_name][key] = audit.encode_outcome(status)
            except audit.ProvenanceError:
                raise
            except Exception as exc:
                print(f"Error evaluating {task_name} episode {episode_id}: {exc}", flush=True)
                log_dict[task_name][key] = "error"
            finally:
                try:
                    runner.close_env()
                finally:
                    audit.atomic_json(save_dir / "progress.json", log_dict)

    try:
        results = audit.complete_results(log_dict, expected)
    except ValueError as exc:
        audit.atomic_json(save_dir / "incomplete.json", {"reason": str(exc), "expected": expected})
        raise RuntimeError(f"Evaluation incomplete; resume to retry errors: {exc}") from exc
    (save_dir / "incomplete.json").unlink(missing_ok=True)
    provenance_path = save_dir / "server_provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        results["benchmark_eligible"] = provenance.get("benchmark_eligible", True)
        results["memory_condition"] = provenance.get("memory_condition")
    audit.atomic_json(save_dir / "log.json", results)
    print(f"Verified {results['episodes']} episodes: {save_dir}", flush=True)


if __name__ == "__main__":
    import tyro
    tyro.cli(evaluate)
