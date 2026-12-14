"""Evaluation provenance and completeness checks, independent of policy architecture."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np


class ProvenanceError(ValueError):
    """Inputs changed within a run or disagree with its declared reference."""


def atomic_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_digest(root: Path, suffixes: tuple[str, ...]) -> str:
    """Content fingerprint: independent of absolute checkout path and mtimes."""
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix in suffixes:
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(sha256_file(path).encode() + b"\0")
    return digest.hexdigest()


def git_revision(root: Path) -> str | None:
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def immutable_json(path: Path, value) -> None:
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ProvenanceError(f"Provenance changed: {path}. Start a new output directory.")
    else:
        atomic_json(path, value)


def build_manifest(repo: Path, benchmark: Path, args: dict) -> dict:
    versions = {}
    for name in ("numpy", "sapien", "mani_skill", "torch", "gymnasium", "jax"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    protocol_keys = ("dataset", "model_seed", "obs_horizon", "max_steps", "geometry_inputs",
                     "use_oracle", "use_qwenvl", "use_memer", "use_gemini", "subgoal_type",
                     "subgoal_keep_period", "only_tasks", "exclude_tasks", "episode_ids", "identity_only")
    return {
        "schema_version": 1,
        "protocol": {k: args.get(k) for k in protocol_keys},
        "repo_revision": git_revision(repo),
        "policy_source_sha256": tree_digest(repo / "src", (".py", ".yaml")),
        "evaluator_source_sha256": tree_digest(repo / "examples/robomme", (".py",)),
        "benchmark_revision": git_revision(benchmark),
        "benchmark_source_sha256": tree_digest(benchmark / "src", (".py", ".json", ".yaml", ".yml")),
        "benchmark_bundled_assets_sha256": tree_digest(benchmark / "assets",
            (".obj", ".glb", ".gltf", ".png", ".jpg", ".jpeg", ".stl", ".json", ".urdf", ".mtl", ".dae", ".ply", ".xml")),
        "python_version": platform.python_version(),
        "packages": versions,
        "render_environment": {k: os.environ.get(k) for k in
                               ("MUJOCO_GL", "PYOPENGL_PLATFORM", "SAPIEN_RENDER_DEVICE", "PYTHONHASHSEED")},
        "note": "Bundled assets are fingerprinted; external ManiSkill asset caches still require a pinned deployment image.",
    }


def reset_identity(task: str, episode: int, dataset: str, trajectory: dict, metadata: dict) -> dict:
    identity = {"schema_version": 1, "task": task, "episode": episode, "dataset": dataset,
                "prompt": trajectory["task_goal"], "episode_metadata": metadata}
    for name in ("images", "wrist_images", "states"):
        array = np.ascontiguousarray(np.stack(trajectory[name]))
        if array.dtype.hasobject or not np.isfinite(array).all():
            raise ProvenanceError(f"Invalid reset array: {name}")
        identity[name] = {"shape": list(array.shape), "dtype": str(array.dtype),
                          "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
    if trajectory.get("geometry") is not None:
        geometry = trajectory["geometry"]
        identity["geometry"] = {}
        for name in sorted(geometry[0]):
            array = np.ascontiguousarray(np.stack([frame[name] for frame in geometry]))
            if array.dtype.hasobject or not np.isfinite(array).all():
                raise ProvenanceError(f"Invalid reset geometry: {name}")
            identity["geometry"][name] = {"shape": list(array.shape), "dtype": str(array.dtype),
                                          "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
    return identity


def record_identity(output: Path, identity: dict, reference: Path | None = None) -> None:
    key = f"{identity['task']}/{identity['episode']}"
    if reference is not None:
        expected = json.loads(Path(reference).read_text())
        if key not in expected or expected[key] != identity:
            raise ProvenanceError(f"Reset identity disagrees with reference for {key}")
    path = Path(output) / "reset_identity.json"
    identities = json.loads(path.read_text()) if path.exists() else {}
    if key in identities and identities[key] != identity:
        raise ProvenanceError(f"Reset identity changed on retry: {key}")
    identities[key] = identity
    atomic_json(path, identities)


def verify_server_provenance(provenance: dict, *, seed: int, checkpoint_id: int, source_digest: str) -> None:
    required = {"checkpoint", "seed", "parameter_manifest_sha256", "history_config_sha256",
                "normalization_sha256", "policy_source_sha256"}
    if not required.issubset(provenance):
        raise ProvenanceError("Policy server did not provide complete provenance")
    if provenance["seed"] != seed:
        raise ProvenanceError("Policy server seed differs from evaluation seed")
    if Path(provenance["checkpoint"]).name != str(checkpoint_id):
        raise ProvenanceError("Policy server checkpoint differs from evaluation checkpoint ID")
    if provenance["policy_source_sha256"] != source_digest:
        raise ProvenanceError("Policy server and evaluator use different policy source code")


def parse_episode_ids(value: str, count: int) -> list[int]:
    ids = list(range(count)) if not value else [int(x.strip()) for x in value.split(",")]
    if not ids or len(ids) != len(set(ids)) or any(i < 0 or i >= count for i in ids):
        raise ValueError(f"Episode IDs must be distinct integers in [0, {count})")
    return ids


def encode_outcome(status: str) -> bool | str:
    if status == "success":
        return True
    if status in ("fail", "timeout"):
        return False
    return "error"


def complete_results(progress: dict, expected: dict[str, list[int]]) -> dict:
    if set(progress) != set(expected):
        raise ValueError("Unexpected or missing tasks in evaluation progress")
    rates = {}
    for task, ids in expected.items():
        episodes = progress.get(task, {})
        if set(episodes) != {str(i) for i in ids}:
            raise ValueError(f"Incomplete or unexpected episode IDs for {task}")
        if any(type(v) is not bool for v in episodes.values()):
            raise ValueError(f"Unresolved simulator/policy errors for {task}")
        rates[task] = sum(episodes.values()) / len(ids)
    if not rates:
        raise ValueError("No evaluation tasks selected")
    return {"success_rate": rates, "total_success_rate": sum(rates.values()) / len(rates),
            "episodes": sum(len(ids) for ids in expected.values()), "complete": True}
