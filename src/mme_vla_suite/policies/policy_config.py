import logging
import pathlib
from typing import Any

import jax.numpy as jnp
import jax

import dataclasses

import openpi.models.model as _model
from openpi.training import checkpoints as _checkpoints
import openpi.transforms as transforms

import mme_vla_suite.policies.policy as _policy
import mme_vla_suite.training.config as _config



def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    seed: int = 42,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    history_config_override: str | None = None,
    allow_reference_memory: bool = False,
) -> _policy.MME_VLA_Policy:
    checkpoint_dir = pathlib.Path(checkpoint_dir)
    repack_transforms = repack_transforms or transforms.Group()
    
    logging.info(f"Checking history config")
    history_config = None
    history_config_path = checkpoint_dir.parent / "history_config.txt"
    if history_config_path.exists():
        with open(history_config_path, "r") as f:
            history_config = f.read()
    snapshot = checkpoint_dir.parent / "history_config.yaml"
    if snapshot.exists():
        history_config = str(snapshot.resolve())
    if history_config_override is not None:
        override_path = pathlib.Path(history_config_override).resolve(strict=True)
        history_config = str(override_path)
    
    if train_config.model.history_config != history_config:
        print(f" == You are using {train_config.model.history_config}, changing to {history_config} ==")
        train_config = dataclasses.replace(
            train_config, 
            model=dataclasses.replace(train_config.model, history_config=history_config, use_history=history_config is not None)
        )
    

    logging.info("Loading model...")
    params = _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    model = train_config.model.load(params)
    memory_condition = None
    if model.history_config is not None and (model.history_config.representation_type == "structured"
                                             or model.history_config.get("structured_memory") is not None):
        memory_condition = str(model.history_config.structured_memory.condition)
        if memory_condition == "reference" and not allow_reference_memory:
            raise ValueError("Reference memory is diagnostic only; explicitly opt in to serve it")
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    
    if norm_stats is None:
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    print("Training config: ", train_config)
    print("Data config: ", data_config)

    from mme_vla_suite.shared.evaluation_audit import sha256_file, tree_digest
    from omegaconf import OmegaConf
    import hashlib
    config_text = OmegaConf.to_yaml(model.history_config, resolve=True) if model.history_config is not None else "null"
    provenance = {
        "checkpoint": str(checkpoint_dir.resolve()), "seed": seed,
        "parameter_manifest_sha256": sha256_file(checkpoint_dir / "params/manifest.ocdbt"),
        "history_config_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        "normalization_sha256": tree_digest(checkpoint_dir / "assets", (".json",)),
        "policy_source_sha256": tree_digest(pathlib.Path(__file__).resolve().parents[2], (".py", ".yaml")),
        "jax_version": jax.__version__,
        "sample_kwargs": sample_kwargs or {},
        "memory_condition": memory_condition,
        "benchmark_eligible": memory_condition != "reference",
        "policy_interface": {name: getattr(train_config.model, name) for name in
                             ("pi05", "action_dim", "action_horizon", "max_token_len", "discrete_state_input",
                              "paligemma_variant", "action_expert_variant")},
    }
    if model.history_config is not None:
        perceptual = model.history_config.get("perceptual_memory", {})
        compressor = perceptual.get("compressor_checkpoint")
        if compressor:
            provenance["compressor_sha256"] = sha256_file(pathlib.Path(compressor))
    return _policy.MME_VLA_Policy(
        model,
        seed=seed,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata={**(train_config.policy_metadata or {}), "provenance": provenance},
        norm_stats=norm_stats,
        use_quantiles=data_config.use_quantile_norm
    )
