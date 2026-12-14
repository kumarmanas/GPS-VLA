import dataclasses
import functools
import logging
import os
import platform
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
import time

from typing import Any
import tqdm_loggable.auto as tqdm
import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util

import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


import mme_vla_suite.models.integration.history_pi0 as _model
from mme_vla_suite.models.integration.history_observation import (
    HistAugObservation,
)
import mme_vla_suite.training.config as _config
import mme_vla_suite.training.dataloader as _data_loader
from mme_vla_suite.models.config.utils import get_history_config

#Note: V2 means our internal naming convention where we updated our memory design after initial testing
def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {
        "DEBUG": "D",
        "INFO": "I",
        "WARNING": "W",
        "ERROR": "E",
        "CRITICAL": "C",
    }

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def freeze_updates(tx, patterns: tuple[str, ...]):
    """Wrap `tx` so the updates of parameters whose path matches one of `patterns` are zeroed after the optimizer
    step: they stay exactly at their restored values, and the optimizer state is `tx`'s own (no extra chain entry),
    so a full-state resume of a checkpoint whose optimizer tracked them still restores."""
    import re

    compiled = [re.compile(pattern) for pattern in patterns]

    def update(updates, state, params=None, **extra):
        updates, state = tx.update(updates, state, params, **extra)

        def scale(path, value):
            joined = "/".join(str(getattr(part, "key", getattr(part, "name", part))) for part in path)
            frozen = any(p.fullmatch(joined) or p.fullmatch(joined.removesuffix("/value")) for p in compiled)
            return value * 0.0 if frozen else value

        return jax.tree_util.tree_map_with_path(scale, updates), state

    return optax.GradientTransformationExtraArgs(tx.init, update)


def scale_updates(tx, patterns: tuple[str, ...], factor: float):
    """Wrap `tx` so the updates of parameters matching `patterns` are multiplied by `factor` after the optimizer step.
    Like freeze_updates, the optimizer state stays `tx`'s own, so full-state checkpoints keep their structure."""
    import re

    compiled = [re.compile(pattern) for pattern in patterns]

    def update(updates, state, params=None, **extra):
        updates, state = tx.update(updates, state, params, **extra)

        def scale(path, value):
            joined = "/".join(str(getattr(part, "key", getattr(part, "name", part))) for part in path)
            hit = any(p.fullmatch(joined) or p.fullmatch(joined.removesuffix("/value")) for p in compiled)
            return value * factor if hit else value

        return jax.tree_util.tree_map_with_path(scale, updates), state

    return optax.GradientTransformationExtraArgs(tx.init, update)


def init_wandb(
    config: _config.TrainConfig,
    *,
    resuming: bool,
    log_code: bool = False,
    enabled: bool = True,
):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
            entity="daiyp_umich",
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


def init_history_config(config: _config.TrainConfig):
    # this is for evaluation config checking
    if config.model.history_config is not None:
        with open(config.checkpoint_dir / "history_config.txt", "w") as f:
            f.write(config.model.history_config)
        from omegaconf import OmegaConf

        resolved = get_history_config(config.model.history_config)
        OmegaConf.save(resolved, config.checkpoint_dir / "history_config.yaml", resolve=True)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


def params_split(params, trainable_filter):
    memory_filter = params.filter(trainable_filter).filter(nnx.All(nnx.Param, nnx_utils.PathRegex(".*mem.*")))
    non_memory_filter = params.filter(trainable_filter).filter(
        nnx.All(nnx.Param, nnx.Not(nnx_utils.PathRegex(".*mem.*")))
    )
    return memory_filter, non_memory_filter


@at.typecheck
def init_train_state(
    config: _config.TrainConfig,
    init_rng: at.KeyArrayLike,
    mesh: jax.sharding.Mesh,
    *,
    resume: bool,
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)
    from mme_vla_suite.training.structured_memory import options as structured_options
    from mme_vla_suite.training.structured_memory import reader_frozen
    if reader_frozen(config):  # the symbolic-memory Reader keeps its restored weights (updates zeroed, optimizer state intact)
        tx = freeze_updates(tx, (r".*concept_reader/.*",))
    marker = (structured_options(config) or {}).get("goal_marker", False)
    if marker:  # new zero-initialized vectors next to a tail-of-schedule continuation: a larger step for them only
        tx = scale_updates(tx, (r"goal_marker/.*",),
                           float((structured_options(config) or {}).get("goal_marker_lr_multiplier", 30.0)))
    if (structured_options(config) or {}).get("goal_cell_loss", False):
        tx = scale_updates(tx, (r"goal_cell_head/.*",),
                           float((structured_options(config) or {}).get("goal_cell_lr_multiplier", 1.0)))

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)
        model_def = nnx.graphdef(model)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(
            params,
            config.freeze_filter,
            lambda p: p.replace(p.value.astype(jnp.bfloat16)),
        )

        logging.info(f"Total Model Size: {sum(x.size for x in jax.tree_util.tree_leaves(params)) / 1024 / 1024} MB")
        logging.info(
            f"Trainable Model Size: {sum(x.size for x in jax.tree_util.tree_leaves(params.filter(config.trainable_filter))) / 1024 / 1024} MB"
        )

        memory_params, non_memory_params = params_split(params, config.trainable_filter)
        logging.info(
            f"Memory-related  Size: {sum(x.size for x in jax.tree_util.tree_leaves(memory_params)) / 1024 / 1024} MB"
        )
        logging.info(
            f"Non-Memory Size: {sum(x.size for x in jax.tree_util.tree_leaves(non_memory_params)) / 1024 / 1024} MB"
        )

        return training_utils.TrainState(
            step=0,
            params=params,
            # The module graph is static. Capturing it before the parameter merge
            # avoids concrete/abstract NNX metadata differences under pjit.
            model_def=model_def,
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        # replace pi05_base with the checkpoint id
        ckpt_epath = config.checkpoint_dir / str(config.resum_ckpt_id) / "params"
        weight_loader = _weight_loaders.CheckpointWeightLoader(str(ckpt_epath))
        partial_params = _load_weights_and_validate(weight_loader, train_state_shape.params.to_pure_dict())
    else:
        partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())

    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state directly with the final FSDP placement.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[HistAugObservation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array], Any]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.HistoryPi0,
        rng: at.KeyArrayLike,
        observation: HistAugObservation,
        actions: _model.Actions,
    ):
        extra = {}
        from mme_vla_suite.training.structured_memory import options as structured_options

        schedule = (structured_options(config) or {}).get("record_keep_schedule")
        if schedule:  # training-only records: keep probability 1 before start, 0 after end, linear in between
            start, end = (float(v) for v in schedule)
            extra["record_keep"] = jnp.clip(1.0 - (state.step.astype(jnp.float32) - start) / (end - start), 0.0, 1.0)
        chunked_loss, stats = model.compute_loss(
            rng, observation, actions, train=True,
            aux_loss_scale=jnp.minimum(state.step.astype(jnp.float32) / 500.0, 1.0), **extra,
        )
        if "record_keep" in extra:
            stats = {**(stats or {}), "record_keep": extra["record_keep"]}
        return jnp.mean(chunked_loss), stats

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, stats), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions
    )

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)

    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new,
                state.ema_params,
                new_params,
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )

    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    if hasattr(grads, "PaliGemma") and hasattr(grads.PaliGemma, "llm"):
        info["llm_grad_norm"] = optax.global_norm(grads.PaliGemma.llm)
        if config.name in _config.GPS_VLA_CONFIGS:
            from mme_vla_suite.training.structured_memory import backbone_gradient_norms
            info.update(backbone_gradient_norms(grads.PaliGemma.llm))
    if config.model.use_history and hasattr(grads, "mem_encoder"):
        info["mem_enc_norm"] = optax.global_norm(grads.mem_encoder)
    if config.model.use_history and hasattr(grads, "concept_reader"):  # symbolic-memory reader
        info["symbolic_reader_norm"] = optax.global_norm(grads.concept_reader)
    if config.model.use_history and hasattr(grads, "goal_marker"):  # hybrid + goal marker
        info["goal_marker_grad_norm"] = optax.global_norm(grads.goal_marker)
        info["goal_marker_norm"] = optax.global_norm(model.goal_marker.embedding.value)
    if config.model.use_history and hasattr(grads, "goal_cell_head"):  # hybrid + goal-cell auxiliary loss
        info["goal_cell_head_grad_norm"] = optax.global_norm(grads.goal_cell_head)
    if isinstance(stats, dict) and "aux_subgoal_loss" in stats:
        info["aux_subgoal_loss"] = stats["aux_subgoal_loss"]
    if isinstance(stats, dict):
        for name in ("reader_latent_rms", "reader_delta_rms", "reader_base_rms",
                     "symbolic_token_rms", "symbolic_text_rms", "goal_marker_rms", "goal_marker_marked",
                     "goal_cell_loss", "goal_cell_acc", "goal_cell_valid", "record_keep"):
            if name in stats:
                info[name] = stats[name]

    return new_state, info, stats


def get_stats(stats_dict) -> dict[str, at.Array]:
    mask = stats_dict["mask"]
    if mask.ndim == 2:
        b, l = mask.shape  # for rmt
    else:
        b, _, l = mask.shape  # for ttt
        stats_dict = {k: v.mean(axis=1) for k, v in stats_dict.items()}

    dic = {}
    for k in stats_dict.keys():
        dic[k] = [[] for _ in range(l)]

    mask = stats_dict["mask"]
    for batch_idx in range(b):
        for step_idx in range(l):
            if mask[batch_idx, step_idx]:
                for k, v in stats_dict.items():
                    dic[k][step_idx].append(v[batch_idx, step_idx])

    stats = {}
    for k, v in dic.items():
        stats[k] = np.zeros((l,))
        for step in range(l):
            if len(v[step]) > 0:
                stats[k][step] = np.array(v[step]).mean()
    return stats


def main(config: _config.TrainConfig, tentative_run: bool = False):
    init_logging()
    logging.info(f"Running on: {platform.node()}")
    logging.info(f"TrainConfig: {config}")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax_cache_dir = os.environ.get(
        "JAX_COMPILATION_CACHE_DIR",
        f"~/.cache/jax_{config.exp_name}",
    )
    jax.config.update(
        "jax_compilation_cache_dir",
        str(epath.Path(jax_cache_dir).expanduser()),
    )

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        keep_from_step=config.keep_from_step,
        keep_every=config.keep_every,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    if resuming and config.resum_ckpt_id is None:
        config = dataclasses.replace(config, resum_ckpt_id=int(checkpoint_manager.latest_step()))
        logging.info(f"Auto-selected resume checkpoint {config.resum_ckpt_id}.")
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)
    init_history_config(config)
    history_config = get_history_config(config.model.history_config)

    if history_config:
        if history_config.streaming_obs_horizon == 16:
            assert config.model.action_horizon == 20, "action_horizon must be 20 when streaming_obs_horizon is 16"
        else:
            raise ValueError(f"Unsupported streaming_obs_horizon: {history_config.streaming_obs_horizon}")

    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    data_loader = _data_loader.create_data_loader(
        config.dataset_path,
        data_config,
        history_config=config.model.history_config,
        sharding=data_sharding,
        shuffle=True,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed,
        extra_dataset_paths=tuple(config.extra_dataset_paths),
        extra_fraction=config.extra_dataset_fractions or config.extra_dataset_fraction,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    # Log images from first batch to sanity check.
    images_to_log = [
        wandb.Image(np.concatenate([np.array(img[i]) for img in batch[0].images.values()], axis=1))
        for i in range(min(1, len(next(iter(batch[0].images.values())))))
    ]
    wandb.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    if resuming and config.full_state_checkpoint:
        from mme_vla_suite.training import state_surgery
        from mme_vla_suite.training.structured_memory import options as structured_options

        params_dir = config.checkpoint_dir / str(config.resum_ckpt_id) / "params"
        memory = structured_options(config) or {}
        new_params = tuple(rf"{name}/.*" for name, flag in (("goal_marker", "goal_marker"),
                                                            ("goal_cell_head", "goal_cell_loss"))
                           if memory.get(flag, False) and not state_surgery.checkpoint_has(params_dir, name))
        if new_params:
            # The checkpoint predates the goal marker: restore everything else, keep the marker at its zero init
            # (weights, EMA weights and Adam moments).
            template = state_surgery.strip(train_state, new_params)
            restored = _checkpoints.restore_state(checkpoint_manager, template, data_loader, config.resum_ckpt_id)
            train_state = state_surgery.insert(restored, train_state, new_params)
            logging.info(f"Restored step {config.resum_ckpt_id} without {new_params}; inserted them at their init.")
        else:
            train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader, config.resum_ckpt_id)
    jax.block_until_ready(train_state)
    logging.info(
        f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params.filter(nnx.All(nnx.Param)))}"
    )

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    start_step = int(train_state.step)
    tentative_run_step = (
        10  # on our cluster, we need to run the tentative run for a few steps to warm up the GPU machine.
    )
    # Otherwise it would be very slow. I guess it is because of JAX compilation cache.

    if config.resum_ckpt_id is not None and not config.full_state_checkpoint:
        start_step += config.resum_ckpt_id
        tentative_run_step += config.resum_ckpt_id

    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    infos = []
    from mme_vla_suite.training.structured_memory import is_hybrid, options as structured_options
    progress = None
    sanity_updates = int(os.environ.get("MME_CAUSAL_SANITY_UPDATES", "0"))
    if structured_options(config) is not None:
        from mme_vla_suite.training.progress import TrainingProgress
        progress = TrainingProgress(Path(config.checkpoint_dir), config.num_train_steps)
    elif sanity_updates:
        raise ValueError("The causal-memory sanity limit must not change legacy training runs")
    last_metrics = {}
    sanity_finished = False
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info, stats = ptrain_step(train_rng, train_state, batch)
        infos.append(info)
        if step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            if os.environ.get("MME_REQUIRE_FINITE") == "1":
                invalid = [name for name, value in reduced_info.items() if not np.all(np.isfinite(value))]
                if invalid:
                    raise FloatingPointError(f"Non-finite training metrics at step {step}: {invalid}")

            if (
                config.model.use_history
                and history_config.representation_type == "recurrent"
                and history_config.recurrent_memory.output_stats
            ):
                stats = jax.device_get(stats)
                if stats:
                    stats_dict = get_stats(stats)
                    pbar.write(f"Recurrent Memory Stats: {stats_dict}")

            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            pbar.write(f"Step {step}: {info_str}")
            wandb.log(reduced_info, step=step)
            last_metrics = reduced_info
            if progress is not None:
                progress.record(step + 1, reduced_info)
            infos = []

        batch = next(data_iter)

        if tentative_run and step > tentative_run_step:
            print("\n\n\n==========Tentative run completed==========\n\n\n")
            break

        sanity_finished = bool(sanity_updates and step + 1 - start_step >= sanity_updates)
        save_due = ((step + 1) % config.save_interval == 0 if progress is not None
                    else step % config.save_interval == 0 and step > start_step)
        if save_due or step == config.num_train_steps - 1 or sanity_finished:
            _checkpoints.save_state(
                checkpoint_manager,
                train_state,
                data_loader,
                step,
                full_state=config.full_state_checkpoint,
            )
        if sanity_finished:
            break

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()
    if progress is not None:
        from mme_vla_suite.shared.evaluation_audit import atomic_json
        updates = int(train_state.step)
        if sanity_finished:
            required = ("loss", "language_grad_norm", "action_expert_grad_norm", "mem_enc_norm")
            # record_dropout 1.0 (perceptual-only ablation): no record ever reaches the policy, so the Reader gets
            # no gradient by design and its norm must not be required
            records_reach_policy = float((structured_options(config) or {}).get("record_dropout", 0.0) or 0.0) < 1.0
            if is_hybrid(config):  # the hybrid's records reach the policy through the symbolic-memory Reader
                required += ("symbolic_reader_norm",)
            if (structured_options(config) or {}).get("goal_marker", False):  # and through the goal marker
                required += ("goal_marker_grad_norm",)
                if not last_metrics.get("goal_marker_grad_norm", 0) > 0:
                    raise ValueError("Sanity job: no gradient reaches the goal marker (no frontier goal cells?)")
            if (structured_options(config) or {}).get("goal_cell_loss", False):
                required += ("goal_cell_head_grad_norm", "goal_cell_loss")
                if not last_metrics.get("goal_cell_head_grad_norm", 0) > 0:
                    raise ValueError("Sanity job: no gradient reaches the goal-cell head (no frontier goal cells?)")
            if (not all(key in last_metrics and np.isfinite(last_metrics[key]) for key in required)
                    or last_metrics["language_grad_norm"] <= 0 or last_metrics["action_expert_grad_norm"] <= 0
                    or (structured_options(config).condition != "none" and last_metrics["mem_enc_norm"] <= 0)
                    or (is_hybrid(config) and records_reach_policy and last_metrics["symbolic_reader_norm"] <= 0)):
                raise ValueError("Sanity job did not establish finite loss and live language/reader gradients")
            atomic_json(Path(config.checkpoint_dir) / "sanity_training.json",
                        {"training_passed": True, "updates": updates, "checkpoint": step,
                         "note": "Training/backprop/checkpoint check only; closed-loop evaluation remains required."})
        progress.record(updates, last_metrics, status="sanity_complete" if sanity_finished else "complete")


if __name__ == "__main__":
    if os.environ.get("MME_DISTRIBUTED", "0") == "1":
        jax.distributed.initialize()
    from mme_vla_suite.training.structured_memory import configure as configure_structured_memory
    config = configure_structured_memory(_config.cli())
    from mme_vla_suite.training.structured_memory import options as structured_options
    if os.environ.get("MME_SKIP_TENTATIVE", "0") != "1" and structured_options(config) is None:
        main(config, tentative_run=True)
        time.sleep(20)
    main(config)
