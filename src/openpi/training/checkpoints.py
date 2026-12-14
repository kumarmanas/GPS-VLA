from __future__ import annotations

import asyncio
import concurrent.futures as futures
import dataclasses
import logging
from typing import Protocol

from etils import epath
from flax import nnx
import jax
import orbax.checkpoint as ocp
import orbax.checkpoint.future as future

from openpi.shared import array_typing as at
import openpi.shared.normalize as _normalize
import openpi.training.data_loader as _data_loader
import openpi.training.utils as training_utils


def initialize_checkpoint_dir(
    checkpoint_dir: epath.Path | str,
    *,
    keep_period: int | None,
    keep_from_step: int | None,
    overwrite: bool,
    resume: bool,
    keep_every: int | None = None,
) -> tuple[ocp.CheckpointManager, bool]:
    checkpoint_dir = epath.Path(checkpoint_dir).resolve()

    # In a multi-host JAX job every process enters this function. Only process
    # zero may create/remove the shared directory; otherwise --overwrite can
    # race and delete another host's freshly initialized checkpoint state.
    if jax.process_index() == 0:
        if checkpoint_dir.exists():
            if overwrite:
                checkpoint_dir.rmtree()
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                logging.info(f"Wiped checkpoint directory {checkpoint_dir}")
            elif not resume:
                raise FileExistsError(
                    f"Checkpoint directory {checkpoint_dir} already exists. Use --overwrite or --resume "
                    "to indicate how to handle it."
                )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if jax.process_count() > 1:
        from jax.experimental import multihost_utils

        multihost_utils.sync_global_devices("checkpoint_dir_initialized")

    mngr = ocp.CheckpointManager(
        checkpoint_dir,
        item_handlers={
            "assets": CallbackHandler(),
            "train_state": ocp.PyTreeCheckpointHandler(),
            "training_params": ocp.PyTreeCheckpointHandler(),
            "params": ocp.PyTreeCheckpointHandler(),
        },
        options=ocp.CheckpointManagerOptions(
            max_to_keep=1,
            keep_period=None if keep_from_step is not None else keep_period,
            should_keep_fn=((lambda step: step >= keep_from_step and (keep_every is None or (step + 1) % keep_every == 0))
                            if keep_from_step is not None else None),
            create=False,
            async_options=ocp.AsyncOptions(timeout_secs=7200),
        ),
    )

    # Derive resume state after all hosts see the same shared directory.
    # A requested resume against an empty directory intentionally starts fresh.
    available_steps = tuple(mngr.all_steps())
    resuming = bool(resume and not overwrite and available_steps not in [(), (0,)])
    if resume and not resuming:
        logging.info("Checkpoint directory has no restorable checkpoint; starting fresh.")

    return mngr, resuming


def save_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int,
    *,
    full_state: bool = False,
):
    def save_assets(directory: epath.Path):
        # Save the normalization stats.
        data_config = data_loader.data_config()
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(directory / data_config.asset_id, norm_stats)

    # Keep the inference checkpoint schema unchanged. For exact resume, save
    # optimizer/step separately from both training and EMA parameter trees;
    # Orbax cannot serialize NNX Variable wrappers embedded in TrainState.
    inference_params = state.ema_params if state.ema_params is not None else state.params
    items = {
        "assets": save_assets,
        "params": {"params": inference_params},
    }
    if full_state:
        items["train_state"] = dataclasses.replace(
            state, params=nnx.State({}), ema_params=None
        )
        items["training_params"] = {"params": state.params}
    checkpoint_manager.save(step, items)


def restore_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int | None = None,
) -> training_utils.TrainState:
    del data_loader

    with at.disable_typechecking():
        inference_params = state.ema_params if state.ema_params is not None else state.params
        restored = checkpoint_manager.restore(
            step,
            items={
                "train_state": dataclasses.replace(
                    state, params=nnx.State({}), ema_params=None
                ),
                "training_params": {"params": state.params},
                "params": {"params": inference_params},
            },
        )
    return dataclasses.replace(
        restored["train_state"],
        params=restored["training_params"]["params"],
        ema_params=(
            restored["params"]["params"]
            if state.ema_params is not None
            else None
        ),
    )


def load_norm_stats(assets_dir: epath.Path | str, asset_id: str) -> dict[str, _normalize.NormStats] | None:
    norm_stats_dir = epath.Path(assets_dir) / asset_id
    norm_stats = _normalize.load(norm_stats_dir)
    logging.info(f"Loaded norm stats from {norm_stats_dir}")
    return norm_stats


class Callback(Protocol):
    def __call__(self, directory: epath.Path) -> None: ...


class CallbackHandler(ocp.AsyncCheckpointHandler):
    """A CheckpointHandler for calling an arbitrary function asynchronously. Only for saving, not for restoring."""

    def save(self, directory: epath.Path, args: CallbackSave):
        if jax.process_index() == 0:
            args.callback(directory)

    async def async_save(self, directory: epath.Path, args: CallbackSave) -> list[futures.Future]:
        return [future.CommitFutureAwaitingContractedSignals(asyncio.to_thread(self.save, directory, args))]

    def restore(self, *args, **kwargs):
        raise NotImplementedError("CallbackHandler does not support restore")


@ocp.args.register_with_handler(CallbackHandler, for_save=True)
@dataclasses.dataclass
class CallbackSave(ocp.args.CheckpointArgs):
    callback: Callback


@ocp.args.register_with_handler(CallbackHandler, for_restore=True)
class CallbackRestore(ocp.args.CheckpointArgs): ...


def _split_params(state: training_utils.TrainState) -> tuple[training_utils.TrainState, at.Params]:
    if state.ema_params is not None:
        params = state.ema_params
        train_state = dataclasses.replace(state, ema_params=None)
    else:
        params = state.params
        train_state = dataclasses.replace(state, params={})
    return train_state, params


def _merge_params(train_state: training_utils.TrainState, params: dict[str, at.Params]) -> training_utils.TrainState:
    # Revert the logic inside `_split_params`. Assumes that existence of `params` means that EMA params were used during the split.
    if train_state.params:
        return dataclasses.replace(train_state, ema_params=params["params"])
    return dataclasses.replace(train_state, params=params["params"])


def save_state_trainable_only(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int,
    trainable_filter: nnx.filterlib.Filter,
    variables_filter: nnx.filterlib.Filter,
):
    def save_assets(directory: epath.Path):
        # Save the normalization stats.
        data_config = data_loader.data_config()
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(directory / data_config.asset_id, norm_stats)

    # Split params that can be used for inference into a separate item.
    ema_params = state.ema_params
    params = state.params
    train_state = dataclasses.replace(state, ema_params=None, params=nnx.statelib.State({}))

    if ema_params is not None:
        params_to_save = ema_params
    else:
        params_to_save = params.filter(trainable_filter)

    items = {
        "assets": save_assets,
        "train_state": train_state,
        "params": {
            "params": params_to_save,
            "variables": params.filter(variables_filter),
        },
    }
    checkpoint_manager.save(step, items)


def restore_state_trainable_only(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int | None,
    trainable_filter: nnx.filterlib.Filter,
    variables_filter: nnx.filterlib.Filter,
    partial_params: at.Params,
    no_sharding: bool = False,
) -> training_utils.TrainState:
    del data_loader

    with at.disable_typechecking():
        # Split params that can be used for inference into a separate item.
        ema_params = state.ema_params
        params = state.params
        train_state = dataclasses.replace(state, ema_params=None, params=nnx.statelib.State({}))

        if no_sharding:
            import numpy as np
            from flax import traverse_util

            mesh = jax.sharding.Mesh(jax.devices(), ("x",))
            sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
            path = checkpoint_manager.directory
            step = checkpoint_manager.latest_step()
            ckpt_path = path / str(step)

            with ocp.PyTreeCheckpointer() as ckptr:
                params_path = ckpt_path / "params"
                item = ckptr.metadata(params_path)
                restored_params = ckptr.restore(
                    params_path,
                    ocp.args.PyTreeRestore(
                        item=item,
                        restore_args=jax.tree.map(
                            lambda _: ocp.ArrayRestoreArgs(sharding=sharding, restore_type=np.ndarray), item
                        ),
                    ),
                )

                flat_params = traverse_util.flatten_dict(restored_params)
                if all(kp[-1] == "value" for kp in flat_params):
                    flat_params = {kp[:-1]: v for kp, v in flat_params.items()}
                restored_params = traverse_util.unflatten_dict(flat_params)

                partial_params = jax.tree.map(lambda x: x.astype(jax.numpy.bfloat16), partial_params)
                params.replace_by_pure_dict(partial_params)  # restore the frozen params (bfloat16)
                params.replace_by_pure_dict(restored_params["params"])  # restore the trainable params
                if "variables" in restored_params:
                    params.replace_by_pure_dict(restored_params["variables"])  # restore the variables params

        else:
            trainable_params = params.filter(trainable_filter)
            variables_params = params.filter(variables_filter)
            restored = checkpoint_manager.restore(
                step,
                items={
                    "train_state": train_state,
                    "params": {"params": trainable_params, "variables": variables_params},
                },
            )
            partial_params = jax.tree.map(lambda x: x.astype(jax.numpy.bfloat16), partial_params)
            params.replace_by_pure_dict(partial_params)  # restore the frozen params (bfloat16)
            params.replace_by_pure_dict(restored["params"]["params"].to_pure_dict())  # restore the trainable params
            params.replace_by_pure_dict(restored["params"]["variables"].to_pure_dict())  # restore the variables params

    if ema_params is not None:
        return dataclasses.replace(restored["train_state"], ema_params=restored["params"]["params"], params=params)
    else:
        return dataclasses.replace(restored["train_state"], params=params)
