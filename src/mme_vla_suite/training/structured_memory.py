"""pi0.5 initialization, frozen modules and learning-rate schedule of the memory policies."""

import dataclasses
import os
from pathlib import Path

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import numpy as np
import optax

from mme_vla_suite.models.config.utils import get_history_config
from openpi.shared import nnx_utils
from openpi.training.optimizer import CosineDecaySchedule


def options(config):
    """structured_memory options of the model yaml (symbolic records, schema 4), or None."""
    history = get_history_config(config.model.history_config)
    if history is None or history.get("structured_memory") is None:
        return None
    return history.structured_memory


def reader_frozen(config) -> bool:
    """True for a continuation that keeps the Reader's restored weights (scripts/train.py then zeroes its updates
    instead of using a freeze filter, which would drop the Reader from the optimizer state and break a full-state
    resume). None of the released configs freezes the Reader."""
    return False


def _lr_schedule(config):
    """The recipe's schedule: warmup over num_train_steps / 20, then cosine 5e-5 -> 1e-6 over num_train_steps.
    MME_CONST_LR=<lr> replaces it by a constant learning rate (short continuation of a saved full state)."""
    const = os.environ.get("MME_CONST_LR")
    if const:
        return CosineDecaySchedule(warmup_steps=1, peak_lr=float(const), decay_steps=config.num_train_steps,
                                   decay_lr=float(const))
    return CosineDecaySchedule(warmup_steps=max(1, config.num_train_steps // 20),
                               peak_lr=5e-5, decay_steps=config.num_train_steps, decay_lr=1e-6)


def is_hybrid(config):
    history = get_history_config(config.model.history_config)
    return history is not None and history.representation_type == "perceptual" and options(config) is not None


def backbone_gradient_norms(llm_grads):
    """Gemma expert 0 is language; the second expert uses the _1 suffix."""
    action = nnx_utils.PathRegex(r".*_1.*")
    return {"language_grad_norm": optax.global_norm(llm_grads.filter(nnx.Not(action))),
            "action_expert_grad_norm": optax.global_norm(llm_grads.filter(action))}


def merge_pretrained(source, target, new_modules=("mem_encoder",)):
    """pi0.5 base parameters into `target`; only parameters under `new_modules` (top-level module names, or
    gemma submodules for the memory cross-attention) may be absent from the source."""
    source = traverse_util.flatten_dict(source)
    target = traverse_util.flatten_dict(target)
    if set(source) - set(target):
        raise ValueError("Unexpected pretrained parameters; expected a pi0.5 base checkpoint")
    missing = set(target) - set(source)
    is_new = lambda key: key[0] in new_modules or any(str(k).startswith("mem_") for k in key)  # noqa: E731
    if not missing or not all(is_new(key) for key in missing):
        raise ValueError("Every inherited pi0.5 parameter must be restored; only the memory modules may be new: "
                         f"{sorted(k for k in missing if not is_new(k))[:5]}")
    if any(key[0] == "mem_encoder" for key in source):
        raise ValueError("Training starts from base pi0.5, not from an existing memory model")
    result = {}
    for key, expected in target.items():
        actual = source.get(key, expected)
        if actual.shape != expected.shape:
            raise ValueError(f"Pretrained shape mismatch at {key}: {actual.shape} != {expected.shape}")
        result[key] = actual.astype(expected.dtype) if actual.dtype != expected.dtype else actual
    return traverse_util.unflatten_dict(result)


@dataclasses.dataclass(frozen=True)
class StructuredWeightLoader:
    params_path: str
    new_modules: tuple[str, ...] = ("mem_encoder",)

    def load(self, params):
        from openpi.models.model import restore_params

        return merge_pretrained(restore_params(self.params_path, restore_type=np.ndarray), params, self.new_modules)


def configure_symbolic_memory(config, memory):
    """Training setup of a policy with symbolic records (schema 4): pi0.5 initialization, frozen vision encoder
    (and frozen compressor stem when the perceptual memory is present); language backbone, action expert, memory
    modules and Reader trained jointly with flow matching on all execution samples; EMA weights."""
    hybrid = is_hybrid(config)
    if not hybrid or config.model.action_horizon != 20 or not config.model.pi05:
        raise ValueError("Symbolic records are trained together with the perceptual memory: pi0.5, 20-action chunks")
    if os.environ.get("MME_CAUSAL_INDEX_MAP"):
        raise ValueError("Training samples uniformly from all execution frames; unset sample index maps")
    if config.ema_decay is None:
        raise ValueError("Evaluation uses the EMA weights; set ema_decay")
    source = Path(config.weight_loader.params_path)
    frozen = [nnx_utils.PathRegex(r"PaliGemma/img/.*")]
    return dataclasses.replace(
        config,
        weight_loader=StructuredWeightLoader(str(source), ("mem_encoder", "concept_reader")
                                             + (("goal_marker",) if bool(memory.get("goal_marker", False)) else ())
                                             + (("goal_cell_head",) if bool(memory.get("goal_cell_loss", False)) else ())),
        freeze_filter=nnx.Any(*frozen),
        lr_schedule=_lr_schedule(config),
        policy_metadata={**(config.policy_metadata or {}), "study": "gps_vla",
                         "memory_condition": "symbolic", "benchmark_eligible": True},
    )


def configure(config):
    memory = options(config)
    if memory is None:
        return config
    if int(memory.get("schema", 1)) != 4:
        raise ValueError("Only the record schema 4 (see mme_vla_suite.symbolic_memory.interface) is supported")
    return configure_symbolic_memory(config, memory)
