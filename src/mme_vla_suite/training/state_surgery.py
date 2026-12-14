"""Full-state resume of a checkpoint that predates newly added parameters.

A full-state checkpoint (weights, EMA weights, Adam moments, step) restores only into a template of identical
structure. To continue such a checkpoint with a model that has extra parameters, restore into the template without
them (`strip`), then put them back from the freshly initialized state (`insert`): their weights, EMA weights and
Adam moments keep their initial values (zero-initialized parameters and zero moments), every other leaf is the
restored one, and the result has exactly the fresh state's tree structure (so the jitted step's shardings apply).
"""

from __future__ import annotations

import dataclasses
import re

import jax
from flax import nnx

from openpi.shared import nnx_utils


def _map_states(tree, fn):
    """Apply `fn` to every nnx.State inside an optimizer-state tree (tuples, NamedTuples, lists, dicts)."""
    if isinstance(tree, nnx.State):
        return fn(tree)
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
        return type(tree)(*(_map_states(x, fn) for x in tree))
    if isinstance(tree, (tuple, list)):
        return type(tree)(_map_states(x, fn) for x in tree)
    if isinstance(tree, dict):
        return {k: _map_states(v, fn) for k, v in tree.items()}
    return tree


def _zip_states(restored, fresh, fn):
    if isinstance(fresh, nnx.State):
        return fn(restored, fresh)
    if isinstance(fresh, tuple) and hasattr(fresh, "_fields"):
        return type(fresh)(*(_zip_states(r, f, fn) for r, f in zip(restored, fresh, strict=True)))
    if isinstance(fresh, (tuple, list)):
        return type(fresh)(_zip_states(r, f, fn) for r, f in zip(restored, fresh, strict=True))
    if isinstance(fresh, dict):
        return {k: _zip_states(restored[k], v, fn) for k, v in fresh.items()}
    return restored


def strip(state, patterns: tuple[str, ...]):
    """The train state without the parameters (and their optimizer moments) whose path matches `patterns`."""
    keep = nnx.Not(nnx.Any(*(nnx_utils.PathRegex(p) for p in patterns)))
    drop = lambda s: s.filter(keep)  # noqa: E731
    return dataclasses.replace(
        state, params=drop(state.params), opt_state=_map_states(state.opt_state, drop),
        ema_params=None if state.ema_params is None else drop(state.ema_params))


def insert(restored, fresh, patterns: tuple[str, ...]):
    """`restored` (a stripped train state) completed with the matching parameters of `fresh`, in `fresh`'s structure."""
    compiled = [re.compile(p) for p in patterns]

    def merge(r: nnx.State, f: nnx.State) -> nnx.State:
        from flax import traverse_util

        out = jax.tree.map(lambda x: x, f)  # a new State with fresh's structure; leaves are replaced below
        pure = r.to_pure_dict()
        out.replace_by_pure_dict(pure)
        have = set(traverse_util.flatten_dict(pure))
        for path in traverse_util.flatten_dict(f.to_pure_dict()):
            joined = "/".join(str(p) for p in path)
            if path not in have and not any(c.fullmatch(joined) for c in compiled):
                raise ValueError(f"{joined} is neither restored nor a new parameter")
        return out

    return dataclasses.replace(
        restored, params=merge(restored.params, fresh.params),
        opt_state=_zip_states(restored.opt_state, fresh.opt_state, merge),
        ema_params=None if fresh.ema_params is None else merge(restored.ema_params, fresh.ema_params))


def checkpoint_has(params_dir, name: str) -> bool:
    """Whether a saved params item contains a parameter whose path includes `name`."""
    import orbax.checkpoint as ocp
    from flax import traverse_util

    with ocp.PyTreeCheckpointer() as checkpointer:
        metadata = checkpointer.metadata(params_dir)
    tree = metadata.tree if hasattr(metadata, "tree") else metadata
    return any(name in key for key in traverse_util.flatten_dict(dict(tree), sep="/"))
