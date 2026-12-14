"""strip / insert round trip on a small nnx model with a real optax Adam state."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from mme_vla_suite.training.state_surgery import insert, strip


@dataclasses.dataclass(frozen=True)
class State:  # the fields of training_utils.TrainState that the surgery touches
    step: int
    params: nnx.State
    opt_state: object
    ema_params: nnx.State | None


class Old(nnx.Module):
    def __init__(self, rngs):
        self.body = nnx.Linear(3, 4, rngs=rngs)


class New(Old):
    def __init__(self, rngs):
        super().__init__(rngs)
        self.goal_marker = nnx.Embed(5, 4, embedding_init=jax.nn.initializers.zeros, rngs=rngs)


def train_state(model, tx):
    params = nnx.state(model)
    return State(step=0, params=params, opt_state=tx.init(params), ema_params=jax.tree.map(lambda x: x, params))


def test_restore_old_checkpoint_into_model_with_new_parameter():
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3))
    old = train_state(Old(nnx.Rngs(0)), tx)
    # pretend training happened: distinct weights, EMA and Adam moments
    old = dataclasses.replace(old, step=89999,
                              params=jax.tree.map(lambda x: x + 1.0, old.params),
                              ema_params=jax.tree.map(lambda x: x + 2.0, old.ema_params),
                              opt_state=jax.tree.map(lambda x: x + 3.0 if jnp.issubdtype(x.dtype, jnp.floating) else x,
                                                     old.opt_state))
    fresh = train_state(New(nnx.Rngs(1)), tx)
    template = strip(fresh, (r"goal_marker/.*",))
    # the stripped template has the old checkpoint's structure (what a full-state restore needs)
    assert jax.tree.structure(template.params) == jax.tree.structure(old.params)
    assert jax.tree.structure(template.opt_state) == jax.tree.structure(old.opt_state)
    restored = dataclasses.replace(template, step=old.step, params=old.params, ema_params=old.ema_params,
                                   opt_state=old.opt_state)
    merged = insert(restored, fresh, (r"goal_marker/.*",))
    assert jax.tree.structure(merged.params) == jax.tree.structure(fresh.params)
    assert jax.tree.structure(merged.opt_state) == jax.tree.structure(fresh.opt_state)
    assert merged.step == 89999
    np.testing.assert_array_equal(merged.params["body"]["kernel"].value, old.params["body"]["kernel"].value)
    np.testing.assert_array_equal(merged.ema_params["body"]["kernel"].value, old.ema_params["body"]["kernel"].value)
    assert np.all(merged.params["goal_marker"]["embedding"].value == 0)
    assert np.all(merged.ema_params["goal_marker"]["embedding"].value == 0)
    adam = merged.opt_state[1][0]
    np.testing.assert_array_equal(adam.mu["body"]["kernel"].value, old.opt_state[1][0].mu["body"]["kernel"].value)
    assert np.all(adam.mu["goal_marker"]["embedding"].value == 0) and np.all(adam.nu["goal_marker"]["embedding"].value == 0)
    # and the merged state trains: one Adam step moves the new parameter off zero
    grads = jax.tree.map(jnp.ones_like, merged.params)
    updates, _ = tx.update(grads, merged.opt_state, merged.params)
    assert np.any(updates["goal_marker"]["embedding"].value != 0)
