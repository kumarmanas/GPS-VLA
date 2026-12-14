from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import optax

from openpi.training import checkpoints
from openpi.training import utils


class _TinyModel(nnx.Module):
    def __init__(self):
        self.weight = nnx.Param(jnp.array([1.0, 2.0]))


class _Loader:
    class _Config:
        norm_stats = None
        asset_id = None

    def data_config(self):
        return self._Config()


def test_full_state_round_trip_with_ema(tmp_path: Path):
    model = _TinyModel()
    model_def, params = nnx.split(model)
    ema_params = jax.tree.map(lambda value: value + 2, params)
    optimizer = optax.adam(1e-3)
    state = utils.TrainState(
        step=jnp.array(11),
        params=params,
        model_def=model_def,
        tx=optimizer,
        opt_state=optimizer.init(params),
        ema_decay=0.99,
        ema_params=ema_params,
    )

    manager, resuming = checkpoints.initialize_checkpoint_dir(
        tmp_path / "checkpoint",
        keep_period=None,
        keep_from_step=None,
        overwrite=True,
        resume=False,
    )
    assert not resuming
    checkpoints.save_state(manager, state, _Loader(), 11, full_state=True)
    manager.wait_until_finished()
    restored = checkpoints.restore_state(manager, state, _Loader(), 11)
    manager.close()

    assert int(restored.step) == 11
    assert jnp.array_equal(restored.params["weight"].value, jnp.array([1.0, 2.0]))
    assert jnp.array_equal(restored.ema_params["weight"].value, jnp.array([3.0, 4.0]))
    assert jax.tree_util.tree_structure(restored.opt_state) == jax.tree_util.tree_structure(state.opt_state)
