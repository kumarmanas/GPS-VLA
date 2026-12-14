import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax
import pytest

from mme_vla_suite.models.representation.temporal import (
    SUBGOAL_EOS,
    SUBGOAL_PAD,
    SubgoalTeacher,
    TemporalMemory,
)


def test_temporal_memory_starts_as_identity_and_masks_padding():
    model = TemporalMemory(nnx.Rngs(0))
    history = jax.random.normal(jax.random.key(1), (1, 8, 1024))
    mask = jnp.asarray([[True] * 5 + [False] * 3])
    original = model(history, mask)
    assert jnp.array_equal(original[:, :5], history[:, :5])
    assert jnp.all(original[:, 5:] == 0)

    # Once the residual has learned an update, padded values still cannot
    # influence any valid token through temporal attention.
    model.output.kernel.value = jax.random.normal(jax.random.key(2), model.output.kernel.shape) * 0.001
    altered = history.at[:, 5:].set(1000)
    assert jnp.allclose(model(history, mask)[:, :5], model(altered, mask)[:, :5], atol=1e-6)


def test_teacher_ignores_padding_and_future_target_tokens():
    head = SubgoalTeacher(nnx.Rngs(3))
    memory = jnp.ones((1, 5, 1024))
    prefix = jnp.ones((1, 2, 2048))
    target = jnp.full((1, 128), SUBGOAL_PAD, dtype=jnp.int32)
    target = target.at[0, 0].set(ord("a")).at[0, 1].set(SUBGOAL_EOS)
    target_mask = jnp.arange(128)[None] < 2
    loss = head(memory, jnp.ones((1, 5), bool), prefix, jnp.ones((1, 2), bool), target, target_mask)
    future_altered = target.at[:, 2:].set(ord("z"))
    other = head(memory, jnp.ones((1, 5), bool), prefix, jnp.ones((1, 2), bool),
                 future_altered, target_mask)
    assert jnp.all(jnp.isfinite(loss))
    assert jnp.array_equal(loss, other)


def test_parallel_teacher_cannot_read_previous_target_bytes():
    head = SubgoalTeacher(nnx.Rngs(4), teacher_forcing=False)
    memory = jnp.ones((1, 5, 1024))
    prefix = jnp.ones((1, 2, 2048))
    target = jnp.full((1, 128), SUBGOAL_PAD, dtype=jnp.int32)
    target = target.at[0, 0].set(ord("a")).at[0, 1].set(SUBGOAL_EOS)
    # Score the second byte only; changing the previous gold byte must leave
    # its prediction unchanged in the direct-prediction variant.
    score_second = (jnp.arange(128)[None] == 1)
    changed_previous = target.at[0, 0].set(ord("z"))
    first = head(memory, jnp.ones((1, 5), bool), prefix, jnp.ones((1, 2), bool),
                 target, score_second)
    second = head(memory, jnp.ones((1, 5), bool), prefix, jnp.ones((1, 2), bool),
                  changed_previous, score_second)
    assert jnp.array_equal(first, second)
    logits = head.logits(memory, jnp.ones((1, 5), bool), prefix, jnp.ones((1, 2), bool))
    expected = optax.softmax_cross_entropy_with_integer_labels(logits, target)[:, 1]
    assert jnp.array_equal(first, expected)
    head.teacher_forcing = True
    with pytest.raises(ValueError, match="not free-running"):
        head.logits(memory, jnp.ones((1, 5), bool), prefix, jnp.ones((1, 2), bool))
