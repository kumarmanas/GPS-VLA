from flax import nnx
import jax
import jax.numpy as jnp
import pytest

from mme_vla_suite.models.representation.percep_mem import PerceptualMemory


class _Config(dict):
    __getattr__ = dict.__getitem__


def _test_config():
    return _Config(
        budget=8,
        use_pos_emb=True,
        use_state_emb=False,
        memory_token_dim=32,
        perceptual_memory=_Config(
            type="learned_compression",
            task_conditioning=_Config(
                enabled=True,
                hidden_dim=8,
                temperature=4.0,
                stop_gradient_context=True,
            ),
        ),
        memory_feature=_Config(
            img=_Config(input_dim=16),
            pos=_Config(input_dim=6, hidden_dim=6),
            state=_Config(input_dim=2, hidden_dim=4),
        ),
    )


def test_task_calibration_backward_is_finite_for_zero_padded_history():
    model = PerceptualMemory(_test_config(), nnx.Rngs(0), task_input_dim=12)
    image = jnp.ones((2, 8, 16)).at[:, 0].set(0)
    position = jnp.ones((2, 8, 6)).at[:, 0].set(0)
    state = jnp.zeros((2, 8, 2))
    task_tokens = jnp.ones((2, 3, 12))
    task_mask = jnp.array([[True, True, False], [True, False, False]])

    def loss_fn(module):
        memory, _, _ = module(
            image,
            position,
            state,
            task_tokens=task_tokens,
            task_mask=task_mask,
        )
        return jnp.mean(jnp.square(memory))

    gradients = nnx.grad(loss_fn)(model)
    gradient_leaves = jax.tree_util.tree_leaves(gradients)

    assert gradient_leaves
    assert all(bool(jnp.all(jnp.isfinite(getattr(leaf, "value", leaf)))) for leaf in gradient_leaves)


def test_decision_reader_is_zero_initialized_and_keeps_detailed_memory():
    reader_config = _test_config()
    reader_config["perceptual_memory"]["decision_reader"] = _Config(enabled=True, tokens=2, depth=1, heads=4)
    model = PerceptualMemory(reader_config, nnx.Rngs(5), task_input_dim=12)
    image = jnp.ones((2, 8, 16))
    position = jnp.ones((2, 8, 6))
    state = jnp.zeros((2, 8, 2))
    task = jnp.ones((2, 3, 12))
    task_mask = jnp.ones((2, 3), dtype=bool)
    history_mask = jnp.ones((2, 8), dtype=bool)
    model.use_decision_reader = False
    baseline_output, _, _ = model(
        image,
        position,
        state,
        task_tokens=task,
        task_mask=task_mask,
    )
    model.use_decision_reader = True
    output, _, _ = model(
        image,
        position,
        state,
        task_tokens=task,
        task_mask=task_mask,
        decision_tokens=task,
        decision_mask=task_mask,
        current_state=jnp.zeros((2, 8)),
        history_mask=history_mask,
    )
    assert output.shape == (2, 8, 32)
    assert jnp.array_equal(output, baseline_output)

    def loss_fn(module):
        values, _, _ = module(
            image,
            position,
            state,
            task_tokens=task,
            task_mask=task_mask,
            decision_tokens=task,
            decision_mask=task_mask,
            current_state=jnp.zeros((2, 8)),
            history_mask=history_mask,
        )
        return jnp.square(values - 1).mean()

    gradients = nnx.grad(loss_fn)(model)
    assert jnp.linalg.norm(gradients.reader_to_history.out.kernel.value) > 0


def test_subgoal_alignment_is_finite_and_trains_projection():
    config = _test_config()
    config["perceptual_memory"]["auxiliary_subgoal"] = _Config(enabled=True, weight=0.1)
    model = PerceptualMemory(config, nnx.Rngs(9), task_input_dim=12)
    memory = jnp.ones((2, 8, 32))
    memory_mask = jnp.array(
        [
            [True] * 8,
            [False, False, True, True, True, True, True, True],
        ]
    )
    target = jnp.arange(96, dtype=jnp.float32).reshape(2, 4, 12)
    target_mask = jnp.array(
        [
            [True, True, False, False],
            [True, True, True, False],
        ]
    )

    def loss_fn(module):
        return module.subgoal_alignment_loss(memory, memory_mask, target, target_mask).mean()

    loss = loss_fn(model)
    gradients = nnx.grad(loss_fn)(model)
    assert jnp.isfinite(loss)
    assert jnp.linalg.norm(gradients.subgoal_projection.kernel.value) > 0


def _shared_reader_config(supervised):
    config = _test_config()
    config.perceptual_memory["decision_reader"] = _Config(
        enabled=True, tokens=2, depth=1, heads=4, report_statistics=True)
    config.perceptual_memory["temporal_memory"] = _Config(
        enabled=False, subgoal_supervision=supervised,
        teacher_context="reader" if supervised else "full_prefix", teacher_forcing=False)
    return config


def test_reader_interventions_leave_raw_memory_and_default_path_unchanged():
    model = PerceptualMemory(_shared_reader_config(True), nnx.Rngs(21), task_input_dim=12)
    model.reader_to_history.out.kernel.value = jax.random.normal(
        jax.random.key(22), model.reader_to_history.out.kernel.shape) * 0.02
    image = jax.random.normal(jax.random.key(23), (1, 8, 16))
    position = jnp.ones((1, 8, 6))
    state = jnp.zeros((1, 8, 2))
    prefix = jnp.ones((1, 3, 12))
    mask = jnp.ones((1, 8), bool)
    kwargs = dict(task_tokens=prefix, task_mask=jnp.ones((1, 3), bool), decision_tokens=prefix,
                  decision_mask=jnp.ones((1, 3), bool), current_state=jnp.zeros((1, 2)), history_mask=mask)

    def encode(**extra):
        return model(image, position, state, **kwargs, **extra)

    normal, _, _ = encode()
    explicit, _, _ = encode(reader_scale=1.0)
    assert jnp.array_equal(normal, explicit)
    disabled, _, _ = encode(reader_scale=0.0)
    amplified, _, _ = encode(reader_scale=4.0)
    assert jnp.allclose(amplified - disabled, 4 * (normal - disabled), atol=1e-5)
    donor = (image * -5, position, state, mask)
    corrupt, _, corrupt_stats = encode(reader_history=donor)
    donor_disabled, _, _ = encode(reader_history=donor, reader_scale=0.0)
    assert jnp.array_equal(donor_disabled, disabled)
    assert not jnp.allclose(corrupt, normal)
    self_donor, _, self_stats = encode(reader_history=(image, position, state, mask))
    assert jnp.array_equal(self_donor, normal)
    assert not jnp.allclose(corrupt_stats["subgoal_reader_tokens"], self_stats["subgoal_reader_tokens"])
    # Removing the reader entirely must equal scale zero, not a new baseline.
    model.use_decision_reader = False
    base, _, _ = encode()
    assert jnp.array_equal(base, disabled)


def test_supervised_reader_shares_initialization_and_has_no_teacher_bypass():
    control = PerceptualMemory(_shared_reader_config(False), nnx.Rngs(7), task_input_dim=12)
    supervised = PerceptualMemory(_shared_reader_config(True), nnx.Rngs(7), task_input_dim=12)
    control_reader = nnx.state(control, nnx.Param).to_pure_dict()
    supervised_reader = nnx.state(supervised, nnx.Param).to_pure_dict()
    for key in control_reader:
        if key.startswith("reader_"):
            for a, b in zip(jax.tree_util.tree_leaves(control_reader[key]),
                            jax.tree_util.tree_leaves(supervised_reader[key]), strict=True):
                assert jnp.array_equal(a, b)

    memory = jnp.ones((1, 8, 32))
    prefix = jnp.ones((1, 3, 12))
    reader = jax.random.normal(jax.random.key(8), (1, 2, 32))
    targets = jnp.full((1, 128), 256, jnp.int32)
    target_mask = jnp.arange(128)[None] < 3

    def loss(m, p, r):
        return supervised.grounded_subgoal_loss(
            m, jnp.ones((1, 8), bool), p, jnp.ones((1, 3), bool), targets, target_mask,
            reader_tokens=r, reader_mask=jnp.ones((1, 2), bool)).mean()

    memory_grad, prefix_grad, reader_grad = jax.grad(loss, argnums=(0, 1, 2))(memory, prefix, reader)
    assert jnp.all(memory_grad == 0)
    assert jnp.all(prefix_grad == 0)
    assert jnp.linalg.norm(reader_grad) > 0
    with pytest.raises(ValueError, match="latent tokens"):
        supervised.grounded_subgoal_loss(memory, jnp.ones((1, 8), bool), prefix,
                                         jnp.ones((1, 3), bool), targets, target_mask)


def test_reader_supervision_trains_the_action_reader_and_respects_history_mask():
    model = PerceptualMemory(_shared_reader_config(True), nnx.Rngs(10), task_input_dim=12)
    image = jax.random.normal(jax.random.key(11), (1, 8, 16))
    position = jnp.ones((1, 8, 6))
    state = jnp.zeros((1, 8, 2))
    prefix = jnp.ones((1, 3, 12))
    prefix_mask = jnp.ones((1, 3), bool)
    mask = jnp.array([[True] * 5 + [False] * 3])

    def encode(module, visual):
        return module(visual, position, state, task_tokens=prefix, task_mask=prefix_mask,
                      decision_tokens=prefix, decision_mask=prefix_mask,
                      current_state=jnp.zeros((1, 2)), history_mask=mask)

    output, _, stats = encode(model, image)
    altered_output, _, altered_stats = encode(model, image.at[:, 5:].set(1000))
    assert output.shape == (1, 8, 32)
    assert stats["reader_delta_rms"] == 0
    assert jnp.array_equal(output[:, :5], altered_output[:, :5])
    assert jnp.allclose(stats["subgoal_reader_tokens"], altered_stats["subgoal_reader_tokens"])

    def teacher_loss(module):
        encoded, _, aux = encode(module, image)
        return module.grounded_subgoal_loss(
            encoded, mask, prefix, prefix_mask, jnp.full((1, 128), 256, jnp.int32),
            jnp.arange(128)[None] < 3, reader_tokens=aux["subgoal_reader_tokens"],
            reader_mask=aux["subgoal_reader_mask"]).mean()

    grads = nnx.grad(teacher_loss)(model)
    assert jnp.linalg.norm(grads.reader_history[0].v.kernel.value) > 0
    assert jnp.linalg.norm(grads.reader_queries.value) > 0
    assert all(jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(grads))

    # After the zero-output projection starts learning, action gradients also
    # reach the same reader parameters supervised by the auxiliary head.
    model.reader_to_history.out.kernel.value = jnp.eye(32) * 0.01
    action_grads = nnx.grad(lambda module: jnp.square(encode(module, image)[0][:, :5] - 1).mean())(model)
    assert jnp.linalg.norm(action_grads.reader_history[0].v.kernel.value) > 0
