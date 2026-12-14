"""Goal-cell auxiliary loss: soft patch target from frontier goal records, masked cross-entropy."""
import jax.numpy as jnp
import numpy as np

from mme_vla_suite.symbolic_memory.goal_marker_test import SIDE, record
from mme_vla_suite.symbolic_memory.interface import FRONTIER, RELATION_ID
from mme_vla_suite.symbolic_memory.reader import goal_cell_loss, goal_cell_target


def ids_of(*batch):
    ids = jnp.asarray(np.stack([np.stack(records) for records in batch]))
    return ids, jnp.ones(ids.shape[:2], bool)


def test_target_is_a_distribution_over_patches_and_invalid_without_a_frontier_goal():
    ids, mask = ids_of([record(row=17, col=9), record(row=3, col=3, flags=0)],
                       [record(row=5, col=5, flags=0), record(row=9, col=9, flags=0)])
    target, valid = goal_cell_target(ids, mask, SIDE * SIDE)
    assert target.shape == (2, SIDE * SIDE)
    assert abs(float(target[0].sum()) - 1.0) < 1e-5 and bool(valid[0])
    assert float(target[1].sum()) == 0.0 and not bool(valid[1])


def test_loss_counts_valid_samples_only_and_rewards_the_right_patch():
    ids, mask = ids_of([record(row=17, col=9)], [record(row=1, col=1, flags=0)])
    target, valid = goal_cell_target(ids, mask, SIDE * SIDE)
    right = jnp.log(target[0] + 1e-9)[None].repeat(2, 0)  # logits whose softmax equals the target
    nll, stats = goal_cell_loss(right, target, valid)
    entropy = -float(jnp.sum(target[0] * jnp.log(target[0] + 1e-9)))
    assert float(nll[1]) == 0.0 and float(stats["goal_cell_valid"]) == 0.5
    assert float(stats["goal_cell_acc"]) == 1.0 and abs(float(stats["goal_cell_loss"]) - entropy) < 1e-3
    wrong = jnp.roll(right, 7, axis=-1)
    assert float(goal_cell_loss(wrong, target, valid)[1]["goal_cell_loss"]) > entropy + 5.0


def test_target_from_the_full_record_set_survives_dropping_the_frontier_goal():
    # Record dropout hides the frontier goal from the policy; with goal_cell_target_full_records the target is still
    # computed from the undropped mask (history_pi0.py), so the loss stays valid and unchanged.
    ids = jnp.asarray(np.stack([record(row=5, col=7)]))[None]  # [1, 1, 11]
    full = jnp.ones((1, 1), dtype=bool)
    dropped = jnp.zeros((1, 1), dtype=bool)
    t_full, v_full = goal_cell_target(ids, full, SIDE * SIDE)
    t_drop, v_drop = goal_cell_target(ids, dropped, SIDE * SIDE)
    assert bool(v_full[0]) and not bool(v_drop[0])
    assert float(jnp.sum(t_full)) == 1.0 and float(jnp.sum(t_drop)) == 0.0

def test_predicate_restriction_keeps_only_the_listed_goals():
    hold, ins = RELATION_ID["holding"], RELATION_ID["inserted"]
    ids, mask = ids_of([record(row=17, col=9, predicate=hold)], [record(row=17, col=9, predicate=ins)])
    _, valid = goal_cell_target(ids, mask, SIDE * SIDE, (hold, RELATION_ID["release"]))
    assert bool(valid[0]) and not bool(valid[1])
    _, both = goal_cell_target(ids, mask, SIDE * SIDE)
    assert bool(both[0]) and bool(both[1])


def test_drop_records_keeps_or_drops_whole_samples():
    import jax
    from mme_vla_suite.symbolic_memory.reader import drop_records

    mask = jnp.ones((512, 8), bool)
    kept = np.asarray(drop_records(jax.random.PRNGKey(0), mask, 0.3))
    rows = kept.all(axis=1) | (~kept).all(axis=1)
    assert rows.all()  # every sample keeps all or none of its records
    assert 0.2 < kept.all(axis=1).mean() < 0.4
    assert np.asarray(drop_records(jax.random.PRNGKey(1), mask, 1.0)).all()
    assert not np.asarray(drop_records(jax.random.PRNGKey(2), mask, 0.0)).any()
