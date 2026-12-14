"""Goal marker geometry: frontier goal records map to the front-image patch at their cell; nothing else does."""
import jax.numpy as jnp
import numpy as np

from mme_vla_suite.symbolic_memory.interface import FIELDS, FRONTIER, GRID, TYPES, SATISFIED
from mme_vla_suite.symbolic_memory.reader import goal_marker_weights

SIDE = 16  # So400m/14 at 224 px


def record(kind="goal", flags=FRONTIER, row=0, col=0, predicate=9):
    r = np.zeros(len(FIELDS), np.int32)
    r[FIELDS.index("type")] = TYPES.index(kind) + 1
    r[FIELDS.index("relation")] = predicate
    r[FIELDS.index("marks")] = flags
    r[FIELDS.index("cell_y")], r[FIELDS.index("cell_x")] = row, col
    return r


def weights(*records, mask=None):
    ids = jnp.asarray(np.stack(records)[None])
    m = jnp.ones(ids.shape[:2], bool) if mask is None else jnp.asarray([mask])
    return np.asarray(goal_marker_weights(ids, m, SIDE * SIDE))[0].reshape(len(records), SIDE, SIDE)


def test_a_frontier_goal_lands_on_the_patch_under_its_cell():
    # cell (17, 9) of 32: pixel centre (132, 68) on the 256-px image -> patch row 8, column 4 of 16
    w = weights(record(row=17, col=9))[0]
    assert abs(w.sum() - 1.0) < 1e-6
    r, c = np.unravel_index(np.argmax(w), w.shape)
    assert (r, c) == (8, 4)
    assert w[8, 4] > 0.5


def test_corner_cells_stay_on_the_grid():
    for cell, expect in ((1, 0), (GRID, SIDE - 1)):
        w = weights(record(row=cell, col=cell))[0]
        assert abs(w.sum() - 1.0) < 1e-6 and w[expect, expect] > 0.9


def test_only_valid_executable_frontier_goals_with_a_cell_are_marked():
    w = weights(record(row=10, col=10),                       # marked
                record(row=10, col=10, flags=SATISFIED),       # satisfied goal: not marked
                record(kind="belief", row=10, col=10),         # belief: not marked
                record(row=0, col=0),                          # frontier goal without a cell (e.g. a press)
                record(row=12, col=20),                        # masked out below
                mask=[True, True, True, True, False])
    assert abs(w[0].sum() - 1.0) < 1e-6
    assert np.all(w[1:] == 0)


def test_patch_order_is_row_major():
    w = weights(record(row=3, col=30))[0]                     # top-right of the image
    r, c = np.unravel_index(np.argmax(w), w.shape)
    assert r < 3 and c > SIDE - 3
