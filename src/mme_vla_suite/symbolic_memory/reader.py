"""The Reader: one prefix token per memory record, and entity-identifier augmentation for training.

Each of the eleven fields has its own 256-d embedding table; the embeddings are summed and layer-normalized
into one vector per record. Two pre-normalized Transformer blocks (4 heads, feed-forward width 1024, GELU)
relate the valid records; no position embeddings (records form a set). Output normalization and a linear
projection give one 2048-d token per record, scaled by sqrt(2048), for the pi0.5 prefix.

Gemma scales its (small) token embeddings by sqrt(width); the output projection here starts with per-dimension
output RMS ~1 after that scaling (std = OUTPUT_INIT_STD), and training logs the memory-token and language-token
RMS (`symbolic_token_rms`, `symbolic_text_rms`) so the two can be compared.
"""

import functools
import math

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from mme_vla_suite.symbolic_memory.interface import FIELD_SIZES, FIELDS, MAX_ENTITIES, TARGET, ENTITY

PATCHES = 16 * 16  # SigLIP-So400m/14 patch grid of the 224 x 224 front image (output size of the goal-cell head)

WIDTH, DEPTH, HEADS, MLP = 256, 2, 4, 1024


@functools.cache
def _normal(std):  # one initializer object per std: nnx.Linear keeps it in the static graph, which jit compares
    return nnx.initializers.normal(std)


class _Block(nnx.Module):
    def __init__(self, width, heads, mlp, rngs):
        self.norm1 = nnx.LayerNorm(width, rngs=rngs)
        self.attn = nnx.MultiHeadAttention(heads, width, decode=False, rngs=rngs)
        self.norm2 = nnx.LayerNorm(width, rngs=rngs)
        self.fc1 = nnx.Linear(width, mlp, rngs=rngs)
        self.fc2 = nnx.Linear(mlp, width, rngs=rngs)

    def __call__(self, x, mask):
        pair = mask[:, None, :, None] & mask[:, None, None, :]
        x = x + self.attn(self.norm1(x), mask=pair)
        return x + self.fc2(jax.nn.gelu(self.fc1(self.norm2(x))))


class ConceptMemoryReader(nnx.Module):
    def __init__(self, output_width: int, *, rngs: nnx.Rngs, width: int = WIDTH, depth: int = DEPTH,
                 heads: int = HEADS, mlp: int = MLP):
        self.tables = [nnx.Embed(size, width, rngs=rngs) for size in FIELD_SIZES]
        self.embed_norm = nnx.LayerNorm(width, rngs=rngs)
        self.blocks = [_Block(width, heads, mlp, rngs) for _ in range(depth)]
        self.out_norm = nnx.LayerNorm(width, rngs=rngs)
        self.scale = math.sqrt(output_width)
        std = 1.0 / (math.sqrt(width) * self.scale)  # OUTPUT_INIT_STD: per-dimension token RMS ~1 at init
        self.out = nnx.Linear(width, output_width, kernel_init=_normal(std), rngs=rngs)

    def __call__(self, ids: jax.Array, mask: jax.Array) -> tuple[jax.Array, jax.Array]:
        """ids [B, R, 11] int32, mask [B, R] bool -> tokens [B, R, output_width], mask."""
        x = sum(table(ids[..., k]) for k, table in enumerate(self.tables))
        x = self.embed_norm(x)
        for block in self.blocks:
            x = block(x, mask)
        tokens = self.out(self.out_norm(x)) * self.scale
        return jnp.where(mask[..., None], tokens, 0), mask


def permute_entities(rng: jax.Array, ids: jax.Array) -> jax.Array:
    """A uniformly sampled bijection of entity slots 1..MAX_ENTITIES per sample, applied to entity and target
    alike; slot 0 (unspecified) is fixed. Renames entities, not record positions."""
    batch = ids.shape[0]
    perm = jnp.argsort(jax.random.uniform(rng, (batch, MAX_ENTITIES)), axis=-1) + 1
    table = jnp.concatenate([jnp.zeros((batch, 1), perm.dtype), perm], axis=-1).astype(ids.dtype)
    rename = lambda field: jnp.take_along_axis(table, ids[..., field], axis=-1)  # noqa: E731
    return ids.at[..., ENTITY].set(rename(ENTITY)).at[..., TARGET].set(rename(TARGET))


def goal_marker_weights(ids: jax.Array, mask: jax.Array, num_patches: int) -> jax.Array:
    """Where each executable-frontier goal record points on the front image's patch grid (goal marker).

    ids [B, R, 11], mask [B, R] -> [B, R, num_patches] float32: bilinear weights of the record's cell centre over the
    sqrt(num_patches) x sqrt(num_patches) patch grid (row-major, as the vision encoder flattens it), summing to 1
    for a valid frontier goal with a cell and 0 for every other record. Writer cells are 1-based on a GRID x GRID
    grid of the IMAGE_SIZE front image; the policy sees the same image resized, so relative positions carry over.
    """
    from mme_vla_suite.symbolic_memory.interface import FIELDS, FRONTIER, GRID, TYPES

    side = int(round(num_patches ** 0.5))
    if side * side != num_patches:
        raise ValueError(f"{num_patches} image tokens do not form a square patch grid")
    kind, flags = ids[..., FIELDS.index("type")], ids[..., FIELDS.index("marks")]
    row, col = ids[..., FIELDS.index("cell_y")], ids[..., FIELDS.index("cell_x")]
    goal = mask & (kind == TYPES.index("goal") + 1) & ((flags & FRONTIER) != 0) & (row > 0) & (col > 0)

    def axis(cell):
        u = (cell.astype(jnp.float32) - 0.5) / GRID * side - 0.5  # cell centre in patch-centre coordinates
        u = jnp.clip(u, 0.0, side - 1.0)
        return jnp.maximum(0.0, 1.0 - jnp.abs(u[..., None] - jnp.arange(side, dtype=jnp.float32)))

    weights = axis(row)[..., :, None] * axis(col)[..., None, :]  # [B, R, side, side]
    return weights.reshape(*weights.shape[:2], num_patches) * goal[..., None].astype(jnp.float32)


def goal_cell_target(ids: jax.Array, mask: jax.Array, num_patches: int, predicates: tuple[int, ...] = ()):
    """Soft target over the front-image patches for the goal-cell auxiliary loss: the bilinear weights of every
    executable-frontier goal record (goal_marker_weights) summed over records and normalized. Returns the target
    [B, patches] and a validity flag [B] (False when the frame holds no frontier goal with a cell). With
    `predicates` (predicate ids), only goals of those predicates count, e.g. the pick/place goals ("holding",
    "release") of the record-dependent tasks and not the insertion, milestone or region goals of the motion tasks."""
    if predicates:
        pred = ids[..., FIELDS.index("relation")]
        mask = mask & jnp.isin(pred, jnp.asarray(predicates))
    weights = jnp.sum(goal_marker_weights(ids, mask, num_patches), axis=1)  # [B, patches]
    total = jnp.sum(weights, axis=-1)
    return weights / jnp.maximum(total, 1e-6)[..., None], total > 1e-6


def goal_cell_loss(logits: jax.Array, target: jax.Array, valid: jax.Array):
    """Cross-entropy between the head's patch logits [B, patches] and the soft target, on valid samples only
    (zero elsewhere). Also returns the mean loss over valid samples, the fraction of valid samples and the
    accuracy of the arg-max patch against the target's arg-max patch."""
    logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    nll = -jnp.sum(target * logp, axis=-1) * valid.astype(jnp.float32)
    n = jnp.maximum(jnp.sum(valid), 1)
    hit = (jnp.argmax(logits, axis=-1) == jnp.argmax(target, axis=-1)) & valid
    return nll, {"goal_cell_loss": jnp.sum(nll) / n, "goal_cell_acc": jnp.sum(hit) / n,
                 "goal_cell_valid": jnp.mean(valid.astype(jnp.float32))}


def drop_records(rng: jax.Array, mask: jax.Array, keep_prob) -> jax.Array:
    """Per-sample record dropout for training-only ("privileged") records: each sample keeps ALL of its records with
    probability `keep_prob` and loses all of them otherwise, so the policy learns to act from the rest of its inputs
    when no record is present. mask [B, R] -> [B, R]."""
    keep = jax.random.bernoulli(rng, jnp.asarray(keep_prob, jnp.float32), (mask.shape[0],))
    return mask & keep[:, None]
