"""Temporal memory block and training-only grounded-subgoal decoder."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax


SUBGOAL_EOS = 256
SUBGOAL_BOS = 257
SUBGOAL_PAD = 258
SUBGOAL_VOCAB = 259
SUBGOAL_LENGTH = 128


class MaskedAttention(nnx.Module):
    def __init__(self, width: int, heads: int, rngs: nnx.Rngs):
        if width % heads:
            raise ValueError("Attention width must be divisible by head count")
        self.heads = heads
        self.q = nnx.Linear(width, width, rngs=rngs)
        self.k = nnx.Linear(width, width, rngs=rngs)
        self.v = nnx.Linear(width, width, rngs=rngs)
        self.out = nnx.Linear(width, width, rngs=rngs)

    def __call__(self, queries, context, context_mask, *, causal=False):
        batch, length, width = queries.shape
        heads = self.heads
        q = self.q(queries).reshape(batch, length, heads, width // heads)
        k = self.k(context).reshape(batch, context.shape[1], heads, width // heads)
        v = self.v(context).reshape(batch, context.shape[1], heads, width // heads)
        scores = jnp.einsum("bqhd,bkhd->bhqk", q, k).astype(jnp.float32) * (width // heads) ** -0.5
        valid = context_mask[:, None, None, :]
        if causal:
            valid = valid & (jnp.arange(context.shape[1])[None, None, None, :] <=
                             jnp.arange(length)[None, None, :, None])
        scores = jnp.where(valid, scores, -1e30)
        weights = jax.nn.softmax(scores, axis=-1)
        weights = jnp.where(valid, weights, 0.0)
        attended = jnp.einsum("bhqk,bkhd->bqhd", weights.astype(v.dtype), v)
        return self.out(attended.reshape(batch, length, width))


class TemporalBlock(nnx.Module):
    def __init__(self, width: int, heads: int, rngs: nnx.Rngs):
        self.norm_attention = nnx.LayerNorm(width, rngs=rngs)
        self.attention = MaskedAttention(width, heads, rngs)
        self.norm_mlp = nnx.LayerNorm(width, rngs=rngs)
        self.mlp_in = nnx.Linear(width, 4 * width, rngs=rngs)
        self.mlp_out = nnx.Linear(4 * width, width, rngs=rngs)

    def __call__(self, tokens, mask):
        tokens = tokens + self.attention(self.norm_attention(tokens),
                                         self.norm_attention(tokens), mask)
        tokens = tokens + self.mlp_out(jax.nn.gelu(self.mlp_in(self.norm_mlp(tokens))))
        return jnp.where(mask[..., None], tokens, 0.0)


class TemporalMemory(nnx.Module):
    """All observed frames interact while retaining the 512 output positions of the perceptual memory."""

    def __init__(self, rngs: nnx.Rngs, width: int = 512, output_width: int = 1024):
        self.input = nnx.Linear(output_width, width, rngs=rngs)
        self.blocks = [TemporalBlock(width, 8, rngs) for _ in range(2)]
        self.output = nnx.Linear(width, output_width, rngs=rngs,
                                 kernel_init=nnx.initializers.zeros)

    def __call__(self, original, mask):
        tokens = jnp.where(mask[..., None], self.input(original), 0.0)
        for block in self.blocks:
            tokens = block(tokens, mask)
        return jnp.where(mask[..., None], original + self.output(tokens), 0.0)


class DecoderBlock(nnx.Module):
    def __init__(self, rngs: nnx.Rngs, width: int = 256):
        self.self_norm = nnx.LayerNorm(width, rngs=rngs)
        self.self_attention = MaskedAttention(width, 4, rngs)
        self.cross_norm = nnx.LayerNorm(width, rngs=rngs)
        self.cross_attention = MaskedAttention(width, 4, rngs)
        self.mlp_norm = nnx.LayerNorm(width, rngs=rngs)
        self.mlp_in = nnx.Linear(width, 4 * width, rngs=rngs)
        self.mlp_out = nnx.Linear(4 * width, width, rngs=rngs)

    def __call__(self, tokens, context, context_mask):
        normalized = self.self_norm(tokens)
        tokens = tokens + self.self_attention(normalized, normalized,
                                               jnp.ones(tokens.shape[:2], dtype=jnp.bool_), causal=True)
        tokens = tokens + self.cross_attention(self.cross_norm(tokens), context, context_mask)
        return tokens + self.mlp_out(jax.nn.gelu(self.mlp_in(self.mlp_norm(tokens))))


class SubgoalTeacher(nnx.Module):
    """Auxiliary target decoder. It is never called from action inference."""

    def __init__(self, rngs: nnx.Rngs, memory_width: int = 1024, prefix_width: int = 2048,
                 teacher_forcing: bool = True):
        self.teacher_forcing = teacher_forcing
        self.memory_projection = nnx.Linear(memory_width, 256, rngs=rngs)
        self.prefix_projection = nnx.Linear(prefix_width, 256, rngs=rngs)
        self.embedding = nnx.Embed(SUBGOAL_VOCAB, 256, rngs=rngs)
        self.position = nnx.Param(jax.random.normal(rngs.params(), (SUBGOAL_LENGTH, 256)) * 0.02)
        self.blocks = [DecoderBlock(rngs) for _ in range(2)]
        self.output = nnx.Linear(256, SUBGOAL_VOCAB, rngs=rngs)

    def logits(self, memory, memory_mask, prefix, prefix_mask, targets=None):
        """Expose predictions for diagnostics, without gold inputs in parallel mode."""
        context = jnp.concatenate([self.memory_projection(memory), self.prefix_projection(prefix)], axis=1)
        context_mask = jnp.concatenate([memory_mask, prefix_mask], axis=1)
        if self.teacher_forcing:
            if targets is None:
                raise ValueError("Teacher-forced logits require targets; not free-running predictions")
            shifted = jnp.concatenate([
                jnp.full_like(targets[:, :1], SUBGOAL_BOS), targets[:, :-1]
            ], axis=1)
        else:
            shifted = jnp.full((memory.shape[0], SUBGOAL_LENGTH), SUBGOAL_BOS, dtype=jnp.int32)
        tokens = self.embedding(shifted) + self.position[None]
        for block in self.blocks:
            tokens = block(tokens, context, context_mask)
        return self.output(tokens)

    def __call__(self, memory, memory_mask, prefix, prefix_mask, targets, target_mask):
        if targets.shape[-1] != SUBGOAL_LENGTH:
            raise ValueError("Grounded subgoal targets must have fixed length 128")
        ce = optax.softmax_cross_entropy_with_integer_labels(
            self.logits(memory, memory_mask, prefix, prefix_mask, targets), targets)
        weights = target_mask.astype(ce.dtype)
        return (ce * weights).sum(axis=1) / jnp.maximum(weights.sum(axis=1), 1.0)
