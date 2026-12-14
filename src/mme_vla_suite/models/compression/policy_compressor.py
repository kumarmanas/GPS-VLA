"""Small attention building blocks (layer norm, cross-attention) used by the optional decision reader."""
from flax import nnx
import jax
import jax.numpy as jnp


class LayerNorm(nnx.Module):
    def __init__(self, width):
        self.scale = nnx.Param(jnp.ones(width))
        self.bias = nnx.Param(jnp.zeros(width))

    def __call__(self, x):
        x = x.astype(jnp.float32)
        mean = x.mean(-1, keepdims=True)
        return (x - mean) * jax.lax.rsqrt(jnp.mean((x - mean) ** 2, -1, keepdims=True) + 1e-5) * self.scale + self.bias


class Attention(nnx.Module):
    def __init__(self, width, heads, rngs, *, context_dim=None, zero_output=False):
        self.heads = heads
        self.q = nnx.Linear(width, width, rngs=rngs)
        self.k = nnx.Linear(context_dim or width, width, rngs=rngs)
        self.v = nnx.Linear(context_dim or width, width, rngs=rngs)
        if zero_output:
            self.out = nnx.Linear(width, width, rngs=rngs, kernel_init=nnx.initializers.zeros)
        else:
            self.out = nnx.Linear(width, width, rngs=rngs)

    def __call__(self, queries, context, mask=None):
        def split(x):
            return x.reshape(*x.shape[:-1], self.heads, x.shape[-1] // self.heads)
        q, k, v = split(self.q(queries)), split(self.k(context)), split(self.v(context))
        logits = jnp.einsum("...qhd,...khd->...hqk", q, k).astype(jnp.float32) / jnp.sqrt(q.shape[-1])
        if mask is not None:
            logits = jnp.where(mask[..., None, None, :], logits, -1e30)
        weights = jax.nn.softmax(logits, -1)
        if mask is not None:
            weights = weights * mask[..., None, None, :]
        values = jnp.einsum("...hqk,...khd->...qhd", weights, v).reshape(queries.shape)
        output = self.out(values)
        if mask is not None:
            output = output * jnp.any(mask, axis=-1)[..., None, None]
        return output, weights.mean(-3)
