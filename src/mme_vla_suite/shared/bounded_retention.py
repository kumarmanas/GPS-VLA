"""Causal, fixed-capacity frame retention for the four-token frame compressor.

Coverage is deliberately independent of image content.  It is the control for
subsequent learned evidence retention, not a delayed-utility method by itself.
"""

import jax.numpy as jnp
import numpy as np

from openpi.shared import image_tools

from mme_vla_suite.shared.data_utils import pool_tokens_to_size
from mme_vla_suite.shared.mem_buffer import MemoryBuffer
from mme_vla_suite.shared.posemb_3d import PosEmb3D


_COVERAGE_CACHE: dict[int, list[tuple[int, ...]]] = {}


def advance_coverage(previous: tuple[int, ...], step_idx: int, capacity: int) -> tuple[int, ...]:
    """One chronological write; the deployed buffer stores only this result."""
    if capacity < 2:
        raise ValueError("Coverage capacity must be at least two frames.")
    if step_idx != (previous[-1] + 1 if previous else 0):
        raise ValueError("Coverage writes must be consecutive.")
    kept = [*previous, step_idx]
    if len(kept) > capacity:
        victim = min(
            range(1, len(kept) - 1),
            key=lambda i: (kept[i + 1] - kept[i - 1], kept[i]),
        )
        kept.pop(victim)
    return tuple(kept)


def coverage_indices(step_idx: int, capacity: int = 128) -> tuple[int, ...]:
    """Random-access training schedule, replayed causally from episode start."""
    if capacity < 2:
        raise ValueError("Coverage capacity must be at least two frames.")
    if step_idx < 0:
        return ()
    schedules = _COVERAGE_CACHE.setdefault(capacity, [])
    for frame_idx in range(len(schedules), step_idx + 1):
        schedules.append(advance_coverage(schedules[-1] if schedules else (), frame_idx, capacity))
    return schedules[step_idx]


class BoundedCoverageBuffer:
    """Keep only compressed frame tokens; never archive pixels or patch grids."""

    def __init__(
        self,
        *,
        num_views: int,
        img_emb_dim: int,
        pos_emb_dim: int,
        state_emb_dim: int,
        capacity: int,
        tokens_per_image: int,
        vision_enc_fn,
        learned_compress_fn,
    ):
        if capacity * tokens_per_image * num_views != 512:
            raise ValueError("Bounded coverage currently requires exactly 512 tokens.")
        self.num_views = num_views
        self.capacity = capacity
        self.tokens_per_image = tokens_per_image
        self.vision_enc = vision_enc_fn
        self.learned_compress_fn = learned_compress_fn
        posemb = PosEmb3D(dim=pos_emb_dim)
        self._temporal_omega = posemb.temporal_omega
        self._spatial_pe = posemb.spatial_pe8x8
        self._packer = MemoryBuffer(
            num_views=num_views,
            img_emb_dim=img_emb_dim,
            pos_emb_dim=pos_emb_dim,
            state_emb_dim=state_emb_dim,
        )
        self._history_feats: dict[int, dict[str, np.ndarray]] = {}
        self._last_step = -1
        self._selected: tuple[int, ...] = ()

    def add_buffer(self, images, states, step_idx_list: list[int]):
        if len(images) != len(step_idx_list) or len(states) != len(step_idx_list):
            raise ValueError("Image, state and timestamp counts disagree.")
        for image, step_idx in zip(images, step_idx_list, strict=True):
            if step_idx != self._last_step + 1:
                raise ValueError("Bounded memory must receive consecutive frames from episode start.")
            if image.shape[0] != self.num_views:
                raise ValueError("Unexpected camera-view count.")
            # Match MemoryBuffer/the dataset builder exactly. Moving division to
            # JAX changes a few fp32 input bits, which bf16 vision can amplify.
            normalized = jnp.asarray(np.asarray(image, dtype=np.float32) / 255.0 * 2.0 - 1.0)
            resized = image_tools.resize_with_pad(normalized, 224, 224)
            # The frame compressor was trained on pooled 8x8 SigLIP tokens.
            # vision_encode returns the original 16x16 (256-token) grid.
            patches = np.asarray(pool_tokens_to_size(self.vision_enc(resized[None, ...]), 64))[0]
            phase = step_idx * self._temporal_omega
            clock = jnp.concatenate((jnp.sin(phase), jnp.cos(phase)))
            temporal = jnp.broadcast_to(clock, (self.num_views, 64, clock.shape[0]))
            spatial = jnp.broadcast_to(self._spatial_pe, (self.num_views, *self._spatial_pe.shape))
            position = np.asarray(jnp.concatenate((temporal, spatial), axis=-1))
            compressed_image, compressed_position = self.learned_compress_fn(patches, position)
            self._history_feats[step_idx] = {
                # Own the selected prefixes: a NumPy view keeps all 12 compressor
                # tokens alive even though only four are exposed to the reader.
                "image_emb_learned": np.array(
                    compressed_image[:, : self.tokens_per_image], dtype=np.float32, copy=True
                ),
                "pos_emb_learned": np.array(
                    compressed_position[:, : self.tokens_per_image], dtype=np.float32, copy=True
                ),
            }
            self._last_step = step_idx
            self._selected = advance_coverage(self._selected, step_idx, self.capacity)
            selected = set(self._selected)
            for old_step in tuple(self._history_feats):
                if old_step not in selected:
                    del self._history_feats[old_step]
            if len(self._history_feats) > self.capacity:
                raise AssertionError("Persistent memory capacity exceeded.")

    def prepare_learned_compression_sampling(
        self, step_idx: int, token_budget: int, *, time_encoding: str, temporal_base: float, age_base=None
    ):
        if step_idx != self._last_step:
            raise ValueError("Read must use the latest observed frame.")
        indices = self._selected
        if set(indices) != set(self._history_feats):
            raise AssertionError("Online retention differs from the causal coverage schedule.")
        # State is intentionally not persisted. GPS-VLA does not enable state memory.
        history = {
            idx: {**self._history_feats[idx], "state_emb": np.zeros(self._packer.state_emb_dim, np.float32)}
            for idx in indices
        }
        return self._packer._prepare_learned_compression_sampling(
            history,
            [(idx, self.tokens_per_image) for idx in indices],
            token_budget,
            current_step_idx=step_idx,
            time_encoding=time_encoding,
            temporal_base=temporal_base,
            age_base=age_base,
        )

    @property
    def persistent_feature_bytes(self) -> int:
        return sum(
            value.nbytes for record in self._history_feats.values() for value in record.values()
        )
