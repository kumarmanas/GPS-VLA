import numpy as np
import pytest

from mme_vla_suite.shared.mem_buffer import MemoryBuffer
from mme_vla_suite.shared.mem_buffer import make_dual_clock_position_embedding


def _history_features(num_frames, *, pos_dim=3):
    history = {}
    for frame_idx in range(num_frames):
        frame = {
            "state_emb": np.asarray([frame_idx], dtype=np.float32),
        }
        for spatial_size, tokens in ((8, 64), (4, 16), (2, 4)):
            frame[f"image_emb_{spatial_size}x{spatial_size}"] = np.full((1, tokens, 2), frame_idx, dtype=np.float32)
            frame[f"pos_emb_{spatial_size}x{spatial_size}"] = np.full((1, tokens, pos_dim), frame_idx, dtype=np.float32)
        learned_values = frame_idx * 100 + np.arange(12, dtype=np.float32)
        frame["image_emb_learned"] = np.repeat(learned_values[None, :, None], 2, axis=-1)
        frame["pos_emb_learned"] = np.repeat(learned_values[None, :, None], pos_dim, axis=-1)
        history[frame_idx] = frame
    return history


def _ranked_events():
    ranked = []
    for frame_idx in (20, 40, 60, 80):
        ranked.extend((frame_idx, 0, patch_idx) for patch_idx in range(8))
    ranked.extend((0, 0, patch_idx) for patch_idx in range(64))
    return ranked


def test_event_protected_layout_uses_exact_budget_and_unique_frames():
    buffer = MemoryBuffer(num_views=1, img_emb_dim=2, pos_emb_dim=3, state_emb_dim=1)
    specs = buffer.get_event_protected_frame_specs(99, 512, _ranked_events())

    assert specs == sorted(specs)
    assert len(specs) == 44
    assert len({frame_idx for frame_idx, _ in specs}) == 44
    assert sum(tokens for _, tokens in specs) == 512
    assert sum(tokens == 64 for _, tokens in specs) == 4
    assert sum(tokens == 16 for _, tokens in specs) == 8
    assert sum(tokens == 4 for _, tokens in specs) == 32

    anchor_indices = {frame_idx for frame_idx, tokens in specs if tokens == 64}
    assert anchor_indices == {0, 40, 60, 80}
    recent_indices = {frame_idx for frame_idx, tokens in specs if tokens == 16}
    assert recent_indices == set(range(92, 100))


def test_event_protected_lite_layout_preserves_more_recent_frames():
    buffer = MemoryBuffer(num_views=1, img_emb_dim=2, pos_emb_dim=3, state_emb_dim=1)
    specs = buffer.get_event_protected_frame_specs(
        99,
        512,
        _ranked_events(),
        anchor_frames=2,
        anchor_tokens_per_image=64,
        recent_frames=20,
        recent_tokens_per_image=16,
        history_frames=16,
        history_tokens_per_image=4,
    )

    assert specs == sorted(specs)
    assert len(specs) == 38
    assert len({frame_idx for frame_idx, _ in specs}) == 38
    assert sum(tokens for _, tokens in specs) == 512
    assert sum(tokens == 64 for _, tokens in specs) == 2
    assert sum(tokens == 16 for _, tokens in specs) == 20
    assert sum(tokens == 4 for _, tokens in specs) == 16

    anchor_indices = {frame_idx for frame_idx, tokens in specs if tokens == 64}
    assert anchor_indices == {0, 80}
    recent_indices = {frame_idx for frame_idx, tokens in specs if tokens == 16}
    assert recent_indices == {79, *range(81, 100)}


def test_event_protected_packing_is_chronological_and_padded_for_short_history():
    buffer = MemoryBuffer(num_views=1, img_emb_dim=2, pos_emb_dim=3, state_emb_dim=1)
    history = _history_features(6)
    specs = buffer.get_event_protected_frame_specs(5, 512, _ranked_events())

    image, position, state, mask = buffer.prepare_event_protected_sampling(
        5,
        512,
        lambda indices: {idx: history[idx] for idx in indices},
        ranked_event_indices=_ranked_events(),
    )

    assert image.shape == (512, 2)
    assert position.shape == (512, 3)
    assert state.shape == (512, 1)
    assert mask.shape == (512,)
    assert mask.sum() == sum(tokens for _, tokens in specs)
    assert not mask[mask.sum() :].any()

    cursor = 0
    for frame_idx, tokens in specs:
        np.testing.assert_array_equal(image[cursor : cursor + tokens, 0], frame_idx)
        np.testing.assert_array_equal(position[cursor : cursor + tokens, 0], frame_idx)
        np.testing.assert_array_equal(state[cursor : cursor + tokens, 0], frame_idx)
        cursor += tokens


def test_event_protected_layout_rejects_budget_mismatch():
    buffer = MemoryBuffer(num_views=1)
    with pytest.raises(ValueError, match="exactly match"):
        buffer.get_event_protected_frame_specs(99, 511, _ranked_events())


def test_learned_compression_layout_uses_64_frames_and_exact_budget():
    buffer = MemoryBuffer(num_views=1, img_emb_dim=2, pos_emb_dim=3, state_emb_dim=1)
    specs = buffer.get_learned_compression_frame_specs(99, 512)

    assert specs == sorted(specs)
    assert len(specs) == 64
    assert len({frame_idx for frame_idx, _ in specs}) == 64
    assert sum(tokens for _, tokens in specs) == 512
    assert sum(tokens == 4 for _, tokens in specs) == 32
    assert sum(tokens == 12 for _, tokens in specs) == 32
    assert {frame_idx for frame_idx, tokens in specs if tokens == 12} == set(range(68, 100))


def test_learned_compression_packs_ordered_prefixes_and_pads_short_history():
    buffer = MemoryBuffer(num_views=1, img_emb_dim=2, pos_emb_dim=3, state_emb_dim=1)
    history = _history_features(6)
    specs = buffer.get_learned_compression_frame_specs(5, 512)

    image, position, state, mask = buffer.prepare_learned_compression_sampling(
        5,
        512,
        lambda indices: {idx: history[idx] for idx in indices},
    )

    assert image.shape == (512, 2)
    assert position.shape == (512, 3)
    assert state.shape == (512, 1)
    assert mask.sum() == 6 * 12
    assert not mask[72:].any()

    cursor = 0
    for frame_idx, tokens in specs:
        expected = frame_idx * 100 + np.arange(tokens)
        np.testing.assert_array_equal(image[cursor : cursor + tokens, 0], expected)
        np.testing.assert_array_equal(position[cursor : cursor + tokens, 0], expected)
        np.testing.assert_array_equal(state[cursor : cursor + tokens, 0], frame_idx)
        cursor += tokens


def test_learned_compression_layout_rejects_budget_mismatch():
    buffer = MemoryBuffer(num_views=1)
    with pytest.raises(ValueError, match="exactly match"):
        buffer.get_learned_compression_frame_specs(99, 511)


def test_uniform_four_layout_evenly_samples_128_frames():
    buffer = MemoryBuffer(num_views=1)
    specs = buffer.get_learned_compression_frame_specs(
        199,
        512,
        recent_frames=0,
        recent_tokens_per_image=4,
        history_frames=128,
        history_tokens_per_image=4,
    )

    assert len(specs) == 128
    assert specs == sorted(specs)
    assert all(tokens == 4 for _, tokens in specs)
    assert sum(tokens for _, tokens in specs) == 512
    assert specs[0][0] == 0
    assert specs[-1][0] == 199


def test_dual_clock_preserves_spatial_position_and_changes_with_age():
    position = np.arange(2 * 768, dtype=np.float32).reshape(2, 768)
    recent = make_dual_clock_position_embedding(
        position,
        frame_idx=9,
        current_step_idx=10,
    )
    older = make_dual_clock_position_embedding(
        position,
        frame_idx=1,
        current_step_idx=10,
    )

    assert recent.shape == position.shape
    np.testing.assert_array_equal(recent[..., 256:], position[..., 256:])
    np.testing.assert_array_equal(older[..., 256:], position[..., 256:])
    assert not np.allclose(recent[..., 128:256], older[..., 128:256])


def test_dual_clock_age_base_default_matches_original_and_spreads_age_channels():
    position = np.arange(2 * 768, dtype=np.float32).reshape(2, 768)
    kw = dict(frame_idx=0, current_step_idx=1200)
    original = make_dual_clock_position_embedding(position, **kw)
    default = make_dual_clock_position_embedding(position, age_base=None, **kw)
    spread = make_dual_clock_position_embedding(position, age_base=8.0, **kw)

    np.testing.assert_array_equal(default, original)  # default = the original dual clock
    np.testing.assert_array_equal(spread[..., :128], original[..., :128])  # absolute clock unchanged
    np.testing.assert_array_equal(spread[..., 256:], original[..., 256:])  # spatial unchanged
    # Age channels are sin(log1p(age) * omega_k) at [128:192]; at age 0 every sin channel is 0.
    # Original: the 16 lowest-frequency channels barely move even at age 1200 (phase < 0.05 rad).
    # age_base=8: the lowest-frequency channel moves by ~0.8 rad (sin ~ 0.78) over the same range.
    age_sin_orig = original[0, 128:192]
    age_sin_spread = spread[0, 128:192]
    assert np.abs(age_sin_orig[-16:]).max() < 0.05
    assert abs(age_sin_spread[-1]) > 0.7


def test_uniform_four_dual_clock_keeps_exact_budget():
    buffer = MemoryBuffer(num_views=1, img_emb_dim=2, pos_emb_dim=768, state_emb_dim=1)
    history = _history_features(6, pos_dim=768)
    image, position, state, mask = buffer.prepare_learned_compression_sampling(
        5,
        512,
        lambda indices: {idx: history[idx] for idx in indices},
        recent_frames=0,
        recent_tokens_per_image=4,
        history_frames=128,
        history_tokens_per_image=4,
        time_encoding="dual_clock_log",
    )

    assert image.shape == (512, 2)
    assert position.shape == (512, 768)
    assert state.shape == (512, 1)
    assert mask.sum() == 6 * 4
