import numpy as np

from mme_vla_suite.shared.bounded_retention import BoundedCoverageBuffer, coverage_indices
from mme_vla_suite.shared.mem_buffer import MemoryBuffer


def test_normalization_matches_original_exporter_exactly():
    inputs = []

    def vision(images):
        inputs.append(np.asarray(images).copy())
        return np.ones((1, 1, 256, 2048), np.float32)

    def compressor(images, positions):
        return images[:, :12].copy(), positions[:, :12].copy()

    reference = MemoryBuffer(max_steps=2, prepare_buffer=True, vision_enc_fn=vision,
                             learned_compress_fn=compressor)
    bounded = BoundedCoverageBuffer(num_views=1, img_emb_dim=2048, pos_emb_dim=768,
                                    state_emb_dim=8, capacity=128, tokens_per_image=4,
                                    vision_enc_fn=vision, learned_compress_fn=compressor)
    pixels = np.random.default_rng(7).integers(0, 256, (1, 1, 256, 256, 3), dtype=np.uint8)
    states = np.zeros((1, 8), np.float32)
    reference.add_buffer(pixels, states, [0])
    bounded.add_buffer(pixels, states, [0])
    np.testing.assert_array_equal(inputs[0], inputs[1])
    for key in ('image_emb_learned', 'pos_emb_learned'):
        np.testing.assert_array_equal(bounded._history_feats[0][key], reference._history_feats[0][key][:, :4])


def test_coverage_is_causal_and_bounded_beyond_training_length():
    previous = set()
    for step in range(4096):
        indices = coverage_indices(step)
        assert indices == tuple(sorted(indices))
        assert len(indices) == min(step + 1, 128)
        assert indices[0] == 0 and indices[-1] == step
        assert set(indices) <= previous | {step}
        previous = set(indices)


def test_online_read_matches_offline_packing():
    compressor_outputs = []

    def vision(images):
        value = float(np.asarray(images).mean())
        return np.full((1, 1, 256, 2048), value, dtype=np.float32)

    def compressor(images, positions):
        assert images.shape == (1, 64, 2048)
        assert positions.shape == (1, 64, 768)
        output = images[:, :12].copy(), positions[:, :12].copy()
        compressor_outputs.append(output)
        return output

    buffer = BoundedCoverageBuffer(
        num_views=1,
        img_emb_dim=2048,
        pos_emb_dim=768,
        state_emb_dim=8,
        capacity=128,
        tokens_per_image=4,
        vision_enc_fn=vision,
        learned_compress_fn=compressor,
    )
    images = np.zeros((2, 1, 224, 224, 3), dtype=np.uint8)
    images[1] = 255
    buffer.add_buffer(images, np.zeros((2, 8), dtype=np.float32), [0, 1])
    for frame, record in buffer._history_feats.items():
        for key, original in zip(
            ("image_emb_learned", "pos_emb_learned"), compressor_outputs[frame], strict=True
        ):
            assert record[key].flags.owndata
            assert record[key].base is None
            assert not np.shares_memory(record[key], original)
            np.testing.assert_array_equal(record[key], original[:, :4])
    online = buffer.prepare_learned_compression_sampling(
        1, 512, time_encoding="dual_clock_log", temporal_base=10000.0
    )
    features = {
        idx: {**record, "state_emb": np.zeros(8, dtype=np.float32)}
        for idx, record in buffer._history_feats.items()
    }
    offline = buffer._packer._prepare_learned_compression_sampling(
        features, [(0, 4), (1, 4)], 512,
        current_step_idx=1, time_encoding="dual_clock_log", temporal_base=10000.0,
    )
    for online_array, offline_array in zip(online, offline, strict=True):
        np.testing.assert_array_equal(online_array, offline_array)
    assert buffer.persistent_feature_bytes == 2 * 4 * (2048 + 768) * 4
