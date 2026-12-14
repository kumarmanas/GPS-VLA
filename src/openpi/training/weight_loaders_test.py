import numpy as np

from openpi.training.weight_loaders import _merge_params


def test_merge_params_preserves_integer_reader_keys():
    reference = {
        "PaliGemma": {"llm": {"weight": np.zeros((2,), dtype=np.float32)}},
        "mem_encoder": {"reader_self": {0: {"q": np.ones((2,), dtype=np.float32)}}},
    }
    loaded = {"PaliGemma": {"llm": {"weight": np.full((2,), 3, dtype=np.float32)}}}
    merged = _merge_params(loaded, reference, missing_regex=".*")

    assert 0 in merged["mem_encoder"]["reader_self"]
    np.testing.assert_array_equal(merged["PaliGemma"]["llm"]["weight"], [3, 3])
    np.testing.assert_array_equal(merged["mem_encoder"]["reader_self"][0]["q"], [1, 1])
