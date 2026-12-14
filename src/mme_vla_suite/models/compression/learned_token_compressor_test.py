import numpy as np
import torch

from mme_vla_suite.models.compression import CompressorConfig
from mme_vla_suite.models.compression import LearnedTokenCompressor
from mme_vla_suite.models.compression import LearnedTokenCompressorRuntime
from mme_vla_suite.models.compression import load_compressor
from mme_vla_suite.models.compression import save_compressor


def _model():
    return LearnedTokenCompressor(
        CompressorConfig(
            input_dim=32,
            latent_dim=16,
            max_tokens=12,
            num_patches=16,
            num_heads=4,
            mlp_ratio=2,
        )
    )


def test_variable_rate_forward_and_backward():
    model = _model()
    features = torch.randn(2, 16, 32)

    outputs = model(features, num_tokens=4)
    assert outputs["tokens"].shape == (2, 12, 32)
    assert outputs["attention"].shape == (2, 12, 16)
    assert outputs["coordinates"].shape == (2, 12, 2)
    assert outputs["reconstruction"].shape == features.shape
    torch.testing.assert_close(
        outputs["attention"].sum(dim=-1),
        torch.ones(2, 12),
    )
    assert torch.all(outputs["coordinates"].abs() <= 1.0 + 1e-6)

    loss, metrics = model.reconstruction_loss(outputs["reconstruction"], features)
    assert torch.isfinite(loss)
    assert set(metrics) == {"mse", "cosine"}
    loss.backward()
    assert model.query_tokens.grad is not None


def test_spatial_residual_and_attention_diversity_losses():
    model = _model()
    features = torch.randn(2, 16, 32)
    outputs = model(features, num_tokens=4)

    spatial_loss, metrics = model.spatial_residual_loss(outputs["reconstruction"], features)
    assert torch.isfinite(spatial_loss)
    assert set(metrics) == {"spatial_mse", "spatial_cosine"}

    identical = torch.full((1, 4, 16), 1.0 / 16)
    distinct = torch.eye(4, 16).unsqueeze(0)
    assert model.attention_diversity_loss(distinct, 4) < model.attention_diversity_loss(identical, 4)


def test_checkpoint_and_cpu_runtime_round_trip(tmp_path):
    model = _model().eval()
    checkpoint_path = tmp_path / "compressor.pt"
    save_compressor(checkpoint_path, model, step=7, metadata={"rates": [4, 12]})

    loaded, payload = load_compressor(checkpoint_path)
    assert payload["step"] == 7
    assert payload["metadata"]["rates"] == [4, 12]

    image = np.random.default_rng(0).normal(size=(1, 16, 32)).astype(np.float32)
    position = np.random.default_rng(1).normal(size=(1, 16, 6)).astype(np.float32)
    runtime = LearnedTokenCompressorRuntime(checkpoint_path)
    compressed_image, compressed_position = runtime(image, position)
    assert compressed_image.shape == (1, 12, 32)
    assert compressed_position.shape == (1, 12, 6)

    with torch.inference_mode():
        expected, _, _ = loaded.encode(torch.from_numpy(image))
    np.testing.assert_allclose(compressed_image, expected.numpy(), atol=1e-6)
