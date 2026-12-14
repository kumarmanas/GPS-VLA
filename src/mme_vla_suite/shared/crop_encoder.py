"""Encode evidence crops with the frozen pi0.5-base SigLIP tower (16 tokens of width 2048 per crop).

The structured-memory reader receives up to eight evidence crops. Offline caches and the online
policy must encode them with the same frozen vision weights, so this encoder loads `PaliGemma/img`
directly from the pi0.5-base checkpoint and reports that checkpoint's manifest fingerprint, which the
training configuration checks (`vision_checkpoint_manifest_sha256`).

Preprocessing matches the existing feature pipeline (`shared/siglip_tokenizer.py`): RGB resized to
224x224, scaled to [-1, 1]; the 16x16 token grid is average-pooled to 4x4 = 16 tokens.
"""

from pathlib import Path

import numpy as np

from mme_vla_suite.shared.evaluation_audit import sha256_file
from mme_vla_suite.shared.structured_memory import CROP_TOKENS, VISION_WIDTH

IMAGE = 224
GRID = 16  # 224 / 14 patches per side
POOL = GRID // int(np.sqrt(CROP_TOKENS))  # 4x4 output grid


def crop_uint8(image: np.ndarray, box_xyxy: tuple[float, float, float, float]) -> np.ndarray:
    """Crop a normalized xyxy box from an HxWx3 uint8 image and resize it to 224x224 (uint8)."""
    from PIL import Image

    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an HxWx3 uint8 RGB image")
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    left, top = int(np.floor(x1 * w)), int(np.floor(y1 * h))
    right, bottom = max(left + 1, int(np.ceil(x2 * w))), max(top + 1, int(np.ceil(y2 * h)))
    return np.asarray(Image.fromarray(image[top:bottom, left:right]).resize((IMAGE, IMAGE), Image.BILINEAR), np.uint8)


def normalize_crops(crops: np.ndarray) -> np.ndarray:
    """uint8 crops (..., 224, 224, 3) -> float32 in [-1, 1], the SigLIP input range."""
    crops = np.asarray(crops)
    if crops.dtype != np.uint8 or crops.shape[-3:] != (IMAGE, IMAGE, 3):
        raise ValueError("Expected uint8 crops of shape (..., 224, 224, 3)")
    return crops.astype(np.float32) / 255.0 * 2.0 - 1.0


def crop_pixels(image: np.ndarray, box_xyxy: tuple[float, float, float, float]) -> np.ndarray:
    """Crop, resize to 224x224 and scale to [-1, 1] (float32). The online client sends `crop_uint8` output and
    the policy server applies `normalize_crops`, which is the same computation split across the connection."""
    return normalize_crops(crop_uint8(image, box_xyxy))


def pool_tokens(tokens: np.ndarray) -> np.ndarray:
    """(..., 256, 2048) SigLIP tokens -> (..., 16, 2048) by 4x4 average pooling over the patch grid."""
    lead = tokens.shape[:-2]
    grid = tokens.reshape(*lead, GRID // POOL, POOL, GRID // POOL, POOL, VISION_WIDTH)
    return grid.mean(axis=(-4, -2)).reshape(*lead, CROP_TOKENS, VISION_WIDTH)


class CropEncoder:
    def __init__(self, pi05_base_params: Path, *, batch_size: int = 64):
        import flax.nnx as nnx
        import flax.nnx.bridge as nnx_bridge
        import jax
        import jax.numpy as jnp
        from openpi.models import siglip as _siglip
        from openpi.models.model import restore_params

        params_path = Path(pi05_base_params)
        self.fingerprint = sha256_file(params_path / "manifest.ocdbt")
        params = restore_params(params_path, restore_type=np.ndarray)
        img_params = params["PaliGemma"]["img"]
        module = nnx_bridge.ToNNX(_siglip.Module(num_classes=VISION_WIDTH, variant="So400m/14", pool_type="none",
                                                 scan=True, dtype_mm="bfloat16"))
        module.lazy_init(jnp.ones((1, IMAGE, IMAGE, 3)), train=False, rngs=nnx.Rngs(0))
        graph, state = nnx.split(module)
        state.replace_by_pure_dict(jax.tree.map(jnp.asarray, img_params))
        self._module = nnx.merge(graph, state)
        self._encode = nnx.jit(lambda m, x: m(x, train=False)[0])
        self.batch_size = batch_size

    def encode(self, crops: np.ndarray) -> np.ndarray:
        """(N, 224, 224, 3) float32 crops in [-1, 1] -> (N, 16, 2048) float32 pooled tokens."""
        import jax.numpy as jnp

        out = []
        for i in range(0, len(crops), self.batch_size):
            batch = jnp.asarray(crops[i:i + self.batch_size])
            out.append(pool_tokens(np.asarray(self._encode(self._module, batch), dtype=np.float32)))
        result = np.concatenate(out) if out else np.zeros((0, CROP_TOKENS, VISION_WIDTH), np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite crop features")
        return result
