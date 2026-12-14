from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional


@dataclass(frozen=True)
class CompressorConfig:
    input_dim: int = 2048
    latent_dim: int = 512
    max_tokens: int = 16
    num_patches: int = 64
    num_heads: int = 8
    mlp_ratio: int = 4

    def validate(self) -> None:
        if self.input_dim <= 0 or self.latent_dim <= 0:
            raise ValueError("Compressor dimensions must be positive.")
        if self.max_tokens <= 0 or self.num_patches <= 0:
            raise ValueError("Token and patch counts must be positive.")
        if self.latent_dim % self.num_heads != 0:
            raise ValueError("latent_dim must be divisible by num_heads.")


def make_patch_coordinates(
    num_patches: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    side = int(num_patches**0.5)
    if side * side != num_patches:
        raise ValueError(f"Expected a square patch grid, got {num_patches} patches.")
    axis = torch.linspace(-1.0, 1.0, side, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((xx, yy), dim=-1).reshape(num_patches, 2)


class LearnedTokenCompressor(nn.Module):
    """Variable-rate query autoencoder for frozen ViT patch features.

    The encoder always produces ``max_tokens`` ordered latent tokens. A rate K
    uses the first K tokens. Sampling K during pretraining makes a single
    checkpoint usable at several memory rates without changing tensor shapes.
    """

    def __init__(self, config: CompressorConfig | None = None):
        super().__init__()
        config = config or CompressorConfig()
        config.validate()
        self.config = config

        self.input_norm = nn.LayerNorm(config.input_dim)
        self.input_projection = nn.Linear(config.input_dim, config.latent_dim)
        self.patch_position = nn.Sequential(
            nn.Linear(2, config.latent_dim),
            nn.GELU(),
            nn.Linear(config.latent_dim, config.latent_dim),
        )
        self.query_tokens = nn.Parameter(torch.empty(config.max_tokens, config.latent_dim))
        self.encoder_attention = nn.MultiheadAttention(
            config.latent_dim,
            config.num_heads,
            batch_first=True,
        )
        self.encoder_norm = nn.LayerNorm(config.latent_dim)
        self.encoder_mlp = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim * config.mlp_ratio),
            nn.GELU(),
            nn.Linear(config.latent_dim * config.mlp_ratio, config.latent_dim),
        )
        self.encoder_output_norm = nn.LayerNorm(config.latent_dim)
        self.token_projection = nn.Linear(config.latent_dim, config.input_dim)

        self.decoder_queries = nn.Parameter(torch.empty(config.num_patches, config.latent_dim))
        self.decoder_attention = nn.MultiheadAttention(
            config.latent_dim,
            config.num_heads,
            batch_first=True,
        )
        self.decoder_norm = nn.LayerNorm(config.latent_dim)
        self.decoder_mlp = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim * config.mlp_ratio),
            nn.GELU(),
            nn.Linear(config.latent_dim * config.mlp_ratio, config.latent_dim),
        )
        self.decoder_output_norm = nn.LayerNorm(config.latent_dim)
        self.reconstruction_head = nn.Linear(config.latent_dim, config.input_dim)

        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        nn.init.trunc_normal_(self.decoder_queries, std=0.02)

    def _validate_features(self, features: torch.Tensor) -> None:
        expected = (self.config.num_patches, self.config.input_dim)
        if features.ndim != 3 or tuple(features.shape[1:]) != expected:
            raise ValueError(
                f"Expected features shaped [batch, {expected[0]}, {expected[1]}], got {tuple(features.shape)}."
            )

    def encode(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return compatible tokens, patch attention, and weighted XY coordinates."""
        self._validate_features(features)
        batch_size = features.shape[0]
        coordinates = make_patch_coordinates(
            self.config.num_patches,
            device=features.device,
            dtype=features.dtype,
        )
        memory = self.input_projection(self.input_norm(features))
        memory = memory + self.patch_position(coordinates).unsqueeze(0)

        queries = self.query_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        attended, attention = self.encoder_attention(
            queries,
            memory,
            memory,
            need_weights=True,
            average_attn_weights=True,
        )
        latents = self.encoder_norm(queries + attended)
        latents = self.encoder_output_norm(latents + self.encoder_mlp(latents))
        tokens = self.token_projection(latents)
        weighted_coordinates = torch.einsum("bkn,nd->bkd", attention, coordinates)
        return tokens, attention, weighted_coordinates

    def decode(self, tokens: torch.Tensor, num_tokens: int) -> torch.Tensor:
        if not 1 <= num_tokens <= self.config.max_tokens:
            raise ValueError(f"num_tokens must be in [1, {self.config.max_tokens}], got {num_tokens}.")
        if tokens.ndim != 3 or tokens.shape[-1] != self.config.input_dim:
            raise ValueError("Compressed tokens have an incompatible shape.")

        batch_size = tokens.shape[0]
        coordinates = make_patch_coordinates(
            self.config.num_patches,
            device=tokens.device,
            dtype=tokens.dtype,
        )
        memory = self.input_projection(self.input_norm(tokens[:, :num_tokens]))
        queries = self.decoder_queries.unsqueeze(0).expand(batch_size, -1, -1)
        queries = queries + self.patch_position(coordinates).unsqueeze(0)
        attended, _ = self.decoder_attention(queries, memory, memory, need_weights=False)
        decoded = self.decoder_norm(queries + attended)
        decoded = self.decoder_output_norm(decoded + self.decoder_mlp(decoded))
        return self.reconstruction_head(decoded)

    def forward(
        self,
        features: torch.Tensor,
        *,
        num_tokens: int,
    ) -> dict[str, torch.Tensor]:
        tokens, attention, coordinates = self.encode(features)
        reconstruction = self.decode(tokens, num_tokens)
        return {
            "tokens": tokens,
            "attention": attention,
            "coordinates": coordinates,
            "reconstruction": reconstruction,
        }

    @staticmethod
    def reconstruction_loss(
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        *,
        cosine_weight: float = 1.0,
        mse_weight: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        normalized_target = functional.layer_norm(target.float(), (target.shape[-1],))
        normalized_reconstruction = functional.layer_norm(
            reconstruction.float(),
            (reconstruction.shape[-1],),
        )
        mse = functional.mse_loss(normalized_reconstruction, normalized_target)
        cosine = (
            1.0
            - functional.cosine_similarity(
                normalized_reconstruction,
                normalized_target,
                dim=-1,
            ).mean()
        )
        loss = mse_weight * mse + cosine_weight * cosine
        return loss, {"mse": mse.detach(), "cosine": cosine.detach()}

    @staticmethod
    def spatial_residual_loss(
        reconstruction: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        target_residual = target.float() - target.float().mean(dim=1, keepdim=True)
        reconstruction_residual = reconstruction.float() - reconstruction.float().mean(dim=1, keepdim=True)
        target_residual = functional.layer_norm(target_residual, (target.shape[-1],))
        reconstruction_residual = functional.layer_norm(
            reconstruction_residual,
            (reconstruction.shape[-1],),
        )
        mse = functional.mse_loss(reconstruction_residual, target_residual)
        cosine = (
            1.0
            - functional.cosine_similarity(
                reconstruction_residual,
                target_residual,
                dim=-1,
            ).mean()
        )
        return mse + cosine, {
            "spatial_mse": mse.detach(),
            "spatial_cosine": cosine.detach(),
        }

    @staticmethod
    def attention_diversity_loss(attention: torch.Tensor, num_tokens: int) -> torch.Tensor:
        selected = functional.normalize(attention[:, :num_tokens].float(), dim=-1)
        similarity = torch.matmul(selected, selected.transpose(1, 2))
        identity = torch.eye(num_tokens, device=attention.device, dtype=similarity.dtype)
        off_diagonal = similarity - identity.unsqueeze(0)
        return off_diagonal.square().sum() / (attention.shape[0] * num_tokens * max(1, num_tokens - 1))


def save_compressor(
    path: str | Path,
    model: LearnedTokenCompressor,
    *,
    step: int,
    optimizer_state: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    torch.save(
        {
            "config": asdict(model.config),
            "model": model.state_dict(),
            "optimizer": optimizer_state,
            "step": int(step),
            "metadata": metadata or {},
        },
        temporary,
    )
    os.replace(temporary, path)


def load_compressor(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[LearnedTokenCompressor, dict[str, Any]]:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    model = LearnedTokenCompressor(CompressorConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint


class LearnedTokenCompressorRuntime:
    """CPU runtime used by online policy memory without sharing JAX GPU memory."""

    def __init__(self, checkpoint_path: str | Path):
        self.model, self.checkpoint = load_compressor(checkpoint_path, device="cpu")

    @property
    def max_tokens(self) -> int:
        return self.model.config.max_tokens

    def __call__(
        self,
        image_features: np.ndarray,
        position_features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        image = np.asarray(image_features, dtype=np.float32)
        position = np.asarray(position_features, dtype=np.float32)
        if image.ndim != 3 or position.ndim != 3:
            raise ValueError("Runtime compressor expects [views, patches, dim] image and position features.")
        if image.shape[:2] != position.shape[:2]:
            raise ValueError(f"Image/position grids do not match: image={image.shape}, position={position.shape}.")

        with torch.inference_mode():
            image_tensor = torch.from_numpy(image)
            position_tensor = torch.from_numpy(position)
            tokens, attention, _ = self.model.encode(image_tensor)
            compressed_position = torch.einsum(
                "vkn,vnd->vkd",
                attention.float(),
                position_tensor.float(),
            )
        return (
            tokens.float().cpu().numpy(),
            compressed_position.cpu().numpy(),
        )
