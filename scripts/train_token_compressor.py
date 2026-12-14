from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

from mme_vla_suite.models.compression import CompressorConfig
from mme_vla_suite.models.compression import LearnedTokenCompressor
from mme_vla_suite.models.compression import load_compressor
from mme_vla_suite.models.compression import save_compressor


class FrameFeatureDataset(Dataset):
    def __init__(self, paths: list[Path], *, preload: bool = False, split: str = "train"):
        if not paths:
            raise ValueError(f"The {split} feature split is empty.")
        self.paths = paths
        self.features: torch.Tensor | None = None
        if preload:
            self.features = torch.empty((len(paths), 64, 2048), dtype=torch.float16)
            started = time.monotonic()
            for index, path in enumerate(paths):
                self.features[index].copy_(self._load(path).to(torch.float16))
                if (index + 1) % 1_000 == 0 or index + 1 == len(paths):
                    print(
                        json.dumps(
                            {
                                "event": "preload",
                                "split": split,
                                "loaded": index + 1,
                                "total": len(paths),
                                "elapsed_seconds": time.monotonic() - started,
                            }
                        ),
                        flush=True,
                    )

    @staticmethod
    def _load(path: Path) -> torch.Tensor:
        payload = np.load(path, allow_pickle=True).item()
        features = np.asarray(payload["image_emb_8x8"], dtype=np.float32)
        if features.shape != (1, 64, 2048):
            raise ValueError(
                f"Compressor pretraining expects one 8x8 camera view per feature file; got {features.shape} in {path}."
            )
        return torch.from_numpy(features[0])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        if self.features is not None:
            return self.features[index]
        return self._load(self.paths[index])


def discover_feature_paths(
    feature_root: Path,
    *,
    max_files: int | None,
    seed: int,
) -> list[Path]:
    paths = sorted(feature_root.glob("episode_*/token_emb_*.npy"))
    if not paths:
        raise FileNotFoundError(f"No token_emb_*.npy files found below {feature_root}.")
    random.Random(seed).shuffle(paths)
    if max_files is not None:
        paths = paths[:max_files]
    return paths


def split_feature_paths(
    paths: list[Path],
    *,
    validation_fraction: float,
) -> tuple[list[Path], list[Path]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation-fraction must be between 0 and 1.")
    validation_size = max(1, round(len(paths) * validation_fraction))
    if validation_size >= len(paths):
        raise ValueError("At least two feature files are required for train/validation splitting.")
    return paths[validation_size:], paths[:validation_size]


def parse_rates(value: str) -> tuple[int, ...]:
    rates = tuple(sorted({int(item) for item in value.split(",")}))
    if not rates or rates[0] <= 0:
        raise argparse.ArgumentTypeError("Rates must be a comma-separated list of positive integers.")
    return rates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain a variable-rate ViT token autoencoder.")
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rates", type=parse_rates, default=(4, 8, 12, 16))
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--cosine-weight", type=float, default=1.0)
    parser.add_argument("--mse-weight", type=float, default=1.0)
    parser.add_argument("--spatial-weight", type=float, default=0.0)
    parser.add_argument("--diversity-weight", type=float, default=0.0)
    parser.add_argument("--progressive-gain", type=float, default=0.0)
    parser.add_argument("--progressive-weight", type=float, default=1.0)
    parser.add_argument("--train-all-rates", action="store_true")
    parser.add_argument("--save-every", type=int, default=5_000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--validate-every", type=int, default=1_000)
    parser.add_argument("--validation-batches", type=int, default=32)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--preload-features", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def reconstruction_objective(
    model: LearnedTokenCompressor,
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    *,
    cosine_weight: float,
    mse_weight: float,
    spatial_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    base_loss, base_metrics = model.reconstruction_loss(
        reconstruction,
        target,
        cosine_weight=cosine_weight,
        mse_weight=mse_weight,
    )
    spatial_loss, spatial_metrics = model.spatial_residual_loss(reconstruction, target)
    total = base_loss + spatial_weight * spatial_loss
    return (
        total,
        spatial_loss,
        {
            **base_metrics,
            **spatial_metrics,
            "spatial_loss": spatial_loss.detach(),
        },
    )


def evaluate(
    model: LearnedTokenCompressor,
    loader: DataLoader,
    *,
    rates: tuple[int, ...],
    device: torch.device,
    max_batches: int,
    cosine_weight: float,
    mse_weight: float,
    spatial_weight: float,
) -> dict[str, dict[str, float]]:
    model.eval()
    metric_names = (
        "loss",
        "mse",
        "cosine",
        "spatial_loss",
        "spatial_mse",
        "spatial_cosine",
    )
    totals = {rate: dict.fromkeys(metric_names, 0.0) for rate in rates}
    batches = 0
    with torch.inference_mode():
        for batch in loader:
            features = batch.to(device, dtype=torch.float32, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                tokens, _, _ = model.encode(features)
                for rate in rates:
                    reconstruction = model.decode(tokens, rate)
                    loss, _, metrics = reconstruction_objective(
                        model,
                        reconstruction,
                        features,
                        cosine_weight=cosine_weight,
                        mse_weight=mse_weight,
                        spatial_weight=spatial_weight,
                    )
                    values = {"loss": loss.detach(), **metrics}
                    for name, value in values.items():
                        totals[rate][name] += float(value)
            batches += 1
            if batches >= max_batches:
                break

    model.train()
    return {
        str(rate): {
            **{name: value / batches for name, value in totals[rate].items()},
            "cosine_similarity": 1.0 - totals[rate]["cosine"] / batches,
            "spatial_cosine_similarity": 1.0 - totals[rate]["spatial_cosine"] / batches,
        }
        for rate in rates
    }


def main() -> None:
    args = parse_args()
    if args.steps <= 0 or args.batch_size <= 0:
        raise ValueError("steps and batch-size must be positive.")
    if min(args.save_every, args.log_every, args.validate_every, args.validation_batches) <= 0:
        raise ValueError("Save, log, validation intervals, and validation-batches must be positive.")
    if (
        min(
            args.spatial_weight,
            args.diversity_weight,
            args.progressive_gain,
            args.progressive_weight,
        )
        < 0
    ):
        raise ValueError("Objective weights and progressive-gain must be non-negative.")
    if args.progressive_gain >= 1.0:
        raise ValueError("progressive-gain must be less than 1.")
    if args.train_all_rates and len(args.rates) < 2:
        raise ValueError("train-all-rates requires at least two rates.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    all_paths = discover_feature_paths(
        args.dataset_path / "features",
        max_files=args.max_files,
        seed=args.seed,
    )
    train_paths, validation_paths = split_feature_paths(
        all_paths,
        validation_fraction=args.validation_fraction,
    )
    print(
        json.dumps(
            {
                "event": "dataset_split",
                "train_files": len(train_paths),
                "validation_files": len(validation_paths),
                "preload_features": args.preload_features,
            }
        ),
        flush=True,
    )
    train_dataset = FrameFeatureDataset(
        train_paths,
        preload=args.preload_features,
        split="train",
    )
    validation_dataset = FrameFeatureDataset(
        validation_paths,
        preload=args.preload_features,
        split="validation",
    )
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": 0 if args.preload_features else args.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_kwargs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start_step = 0
    checkpoint_payload = None
    if args.resume is not None:
        model, checkpoint_payload = load_compressor(args.resume, device=device)
        start_step = int(checkpoint_payload.get("step", 0))
    else:
        model = LearnedTokenCompressor(
            CompressorConfig(
                latent_dim=args.latent_dim,
                max_tokens=max(args.rates),
                num_heads=args.num_heads,
            )
        ).to(device)
        if args.init_checkpoint is not None:
            initialized, _ = load_compressor(args.init_checkpoint, device="cpu")
            source = initialized.state_dict()
            target = model.state_dict()
            with torch.no_grad():
                for name, value in source.items():
                    if name == "query_tokens":
                        target[name][: min(target[name].shape[0], value.shape[0])].copy_(
                            value[: min(target[name].shape[0], value.shape[0])]
                        )
                    elif name in target and target[name].shape == value.shape:
                        target[name].copy_(value)
            model.load_state_dict(target)

    if max(args.rates) > model.config.max_tokens:
        raise ValueError(f"Requested rate {max(args.rates)} exceeds model max_tokens={model.config.max_tokens}.")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    if checkpoint_payload is not None and checkpoint_payload.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint_payload["optimizer"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.train()
    latest_validation = evaluate(
        model,
        validation_loader,
        rates=args.rates,
        device=device,
        max_batches=args.validation_batches,
        cosine_weight=args.cosine_weight,
        mse_weight=args.mse_weight,
        spatial_weight=args.spatial_weight,
    )
    print(
        json.dumps(
            {
                "event": "validation",
                "step": start_step,
                "rates": latest_validation,
            }
        ),
        flush=True,
    )

    data_iterator = iter(train_loader)
    window_objective = 0.0
    window_reconstruction = 0.0
    window_progressive = 0.0
    window_diversity = 0.0
    window_started = time.monotonic()

    for step in range(start_step + 1, args.steps + 1):
        try:
            features = next(data_iterator)
        except StopIteration:
            data_iterator = iter(train_loader)
            features = next(data_iterator)

        features = features.to(device, dtype=torch.float32, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            if args.train_all_rates:
                tokens, attention, _ = model.encode(features)
                rate_losses = {}
                rate_spatial_losses = {}
                rate_metrics = {}
                for rate in args.rates:
                    reconstruction = model.decode(tokens, rate)
                    rate_loss, spatial_loss, metrics = reconstruction_objective(
                        model,
                        reconstruction,
                        features,
                        cosine_weight=args.cosine_weight,
                        mse_weight=args.mse_weight,
                        spatial_weight=args.spatial_weight,
                    )
                    rate_losses[rate] = rate_loss
                    rate_spatial_losses[rate] = spatial_loss
                    rate_metrics[rate] = metrics
                mean_reconstruction_loss = torch.stack(tuple(rate_losses.values())).mean()
                low_rate = min(args.rates)
                high_rate = max(args.rates)
                progressive_loss = torch.relu(
                    rate_spatial_losses[high_rate]
                    - (1.0 - args.progressive_gain) * rate_spatial_losses[low_rate].detach()
                )
                diversity_loss = model.attention_diversity_loss(attention, high_rate)
                objective = (
                    mean_reconstruction_loss
                    + args.progressive_weight * progressive_loss
                    + args.diversity_weight * diversity_loss
                )
            else:
                rate = random.choice(args.rates)
                outputs = model(features, num_tokens=rate)
                rate_loss, _, metrics = reconstruction_objective(
                    model,
                    outputs["reconstruction"],
                    features,
                    cosine_weight=args.cosine_weight,
                    mse_weight=args.mse_weight,
                    spatial_weight=args.spatial_weight,
                )
                rate_losses = {rate: rate_loss}
                rate_metrics = {rate: metrics}
                mean_reconstruction_loss = rate_loss
                progressive_loss = features.new_zeros(())
                diversity_loss = features.new_zeros(())
                objective = rate_loss

        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        window_objective += float(objective.detach())
        window_reconstruction += float(mean_reconstruction_loss.detach())
        window_progressive += float(progressive_loss.detach())
        window_diversity += float(diversity_loss.detach())
        last_rate_metrics = {
            str(rate): {
                "loss": float(rate_losses[rate].detach()),
                **{name: float(value) for name, value in rate_metrics[rate].items()},
            }
            for rate in rate_losses
        }

        if step % args.log_every == 0:
            elapsed = time.monotonic() - window_started
            print(
                json.dumps(
                    {
                        "event": "train",
                        "step": step,
                        "objective": window_objective / args.log_every,
                        "reconstruction_loss": window_reconstruction / args.log_every,
                        "progressive_loss": window_progressive / args.log_every,
                        "diversity_loss": window_diversity / args.log_every,
                        "rates": last_rate_metrics,
                        "steps_per_second": args.log_every / elapsed,
                    }
                ),
                flush=True,
            )
            window_objective = 0.0
            window_reconstruction = 0.0
            window_progressive = 0.0
            window_diversity = 0.0
            window_started = time.monotonic()

        if step % args.validate_every == 0 or step == args.steps:
            latest_validation = evaluate(
                model,
                validation_loader,
                rates=args.rates,
                device=device,
                max_batches=args.validation_batches,
                cosine_weight=args.cosine_weight,
                mse_weight=args.mse_weight,
                spatial_weight=args.spatial_weight,
            )
            print(
                json.dumps(
                    {
                        "event": "validation",
                        "step": step,
                        "rates": latest_validation,
                    }
                ),
                flush=True,
            )
            window_started = time.monotonic()

        if step % args.save_every == 0 or step == args.steps:
            metadata = {
                "rates": list(args.rates),
                "dataset_path": str(args.dataset_path),
                "objective": (
                    "progressive_spatial_feature_reconstruction"
                    if args.train_all_rates
                    else "normalized_feature_reconstruction"
                ),
                "objective_config": {
                    "train_all_rates": args.train_all_rates,
                    "spatial_weight": args.spatial_weight,
                    "diversity_weight": args.diversity_weight,
                    "progressive_gain": args.progressive_gain,
                    "progressive_weight": args.progressive_weight,
                },
                "train_files": len(train_dataset),
                "validation_files": len(validation_dataset),
                "validation": latest_validation,
            }
            save_compressor(
                args.output_dir / f"step_{step}.pt",
                model,
                step=step,
                optimizer_state=optimizer.state_dict(),
                metadata=metadata,
            )
            save_compressor(
                args.output_dir / "latest.pt",
                model,
                step=step,
                optimizer_state=optimizer.state_dict(),
                metadata=metadata,
            )


if __name__ == "__main__":
    main()
