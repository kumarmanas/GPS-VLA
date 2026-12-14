from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

from mme_vla_suite.models.compression import load_compressor


class FeatureExportDataset(Dataset):
    def __init__(self, feature_root: Path, *, max_files: int | None = None):
        self.feature_root = feature_root
        self.paths = sorted(feature_root.glob("episode_*/token_emb_*.npy"))
        if max_files is not None:
            self.paths = self.paths[:max_files]
        if not self.paths:
            raise FileNotFoundError(f"No token_emb_*.npy files found below {feature_root}.")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        path = self.paths[index]
        payload = np.load(path, allow_pickle=True).item()
        image = np.asarray(payload["image_emb_8x8"], dtype=np.float32)
        position = np.asarray(payload["pos_emb_8x8"], dtype=np.float32)
        state = np.asarray(payload["state_emb"], dtype=np.float32)
        if image.shape[0] != 1 or position.shape[0] != 1:
            raise ValueError(f"Expected one view in {path}, got image={image.shape}, position={position.shape}.")
        return {
            "image": torch.from_numpy(image[0]),
            "position": torch.from_numpy(position[0]),
            "state": torch.from_numpy(state),
            "relative_path": str(path.relative_to(self.feature_root)),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute learned visual memory tokens.")
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--output-tokens", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def write_feature(path: Path, payload: dict, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, payload, allow_pickle=True)
    os.replace(temporary, path)


def write_metadata(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2))
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_compressor(args.checkpoint, device=device)
    output_tokens = args.output_tokens or model.config.max_tokens
    if not 1 <= output_tokens <= model.config.max_tokens:
        raise ValueError(f"output-tokens must be in [1, {model.config.max_tokens}], got {output_tokens}.")
    dataset = FeatureExportDataset(
        args.dataset_path / "features",
        max_files=args.max_files,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    args.output_root.mkdir(parents=True, exist_ok=True)
    metadata = {
        "compressor_checkpoint": str(args.checkpoint.resolve()),
        "compressor_step": int(checkpoint.get("step", 0)),
        "compressor_config": checkpoint["config"],
        "exported_tokens": output_tokens,
        "prefix_rates": checkpoint.get("metadata", {}).get("rates", []),
        "source_features": str((args.dataset_path / "features").resolve()),
    }
    metadata_path = args.output_root / "metadata.json"
    if metadata_path.exists():
        existing_metadata = json.loads(metadata_path.read_text())
        if existing_metadata != metadata and not args.overwrite:
            raise ValueError(
                f"Output root {args.output_root} contains features from a different "
                "compressor. Select a new output root or pass --overwrite."
            )
    write_metadata(metadata_path, metadata)

    model.eval()
    processed = 0
    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            position = batch["position"].to(device, non_blocking=True)
            tokens, attention, coordinates = model.encode(image)
            tokens = tokens[:, :output_tokens]
            attention = attention[:, :output_tokens]
            coordinates = coordinates[:, :output_tokens]
            compressed_position = torch.einsum("bkn,bnd->bkd", attention.float(), position.float())

            tokens_np = tokens.float().cpu().numpy().astype(np.float16)
            position_np = compressed_position.cpu().numpy().astype(np.float32)
            coordinates_np = coordinates.float().cpu().numpy().astype(np.float32)
            state_np = batch["state"].numpy().astype(np.float32)

            for index, relative_path in enumerate(batch["relative_path"]):
                write_feature(
                    args.output_root / relative_path,
                    {
                        "image_emb_learned": tokens_np[index][None, ...],
                        "pos_emb_learned": position_np[index][None, ...],
                        "token_coordinates": coordinates_np[index][None, ...],
                        "state_emb": state_np[index],
                    },
                    overwrite=args.overwrite,
                )
                processed += 1
            if processed % 10_000 < args.batch_size:
                print(json.dumps({"processed": processed, "total": len(dataset)}), flush=True)


if __name__ == "__main__":
    main()
