"""
 Same as in RoboMME repo.
We implemented our own data loader,
which can be 5-10x faster than LeRobot dataloader and can avoid memory explosion issue.
"""

import jax
import logging
from omegaconf import DictConfig
from openpi.models import model as _model
from openpi.training.data_loader import DataLoader, TorchDataLoader,transform_dataset
import openpi.training.config as _config

from mme_vla_suite.training.dataset import RoboMMEDataset
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from mme_vla_suite.models.config.utils import get_history_config


def mixture_weights(lengths: list[int], extra_fraction) -> list[float]:
    """Per-sample weights that draw `extra_fraction` of a batch from the extra roots (lengths[1:]) together and
    the rest from the main root, whatever their sizes; within a group every sample is equally likely. A sequence
    of fractions gives every extra root its own share of the batch (uniform within each root)."""
    if len(lengths) < 2 or any(n <= 0 for n in lengths):
        raise ValueError("Mixing needs a main root and at least one non-empty extra root")
    if isinstance(extra_fraction, (int, float)):
        if not 0.0 < extra_fraction < 1.0:
            raise ValueError("extra_fraction must lie strictly between 0 and 1")
        extra_total = sum(lengths[1:])
        shares = [extra_fraction * n / extra_total for n in lengths[1:]]
    else:
        shares = [float(f) for f in extra_fraction]
        if len(shares) != len(lengths) - 1 or any(f <= 0.0 for f in shares) or sum(shares) >= 1.0:
            raise ValueError("One positive share per extra root is needed, summing to less than 1")
    weights = [(1.0 - sum(shares)) / lengths[0]] * lengths[0]
    for n, share in zip(lengths[1:], shares):
        weights += [share / n] * n
    return weights



class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader
        self._total_samples = len(data_loader._data_loader.dataset)

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._data_loader:
            yield HistAugObservation.from_dict(batch), batch["actions"]
            

def create_data_loader(
    dataset_path: str,
    data_config: _config.DataConfig,
    history_config: str | DictConfig | None,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    extra_dataset_paths: tuple[str, ...] = (),
    extra_fraction: float = 0.5,
) -> DataLoader[tuple[HistAugObservation, _model.Actions]]:
    """Samples from `dataset_path`; with `extra_dataset_paths` (e.g. a correction-data root built next to the
    original, same layout, episode ids continuing the original numbering) a weighted sampler draws
    `extra_fraction` of every batch from the extra roots and the rest from the main root."""
    history_config = get_history_config(history_config)

    roots = [dataset_path, *extra_dataset_paths]
    datasets = [RoboMMEDataset(dataset_path=root, data_config=data_config, history_config=history_config,
                               action_horizon=action_horizon) for root in roots]
    sampler = None
    if extra_dataset_paths:
        import torch

        lengths = [len(d) for d in datasets]
        logging.info(f"mixing roots {roots} with sample counts {lengths}, extra fraction {extra_fraction}")
        generator = torch.Generator()
        generator.manual_seed(seed)
        sampler = torch.utils.data.WeightedRandomSampler(mixture_weights(lengths, extra_fraction),
                                                         num_samples=sum(lengths), replacement=True,
                                                         generator=generator)
        dataset = torch.utils.data.ConcatDataset(datasets)
    else:
        dataset = datasets[0]

    dataset = transform_dataset(
        dataset, data_config, skip_norm_stats=skip_norm_stats)

    local_batch_size = batch_size // jax.process_count()
    logging.info(f"local_batch_size: {local_batch_size}")

    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=sharding,
        shuffle=shuffle,
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework="jax",
    )

    return DataLoaderImpl(data_config, data_loader)