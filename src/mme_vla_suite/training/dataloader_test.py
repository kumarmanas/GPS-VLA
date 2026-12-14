import numpy as np
import pytest
import torch

from mme_vla_suite.training.dataloader import mixture_weights


def test_mixture_weights_split_the_batch_by_fraction_not_by_size():
    lengths = [476_857, 3_000]
    w = np.asarray(mixture_weights(lengths, 0.5))
    assert len(w) == sum(lengths)
    main, extra = w[:lengths[0]].sum(), w[lengths[0]:].sum()
    assert abs(main - 0.5) < 1e-9 and abs(extra - 0.5) < 1e-9
    assert np.allclose(w[:lengths[0]], w[0]) and np.allclose(w[lengths[0]:], w[-1])  # uniform within a root


def test_mixture_weights_spread_over_several_extra_roots():
    w = np.asarray(mixture_weights([100, 10, 30], 0.25))
    assert abs(w[:100].sum() - 0.75) < 1e-9 and abs(w[100:].sum() - 0.25) < 1e-9
    assert np.allclose(w[100:110], w[110:140][0])  # every extra sample equally likely


def test_weighted_sampler_draws_the_requested_mix():
    lengths = [900, 100]
    sampler = torch.utils.data.WeightedRandomSampler(mixture_weights(lengths, 0.5), num_samples=20_000,
                                                     replacement=True, generator=torch.Generator().manual_seed(0))
    draws = np.fromiter(iter(sampler), dtype=np.int64)
    extra_share = (draws >= lengths[0]).mean()
    assert abs(extra_share - 0.5) < 0.02


def test_mixture_weights_reject_degenerate_inputs():
    with pytest.raises(ValueError):
        mixture_weights([10], 0.5)
    with pytest.raises(ValueError):
        mixture_weights([10, 0], 0.5)
    with pytest.raises(ValueError):
        mixture_weights([10, 5], 1.0)


def test_per_root_fractions_give_each_extra_root_its_own_share():
    w = np.asarray(mixture_weights([1000, 50, 400], (0.1, 0.3)))
    assert abs(w[:1000].sum() - 0.6) < 1e-9 and abs(w[1000:1050].sum() - 0.1) < 1e-9 and abs(w[1050:].sum() - 0.3) < 1e-9
    assert np.allclose(w[1000:1050], w[1000]) and np.allclose(w[1050:], w[1050])
    with pytest.raises(ValueError):
        mixture_weights([10, 5, 5], (0.5, 0.5))
    with pytest.raises(ValueError):
        mixture_weights([10, 5, 5], (0.3,))
