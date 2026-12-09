import dataclasses
import itertools

import numpy as np
import pytest

from openpi.training import config
from openpi.training import data_loader
from openpi.training import mixed_data_loader as mixed


def test_exact_proportions_and_reproducibility():
    sampler = mixed.ProportionalBatchSampler([100, 20], [0.75, 0.25], 32, seed=42)
    batches = list(itertools.islice(sampler, 12))
    assert batches == list(itertools.islice(sampler, 12))
    for batch in batches:
        assert np.bincount([source for source, _ in batch]).tolist() == [24, 8]


def test_fractional_quota_and_zero_weight():
    batches = list(itertools.islice(mixed.ProportionalBatchSampler([10] * 3, [0.99, 0.01, 0], 7), 100))
    counts = np.bincount([source for batch in batches for source, _ in batch], minlength=3)
    assert counts.tolist() == [693, 7, 0]
    assert all(len(batch) == 7 for batch in batches)


def test_independent_passes():
    batches = list(itertools.islice(mixed.ProportionalBatchSampler([6, 4], [0.5, 0.5], 2), 12))
    for source, length in enumerate([6, 4]):
        indices = [frame for batch in batches for origin, frame in batch if origin == source]
        for start in range(0, 12, length):
            assert sorted(indices[start : start + length]) == list(range(length))


@pytest.mark.parametrize("weights", [[0.1, 0.2], [-0.1, 1.1], [float("nan"), 1], [1]])
def test_invalid_proportions(weights):
    with pytest.raises(ValueError, match="proportion|Proportion"):
        mixed.ProportionalBatchSampler([5, 5], weights, 4)


@pytest.mark.parametrize("workers", [0, 2])
def test_batch_loading(workers):
    cfg = dataclasses.replace(config.get_config("debug"), batch_size=4, num_workers=workers)
    datasets = [data_loader.FakeDataset(cfg.model, n) for n in (8, 3)]
    shared = config.DataConfig()
    loader = mixed.MixedDataLoader(datasets, shared, [0.75, 0.25], cfg)
    iterator = iter(loader)
    for _ in range(4):
        obs, actions = next(iterator)
        assert obs.state.shape[0] == 4
        assert actions.shape == (4, cfg.model.action_horizon, cfg.model.action_dim)
    assert loader.data_config() is shared
    assert loader.metrics()["data/source_0/samples_since_start"] == 12
    assert loader.metrics()["data/source_1/samples_since_start"] == 4
    assert loader.metrics()["data/source_1/completed_passes"] == 1
