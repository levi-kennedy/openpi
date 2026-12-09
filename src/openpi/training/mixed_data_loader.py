"""Proportional minibatches from independent local LeRobot datasets.

One frame index selects one observation and its episode-bounded action chunk.
Each source reshuffles independently on exhaustion. Fractional batch quotas are
carried forward, rather than rounded to the same biased counts on every step.
"""

import dataclasses
import logging
import multiprocessing
from pathlib import Path
import time

import jax
import numpy as np
import torch

import openpi.models.model as model
import openpi.training.data_loader as loaders


def validate_proportions(proportions, count):
    weights = np.asarray(proportions, dtype=np.float64)
    if weights.shape != (count,) or count == 0:
        raise ValueError("Provide one proportion per dataset, and at least one dataset.")
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-8):
        raise ValueError("Proportions must be finite, nonnegative, and sum to 1.")
    return weights / weights.sum()


class ProportionalBatchSampler:
    """Infinite batches of (source, frame) indices, reproducible for a given seed."""

    def __init__(self, lengths, proportions, batch_size, seed=0):
        self.lengths = tuple(lengths)
        self.weights = validate_proportions(proportions, len(lengths))
        if batch_size < 1 or any(n < 1 for n in lengths):
            raise ValueError("Batch size and dataset lengths must be positive.")
        self.batch_size = batch_size
        self.seed = seed

    def __iter__(self):
        streams = np.random.SeedSequence(self.seed).spawn(len(self.lengths) + 1)
        rngs = [np.random.default_rng(seed) for seed in streams[:-1]]
        batch_rng = np.random.default_rng(streams[-1])
        orders = [rng.permutation(n) for rng, n in zip(rngs, self.lengths, strict=True)]
        positions = [0] * len(orders)
        quotas = self.weights * self.batch_size
        # Avoid floating-point artifacts around exact integer quotas.
        quotas = np.where(np.isclose(quotas, np.rint(quotas), rtol=0, atol=1e-12), np.rint(quotas), quotas)
        base = np.floor(quotas).astype(int)
        remainder = self.batch_size - int(base.sum())
        debt = np.zeros_like(quotas)
        while True:
            counts = base.copy()
            debt += quotas - base
            if remainder:
                eligible = np.where(self.weights > 0, debt, -np.inf)
                winners = np.argsort(-eligible, kind="stable")[:remainder]
                counts[winners] += 1
                debt[winners] -= 1
            batch = []
            for source, count in enumerate(counts):
                for _ in range(int(count)):
                    if positions[source] == self.lengths[source]:
                        orders[source] = rngs[source].permutation(self.lengths[source])
                        positions[source] = 0
                    batch.append((source, int(orders[source][positions[source]])))
                    positions[source] += 1
            batch_rng.shuffle(batch)
            yield batch


class MixedDataset:
    def __init__(self, datasets):
        self.datasets = datasets

    def __getitem__(self, index):
        source, frame = index
        return source, self.datasets[source][frame]

    def __len__(self):
        return sum(len(dataset) for dataset in self.datasets)


def collate_mixed(items):
    sources, samples = zip(*items, strict=True)
    batch = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs]), *samples)
    return np.asarray(sources, dtype=np.int64), batch


class MixedDataLoader:
    def __init__(self, datasets, data_config, proportions, config, sharding=None):
        if jax.process_count() != 1:
            raise NotImplementedError("Mixed loading supports one JAX process (with one or multiple GPUs).")
        self._data_config = data_config
        self.lengths = np.asarray([len(d) for d in datasets])
        self.weights = validate_proportions(proportions, len(datasets))
        self._sharding = sharding or jax.sharding.NamedSharding(
            jax.sharding.Mesh(jax.devices(), ("B",)), jax.sharding.PartitionSpec("B")
        )
        sampler = ProportionalBatchSampler(self.lengths, self.weights, config.batch_size, config.seed)
        self._loader = torch.utils.data.DataLoader(
            MixedDataset(datasets),
            batch_sampler=sampler,
            num_workers=config.num_workers,
            multiprocessing_context=multiprocessing.get_context("spawn") if config.num_workers else None,
            persistent_workers=config.num_workers > 0,
            collate_fn=collate_mixed,
            worker_init_fn=loaders._worker_init_fn,  # noqa: SLF001 -- same worker setup as the standard loader
            generator=torch.Generator().manual_seed(config.seed),
        )
        self._totals = np.zeros(len(datasets), dtype=np.int64)
        self._counts = self._totals.copy()
        self._wait_seconds = 0.0

    def data_config(self):
        # Checkpoint saving uses these same shared normalization assets.
        return self._data_config

    def metrics(self):
        result = {"data/wait_seconds": self._wait_seconds}
        for i in range(len(self.lengths)):
            prefix = f"data/source_{i}"
            result.update(
                {
                    f"{prefix}/requested_fraction": float(self.weights[i]),
                    f"{prefix}/batch_samples": int(self._counts[i]),
                    f"{prefix}/samples_since_start": int(self._totals[i]),
                    f"{prefix}/completed_passes": int(self._totals[i] // self.lengths[i]),
                }
            )
        return result

    def __iter__(self):
        self._totals[:] = 0
        iterator = iter(self._loader)
        while True:
            start = time.perf_counter()
            sources, batch = next(iterator)
            self._wait_seconds = time.perf_counter() - start
            # Count delivered samples, not prefetched sampler indices.
            self._counts = np.bincount(sources, minlength=len(self.lengths))
            self._totals += self._counts
            batch = jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
            yield model.Observation.from_dict(batch), batch["actions"]


def prepare_datasets(config, paths, proportions, *, allow_mixed_fps=False):
    """Validate inputs before creating any training output; share the config's stats."""
    weights = validate_proportions(proportions, len(paths))
    roots = [Path(path).expanduser().resolve() for path in paths]
    if len(set(roots)) != len(roots):
        raise ValueError("Duplicate dataset paths; combine their proportions instead.")
    if config.val_split:
        raise ValueError("train_mixed.py does not implement validation splitting; set --val-split=0.")
    shared = config.data.create(config.assets_dirs, config.model)
    if shared.rlds_data_dir is not None or shared.norm_stats is None or shared.asset_id is None:
        raise ValueError("Use a LeRobot config with explicit shared normalization assets and an asset ID.")
    datasets, metadata = [], []
    signature = None
    for root in roots:
        if not (root / "meta/info.json").is_file() or not (root / "data").is_dir():
            raise ValueError(f"Expected a LeRobot root containing meta/info.json and data/: {root}")
        meta = loaders.lerobot_dataset.LeRobotDatasetMetadata(str(root), root=root)
        if meta.total_frames < 1 or not np.isfinite(meta.fps) or meta.fps <= 0:
            raise ValueError(f"Empty dataset or invalid FPS: {root}")
        # Each source resolves prompts and action timestamps using its own metadata.
        source_config = dataclasses.replace(shared, repo_id=str(root), local_files_only=True)
        dataset = loaders.create_torch_dataset(source_config, config.model.action_horizon, config.model)
        transformed = loaders.transform_dataset(dataset, source_config)
        sample = transformed[0]
        leaves, structure = jax.tree.flatten(sample)
        current = (structure, [(np.asarray(x).shape, np.asarray(x).dtype.str) for x in leaves])
        if signature is not None and current != signature:
            raise ValueError(f"Transformed sample structure/shapes/dtypes differ: {root}")
        signature = current
        for key in ("state", "actions"):
            if not np.isfinite(sample[key]).all():
                raise ValueError(f"Nonfinite transformed {key}: {root}")
        datasets.append(transformed)
        metadata.append({"path": str(root), "frames": len(dataset), "fps": meta.fps})
    rates = [source["fps"] for source in metadata]
    if len(set(rates)) > 1:
        if not allow_mixed_fps:
            raise ValueError(
                f"Dataset frame rates differ: {rates}. Resample the data or explicitly pass --allow-mixed-fps. "
                "This flag accepts different physical action horizons; it does not resample."
            )
        logging.warning("Mixed FPS %s explicitly accepted; action chunks have different physical durations.", rates)
    stats = {
        key: {
            name: None if value is None else np.asarray(value).tolist()
            for name, value in dataclasses.asdict(stat).items()
        }
        for key, stat in shared.norm_stats.items()
    }
    manifest = {
        "sources": metadata,
        "proportions": weights.tolist(),
        "batch_size": config.batch_size,
        "seed": config.seed,
        "action_horizon": config.model.action_horizon,
        "allow_mixed_fps": allow_mixed_fps,
        "normalization_asset_id": shared.asset_id,
        "normalization_stats": stats,
        "resume_sampling": "Sampler restarts from its seed; model/optimizer resume normally.",
    }
    return datasets, shared, manifest
