"""Train with explicit per-dataset minibatch proportions and shared normalization."""

import argparse
import logging

# Import the normal trainer first so its runtime environment setup precedes JAX.
if __package__:
    from . import train
else:
    import train

from openpi.training import config as training_config
from openpi.training import mixed_data_loader


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Remaining options (e.g. --exp-name, --batch-size, --num-workers) are passed to train.py's config parser.",
    )
    parser.add_argument(
        "config_name", help="Existing training config; also selects model, transforms and normalization"
    )
    parser.add_argument("--data-paths", nargs="+", required=True, help="Local LeRobot roots containing meta/ and data/")
    parser.add_argument("--data-proportions", nargs="+", type=float, required=True, help="Fractions summing to one")
    parser.add_argument("--allow-mixed-fps", action="store_true", help="Accept differing FPS without resampling")
    parser.add_argument("--dry-run", action="store_true", help="Validate and assemble one batch without training")
    args, overrides = parser.parse_known_args()
    config = training_config.cli([args.config_name, *overrides])
    datasets, shared, metadata = mixed_data_loader.prepare_datasets(
        config, args.data_paths, args.data_proportions, allow_mixed_fps=args.allow_mixed_fps
    )

    def factory(config, *, sharding=None, shuffle=True):
        del shuffle  # Mixing always shuffles each source and the combined batch.
        return mixed_data_loader.MixedDataLoader(datasets, shared, args.data_proportions, config, sharding)

    if args.dry_run:
        loader = factory(config)
        observations, actions = next(iter(loader))
        print("Sources:", metadata["sources"])
        print("State shape:", observations.state.shape, "action shape:", actions.shape)
        print("Mixture metrics:", loader.metrics())
        return
    if config.resume:
        logging.warning("Resuming model/optimizer, but mixed-data sampling restarts from the configured seed.")
    train.main(config, data_loader_factory=factory, run_metadata=metadata)


if __name__ == "__main__":
    main()
