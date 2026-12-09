# Training with multiple local LeRobot datasets

`scripts/train_mixed.py` uses the existing trainer and config, with a batch sampler
that draws a specified fraction of frames from each local dataset root. Roots must
contain `meta/info.json` and `data/`; do not pass the `data/` subdirectory itself.

For 24 lift-marker samples and 8 original bowl samples per batch:

```bash
python scripts/train_mixed.py ur5e_2f85_sim_pi0_lora_adapt_marker_in_bowl \
  --exp-name=lift_marker_mixed_v1 \
  --data-paths \
    /home/levi/projects/openpi/data/lift_marker_subtask_lerobot \
    /home/levi/.cache/huggingface/lerobot/ur5e_2f85_sim_marker_in_bowl_001_050 \
  --data-proportions 0.75 0.25 \
  --batch-size=32 \
  --num-workers=2 \
  --allow-mixed-fps \
  --dry-run
```

This validates the datasets and assembles one batch without loading model weights
or creating a training run. Remove `--dry-run` to train. Other ordinary config
options, including `--num-train-steps`, `--resume`, and `--wandb-enabled`, pass through
to the existing config parser. The selected config determines the starting
checkpoint and which parameters train; this example inherits its LoRA-only filter.

The example explicitly accepts different frame rates. **`--allow-mixed-fps` does
not resample**: a 50-action chunk at 15 Hz covers twice the time of one at 30 Hz.
Consider resampling datasets to the same control rate before training. By default,
differing frame rates are rejected.

## Sampling and preprocessing

- Provide one nonnegative proportion per path, summing to one. Proportions apply
  to frames, not episodes, independently of dataset sizes.
- Integer quotas are exact per batch. Fractional quotas carry rounding debt into
  later batches, so small positive proportions receive samples over time.
- Each source shuffles independently and reshuffles when exhausted. Smaller
  datasets are revisited more often. A dataset smaller than its batch quota can
  contribute repeated frames within a batch. The final mixed batch is shuffled.
- LeRobot assembles action chunks within each source's episodes, using its FPS
  and its normal end-of-episode padding. Task prompts come from that source.
- All sources use the selected config's transforms and **shared normalization
  assets**, which are also saved with checkpoints. They must have compatible
  camera mappings, state/action dimensions, joint ordering, units, and action
  semantics. Sample structure, shapes, dtypes, and finite state/actions are
  checked at startup; this cannot prove semantic compatibility or validate every
  frame in the dataset.
- One JAX process is supported, including multiple local GPUs. Validation splitting
  is not implemented; `val_split` must be zero.

## Logging and resuming

Training logs include `data/source_N/batch_samples`, `samples_since_start`,
`completed_passes`, and `requested_fraction` in the order of `--data-paths`.
`data/wait_seconds` measures time waiting for the latest host batch, excluding
transfer to the accelerator. Counters track delivered batches, not worker prefetch.

`training_metadata.json` in the experiment directory records the source paths,
frame counts, FPS, proportions, seed, batch size, and normalization stats. Resume
rejects changes to these settings. Use a new experiment name for a new mixture.

Model and optimizer resume normally, but the sampler **restarts from its seed**;
resume does not reproduce the exact uninterrupted sample sequence. Counters also
restart. As in the ordinary training loop, one extra batch is fetched after the
last update.
