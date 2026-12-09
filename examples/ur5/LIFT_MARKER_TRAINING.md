# Adapt the simulation pi0 LoRA model to lifting the marker

From `/home/levi/projects/openpi`, use the existing environment:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 .venv/bin/python scripts/train.py \
  ur5e_2f85_pi0_lora_lift_marker --exp-name=lift_marker_sim_v1
```

The configuration in `src/openpi/training/config.py` loads weights from:

```text
checkpoints/ur5e_2f85_sim_pi0_base_lora_finetune_local/ur5e_2f85_sim_marker_in_bowl_001_050_1/9999/params
```

It preserves the pi0 LoRA model architecture and freeze filter, including the
50-step action horizon and 32-dimensional padded model inputs/outputs. Existing
adapters are loaded from the checkpoint. The optimizer and learning-rate schedule
start fresh, with EMA disabled. The schedule uses 200 warmup steps, a `1e-5` peak,
and cosine decay to `1e-6` over 5,000 training steps, with batch size 32.
Checkpoints are saved and retained every 500 steps for evaluation.

The dataset is `data/lift_marker_subtask_lerobot`: all 98 accepted episodes,
25,552 frames, including the six originally labeled validation. No validation
split is reserved in this experiment. Prompts come from the dataset task:
`Grab the marker and lift it up`.

The input pipeline uses both base and wrist RGB images and seven joint positions.
Recorded absolute arm targets are converted to deltas relative to the current
state; the gripper target stays absolute. Normalization is loaded from the source
checkpoint's `assets/ur5e_2f85_sim_marker_in_bowl_001_050/norm_stats.json`, and will be
saved with the new checkpoints. No normalization-statistics computation is needed
for this configuration. Reusing these statistics is the initial experiment choice;
evaluate performance before deciding whether to recompute them for simulation.

The recorded 30 Hz rate is preserved. A 50-action chunk spans about 1.67 seconds;
deployment should use the corresponding action execution period, rather than the
old dataset's 15 Hz. Evaluate saved checkpoints on the lift task before selecting
one for deployment.

Outputs go into:

```text
checkpoints/ur5e_2f85_pi0_lora_lift_marker/lift_marker_sim_v1/<step>/
```

W&B logging follows the existing training defaults. To disable it, append
`--no-wandb-enabled` to the command. Use a new experiment name for another run.
Only use `--resume` when restarting an interrupted **lift-marker** run with the
same experiment name; do not use it for the initial adaptation. Existing output
directories are protected by default.

The model and robot transforms match `ur5e_2f85_sim_pi0_base_lora_finetune_local`.
The adaptation uses the simulation checkpoint's weights and normalization assets,
while retaining the lower learning rate and frequent checkpoint saves described
above. Use the new experiment name shown here to avoid resuming the previous
adaptation initialized from the real-robot checkpoint.

Serve the resulting simulation adaptation with:

```bash
.venv/bin/python scripts/serve_policy.py --port 8000 \
  --default-prompt "Grab the marker and lift it up" \
  policy:checkpoint --policy.config ur5e_2f85_pi0_lora_lift_marker \
  --policy.dir checkpoints/ur5e_2f85_pi0_lora_lift_marker/lift_marker_sim_v1/4999
```

The updated config expects simulation normalization assets. For older lift-marker
checkpoints from the real-robot initialization, use their original config and asset
ID instead of this updated configuration.
