# Converting lift-marker RoboDM recordings

Use the existing environment, which has the legacy
`lerobot.common.datasets.lerobot_dataset` API and the recording project's
`robodm` package installed:

```bash
.venv/bin/python examples/ur5/convert_vla_to_lerobot.py
```

The defaults read `rl_vla/data/ik_lift/pilot_002` and use
`ur5e_2f85_marker_in_bowl_231_320/meta/info.json` as the feature template.
The output is `data/lift_marker_subtask_lerobot`. Paths can be changed with
`--source`, `--reference`, and `--output`. A nonempty output is never overwritten;
choose a different output directory when rerunning.

The converter includes all 98 accepted episodes by default (25,552 frames),
combining the manifest's 92 training and 6 validation episodes as requested.
`--split train` selects training episodes only; `--split validation` selects
validation episodes only. Rejected and unpublished episodes are excluded. To export
validation separately:

```bash
.venv/bin/python examples/ur5/convert_vla_to_lerobot.py \
  --split validation --output data/lift_marker_subtask_lerobot_validation
```

The combined output does not hold out validation episodes. This checkout's
openpi data loader does not automatically filter by the original manifest's
split labels, which are retained in `meta/conversion.json` for provenance.

The output is LeRobot v2.1, with per-episode Parquet files, embedded lossless RGB
images, task indices, and the metadata/statistics written by the installed API.

| LeRobot feature | Source stream |
| --- | --- |
| `image` | `state/base_rgb` |
| `wrist_image` | `state/wrist_rgb` |
| `state` | `state/joint_state` |
| `action` | `action` |
| task text | summary `subtask_prompt` (or `--prompt`) |

States and actions contain six arm joints followed by the gripper, in the
existing UR5e policy order. Actions are the recorded absolute commanded joint
targets, paired with their pre-action observations. They are not replaced by
next measured states, clipped, normalized, or converted to deltas. Openpi's
`LeRobotUR5eDataConfig` performs the arm delta conversion during training.

Images remain 224 × 224 RGB without cropping or resizing. The source's 30 Hz
control rate is preserved, rather than relabeling it as the reference's 15 Hz;
episode timestamps start at zero. At the same action horizon, these new chunks
cover half the physical duration of the old dataset. Account for that when
choosing training and deployment timing.

Every source stream is checked against its recorded shape, dtype, and SHA-256
checksum. Episode boundaries, continuity, and timing are checked too. After
each episode is saved, every state/action and decoded image pixel is compared
with the source. Successful completion creates `meta/conversion.json`, which
records the mapping, source episode IDs, original splits, exclusions, and checks.
An interrupted/failed conversion can leave a partial output without this report.

This does not generate openpi's `norm_stats.json` or modify training configs.
Choose normalization statistics when setting up the adaptation experiment;
LeRobot's own episode statistics are a different format.
