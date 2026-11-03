"""Convert manifest-published RoboDM episodes to this checkout's LeRobot v2.1 API.

Run with .venv/bin/python examples/ur5/convert_vla_to_lerobot.py --help.
Requires the installed robodm package used to record the .vla files. No simulator
or ROS imports are needed. Existing output directories are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

SOURCE = Path("/home/levi/projects/rl_vla/data/ik_lift/pilot_002")
REFERENCE = Path("/home/levi/.cache/huggingface/lerobot/ur5e_2f85_marker_in_bowl_231_320")
OUTPUT = Path("/home/levi/projects/openpi/data/lift_marker_subtask_lerobot")
MAPPING = {
    "image": "state/base_rgb",
    "wrist_image": "state/wrist_rgb",
    "state": "state/joint_state",
    "action": "action",
}
JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
    "finger_joint",
]


def read_json(path):
    return json.loads(path.read_text())


def source_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Source path escapes run directory: {relative}")
    return path


def select_episodes(source, split):
    rows = [json.loads(line) for line in (source / "manifest.jsonl").read_text().splitlines() if line.strip()]
    selected = []
    seen = set()
    for row in rows:
        if row["episode_id"] in seen:
            raise ValueError(f"Duplicate manifest episode: {row['episode_id']}")
        seen.add(row["episode_id"])
        if row["accepted"] is not True or (split != "all" and row["split"] != split):
            continue
        summary = read_json(source_path(source, row["summary"]))
        for key in ("episode_id", "trajectory", "accepted", "split", "transitions"):
            if row[key] != summary[key]:
                raise ValueError(f"Manifest/summary mismatch: {row['episode_id']} {key}")
        if summary["reset_state"]["robot"]["joint_names"][:7] != JOINTS:
            raise ValueError(f"Unexpected joint order in {row['episode_id']}")
        selected.append((row, summary))
    if not selected:
        raise ValueError(f"No accepted episodes for split {split}")
    return rows, selected


def validate_arrays(arrays, summary, features):
    """Reject corrupted or misaligned episodes instead of padding/truncating them."""
    count = summary["transitions"]
    if count <= 0 or set(arrays) != set(summary["streams"]):
        raise ValueError("Empty episode or unexpected stream names")
    for key, spec in summary["streams"].items():
        value = np.asarray(arrays[key])
        if value.shape != (count, *spec["shape"]) or value.dtype.str != spec["dtype"]:
            raise ValueError(f"Shape/dtype mismatch: {key}")
        if hashlib.sha256(value.tobytes(order="C")).hexdigest() != spec["sha256"]:
            raise ValueError(f"Source checksum mismatch: {key}")
    for target, key in MAPPING.items():
        value = arrays[key]
        shape = tuple(features[target]["shape"])
        if target in ("image", "wrist_image"):
            shape = (shape[1], shape[2], shape[0])
            if value.dtype != np.uint8:
                raise ValueError(f"Expected uint8 RGB: {key}")
        elif value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Expected finite float32: {key}")
        if value.shape != (count, *shape):
            raise ValueError(f"Source does not match reference feature: {target}")
    if not np.array_equal(arrays["episode/recording_index"], np.arange(count)):
        raise ValueError("Nonconsecutive recording indices")
    if not np.all(np.diff(arrays["episode/step"]) == 1):
        raise ValueError("Nonconsecutive simulation steps")
    dt = summary["control_dt"]
    if not np.allclose(arrays["episode/control_dt"], dt, rtol=0, atol=1e-12):
        raise ValueError("Inconsistent control period")
    if not np.allclose(arrays["episode/frame_time"], arrays["episode/step"] * dt, rtol=0, atol=1e-12):
        raise ValueError("Inconsistent frame timestamps")
    if arrays["episode/next_observation_is_reset"].any():
        raise ValueError("Reset observation in episode")
    if not arrays["done"][-1] or arrays["done"][:-1].any():
        raise ValueError("Invalid episode boundary")
    for key in ("joint_state", "base_rgb", "wrist_rgb"):
        if not np.array_equal(arrays[f"new_state/{key}"][:-1], arrays[f"state/{key}"][1:]):
            raise ValueError(f"Discontinuous observations: {key}")


def verify_parquet(path, arrays, episode_index, start_index, fps):
    """Check every saved action/state and decoded RGB pixel against its source."""
    table = pq.read_table(path)
    count = len(arrays["action"])
    if table.num_rows != count:
        raise ValueError("Output frame count mismatch")
    for target, key in MAPPING.items():
        values = table[target].to_pylist()
        if target in ("image", "wrist_image"):
            for i, value in enumerate(values):
                with Image.open(io.BytesIO(value["bytes"])) as image:
                    if not np.array_equal(np.asarray(image), arrays[key][i]):
                        raise ValueError(f"Output image mismatch: {target}, frame {i}")
        elif not np.array_equal(np.asarray(values, dtype=np.float32), arrays[key]):
            raise ValueError(f"Output numeric mismatch: {target}")
    for key, expected in {
        "frame_index": np.arange(count),
        "index": np.arange(start_index, start_index + count),
        "episode_index": np.full(count, episode_index),
    }.items():
        if not np.array_equal(table[key].to_numpy(), expected):
            raise ValueError(f"Output index mismatch: {key}")
    if not np.allclose(table["timestamp"].to_numpy(), np.arange(count) / fps, rtol=0, atol=1e-5):
        raise ValueError("Output timestamp mismatch")


def convert(args):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    from robodm.trajectory import Trajectory

    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    # The reference dataset is a format template: only meta/info.json is read.
    # It supplies the v2.1 version check, feature names/shapes/dtypes, and robot_type
    # so the output matches the existing training dataset. Its FPS is recorded
    # only for comparison; output timing comes from the source recordings.
    # No reference images, demonstrations, prompts, or normalization statistics
    # are copied. These schema definitions could be hardcoded instead, but using
    # a reference keeps the format tied to the user's existing LeRobot dataset.
    reference = read_json(args.reference / "meta/info.json")
    if reference["codebase_version"] != "v2.1":
        raise ValueError("Expected a LeRobot v2.1 reference dataset")
    # v2.1's add_frame validator compares shapes to tuples, whereas info.json
    # necessarily stores them as JSON lists.
    features = {
        key: {**reference["features"][key], "shape": tuple(reference["features"][key]["shape"])} for key in MAPPING
    }
    if any(features[key]["dtype"] != "image" for key in ("image", "wrist_image")):
        raise ValueError("Reference must use embedded images")
    rows, selected = select_episodes(source, args.split)
    periods = [summary["control_dt"] for _, summary in selected]
    if not all(np.isfinite(dt) and dt > 0 for dt in periods):
        raise ValueError("Invalid source control period")
    fps = round(1 / periods[0])
    if fps <= 0 or not np.allclose(periods, 1 / fps, rtol=0, atol=1e-12):
        raise ValueError("Source episodes must share an integer frame rate")
    prompts = [args.prompt or summary.get("subtask_prompt") for _, summary in selected]
    if not all(isinstance(prompt, str) and prompt.strip() for prompt in prompts):
        raise ValueError("Missing subtask_prompt; specify --prompt explicitly")
    # The legacy API requires a nonexistent root. Accept a user-created empty
    # destination; rmdir refuses to remove it if anything appeared meanwhile.
    if output.exists():
        output.rmdir()
    dataset = LeRobotDataset.create(
        repo_id=output.name,
        root=output,
        fps=fps,
        features=features,
        robot_type=reference["robot_type"],
        use_videos=False,
        image_writer_threads=4,
    )
    provenance = []
    try:
        for index, ((row, summary), prompt) in enumerate(zip(selected, prompts, strict=True)):
            trajectory = Trajectory(str(source_path(source, row["trajectory"])), mode="r")
            try:
                arrays = trajectory.load(return_type="numpy")
            finally:
                trajectory.close()
            validate_arrays(arrays, summary, features)
            start_index = dataset.meta.total_frames
            for i in range(row["transitions"]):
                dataset.add_frame({**{key: arrays[value][i] for key, value in MAPPING.items()}, "task": prompt})
            dataset.save_episode()
            verify_parquet(output / dataset.meta.get_data_file_path(index), arrays, index, start_index, fps)
            provenance.append({**row, "lerobot_episode_index": index, "task": prompt})
            print(
                f"Verified {index + 1}/{len(selected)}: {row['episode_id']} ({row['transitions']} frames)", flush=True
            )
            del arrays
    finally:
        dataset.stop_image_writer()
    report = {
        "source": str(source),
        "reference": str(args.reference.resolve()),
        "split": args.split,
        "fps": fps,
        "reference_fps": reference["fps"],
        "total_episodes": dataset.meta.total_episodes,
        "total_frames": dataset.meta.total_frames,
        "excluded_episodes": [r for r in rows if r["episode_id"] not in {p["episode_id"] for p in provenance}],
        "mapping": MAPPING,
        "joint_order": JOINTS,
        "action_semantics": "Recorded absolute joint targets, unchanged; no delta conversion or clipping",
        "image_semantics": "Recorded RGB bytes, unchanged; no cropping or resizing",
        "timestamps": "Rebased to zero within each episode; original control period preserved",
        "validation": "All source stream checksums and all output state/action values and RGB pixels verified",
        "episodes": provenance,
    }
    (output / "meta/conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Complete: {dataset.meta.total_episodes} episodes, {dataset.meta.total_frames} frames at {fps} Hz -> {output}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Run directory containing manifest.jsonl and episodes")
    parser.add_argument("--reference", type=Path, default=REFERENCE, help="LeRobot dataset containing meta/info.json")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Destination dataset directory (must be absent or empty)")
    # Filter existing source-manifest labels; this does not create a new split.
    # "train" selects accepted training episodes, "validation" selects accepted
    # validation episodes, and "all" includes both. Rejected episodes are always
    # excluded. For pilot_002, these choices yield 92, 6, and 98 episodes.
    # Separate validation data lets evaluation use demonstrations unseen during
    # training. With "all", original labels remain in meta/conversion.json, but
    # the current openpi training configuration does not hold those episodes out.
    parser.add_argument(
        "--split",
        choices=("train", "validation", "all"),
        default="all",
        help="Only accepted episodes are included. Default: all accepted train and validation episodes.",
    )
    parser.add_argument("--prompt", help="Override each episode's subtask_prompt")
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
