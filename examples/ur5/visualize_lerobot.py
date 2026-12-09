"""View a local LeRobot episode in Rerun with both cameras and joint signals."""

import argparse
from pathlib import Path

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import rerun as rr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Dataset directory containing meta/ and data/ (not the data/ subdirectory)",
    )
    parser.add_argument("--episode", type=int, default=0, help="Episode index (default: 0)")
    parser.add_argument("--save", type=Path, help="Save an .rrd recording instead of opening a viewer")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not (root / "meta/info.json").is_file():
        parser.error(f"Missing {root / 'meta/info.json'}; --root must point to the dataset directory")
    if args.episode < 0:
        parser.error("--episode must be nonnegative")

    dataset = LeRobotDataset(repo_id=root.name, root=root, episodes=[args.episode])
    rr.init(f"{root.name}/episode_{args.episode}", spawn=args.save is None)
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        rr.save(args.save)

    for i in range(len(dataset)):
        frame = dataset[i]
        rr.set_time("frame", sequence=int(frame["frame_index"].item()))
        rr.set_time("time", duration=float(frame["timestamp"].item()))

        for key in ("image", "wrist_image"):
            image = frame[key].numpy().transpose(1, 2, 0)
            image = np.clip(np.rint(image * 255), 0, 255).astype(np.uint8)
            rr.log(f"cameras/{key}", rr.Image(image))

        for key in ("state", "action"):
            for joint, value in enumerate(frame[key]):
                rr.log(f"{key}/joint_{joint}", rr.Scalars(float(value)))

    recording = rr.get_global_data_recording()
    if recording is not None:
        recording.flush()
    print(f"Loaded episode {args.episode}: {len(dataset)} frames.")
    if args.save is not None:
        print(f"Saved recording to {args.save}")


if __name__ == "__main__":
    main()
