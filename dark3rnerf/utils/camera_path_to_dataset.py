#!/usr/bin/env python3
import json
import os
import argparse
import numpy as np
from PIL import Image


def reshape_flat_list(flat):
    """Convert a flat list of length 16 into a 4x4 matrix (row-major)."""
    if len(flat) != 16:
        raise ValueError(f"Expected 16 elements, got {len(flat)}")
    return [flat[i * 4 : (i + 1) * 4] for i in range(4)]


def main():
    parser = argparse.ArgumentParser(
        description="Convert a Nerfstudio camera_path.json to a transforms.json."
    )
    parser.add_argument("--camera-path", required=True, help="Path to camera_path.json")
    parser.add_argument(
        "--out-dir", required=True, help="Directory to write transforms.json and frames"
    )
    parser.add_argument(
        "--transforms-file",
        default="transforms.json",
        help="Output transforms.json filename",
    )
    parser.add_argument("--fl_x", type=float, default=313.08, help="Focal length x")
    parser.add_argument("--fl_y", type=float, default=311.47, help="Focal length y")
    parser.add_argument("--cx", type=float, default=258.01, help="Principal point x")
    parser.add_argument("--cy", type=float, default=176.32, help="Principal point y")
    parser.add_argument("--w", type=int, default=512, help="Image width")
    parser.add_argument("--h", type=int, default=352, help="Image height")
    args = parser.parse_args()

    # 1. Load camera_path.json
    with open(args.camera_path, "r") as f:
        cam_path = json.load(f)

    # 2. Build transforms dict
    transforms = {
        "camera_model": "OPENCV",  # or "PINHOLE", "OPENCV_FISHEYE", etc.
        "fl_x": args.fl_x,
        "fl_y": args.fl_y,
        "cx": args.cx,
        "cy": args.cy,
        "w": args.w,
        "h": args.h,
        "frames": [],
    }

    os.makedirs(args.out_dir, exist_ok=True)

    # 3. Iterate over keyframes
    #    Assumes cam_path["path"] is a list of dicts with "camera_to_world"
    for idx, frame in enumerate(cam_path.get("camera_path", [])):
        tm = frame["camera_to_world"]

        matrix4x4 = reshape_flat_list(tm)

        # Dummy image filenames (you can replace with actual renders later)
        fname = f"{idx:06d}.npy"
        transforms["frames"].append(
            {
                "file_path": fname,
                "transform_matrix": matrix4x4,
            }
        )

        linear_image = np.zeros((args.h, args.w, 3), dtype=np.uint8)
        np.save(os.path.join(args.out_dir, fname), linear_image)

    # 4. Write out transforms.json
    out_path = os.path.join(args.out_dir, args.transforms_file)
    with open(out_path, "w") as f:
        json.dump(transforms, f, indent=2)

    print(
        f"Written transforms.json with {len(transforms['frames'])} frames → {out_path}"
    )


if __name__ == "__main__":
    main()
