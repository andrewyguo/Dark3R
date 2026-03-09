#!/usr/bin/env python3
import subprocess
import argparse
import gzip
from pathlib import Path

import os
import subprocess
import argparse
import gzip
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from camera_pipeline.python.pipeline import get_metadata


class ColorSpaceConverter:
    def __init__(self, dng_file, tone_file, device="cpu"):
        metadata = get_metadata(dng_file)

        self.color_correction_1 = torch.tensor(
            [i.decimal() for i in metadata["camera_calibration_1"]],
            dtype=torch.float32,
            device=device,
        ).reshape(3, 3)
        self.color_correction_2 = torch.tensor(
            [i.decimal() for i in metadata["camera_calibration_2"]],
            dtype=torch.float32,
            device=device,
        ).reshape(3, 3)
        self.forward_matrix_1 = torch.tensor(
            [i.decimal() for i in metadata["forward_matrix_1"]],
            dtype=torch.float32,
            device=device,
        ).reshape(3, 3)
        self.forward_matrix_2 = torch.tensor(
            [i.decimal() for i in metadata["forward_matrix_2"]],
            dtype=torch.float32,
            device=device,
        ).reshape(3, 3)
        self.as_shot_neutral = torch.tensor(
            [i.decimal() for i in metadata["as_shot_neutral"]],
            dtype=torch.float32,
            device=device,
        )
        self.black_level = torch.mean(
            torch.tensor(
                [i for i in metadata["black_level"]], dtype=torch.float32, device=device
            )
        )
        self.white_level = torch.tensor(
            [i for i in metadata["white_level"]], dtype=torch.float32, device=device
        )
        self.analog_balance = metadata["analog_balance"]

        D_inv = torch.diag(self.as_shot_neutral)
        self.D = torch.inverse(D_inv)

        self.xyz_to_prophoto = torch.tensor(
            [
                [1.3459433, -0.2556075, -0.0511118],
                [-0.5445989, 1.5081673, 0.0205351],
                [0.0, 0.0, 1.2118128],
            ],
            dtype=torch.float32,
            device=device,
        )
        self.prophoto_to_xyz = torch.inverse(self.xyz_to_prophoto)

        self.xyz_to_srgb = torch.tensor(
            [
                [3.1338561, -1.6168667, -0.4906146],
                [-0.9787684, 1.9161415, 0.0334540],
                [0.0719453, -0.2289914, 1.4052427],
            ],
            dtype=torch.float32,
            device=device,
        )

        with open(tone_file, "r") as f:
            raw = f.read().replace(" ", "").replace("\t", "").replace("\n", "")
            vals = raw.split(",")
            self.tone_curve = torch.tensor(
                [float(v) for v in vals], dtype=torch.float32, device=device
            )
        self.tone_x = torch.linspace(
            0, 1, len(self.tone_curve), dtype=torch.float32, device=device
        )

    def apply_matrix(self, img, M):
        B, C, H, W = img.shape
        M = M.view(1, 3, 3, 1, 1)
        x = img.unsqueeze(1)
        return (M * x).sum(2)

    def apply_color_space_transform(self, img):
        DF = self.forward_matrix_2 @ self.D
        DF = DF @ torch.inverse(self.color_correction_1)
        return self.apply_matrix(img, DF)

    def transform_xyz_to_prophoto(self, xyz):
        return self.apply_matrix(xyz, self.xyz_to_prophoto)

    def transform_prophoto_to_xyz(self, prophoto):
        return self.apply_matrix(prophoto, self.prophoto_to_xyz)

    def transform_xyz_to_srgb(self, xyz):
        return self.apply_matrix(xyz, self.xyz_to_srgb)

    def apply_tone_curve(self, img):
        flat = img.view(-1)
        tx = self.tone_x.to(flat.device)
        ty = self.tone_curve.to(flat.device)
        idx = torch.bucketize(flat, tx, right=True)
        idx = torch.clamp(idx, 1, tx.numel() - 1)
        x0, x1 = tx[idx - 1], tx[idx]
        y0, y1 = ty[idx - 1], ty[idx]
        t = (flat - x0) / (x1 - x0 + 1e-6)
        out = y0 + t * (y1 - y0)
        return out.view_as(img)

    def convert_image(self, raw_imgs, scale=1.0, normalize=False, subtracted=False):
        if subtracted:
            imgs = raw_imgs * scale / (self.white_level)
        else:
            imgs = (
                (raw_imgs - self.black_level)
                * scale
                / (self.white_level - self.black_level)
            )
        xyz = self.apply_color_space_transform(imgs)
        p = self.transform_xyz_to_prophoto(xyz)
        p = self.apply_tone_curve(p)
        x2 = self.transform_prophoto_to_xyz(p)
        s = self.transform_xyz_to_srgb(x2)
        s = torch.clamp(s, 0, 1)
        s = torch.pow(s, 1 / 2.2)
        return torch.clamp(s, 0, 1)


def process_one(path, out_dir, conv, scale, subtracted=False):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            arr = np.load(f)
    else:
        arr = np.load(path)

    if arr.mean() < 1.0:
        arr *= 2**14 - 1
    t = torch.tensor(arr.astype(np.float32))
    if t.ndim == 3:
        t = t.permute(2, 0, 1).unsqueeze(0)
    else:
        raise ValueError(f"unexpected array shape {arr.shape}")
    out = conv.convert_image(t, scale=scale, subtracted=subtracted)[0]
    img = out.permute(1, 2, 0).cpu().numpy()
    img = (img * 255.0).clip(0, 255).astype(np.uint8)
    img_path = Image.fromarray(img)
    img_path.save(
        out_dir / (path.stem + ".png"),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Convert raw .npy/.npy.gz to sRGB png using ColorSpaceConverter"
    )
    parser.add_argument(
        "--input_dir", "-i", help="Directory containing .npy or .npy.gz files"
    )
    parser.add_argument(
        "--output_dir",
        "-o",
        help="Directory where .png files will be saved",
        default=None,
    )
    parser.add_argument(
        "--dng",
        default=f"{os.path.dirname(__file__)}/assets/000001.dng",
        help="Path to source DNG (for metadata)",
    )
    parser.add_argument(
        "--tone",
        default=f"{os.path.dirname(__file__)}/assets/acr3.txt",
        help="Path to tone-curve file",
    )
    parser.add_argument(
        "--scale", type=float, default=1.0, help="Scale factor for raw normalization"
    )
    parser.add_argument(
        "--subtracted",
        action="store_true",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    parser.add_argument(
        "--video",
        action="store_true",
    )
    parser.add_argument(
        "--frame_rate",
        type=int,
        default=3,
    )
    args = parser.parse_args()

    inp = Path(args.input_dir)
    if args.output_dir is None:
        args.output_dir = inp.parent / inp.name.replace("_npy", "_png")
        if args.output_dir == inp:
            args.output_dir = inp.parent / "vis"

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    conv = ColorSpaceConverter(args.dng, args.tone)

    files = list(inp.glob("*.npy")) + list(inp.glob("*.npy.gz"))
    if not files:
        print("No .npy or .npy.gz files found in", inp)
        return

    for p in tqdm(sorted(files), desc="Processing files"):
        out_path = out / (p.stem + ".png")
        if out_path.exists() and not args.overwrite:
            print("→", p.name, "skipped (exists)")
            continue
        try:
            process_one(p, out, conv, args.scale, args.subtracted)
        except Exception as e:
            print("✗", p.name, "failed:", e)
    if args.video:
        video_path = (out.parent / f"000_rgb_video.mp4").resolve()

        print(f"Creating video at {args.frame_rate} fps: {video_path}")
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(args.frame_rate),
            "-pattern_type",
            "glob",
            "-i",
            "*.png",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video_path),
        ]
        try:
            subprocess.run(cmd, cwd=str(out), check=True)
            print("→ Video saved to", video_path)
        except subprocess.CalledProcessError as e:
            print("❌ Video creation failed:", e)


if __name__ == "__main__":
    main()
