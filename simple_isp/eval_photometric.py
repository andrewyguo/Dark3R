#!/usr/bin/env python3
"""
Script to compute image quality metrics (PSNR, SSIM, LPIPS) in RAW space
for a single image reconstruction method against a ground truth dataset.

Outputs results to a JSON file with per-frame and summary statistics.
Includes options for various alignment methods before metric computation.
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import torchmetrics
import torchmetrics.functional as F
from scipy.optimize import minimize
from functools import partial
import json
import matplotlib.pyplot as plt


def mean_correction(input_img, gt_img, epsilon=1e-8):
    """Scales input by mean(gt) / mean(input)."""
    scale = np.mean(gt_img) / (np.mean(input_img) + epsilon)
    return input_img * scale, scale


def median_correction(input_img, gt_img, epsilon=1e-8):
    """Scales input by median(gt) / median(input)."""
    scale = np.median(gt_img) / (np.median(input_img) + epsilon)
    return input_img * scale, scale


def median_plus_shift_correction(input_img, gt_img, epsilon=1e-8):
    """Scales by median and adds a shift."""
    scale = np.median(gt_img) / (np.median(input_img) + epsilon)
    shift = np.median(gt_img) - np.median(input_img * scale)
    return input_img * scale + shift, (scale, shift)


def gamma_correction(input_img, gt_img):
    """Applies a median gamma correction."""
    # Clip to avoid log(0)
    below_zero = np.sum(input_img < 0) / input_img.size * 100
    below_zero_gt = np.sum(gt_img < 0) / gt_img.size * 100
    print(f"  Pixels below 0: {below_zero:.2f}%, GT below 0: {below_zero_gt:.2f}%")

    input_clipped = np.clip(input_img, 1e-8, 1.0)
    gt_clipped = np.clip(gt_img, 1e-8, 1.0)

    # Compute gamma at every pixel and take median
    gamma_vals = np.log(gt_clipped) / np.log(input_clipped)
    gamma = np.median(gamma_vals)
    print(f"  Median Gamma: {gamma:.4f}")
    return input_img**gamma, gamma


def wb_correction(input_img, gt_img):
    """Applies per-channel white balance based on mean."""
    mean_input = np.mean(input_img, axis=(0, 1))
    mean_gt = np.mean(gt_img, axis=(0, 1))
    scale = mean_gt / mean_input
    return input_img * scale, scale


def scale_and_shift_correction(x_in, gt):
    """Finds optimal per-channel scale, shift, and gamma via optimization."""
    # Flatten spatial dims but keep channels
    X = x_in.reshape(-1, x_in.shape[-1])
    Y = gt.reshape(-1, gt.shape[-1])
    C = X.shape[1]

    # Define the objective (MSE over all elements), per-channel scale/shift/gamma
    def objective(s):
        scales = s[:C]
        shifts = s[C : 2 * C]
        gammas = s[2 * C :]
        residual = np.clip((X * scales + shifts), 0, 100) ** gammas - Y
        return np.mean(residual**2)

    # Initial guess: [scales, shifts, gammas]
    x0 = np.concatenate([np.ones(C), np.zeros(C), np.ones(C)])
    bounds = [(0, None)] * C + [(None, None)] * C + [(0.8, 1.3)] * C

    res = minimize(
        objective, x0, method="Powell", bounds=bounds, options={"maxiter": 10000}
    )
    s_opt = res.x[:C]
    shift_opt = res.x[C : 2 * C]
    gamma_opt = res.x[2 * C :]

    out = np.clip((x_in * s_opt + shift_opt), 0, 100) ** gamma_opt
    return out.reshape(x_in.shape), (s_opt, shift_opt, gamma_opt)


def identity_correction(input_img, gt_img, scale=1.0):
    """Applies a fixed exposure scale (or 1.0)."""
    return input_img * scale, scale


def save_raw_comparison_plot(
    ref_raw_tensor: torch.Tensor,
    tgt_raw_tensor: torch.Tensor,
    filename_stem: str,
    plots_dir: Path,
    psnr_value: float,
    ssim_value: float,
    lpips_value: float,
    vis_scale: float,
    raw_diff_max: float,
):
    """
    Save a 1x3 plot: Reference | Target | Abs Diff (mean over channels).
    Accepts RAW tensors in [0, 1] range.
    Uses 'vis_scale' to brighten GT/Target panels.
    Uses 'raw_diff_max' for the difference map's color scale.
    """
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Convert tensors [0, 1] to numpy arrays [0, 1], (H, W, C)
    ref_raw_np = ref_raw_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    tgt_raw_np = tgt_raw_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

    # Create scaled versions for visualization [0, 255] uint8
    ref_viz = np.clip(ref_raw_np * vis_scale * 255.0, 0, 255).astype(np.uint8)
    tgt_viz = np.clip(tgt_raw_np * vis_scale * 255.0, 0, 255).astype(np.uint8)

    # Per-pixel mean absolute difference across channels (in [0, 1] range)
    diff_gray = np.mean(np.abs(ref_raw_np - tgt_raw_np), axis=2)
    mad_value = float(np.mean(diff_gray))

    plt.figure(figsize=(15, 5))
    ax1 = plt.subplot(1, 3, 1)
    ax1.imshow(ref_viz)
    ax1.set_title(f"Reference (RAW x{vis_scale:.1f})")
    ax1.axis("off")

    ax2 = plt.subplot(1, 3, 2)
    ax2.imshow(tgt_viz)
    ax2.set_title(f"Target (RAW x{vis_scale:.1f})")
    ax2.axis("off")

    ax3 = plt.subplot(1, 3, 3)
    # Show difference map in [0, 1] range, capped by raw_diff_max
    im = ax3.imshow(diff_gray, cmap="magma", vmin=0, vmax=raw_diff_max)
    ax3.set_title(f"Abs Diff (0–{raw_diff_max:.3f})")
    ax3.axis("off")
    cbar = plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label("Absolute difference (RAW space)")
    cbar.set_ticks([0, raw_diff_max])
    cbar.set_ticklabels([f"0", f"{raw_diff_max:.3f}"])

    plt.suptitle(
        f"RAW Metrics | PSNR: {psnr_value:.2f} dB | SSIM: {ssim_value:.4f} | LPIPS: {lpips_value:.4f} | MAD: {mad_value:.4f}",
        fontsize=14,
    )

    out_path = plots_dir / f"comparison_raw_{filename_stem}.png"
    plt.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close()
    # print(f"  Saved comparison plot: {out_path.name}") # Optional: for verbose logging


# --- Main Logic ---


def main(args):
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Falling back to CPU.")
        device = "cpu"
    print(f"Using device: {device}")

    viz_dir = Path(args.viz_dir)
    gt_dir = Path(args.gt_dir)
    method_dir = Path(args.method_dir)
    print(f"Processing method directory: {method_dir}")

    correction_funcs = {
        "mean": mean_correction,
        "median": median_correction,
        "medianplusshift": median_plus_shift_correction,
        "gamma": gamma_correction,
        "wb": wb_correction,
        "scaleandshift": scale_and_shift_correction,
        "identity": partial(identity_correction, scale=args.exposure_scale),
    }

    if args.scale_fitting not in correction_funcs:
        print(f"Error: Unknown scale_fitting method '{args.scale_fitting}'")
        print(f"Available methods: {list(correction_funcs.keys())}")
        sys.exit(1)

    correction_func = correction_funcs[args.scale_fitting]
    print(f"Using scale fitting method: {args.scale_fitting}")

    npy_file_paths = sorted(list(method_dir.rglob("*.npy")))
    if not npy_file_paths:
        print(f"Error: No .npy files found in method directory: {method_dir}")
        sys.exit(1)
    print(f"Found {len(npy_file_paths)} .npy files to process.")

    lpips_metric = torchmetrics.image.LearnedPerceptualImagePatchSimilarity(
        net_type="vgg", normalize=True
    ).to(device)

    frame_metrics_list = []
    black_level_norm = args.black_level / args.white_level

    print(f"\n--- Processing method ---")

    for npy_file_path in npy_file_paths[:: args.subsample]:
        rel_npy_path = npy_file_path.relative_to(method_dir)
        gt_npy_path = gt_dir / rel_npy_path

        if not gt_npy_path.exists():
            print(f"Warning: Missing file: {rel_npy_path}. Skipping.")
            continue

        method_npy = np.load(npy_file_path)
        if method_npy.dtype == np.uint16:
            method_npy = method_npy.astype(np.float32) / args.white_level

        gt_npy = np.load(gt_npy_path)
        if gt_npy.dtype == np.uint16:
            gt_npy = gt_npy.astype(np.float32) / args.white_level

        if args.center_crop is not None:
            x1, y1, x2, y2 = args.center_crop
            gt_npy = gt_npy[y1:y2, x1:x2, :]

        method_npy_w_blacklevel = (
            method_npy - black_level_norm if not args.subtracted else method_npy
        )
        gt_npy_w_blacklevel = gt_npy - black_level_norm

        corrected_method_npy, params = correction_func(
            method_npy_w_blacklevel, gt_npy_w_blacklevel
        )

        method_t = (
            torch.from_numpy(corrected_method_npy)
            .float()
            .unsqueeze(0)
            .permute(0, 3, 1, 2)
        )
        gt_t = (
            torch.from_numpy(gt_npy_w_blacklevel)
            .float()
            .unsqueeze(0)
            .permute(0, 3, 1, 2)
        )

        method_t = torch.clamp(method_t, 0, 1).to(device)
        gt_t = torch.clamp(gt_t, 0, 1).to(device)

        frame_metrics = {"frame": rel_npy_path.stem}

        frame_metrics["psnr"] = F.peak_signal_noise_ratio(
            method_t, gt_t, data_range=1.0
        ).item()
        frame_metrics["ssim"] = F.structural_similarity_index_measure(
            method_t, gt_t, data_range=1.0
        ).item()
        frame_metrics["lpips"] = lpips_metric(method_t, gt_t).item()

        if args.save_vis:
            viz_path = viz_dir / rel_npy_path.parent
            viz_path.mkdir(parents=True, exist_ok=True)

            save_raw_comparison_plot(
                ref_raw_tensor=gt_t,
                tgt_raw_tensor=method_t,
                filename_stem=rel_npy_path.stem,
                plots_dir=viz_path,
                psnr_value=frame_metrics["psnr"],
                ssim_value=frame_metrics["ssim"],
                lpips_value=frame_metrics["lpips"],
                vis_scale=args.viz_scale,
                raw_diff_max=args.raw_diff_max,
            )

        frame_metrics_list.append(frame_metrics)

        print(f"  Processed: {rel_npy_path.stem} | PSNR: {frame_metrics['psnr']:.2f}")

    if not frame_metrics_list:
        print("Error: No frames were processed. Exiting.")
        sys.exit(1)

    def get_stats(scores_list):
        scores_np = np.array(scores_list)
        stats = {
            "mean": np.mean(scores_np),
            "median": np.median(scores_np),
            "std": np.std(scores_np),
        }
        return stats

    def get_error_stats(scores_list):
        scores_np = np.array(scores_list)
        stats = {
            "mean": np.mean(scores_np),
            "median": np.median(scores_np),
            "std": np.std(scores_np),
            "rmse": np.sqrt(np.mean(scores_np**2)),
        }
        return stats

    all_psnr = [d["psnr"] for d in frame_metrics_list]
    all_ssim = [d["ssim"] for d in frame_metrics_list]
    all_lpips = [d["lpips"] for d in frame_metrics_list]

    final_results = {
        "scene_name": gt_dir.name,
        "method_dir": str(method_dir),
        "gt_dir": str(gt_dir),
        "correction_method": args.scale_fitting,
        "summary_metrics": {
            "psnr": {**get_stats(all_psnr), "unit": "dB"},
            "ssim": {**get_stats(all_ssim), "unit": "score"},
            "lpips": {**get_error_stats(all_lpips), "unit": "error"},
        },
        "frame_metrics": frame_metrics_list,
    }

    # Save JSON
    output_json_path = Path(args.output_json)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w") as f:
        json.dump(final_results, f, indent=2)

    print("\n--- Final Summary ---")
    summary = final_results["summary_metrics"]
    print(f"  PSNR (Mean):     {summary['psnr']['mean']:.4f}")
    print(f"  SSIM (Mean):     {summary['ssim']['mean']:.4f}")
    print(f"  LPIPS (Mean):    {summary['lpips']['mean']:.4f}")
    print(f"\nResults saved to: {output_json_path}")


# --- Argument Parsing (CHANGED) ---


def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Compute image quality metrics for a single method."
    )

    # --- Paths ---
    parser.add_argument(
        "--gt_dir",
        "-g",
        type=str,
        required=True,
        help="Path to the ground truth .npy files directory.",
    )

    parser.add_argument(
        "--method_dir",
        "-i",
        type=str,
        required=True,
        help="Path to the method output .npy files directory.",
    )

    parser.add_argument(
        "--viz_dir",
        type=str,
        default=None,
        help="Directory to save visualization images.",
    )

    parser.add_argument(
        "--output_json",
        "-o",
        type=str,
        default=None,
        help="Path to save the final results JSON file.",
    )

    parser.add_argument(
        "--dng_path",
        type=str,
        default="simple_isp/assets/000001.dng",
        help="Path to a sample DNG file for camera pipeline setup.",
    )

    parser.add_argument(
        "--acr_path",
        type=str,
        default="simple_isp/assets/acr3.txt",
        help="Path to the ACR file (camera profile).",
    )

    parser.add_argument(
        "--scale_fitting",
        type=str,
        default="medianplusshift",
        choices=[
            "mean",
            "median",
            "medianplusshift",
            "gamma",
            "wb",
            "scaleandshift",
            "identity",
        ],
        help="Method for aligning method output to ground truth.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run metrics on (e.g., 'cpu', 'cuda').",
    )

    parser.add_argument(
        "--viz_scale",
        type=float,
        default=6.0,
        help="Scaling factor for saving RAW visualization PNGs.",
    )

    parser.add_argument(
        "--white_level",
        type=float,
        default=16383,
        help="Sensor white level (e.g., 16383 for 14-bit).",
    )

    parser.add_argument(
        "--black_level", type=float, default=1024, help="Sensor black level."
    )

    parser.add_argument(
        "--exposure_scale",
        type=float,
        default=1.0,
        help="Exposure scale factor to use for 'identity' correction.",
    )

    parser.add_argument("--subsample", type=int, default=1)

    parser.add_argument("--subtracted", action="store_true")
    parser.add_argument(
        "--save_vis", action="store_true", help="Flag to save visualization images."
    )
    parser.add_argument(
        "--raw_diff_max",
        type=float,
        default=0.1,
        help="Max range [0-1] for RAW Abs Diff visualization. Default: 0.1",
    )
    parser.add_argument(
        "--center_crop",
        nargs=4,
        type=int,
        default=None,
    )
    args = parser.parse_args()

    if args.output_json is None:
        args.output_json = Path(args.method_dir).parent.parent / "eval_photometric.json"

    if args.viz_dir is None:
        args.viz_dir = Path(args.method_dir).parent / "metrics_vis"

    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
