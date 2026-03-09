"""
Color correction utilities for matching predicted images to ground truth.

Uses least squares optimization to find optimal per-channel bias and scale factors.
"""

import numpy as np
from typing import Tuple, Dict, Optional


def compute_optimal_color_correction(
    predicted: np.ndarray, ground_truth: np.ndarray, per_channel: bool = True
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Compute optimal bias and scale to match predicted to ground truth.

    Solves the linear least squares problem:
        ground_truth = scale * predicted + bias

    Args:
        predicted: Predicted image array (H, W, 3)
        ground_truth: Ground truth image array (H, W, 3)
        per_channel: If True, compute separate correction for each RGB channel.
                    If False, compute a single global scale factor (no bias).

    Returns:
        scale: Optimal multiplicative factors (3,) for R, G, B if per_channel, else (1,)
        bias: Optimal bias values (3,) for R, G, B if per_channel, else (1,) of zeros
        metrics: Dictionary containing residuals and R^2 values
    """
    assert predicted.shape == ground_truth.shape, "Images must have the same shape"
    assert predicted.ndim == 3 and predicted.shape[2] == 3, "Images must be (H, W, 3)"

    if per_channel:
        return _compute_per_channel_correction(predicted, ground_truth)
    else:
        return _compute_global_scale_correction(predicted, ground_truth)


def _compute_per_channel_correction(
    predicted: np.ndarray, ground_truth: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Compute per-channel scale and bias."""
    H, W, C = predicted.shape

    # Initialize outputs
    scale = np.zeros(3)
    bias = np.zeros(3)
    metrics = {"residuals": np.zeros(3), "r_squared": np.zeros(3), "mse": np.zeros(3)}

    # Solve for each channel independently
    for c in range(3):
        # Flatten the channel
        pred_flat = predicted[:, :, c].reshape(-1)  # (H*W,)
        gt_flat = ground_truth[:, :, c].reshape(-1)  # (H*W,)

        # Set up the linear system: [pred, 1] * [scale; bias] = gt
        # A shape: (H*W, 2)
        # x shape: (2,) where x = [scale, bias]
        # b shape: (H*W,)
        A = np.stack([pred_flat, np.ones_like(pred_flat)], axis=1)
        b = gt_flat

        # Solve using least squares
        x, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)

        # Extract parameters
        scale[c] = x[0]
        bias[c] = x[1]

        # Compute metrics
        if len(residuals) > 0:
            metrics["residuals"][c] = residuals[0]
        else:
            # Compute manually if not returned by lstsq
            pred_corrected = scale[c] * pred_flat + bias[c]
            residuals_manual = np.sum((gt_flat - pred_corrected) ** 2)
            metrics["residuals"][c] = residuals_manual

        # Compute R^2
        ss_tot = np.sum((gt_flat - np.mean(gt_flat)) ** 2)
        ss_res = metrics["residuals"][c]
        metrics["r_squared"][c] = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        # Compute MSE
        metrics["mse"][c] = metrics["residuals"][c] / (H * W)

    return scale, bias, metrics


def _compute_global_scale_correction(
    predicted: np.ndarray, ground_truth: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Compute a single global scale factor (no bias) for all channels."""
    H, W, C = predicted.shape

    # Flatten all channels together
    pred_flat = predicted.reshape(-1)  # (H*W*3,)
    gt_flat = ground_truth.reshape(-1)  # (H*W*3,)

    # Set up the linear system: pred * scale = gt (no bias term)
    # This is a simple least squares: scale = (pred^T * gt) / (pred^T * pred)
    scale_value = np.dot(pred_flat, gt_flat) / np.dot(pred_flat, pred_flat)

    scale = np.array([scale_value])
    bias = np.array([0.0])

    # Compute metrics
    pred_corrected = scale_value * pred_flat
    residual = np.sum((gt_flat - pred_corrected) ** 2)

    ss_tot = np.sum((gt_flat - np.mean(gt_flat)) ** 2)
    r_squared = 1 - (residual / ss_tot) if ss_tot > 0 else 0.0
    mse = residual / (H * W * C)

    metrics = {
        "residuals": np.array([residual]),
        "r_squared": np.array([r_squared]),
        "mse": np.array([mse]),
    }

    return scale, bias, metrics


def apply_color_correction(
    image: np.ndarray, scale: np.ndarray, bias: np.ndarray
) -> np.ndarray:
    """
    Apply color correction to an image.

    Args:
        image: Input image (H, W, 3)
        scale: Multiplicative factors (3,) for per-channel or (1,) for global
        bias: Bias values (3,) for per-channel or (1,) for global

    Returns:
        Corrected image (H, W, 3)
    """
    corrected = image.copy()

    if len(scale) == 1:
        # Global scale correction
        corrected = scale[0] * image + bias[0]
    else:
        # Per-channel correction
        for c in range(3):
            corrected[:, :, c] = scale[c] * image[:, :, c] + bias[c]

    return corrected


def compute_and_apply_correction(
    predicted: np.ndarray, ground_truth: np.ndarray, per_channel: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Compute and apply color correction in one step.

    Args:
        predicted: Predicted image array (H, W, 3)
        ground_truth: Ground truth image array (H, W, 3)
        per_channel: If True, compute per-channel correction. Otherwise, global scale only.

    Returns:
        corrected: Color-corrected predicted image
        scale: Optimal scale factors
        bias: Optimal bias values
        metrics: Dictionary containing fit metrics
    """
    scale, bias, metrics = compute_optimal_color_correction(
        predicted, ground_truth, per_channel=per_channel
    )
    corrected = apply_color_correction(predicted, scale, bias)
    return corrected, scale, bias, metrics
