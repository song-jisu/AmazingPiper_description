"""Depth reliability for stationary objects. Lengths in metres, diagnostics in mm."""

import cv2
import numpy as np


def aligned_depth(frame):
    if "depths" not in frame:
        return frame["z"], None
    stack = frame["depths"]
    scale = float(frame["scale"])
    if stack.ndim != 3 or not len(stack) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid depth burst")
    # Keep the same majority-valid requirement as the camera audit.
    return np.median(stack, axis=0) * scale, (stack, scale)


def reliability(mask, valid, residual, face, hit, burst):
    """Freeze weights at the contour solution so optimization cannot drop hard rays."""
    interior = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8))[mask] > 0
    temporal = np.ones(len(face))
    if burst is not None:
        stack, scale = burst
        z = stack[:, mask].astype(float) * scale
        ok = np.isfinite(z) & (z > 0.1)
        count = np.maximum(ok.sum(0), 1)
        mean = np.where(ok, z, 0).sum(0) / count
        var = np.where(ok, (z - mean) ** 2, 0).sum(0) / count
        temporal = ok.mean(0) / (1 + var / 0.004**2)
    weights = np.zeros(len(face))
    diagnostics = {}
    for axis, label in enumerate(("x", "y", "top")):
        area = hit & interior & (face == axis)
        used = area & valid
        n = int(used.sum())
        coverage = n / max(1, int(area.sum()))
        row = {"interior": int(area.sum()), "valid": n, "coverage": coverage}
        diagnostics[label] = row
        if n < 12:
            row["confidence"] = 0.0
            continue
        e = residual[used] * 1000
        bias = np.median(e)
        sigma = 1.4826 * np.median(abs(e - bias))
        # Heuristic scales. Coherent bias is not reduced by collecting more pixels.
        quality = coverage / ((1 + (bias / 4) ** 4) * (1 + (sigma / 5) ** 2))
        weights[used] = quality * temporal[used] / (1 + (e / 6) ** 2)
        row.update(
            bias_mm=float(bias),
            mad_sigma_mm=float(sigma),
            confidence=float(weights[used].mean()),
        )
    return weights, diagnostics
