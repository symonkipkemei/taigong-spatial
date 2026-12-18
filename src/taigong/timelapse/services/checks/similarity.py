"""Image similarity helpers shared by the checks (pure numpy)."""

from __future__ import annotations

import numpy as np


def gray(img: np.ndarray) -> np.ndarray:
    return img[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32) if img.ndim == 3 else img


def _box(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over k×k windows (valid region), via an integral image."""
    c = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def ssim(a: np.ndarray, b: np.ndarray, k: int = 7) -> float:
    """Mean structural similarity of two images of equal size, values in [0, 1]."""
    x, y = gray(a).astype(np.float64), gray(b).astype(np.float64)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx, my = _box(x, k), _box(y, k)
    vx = _box(x * x, k) - mx * mx
    vy = _box(y * y, k) - my * my
    cxy = _box(x * y, k) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(np.clip(s.mean(), 0.0, 1.0))


def changed_fraction(a: np.ndarray, b: np.ndarray, threshold: float = 0.12) -> float:
    """Share of pixels whose colour changed by more than threshold (0–1 scale)."""
    return float((np.abs(a - b).max(axis=-1) > threshold).mean())


def change_progress(start: np.ndarray, result: np.ndarray, target: np.ndarray,
                    threshold: float = 0.12) -> float:
    """How far `result` got from `start` towards `target`, measured only where start and target
    differ: 1 = reached the target, 0 = still at the start. Whole-frame SSIM misses this when
    the change is local (a band of glazing, new paint)."""
    mask = np.abs(start - target).max(axis=-1) > threshold
    if not mask.any():
        return 1.0
    gap = np.abs(start - target)[mask].mean()
    left = np.abs(result - target)[mask].mean()
    return float(np.clip(1.0 - left / gap, 0.0, 1.0))


def border_drift(a: np.ndarray, b: np.ndarray, band: float = 0.08) -> float:
    """Mean absolute difference in the outer band of the frame, where the scene should not move."""
    h, w = a.shape[:2]
    bh, bw = max(1, int(h * band)), max(1, int(w * band))
    mask = np.zeros((h, w), dtype=bool)
    mask[:bh, :] = mask[-bh:, :] = True
    mask[:, :bw] = mask[:, -bw:] = True
    return float(np.abs(a - b)[mask].mean())
