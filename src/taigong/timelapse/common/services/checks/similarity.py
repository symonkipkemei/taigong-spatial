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


def edge_map(gray: np.ndarray) -> np.ndarray:
    """Normalised gradient magnitude: the outlines of a scene, independent of its colours."""
    gx, gy = np.zeros_like(gray), np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1] = gray[2:] - gray[:-2]
    e = np.hypot(gx, gy)
    return (e - e.mean()) / (e.std() + 1e-6)


def framing_shift(a: np.ndarray, b: np.ndarray):
    """How far b's outlines moved against a's ((dy, dx) in pixels) and how well they line up
    (phase-correlation peak: 1 = identical outlines; ~0.6 for a relit or edited scene in the
    same place; under ~0.1 when the camera or building moved). Works on grey or RGB arrays."""
    ga = a.mean(axis=-1) if a.ndim == 3 else a
    gb = b.mean(axis=-1) if b.ndim == 3 else b
    fa, fb = np.fft.fft2(edge_map(ga)), np.fft.fft2(edge_map(gb))
    r = fa * np.conj(fb)
    r = np.fft.ifft2(r / (np.abs(r) + 1e-9)).real
    y, x = np.unravel_index(int(r.argmax()), r.shape)
    h, w = r.shape
    dy = y - h if y > h // 2 else y
    dx = x - w if x > w // 2 else x
    return (int(dy), int(dx)), float(r.max())
