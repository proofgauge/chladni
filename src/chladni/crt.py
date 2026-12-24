"""Analog CRT / VHS post-processing: barrel, chroma split, scanlines, tracking."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from chladni.themes import Theme, rgb_f

_GRID_CACHE: dict[tuple[int, int, float], tuple[np.ndarray, np.ndarray]] = {}


def apply_crt(
    frame: np.ndarray,
    amount: float,
    *,
    beat: float = 0.0,
    time: float = 0.0,
    theme: Theme | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Apply CRT/VHS processing. ``amount`` is 0..1. Returns uint8 RGB."""

    amount = float(np.clip(amount, 0.0, 1.0))
    src = _as_uint8(frame)
    if amount <= 1e-6:
        return src

    img = src.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    beat = float(np.clip(beat, 0.0, 1.0))

    barrel = 0.05 + 0.12 * amount
    img = _barrel_distort(img, barrel)

    chroma = (0.35 + 1.7 * amount) * (1.0 + 1.15 * beat)
    img = _chromatic_split(img, chroma)

    scan = 0.12 + 0.30 * amount
    img = _scanlines(img, scan, time=time)

    img = _phosphor_mask(img, 0.08 + 0.18 * amount)

    if amount >= 0.35:
        img = _vhs_tracking(img, amount, time=time, beat=beat, seed=seed)

    noise_amp = 0.008 + 0.022 * amount + 0.012 * beat
    rng = np.random.default_rng((seed + int(time * 1000) + h * 13 + w) & 0xFFFFFFFF)
    noise = rng.normal(0.0, noise_amp, size=img.shape[:2]).astype(np.float32)
    img += noise[..., None]

    # Phosphor bloom
    glow = gaussian_filter(img, sigma=(0.5 + 0.6 * amount, 0.35, 0.0))
    img = np.clip(img * (0.94 - 0.05 * amount) + glow * (0.12 + 0.18 * amount), 0.0, 1.0)

    img = _vignette(img, 0.28 + 0.28 * amount)

    if theme is not None and theme.name == "phosphor":
        tint = np.array(rgb_f(theme.primary), dtype=np.float32)
        luma = img.mean(axis=2, keepdims=True)
        img = np.clip(img * 0.55 + luma * tint * 0.7, 0.0, 1.0)

    # slight curvature darkening already in vignette; lift blacks a hair like a tube
    img = np.clip(img * 0.98 + 0.015 * amount, 0.0, 1.0)
    return (img * 255.0 + 0.5).astype(np.uint8)


def _as_uint8(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.dtype == np.uint8:
        return arr
    if arr.max() <= 1.0:
        return (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _barrel_maps(h: int, w: int, k: float) -> tuple[np.ndarray, np.ndarray]:
    key = (h, w, round(k, 4))
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached
    ys, xs = np.indices((h, w), dtype=np.float32)
    nx = (xs / max(w - 1, 1)) * 2.0 - 1.0
    ny = (ys / max(h - 1, 1)) * 2.0 - 1.0
    r2 = nx * nx + ny * ny
    factor = 1.0 + k * r2
    src_x = ((nx * factor) + 1.0) * 0.5 * (w - 1)
    src_y = ((ny * factor) + 1.0) * 0.5 * (h - 1)
    _GRID_CACHE[key] = (src_y, src_x)
    return src_y, src_x


def _barrel_distort(img: np.ndarray, k: float) -> np.ndarray:
    h, w = img.shape[:2]
    src_y, src_x = _barrel_maps(h, w, k)
    out = np.empty_like(img)
    for c in range(3):
        out[..., c] = map_coordinates(
            img[..., c], [src_y, src_x], order=1, mode="constant", cval=0.0
        )
    return out


def _chromatic_split(img: np.ndarray, pixels: float) -> np.ndarray:
    if pixels < 0.15:
        return img
    h, w = img.shape[:2]
    shift = float(pixels)
    ys, xs = np.indices((h, w), dtype=np.float32)
    out = img.copy()
    out[..., 0] = map_coordinates(img[..., 0], [ys, xs + shift], order=1, mode="nearest")
    out[..., 2] = map_coordinates(img[..., 2], [ys, xs - shift], order=1, mode="nearest")
    return out


def _scanlines(img: np.ndarray, strength: float, time: float) -> np.ndarray:
    h = img.shape[0]
    rows = np.arange(h, dtype=np.float32)
    # rolling scan + static line structure
    roll = 0.5 + 0.5 * np.sin(rows * 0.55 + time * 18.0)
    lines = 1.0 - strength * (0.55 + 0.45 * ((rows.astype(np.int32) % 2) == 0))
    lines *= 0.92 + 0.08 * roll
    return img * lines[:, None, None]


def _phosphor_mask(img: np.ndarray, strength: float) -> np.ndarray:
    w = img.shape[1]
    cols = np.arange(w) % 3
    mask = np.ones((w, 3), dtype=np.float32)
    mask[cols == 0, 0] = 1.0 + 0.18 * strength
    mask[cols == 1, 1] = 1.0 + 0.18 * strength
    mask[cols == 2, 2] = 1.0 + 0.18 * strength
    mask *= 1.0 - 0.10 * strength
    return np.clip(img * mask[None, :, :], 0.0, 1.0)


def _vhs_tracking(
    img: np.ndarray,
    amount: float,
    *,
    time: float,
    beat: float,
    seed: int,
) -> np.ndarray:
    h, w = img.shape[:2]
    out = img.copy()
    rng = np.random.default_rng((seed * 9176 + int(time * 30)) & 0xFFFFFFFF)
    # occasional horizontal tear
    tear_y = int((0.18 + 0.64 * ((np.sin(time * 1.7 + seed) * 0.5) + 0.5)) * (h - 1))
    band = max(2, int(h * (0.008 + 0.016 * amount + 0.012 * beat)))
    y0 = max(0, tear_y - band // 2)
    y1 = min(h, y0 + band)
    shift = int((1 + 7 * amount + 5 * beat) * np.sin(time * 9.0 + seed))
    if shift != 0:
        out[y0:y1] = np.roll(out[y0:y1], shift, axis=1)
    # faint head-switch noise at the bottom
    noise_h = max(2, int(h * 0.018 * amount))
    snow = rng.random((noise_h, w, 1), dtype=np.float32)
    out[-noise_h:] = np.clip(out[-noise_h:] * 0.65 + snow * 0.45 * amount, 0.0, 1.0)
    # tracking shimmer
    shimmer = 0.04 * amount * np.sin(np.arange(h) * 0.2 + time * 22.0)
    out *= (1.0 + shimmer)[:, None, None]
    return np.clip(out, 0.0, 1.0)


def _vignette(img: np.ndarray, strength: float) -> np.ndarray:
    h, w = img.shape[:2]
    ys, xs = np.indices((h, w), dtype=np.float32)
    nx = (xs / max(w - 1, 1)) * 2.0 - 1.0
    ny = (ys / max(h - 1, 1)) * 2.0 - 1.0
    r = np.sqrt(nx * nx * 0.92 + ny * ny)
    vig = np.clip(1.0 - strength * np.clip(r - 0.25, 0.0, 1.0) ** 1.6, 0.15, 1.0)
    return img * vig[..., None]
