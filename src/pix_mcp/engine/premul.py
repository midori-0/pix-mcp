"""Premultiplied-alpha filtering, resampling, and blending primitives.

Prevents dark transparent-black halos during smooth resampling, blurring,
sharpening, antialiased downscaling, and feathered selection blending.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def to_premul(rgba_u8: np.ndarray) -> np.ndarray:
    """Convert straight-alpha uint8 (H, W, 4) to premultiplied float32 (H, W, 4) in [0, 1]."""
    f = rgba_u8.astype(np.float32) * np.float32(1.0 / 255.0)
    a = f[..., 3:4]
    premul = np.empty_like(f, dtype=np.float32)
    premul[..., :3] = f[..., :3] * a
    premul[..., 3:4] = a
    return premul


def from_premul(premul_f32: np.ndarray) -> np.ndarray:
    """Convert premultiplied float32 (H, W, 4) back to straight-alpha uint8 (H, W, 4)."""
    a = np.clip(premul_f32[..., 3:4], np.float32(0.0), np.float32(1.0))
    rgb_p = premul_f32[..., :3]
    nonzero = a > np.float32(1e-7)
    safe_a = np.where(nonzero, a, np.float32(1.0))
    rgb = np.where(nonzero, rgb_p / safe_a, np.float32(0.0))
    rgb = np.clip(rgb, np.float32(0.0), np.float32(1.0))
    out = np.empty(premul_f32.shape, dtype=np.uint8)
    out[..., :3] = np.rint(rgb * np.float32(255.0)).astype(np.uint8)
    out[..., 3:4] = np.rint(a * np.float32(255.0)).astype(np.uint8)
    out[out[..., 3] == 0] = 0
    return out


def premul_lerp(pre_u8: np.ndarray, post_u8: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Premultiplied linear interpolation between pre_u8 and post_u8 with weight in [0, 1].

    `weight` can be shape (H, W) or (H, W, 1) float32 in [0, 1].
    """
    w = weight.astype(np.float32, copy=False)
    if w.ndim == 2:
        w = w[..., None]
    w = np.clip(w, np.float32(0.0), np.float32(1.0))
    p0 = to_premul(pre_u8)
    p1 = to_premul(post_u8)
    blended = (np.float32(1.0) - w) * p0 + w * p1
    return from_premul(blended)


def premul_resize(
    arr: np.ndarray,
    width: int,
    height: int,
    resample: Literal["nearest", "bilinear", "lanczos"] = "lanczos",
) -> np.ndarray:
    """Resize an RGBA uint8 image cleanly; bilinear/lanczos premultiply in float32."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Target dimensions must be > 0, got {(width, height)}")
    if arr.shape[1] == width and arr.shape[0] == height:
        return arr.copy()

    if resample == "nearest":
        img = Image.fromarray(arr, mode="RGBA")
        return np.array(
            img.resize((width, height), Image.Resampling.NEAREST), dtype=np.uint8, copy=True
        )

    pil_filter = (
        Image.Resampling.BILINEAR if resample == "bilinear" else Image.Resampling.LANCZOS
    )
    premul = to_premul(arr)
    resized = np.empty((height, width, 4), dtype=np.float32)
    for ch in range(4):
        plane = Image.fromarray(premul[..., ch], mode="F")
        resized[..., ch] = np.asarray(plane.resize((width, height), pil_filter), dtype=np.float32)

    # Clamp Lanczos overshoot so alpha stays in [0, 1] and premul RGB stays in [0, alpha]
    resized[..., 3] = np.clip(resized[..., 3], np.float32(0.0), np.float32(1.0))
    resized[..., :3] = np.clip(resized[..., :3], np.float32(0.0), resized[..., 3:4])
    return from_premul(resized)


def premul_gaussian_blur(arr: np.ndarray, sigma: float | tuple[float, float]) -> np.ndarray:
    """Premultiplied-alpha Gaussian blur on an RGBA uint8 array."""
    premul = to_premul(arr)
    blurred = np.empty_like(premul, dtype=np.float32)
    for ch in range(4):
        blurred[..., ch] = gaussian_filter(premul[..., ch], sigma=sigma, mode="constant", cval=0.0)
    return from_premul(blurred)


def premul_sharpen(arr: np.ndarray, amount: float = 1.0, radius: float = 1.0) -> np.ndarray:
    """Premultiplied-alpha unsharp mask on an RGBA uint8 array."""
    premul = to_premul(arr)
    blurred = np.empty_like(premul, dtype=np.float32)
    for ch in range(4):
        blurred[..., ch] = gaussian_filter(
            premul[..., ch], sigma=radius, mode="nearest"
        )
    sharpened = premul + np.float32(amount) * (premul - blurred)
    sharpened[..., 3] = np.clip(sharpened[..., 3], np.float32(0.0), np.float32(1.0))
    sharpened[..., :3] = np.clip(sharpened[..., :3], np.float32(0.0), sharpened[..., 3:4])
    return from_premul(sharpened)
