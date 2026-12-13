"""Exact W3C Compositing and Blending Level 1 implementation in float32 NumPy.

All 16 blend modes (12 separable + 4 non-separable BT.601 luma/chroma modes) and
exact straight-alpha Porter-Duff source-over / source-atop compositing.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from pix_mcp.model.types import BlendMode

# BT.601 W3C/PDF luma weights
_LUMA_R = np.float32(0.30)
_LUMA_G = np.float32(0.59)
_LUMA_B = np.float32(0.11)


def _lum(c: np.ndarray) -> np.ndarray:
    """W3C Lum(C) = 0.30*R + 0.59*G + 0.11*B, shape (..., 1)."""
    return (
        _LUMA_R * c[..., 0:1] + _LUMA_G * c[..., 1:2] + _LUMA_B * c[..., 2:3]
    ).astype(np.float32, copy=False)


def _clip_color(c: np.ndarray) -> np.ndarray:
    """W3C ClipColor(C) preserving luma when channels fall outside [0, 1]."""
    l = _lum(c)
    n = np.min(c, axis=-1, keepdims=True)
    x = np.max(c, axis=-1, keepdims=True)

    diff_low = l - n
    safe_low = np.where(diff_low != 0.0, diff_low, np.float32(1.0))
    c = np.where(n < 0.0, l + ((c - l) * l) / safe_low, c)

    diff_high = x - l
    safe_high = np.where(diff_high != 0.0, diff_high, np.float32(1.0))
    c = np.where(x > 1.0, l + ((c - l) * (np.float32(1.0) - l)) / safe_high, c)

    return np.clip(c, np.float32(0.0), np.float32(1.0))


def _set_lum(c: np.ndarray, l: np.ndarray) -> np.ndarray:
    """W3C SetLum(C, l)."""
    d = l - _lum(c)
    return _clip_color(c + d)


def _sat(c: np.ndarray) -> np.ndarray:
    """W3C Sat(C) = max(R, G, B) - min(R, G, B), shape (..., 1)."""
    return np.max(c, axis=-1, keepdims=True) - np.min(c, axis=-1, keepdims=True)


def _set_sat(c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """W3C SetSat(C, s) vectorized across all pixels."""
    order = np.argsort(c, axis=-1)
    c_sorted = np.take_along_axis(c, order, axis=-1)
    c_min = c_sorted[..., 0:1]
    c_mid = c_sorted[..., 1:2]
    c_max = c_sorted[..., 2:3]

    span = c_max - c_min
    has_sat = span > np.float32(0.0)
    safe_span = np.where(has_sat, span, np.float32(1.0))

    min_new = np.zeros_like(c_min, dtype=np.float32)
    mid_new = np.where(has_sat, ((c_mid - c_min) * s) / safe_span, np.float32(0.0))
    max_new = np.where(has_sat, s, np.float32(0.0))

    new_sorted = np.concatenate([min_new, mid_new, max_new], axis=-1)
    out = np.empty_like(c, dtype=np.float32)
    np.put_along_axis(out, order, new_sorted, axis=-1)
    return out


# ---- 12 Separable W3C Blend Modes ----


def _blend_normal(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return cs


def _blend_multiply(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return cb * cs


def _blend_screen(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return cb + cs - cb * cs


def _blend_hard_light(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return np.where(
        cs <= np.float32(0.5),
        np.float32(2.0) * cb * cs,
        np.float32(1.0) - np.float32(2.0) * (np.float32(1.0) - cb) * (np.float32(1.0) - cs),
    )


def _blend_overlay(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return _blend_hard_light(cs, cb)


def _blend_darken(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return np.minimum(cb, cs)


def _blend_lighten(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return np.maximum(cb, cs)


def _blend_add(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return np.minimum(np.float32(1.0), cb + cs)


def _blend_subtract(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return np.maximum(np.float32(0.0), cb - cs)


def _blend_soft_light(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """Exact W3C Soft Light formula (Section 10.1.9)."""
    d_cb = np.where(
        cb <= np.float32(0.25),
        ((np.float32(16.0) * cb - np.float32(12.0)) * cb + np.float32(4.0)) * cb,
        np.sqrt(np.maximum(cb, np.float32(0.0))),
    )
    return np.where(
        cs <= np.float32(0.5),
        cb - (np.float32(1.0) - np.float32(2.0) * cs) * cb * (np.float32(1.0) - cb),
        cb + (np.float32(2.0) * cs - np.float32(1.0)) * (d_cb - cb),
    )


def _blend_difference(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return np.abs(cb - cs)


def _blend_exclusion(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return cb + cs - np.float32(2.0) * cb * cs


# ---- 4 Non-Separable W3C Blend Modes ----


def _blend_hue(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return _set_lum(_set_sat(cs, _sat(cb)), _lum(cb))


def _blend_saturation(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return _set_lum(_set_sat(cb, _sat(cs)), _lum(cb))


def _blend_color(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return _set_lum(cs, _lum(cb))


def _blend_luminosity(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return _set_lum(cb, _lum(cs))


BLEND_FUNCTIONS: dict[BlendMode, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "normal": _blend_normal,
    "multiply": _blend_multiply,
    "screen": _blend_screen,
    "overlay": _blend_overlay,
    "darken": _blend_darken,
    "lighten": _blend_lighten,
    "add": _blend_add,
    "subtract": _blend_subtract,
    "soft_light": _blend_soft_light,
    "hard_light": _blend_hard_light,
    "difference": _blend_difference,
    "exclusion": _blend_exclusion,
    "hue": _blend_hue,
    "saturation": _blend_saturation,
    "color": _blend_color,
    "luminosity": _blend_luminosity,
}


def apply_blend_mode(mode: BlendMode, cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """Compute B(C_b, C_s) for straight float32 RGB arrays in [0, 1]."""
    fn = BLEND_FUNCTIONS.get(mode)
    if fn is None:
        raise ValueError(
            f"Unsupported blend mode {mode!r}. Valid modes: {list(BLEND_FUNCTIONS.keys())}"
        )
    return np.clip(fn(cb, cs), np.float32(0.0), np.float32(1.0))


def blend_over(
    cb: np.ndarray,
    ab: np.ndarray,
    cs: np.ndarray,
    a_s: np.ndarray,
    mode: BlendMode = "normal",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact W3C straight-alpha source-over compositing with blend mode B(C_b, C_s).

    Inputs:
        cb, cs: (H, W, 3) float32 straight RGB in [0, 1]
        ab, a_s: (H, W, 1) float32 alpha in [0, 1]
    Returns:
        (c_out, a_out) as straight float32 arrays in [0, 1].
    """
    a_out = a_s + ab * (np.float32(1.0) - a_s)
    c_blend = apply_blend_mode(mode, cb, cs)
    c_premul = (
        (np.float32(1.0) - ab) * a_s * cs
        + (np.float32(1.0) - a_s) * ab * cb
        + a_s * ab * c_blend
    )
    nonzero = a_out > np.float32(0.0)
    safe_a = np.where(nonzero, a_out, np.float32(1.0))
    c_out = np.where(nonzero, c_premul / safe_a, np.float32(0.0))
    return (
        np.clip(c_out, np.float32(0.0), np.float32(1.0)),
        np.clip(a_out, np.float32(0.0), np.float32(1.0)),
    )


def blend_atop(
    cb: np.ndarray,
    ab: np.ndarray,
    cs: np.ndarray,
    a_s: np.ndarray,
    mode: BlendMode = "normal",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Porter-Duff source-atop compositing with W3C blend mode (for clipping masks).

    Blends source onto backdrop strictly within the backdrop's existing alpha `ab`,
    leaving `a_out == ab` unchanged (never inflating alpha or leaking outside base).
    """
    c_blend = apply_blend_mode(mode, cb, cs)
    c_mixed = (np.float32(1.0) - a_s) * cb + a_s * c_blend
    c_out = np.where(ab > np.float32(0.0), c_mixed, np.float32(0.0))
    return np.clip(c_out, np.float32(0.0), np.float32(1.0)), ab


def float_to_rgba_u8(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Convert straight float32 RGB (H, W, 3) and alpha (H, W, 1) to RGBA uint8."""
    rgba = np.concatenate([rgb, alpha], axis=-1)
    # Zero RGB wherever alpha rounds to 0 to keep canonical transparent pixels (0,0,0,0)
    out = np.rint(np.clip(rgba, np.float32(0.0), np.float32(1.0)) * np.float32(255.0)).astype(
        np.uint8
    )
    out[out[..., 3] == 0] = 0
    return out


def rgba_u8_to_float(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert RGBA uint8 (H, W, 4) to straight float32 RGB (H, W, 3) and alpha (H, W, 1)."""
    f = arr.astype(np.float32) * np.float32(1.0 / 255.0)
    return f[..., :3], f[..., 3:4]
