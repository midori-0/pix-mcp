"""Non-destructive layer effects, adjustment layers, and cached SVG vector rasterization."""

from __future__ import annotations

import io
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from pix_mcp.model import (
    AdjustmentLayer,
    ColorOverlayEffect,
    Document,
    DropShadowEffect,
    InnerShadowEffect,
    LayerEffect,
    OuterGlowEffect,
    OutlineEffect,
)

from .blend import blend_atop, blend_over, float_to_rgba_u8, rgba_u8_to_float


@lru_cache(maxsize=128)
def render_svg_to_rgba(
    svg: str,
    width: int,
    height: int,
    font_files: tuple[str, ...] = (),
) -> np.ndarray:
    """Rasterize an SVG string to a read-only (H, W, 4) uint8 RGBA array via resvg_py.

    Cached by (svg, width, height, font_files). Always returns exact canvas dimensions
    `(height, width, 4)` with canonical transparent pixels `(0, 0, 0, 0)`.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"SVG render dimensions must be > 0, got {(width, height)}")
    if not svg or not svg.strip():
        empty = np.zeros((height, width, 4), dtype=np.uint8)
        empty.flags.writeable = False
        return empty

    try:
        import resvg_py
    except ImportError as exc:
        raise RuntimeError(
            "VectorLayer rendering requires `resvg-py` (install with `pip install pix-mcp[full]`)."
        ) from exc

    kwargs: dict[str, Any] = {
        "svg_string": svg,
        "width": int(width),
        "height": int(height),
    }
    if font_files:
        kwargs["font_files"] = list(font_files)

    png_bytes = resvg_py.svg_to_bytes(**kwargs)
    with Image.open(io.BytesIO(png_bytes)) as img:
        rendered = np.array(img.convert("RGBA"), dtype=np.uint8, copy=True)

    rh, rw = rendered.shape[0], rendered.shape[1]
    if rh == height and rw == width:
        out = rendered
    else:
        # resvg preserves viewBox aspect ratio when fitting inside (width, height);
        # place centered inside the viewport per SVG xMidYMid meet semantics.
        out = np.zeros((height, width, 4), dtype=np.uint8)
        ox = (width - rw) // 2
        oy = (height - rh) // 2
        src_x0 = max(0, -ox)
        src_y0 = max(0, -oy)
        dst_x0 = max(0, ox)
        dst_y0 = max(0, oy)
        copy_w = min(rw - src_x0, width - dst_x0)
        copy_h = min(rh - src_y0, height - dst_y0)
        if copy_w > 0 and copy_h > 0:
            out[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = rendered[
                src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
            ]

    out[out[..., 3] == 0] = 0
    out.flags.writeable = False
    return out


def _shift_alpha(alpha_2d: np.ndarray, dx: int, dy: int, fill: float = 0.0) -> np.ndarray:
    """Shift a 2D float32 alpha plane by (dx, dy) with constant `fill` outside bounds."""
    if dx == 0 and dy == 0:
        return alpha_2d
    h, w = alpha_2d.shape
    out = np.full((h, w), np.float32(fill), dtype=np.float32)
    if abs(dx) >= w or abs(dy) >= h:
        return out

    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + (src_x1 - src_x0)

    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    out[dst_y0:dst_y1, dst_x0:dst_x1] = alpha_2d[src_y0:src_y1, src_x0:src_x1]
    return out


def _solid_rgb(color: tuple[int, int, int, int], h: int, w: int) -> np.ndarray:
    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[..., 0] = np.float32(color[0] / 255.0)
    rgb[..., 1] = np.float32(color[1] / 255.0)
    rgb[..., 2] = np.float32(color[2] / 255.0)
    return rgb


def _dilate_alpha(a2d: np.ndarray, radius: int, connectivity: int) -> np.ndarray:
    if radius <= 0:
        return a2d
    if connectivity == 4:
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    else:
        struct = np.ones((3, 3), dtype=bool)
    cur = a2d
    for _ in range(radius):
        cur = ndimage.grey_dilation(cur, footprint=struct, mode="constant", cval=0.0)
    return cur.astype(np.float32, copy=False)


def _erode_alpha(a2d: np.ndarray, radius: int, connectivity: int) -> np.ndarray:
    if radius <= 0:
        return a2d
    if connectivity == 4:
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    else:
        struct = np.ones((3, 3), dtype=bool)
    cur = a2d
    for _ in range(radius):
        cur = ndimage.grey_erosion(cur, footprint=struct, mode="constant", cval=0.0)
    return cur.astype(np.float32, copy=False)


def apply_layer_effects(
    rgb: np.ndarray,
    alpha: np.ndarray,
    effects: Sequence[LayerEffect],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate enabled non-destructive LayerEffects on a straight-alpha float32 layer buffer."""
    active = [eff for eff in effects if eff.enabled]
    if not active:
        return rgb, alpha

    h, w = rgb.shape[0], rgb.shape[1]
    cur_rgb, cur_a = rgb, alpha

    for eff in active:
        if isinstance(eff, ColorOverlayEffect):
            eff_alpha = np.float32((eff.color[3] / 255.0) * eff.opacity)
            if eff_alpha <= 0.0:
                continue
            ov_rgb = _solid_rgb(eff.color, h, w)
            ov_a = np.full((h, w, 1), eff_alpha, dtype=np.float32)
            cur_rgb, cur_a = blend_atop(cur_rgb, cur_a, ov_rgb, ov_a, eff.blend_mode)

        elif isinstance(eff, InnerShadowEffect):
            col_a = np.float32(eff.color[3] / 255.0)
            if col_a <= 0.0:
                continue
            inv = np.float32(1.0) - cur_a[..., 0]
            shifted = _shift_alpha(inv, int(eff.dx), int(eff.dy), fill=1.0)
            if eff.blur > 0.0:
                shifted = ndimage.gaussian_filter(
                    shifted, sigma=float(eff.blur), mode="constant", cval=1.0
                ).astype(np.float32, copy=False)
            shadow_a = np.clip(shifted * col_a, np.float32(0.0), np.float32(1.0))[..., None]
            sh_rgb = _solid_rgb(eff.color, h, w)
            cur_rgb, cur_a = blend_atop(cur_rgb, cur_a, sh_rgb, shadow_a, "normal")

        elif isinstance(eff, OutlineEffect):
            col_a = np.float32(eff.color[3] / 255.0)
            if col_a <= 0.0:
                continue
            a2d = cur_a[..., 0]
            out_rgb = _solid_rgb(eff.color, h, w)
            if eff.position == "outside":
                dil = _dilate_alpha(a2d, int(eff.thickness), int(eff.connectivity))
                stroke_a = np.clip(dil * col_a, np.float32(0.0), np.float32(1.0))[..., None]
                cur_rgb, cur_a = blend_over(out_rgb, stroke_a, cur_rgb, cur_a, "normal")
            elif eff.position == "inside":
                ero = _erode_alpha(a2d, int(eff.thickness), int(eff.connectivity))
                ring = np.clip(np.float32(1.0) - ero, np.float32(0.0), np.float32(1.0))
                stroke_a = np.clip(ring * col_a, np.float32(0.0), np.float32(1.0))[..., None]
                cur_rgb, cur_a = blend_atop(cur_rgb, cur_a, out_rgb, stroke_a, "normal")
            else:  # center
                out_r = (int(eff.thickness) + 1) // 2
                in_r = int(eff.thickness) // 2
                if out_r > 0:
                    dil = _dilate_alpha(a2d, out_r, int(eff.connectivity))
                    stroke_a = np.clip(dil * col_a, np.float32(0.0), np.float32(1.0))[..., None]
                    cur_rgb, cur_a = blend_over(out_rgb, stroke_a, cur_rgb, cur_a, "normal")
                if in_r > 0:
                    ero = _erode_alpha(a2d, in_r, int(eff.connectivity))
                    ring = np.clip(np.float32(1.0) - ero, np.float32(0.0), np.float32(1.0))
                    stroke_a = np.clip(ring * col_a, np.float32(0.0), np.float32(1.0))[..., None]
                    cur_rgb, cur_a = blend_atop(cur_rgb, cur_a, out_rgb, stroke_a, "normal")

        elif isinstance(eff, OuterGlowEffect):
            col_a = np.float32(eff.color[3] / 255.0)
            if col_a <= 0.0 or eff.strength <= 0.0:
                continue
            glow_a = cur_a[..., 0]
            if eff.radius > 0.0:
                glow_a = ndimage.gaussian_filter(
                    glow_a, sigma=float(eff.radius), mode="constant", cval=0.0
                ).astype(np.float32, copy=False)
            glow_a = np.clip(
                glow_a * np.float32(eff.strength) * col_a, np.float32(0.0), np.float32(1.0)
            )[..., None]
            glow_rgb = _solid_rgb(eff.color, h, w)
            cur_rgb, cur_a = blend_over(glow_rgb, glow_a, cur_rgb, cur_a, "normal")

        elif isinstance(eff, DropShadowEffect):
            col_a = np.float32(eff.color[3] / 255.0)
            if col_a <= 0.0:
                continue
            sh_a = _shift_alpha(cur_a[..., 0], int(eff.dx), int(eff.dy), fill=0.0)
            if eff.blur > 0.0:
                sh_a = ndimage.gaussian_filter(
                    sh_a, sigma=float(eff.blur), mode="constant", cval=0.0
                ).astype(np.float32, copy=False)
            sh_a = np.clip(sh_a * col_a, np.float32(0.0), np.float32(1.0))[..., None]
            sh_rgb = _solid_rgb(eff.color, h, w)
            cur_rgb, cur_a = blend_over(sh_rgb, sh_a, cur_rgb, cur_a, "normal")

    return cur_rgb, cur_a


# ---- Adjustment layer evaluators (float32 straight-alpha) ----


def _rgb_to_hsl_f32(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    l = (cmax + cmin) * np.float32(0.5)

    denom = np.float32(1.0) - np.abs(np.float32(2.0) * l - np.float32(1.0))
    safe_denom = np.where(denom > np.float32(1e-7), denom, np.float32(1.0))
    s = np.where(delta > np.float32(1e-7), delta / safe_denom, np.float32(0.0))

    safe_d = np.where(delta > np.float32(1e-7), delta, np.float32(1.0))
    h = np.zeros_like(l, dtype=np.float32)
    m_r = (delta > np.float32(1e-7)) & (cmax == r)
    m_g = (delta > np.float32(1e-7)) & (cmax == g) & ~m_r
    m_b = (delta > np.float32(1e-7)) & ~m_r & ~m_g
    h = np.where(m_r, ((g - b) / safe_d) % np.float32(6.0), h)
    h = np.where(m_g, ((b - r) / safe_d) + np.float32(2.0), h)
    h = np.where(m_b, ((r - g) / safe_d) + np.float32(4.0), h)
    h = (h / np.float32(6.0)) % np.float32(1.0)
    return h, s, l


def _hsl_to_rgb_f32(h: np.ndarray, s: np.ndarray, l: np.ndarray) -> np.ndarray:
    c = (np.float32(1.0) - np.abs(np.float32(2.0) * l - np.float32(1.0))) * s
    h6 = (h % np.float32(1.0)) * np.float32(6.0)
    x = c * (np.float32(1.0) - np.abs((h6 % np.float32(2.0)) - np.float32(1.0)))
    m = l - c * np.float32(0.5)
    z = np.zeros_like(c, dtype=np.float32)

    sector = np.floor(h6).astype(np.int32) % 6
    r = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
        [c, x, z, z, x, c],
    )
    g = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
        [x, c, c, x, z, z],
    )
    b = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
        [z, z, x, c, c, x],
    )
    return np.clip(np.stack([r + m, g + m, b + m], axis=-1), np.float32(0.0), np.float32(1.0))


def apply_adjustment_layer(
    cb: np.ndarray,
    ab: np.ndarray,
    layer: AdjustmentLayer,
    doc: Document,
    mask_f: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply an AdjustmentLayer non-destructively to backdrop `(cb, ab)`."""
    if layer.opacity <= 0.0:
        return cb, ab

    h, w = cb.shape[0], cb.shape[1]
    weight = np.full((h, w, 1), np.float32(layer.opacity), dtype=np.float32)
    if mask_f is not None:
        weight = weight * mask_f

    kind = layer.adjustment
    params = layer.params or {}
    adj_rgb = cb
    out_ab = ab

    if kind == "hsl":
        hue_shift = float(params.get("hue_shift", 0.0))
        sat_scale = float(params.get("sat_scale", 1.0))
        light_shift = float(params.get("light_shift", 0.0))
        hv, sv, lv = _rgb_to_hsl_f32(cb)
        hv = (hv + np.float32(hue_shift / 360.0)) % np.float32(1.0)
        sv = np.clip(sv * np.float32(sat_scale), np.float32(0.0), np.float32(1.0))
        lv = np.clip(lv + np.float32(light_shift), np.float32(0.0), np.float32(1.0))
        adj_rgb = _hsl_to_rgb_f32(hv, sv, lv)

    elif kind == "levels":
        in_black = float(params.get("in_black", 0)) / 255.0
        in_white = float(params.get("in_white", 255)) / 255.0
        gamma = float(params.get("gamma", 1.0))
        out_black = float(params.get("out_black", 0)) / 255.0
        out_white = float(params.get("out_white", 255)) / 255.0
        span = max(1.0 / 255.0, in_white - in_black)
        v = np.clip((cb - np.float32(in_black)) / np.float32(span), np.float32(0.0), np.float32(1.0))
        if gamma != 1.0:
            v = np.power(v, np.float32(1.0 / max(1e-4, gamma)))
        adj_rgb = np.clip(
            np.float32(out_black) + v * np.float32(out_white - out_black),
            np.float32(0.0),
            np.float32(1.0),
        )

    elif kind == "brightness_contrast":
        brightness = float(params.get("brightness", 0.0))
        contrast = float(params.get("contrast", 0.0))
        factor = (1.0 + contrast) / max(1e-4, 1.0 - contrast) if contrast < 1.0 else 100.0
        adj_rgb = np.clip(
            (cb - np.float32(0.5)) * np.float32(factor) + np.float32(0.5 + brightness),
            np.float32(0.0),
            np.float32(1.0),
        )

    elif kind == "invert":
        adj_rgb = np.float32(1.0) - cb
        if bool(params.get("invert_alpha", False)):
            out_ab = np.clip(
                (np.float32(1.0) - weight) * ab + weight * (np.float32(1.0) - ab),
                np.float32(0.0),
                np.float32(1.0),
            )

    elif kind == "posterize":
        steps = max(2, int(params.get("levels", 4)))
        adj_rgb = np.rint(cb * np.float32(steps - 1)) / np.float32(steps - 1)
        adj_rgb = np.clip(adj_rgb, np.float32(0.0), np.float32(1.0))

    elif kind == "gradient_map":
        from pix_mcp.ops.color import resolve_palette_rgba

        pal_spec = (
            params.get("palette")
            or params.get("colors")
            or params.get("ramp")
            or (doc.palette if doc.palette else [(0, 0, 0, 255), (255, 255, 255, 255)])
        )
        stops = np.asarray(resolve_palette_rgba(pal_spec), dtype=np.float32)[..., :3] / np.float32(
            255.0
        )
        n = len(stops)
        luma = (
            np.float32(0.30) * cb[..., 0]
            + np.float32(0.59) * cb[..., 1]
            + np.float32(0.11) * cb[..., 2]
        )
        if n == 1:
            adj_rgb = np.broadcast_to(stops[0], cb.shape).copy()
        else:
            pos = np.clip(luma, np.float32(0.0), np.float32(1.0)) * np.float32(n - 1)
            idx0 = np.floor(pos).astype(np.int32)
            idx1 = np.minimum(idx0 + 1, n - 1)
            frac = (pos - idx0)[..., None]
            adj_rgb = (np.float32(1.0) - frac) * stops[idx0] + frac * stops[idx1]

    elif kind == "dither":
        from pix_mcp.ops.primitives import dither

        pal_spec = (
            params.get("palette")
            or params.get("colors")
            or (doc.palette if doc.palette else [(0, 0, 0, 255), (255, 255, 255, 255)])
        )
        method = params.get("method", "bayer4")
        strength = float(params.get("strength", 1.0))
        u8 = float_to_rgba_u8(cb, ab)
        dithered = dither(u8, pal_spec, method=method, strength=strength)
        adj_rgb, _ = rgba_u8_to_float(dithered)

    else:
        raise ValueError(f"Unsupported adjustment kind: {kind!r}")

    if kind == "invert" and bool(params.get("invert_alpha", False)):
        out_rgb, _ = blend_atop(cb, np.ones_like(ab), adj_rgb, weight, layer.blend_mode)
        return out_rgb, out_ab

    return blend_atop(cb, ab, adj_rgb, weight, layer.blend_mode)
