"""General 2D illustration, shading, color adjustments, premultiplied filters, and text ops."""

from __future__ import annotations

import inspect
import math
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pix_mcp.assets.fonts import FontRegistry
from pix_mcp.engine import (
    blend_over,
    float_to_rgba_u8,
    from_premul,
    premul_gaussian_blur,
    premul_resize,
    premul_sharpen,
    rgba_u8_to_float,
    shift_rgba,
    to_premul,
)
from pix_mcp.model import BlendMode, Symmetry

from .color import ColorLike, PaletteLike, parse_color, resolve_palette_rgba
from .primitives import DitherMethod, dither, draw_pixel_text, rotsprite

_DEFAULT_FONT_REGISTRY = FontRegistry()


def aa_draw(
    arr: np.ndarray,
    draw_fn: Callable[..., Any],
    supersample: int = 4,
) -> np.ndarray:
    """Antialiased 2D drawing via supersampling + premultiplied Lanczos downscale.

    `draw_fn` is called with `(img, draw)` (or `(draw,)` if 1 param, `(img, draw, ss)` if 3)
    where `img` is a `(W * supersample, H * supersample)` transparent RGBA PIL Image.
    Composites the result cleanly over `arr` in-place and returns `arr`.
    """
    if supersample < 1:
        raise ValueError("supersample must be >= 1")
    h, w = arr.shape[0], arr.shape[1]
    hi_img = Image.new("RGBA", (w * supersample, h * supersample), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hi_img)

    n_params = len(inspect.signature(draw_fn).parameters)
    if n_params == 1:
        draw_fn(draw)
    elif n_params == 2:
        draw_fn(hi_img, draw)
    else:
        draw_fn(hi_img, draw, supersample)

    hi_arr = np.asarray(hi_img, dtype=np.uint8)
    down = (
        premul_resize(hi_arr, w, h, resample="lanczos")
        if supersample > 1
        else hi_arr
    )

    cb, ab = rgba_u8_to_float(arr)
    cs, a_s = rgba_u8_to_float(down)
    out_c, out_a = blend_over(cb, ab, cs, a_s, "normal")
    arr[:] = float_to_rgba_u8(out_c, out_a)
    return arr


def flood_fill(
    arr: np.ndarray,
    x: int,
    y: int,
    color: ColorLike,
    *,
    tolerance: int = 0,
    connectivity: Literal[4, 8] = 4,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Flood-fill contiguous matching pixels starting at (x, y) in-place on `arr`."""
    h, w = arr.shape[0], arr.shape[1]
    x, y = int(x), int(y)
    if not (0 <= x < w and 0 <= y < h):
        return arr

    fill_rgba = np.array(parse_color(color, palette), dtype=np.uint8)
    target = arr[y, x].astype(np.int16)
    if tolerance == 0 and np.array_equal(arr[y, x], fill_rgba):
        return arr

    # Compute match mask vectorized, then BFS from seed
    diff = np.max(np.abs(arr.astype(np.int16) - target), axis=-1)
    match = diff <= int(tolerance)
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque([(y, x)])
    visited[y, x] = True

    steps = (
        [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if connectivity == 4
        else [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    )

    while q:
        cy, cx = q.popleft()
        arr[cy, cx] = fill_rgba
        for dy, dx in steps:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and match[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))
    return arr


def replace_color(
    arr: np.ndarray,
    old_color: ColorLike,
    new_color: ColorLike,
    *,
    tolerance: int = 0,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Return a copy of `arr` with pixels matching `old_color` replaced by `new_color`."""
    old_rgba = np.array(parse_color(old_color, palette), dtype=np.int16)
    new_rgba = np.array(parse_color(new_color, palette), dtype=np.uint8)
    out = arr.copy()
    mask = np.max(np.abs(arr.astype(np.int16) - old_rgba), axis=-1) <= int(tolerance)
    out[mask] = new_rgba
    return out


def recolor_ramp(
    arr: np.ndarray,
    old_ramp: Sequence[ColorLike],
    new_ramp: Sequence[ColorLike],
    *,
    tolerance: int = 0,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Simultaneously remap each color in `old_ramp` to the matching index in `new_ramp`."""
    if len(old_ramp) != len(new_ramp):
        raise ValueError(
            f"old_ramp ({len(old_ramp)}) and new_ramp ({len(new_ramp)}) must have equal length."
        )
    out = arr.copy()
    src_i16 = arr.astype(np.int16)
    for old_c, new_c in zip(old_ramp, new_ramp):
        o = np.array(parse_color(old_c, palette), dtype=np.int16)
        n = np.array(parse_color(new_c, palette), dtype=np.uint8)
        mask = np.max(np.abs(src_i16 - o), axis=-1) <= int(tolerance)
        out[mask] = n
    return out


def gradient(
    w: int,
    h: int,
    color_a: ColorLike,
    color_b: ColorLike,
    *,
    mode: Literal["linear", "radial", "conic"] = "linear",
    angle: float = 0.0,
    dither_method: DitherMethod | None = None,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Generate a (H, W, 4) premultiplied-safe RGBA gradient, optionally dithered."""
    ca = parse_color(color_a, palette)
    cb = parse_color(color_b, palette)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx + 0.5) / max(1, w) - 0.5
    ny = (yy + 0.5) / max(1, h) - 0.5

    if mode == "linear":
        rad = math.radians(angle)
        dx, dy = math.cos(rad), math.sin(rad)
        proj = nx * dx + ny * dy
        span = abs(dx) + abs(dy)
        t = (proj / max(span, 1e-6)) + 0.5
    elif mode == "radial":
        t = np.hypot(nx * 2.0, ny * 2.0)
    elif mode == "conic":
        ang = np.arctan2(ny, nx) - math.radians(angle)
        t = (ang % (2.0 * math.pi)) / (2.0 * math.pi)
    else:
        raise ValueError(f"Unsupported gradient mode {mode!r}. Use linear, radial, or conic.")

    t = np.clip(t, 0.0, 1.0)[..., None].astype(np.float32)
    pa = to_premul(np.array([[ca]], dtype=np.uint8))
    pb = to_premul(np.array([[cb]], dtype=np.uint8))
    arr = from_premul((1.0 - t) * pa + t * pb)

    if dither_method is not None:
        pal = palette if palette is not None else [ca, cb]
        arr = dither(arr, pal, method=dither_method)
    return arr


def gradient_map(arr: np.ndarray, palette_or_ramp: PaletteLike) -> np.ndarray:
    """Map pixel luminance to colors along `palette_or_ramp`, preserving alpha."""
    stops = np.asarray(resolve_palette_rgba(palette_or_ramp), dtype=np.float32)
    n = len(stops)
    out = np.zeros_like(arr, dtype=np.uint8)
    alpha = arr[..., 3]
    opaque = alpha > 0
    if not np.any(opaque):
        return out

    rgb = arr[..., :3].astype(np.float32) / 255.0
    luma = 0.30 * rgb[..., 0] + 0.59 * rgb[..., 1] + 0.11 * rgb[..., 2]
    if n == 1:
        out[opaque, :3] = stops[0, :3].astype(np.uint8)
        out[opaque, 3] = alpha[opaque]
        return out

    pos = np.clip(luma, 0.0, 1.0) * (n - 1)
    idx0 = np.floor(pos).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, n - 1)
    frac = (pos - idx0)[..., None]
    mapped = (1.0 - frac) * stops[idx0, :3] + frac * stops[idx1, :3]
    out[opaque, :3] = np.rint(np.clip(mapped[opaque], 0.0, 255.0)).astype(np.uint8)
    out[opaque, 3] = alpha[opaque]
    return out


def _rgb_to_hsl_vec(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    l = (cmax + cmin) * 0.5

    denom = 1.0 - np.abs(2.0 * l - 1.0)
    safe_denom = np.where(denom > 1e-7, denom, 1.0)
    s = np.where(delta > 1e-7, delta / safe_denom, 0.0)

    safe_d = np.where(delta > 1e-7, delta, 1.0)
    h = np.zeros_like(l)
    m_r = (delta > 1e-7) & (cmax == r)
    m_g = (delta > 1e-7) & (cmax == g) & ~m_r
    m_b = (delta > 1e-7) & ~m_r & ~m_g
    h = np.where(m_r, ((g - b) / safe_d) % 6.0, h)
    h = np.where(m_g, ((b - r) / safe_d) + 2.0, h)
    h = np.where(m_b, ((r - g) / safe_d) + 4.0, h)
    h = (h / 6.0) % 1.0
    return h, s, l


def _hsl_to_rgb_vec(h: np.ndarray, s: np.ndarray, l: np.ndarray) -> np.ndarray:
    c = (1.0 - np.abs(2.0 * l - 1.0)) * s
    h6 = (h % 1.0) * 6.0
    x = c * (1.0 - np.abs((h6 % 2.0) - 1.0))
    m = l - c * 0.5
    z = np.zeros_like(c)

    sector = np.floor(h6).astype(np.int32) % 6
    r = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
                  [c, x, z, z, x, c])
    g = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
                  [x, c, c, x, z, z])
    b = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
                  [z, z, x, c, c, x])
    return np.clip(np.stack([r + m, g + m, b + m], axis=-1), 0.0, 1.0)


def adjust_hsl(
    arr: np.ndarray,
    *,
    hue_shift: float = 0.0,
    sat_scale: float = 1.0,
    light_shift: float = 0.0,
) -> np.ndarray:
    """Adjust hue (degrees), saturation multiplier, and lightness shift (-1..1), preserving alpha."""
    out = arr.copy()
    opaque = out[..., 3] > 0
    if not np.any(opaque):
        return out
    rgb = out[..., :3].astype(np.float32) / 255.0
    h, s, l = _rgb_to_hsl_vec(rgb)
    h = (h + (hue_shift / 360.0)) % 1.0
    s = np.clip(s * sat_scale, 0.0, 1.0)
    l = np.clip(l + light_shift, 0.0, 1.0)
    rgb_out = _hsl_to_rgb_vec(h, s, l)
    out[opaque, :3] = np.rint(rgb_out[opaque] * 255.0).astype(np.uint8)
    return out


def brightness_contrast(
    arr: np.ndarray, *, brightness: float = 0.0, contrast: float = 0.0
) -> np.ndarray:
    """Adjust brightness (-1..1) and contrast (-1..1) on RGB channels, preserving alpha."""
    out = arr.copy()
    opaque = out[..., 3] > 0
    if not np.any(opaque):
        return out
    rgb = out[..., :3].astype(np.float32) / 255.0
    factor = (1.0 + contrast) / max(1e-4, 1.0 - contrast) if contrast < 1.0 else 100.0
    rgb = (rgb - 0.5) * factor + 0.5 + brightness
    out[opaque, :3] = np.rint(np.clip(rgb[opaque], 0.0, 1.0) * 255.0).astype(np.uint8)
    return out


def levels(
    arr: np.ndarray,
    *,
    in_black: int = 0,
    in_white: int = 255,
    gamma: float = 1.0,
    out_black: int = 0,
    out_white: int = 255,
) -> np.ndarray:
    """Apply Photoshop-style levels curve on RGB channels, preserving alpha."""
    out = arr.copy()
    opaque = out[..., 3] > 0
    if not np.any(opaque):
        return out
    span = max(1.0, float(in_white - in_black))
    v = np.clip((out[..., :3].astype(np.float32) - float(in_black)) / span, 0.0, 1.0)
    if gamma != 1.0:
        v = np.power(v, 1.0 / max(1e-4, float(gamma)))
    mapped = float(out_black) + v * float(out_white - out_black)
    out[opaque, :3] = np.rint(np.clip(mapped[opaque], 0.0, 255.0)).astype(np.uint8)
    return out


def invert(arr: np.ndarray, *, invert_alpha: bool = False) -> np.ndarray:
    """Invert RGB colors on non-transparent pixels (or all 4 channels if invert_alpha=True)."""
    out = arr.copy()
    if invert_alpha:
        return (255 - out).astype(np.uint8)
    opaque = out[..., 3] > 0
    out[opaque, :3] = 255 - out[opaque, :3]
    return out


def gaussian_blur(arr: np.ndarray, sigma: float | tuple[float, float] = 1.0) -> np.ndarray:
    """Premultiplied-alpha Gaussian blur."""
    return premul_gaussian_blur(arr, sigma)


def sharpen(arr: np.ndarray, amount: float = 1.0, radius: float = 1.0) -> np.ndarray:
    """Premultiplied-alpha unsharp mask sharpening."""
    return premul_sharpen(arr, amount=amount, radius=radius)


def drop_shadow(
    arr: np.ndarray,
    dx: int = 2,
    dy: int = 2,
    *,
    blur: float = 2.0,
    color: ColorLike = (0, 0, 0, 160),
    behind: bool = True,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Generate a premultiplied-safe drop shadow behind `arr` (or standalone if behind=False)."""
    r, g, b, a_col = parse_color(color, palette)
    shadow = np.zeros_like(arr, dtype=np.uint8)
    shadow[..., 0] = r
    shadow[..., 1] = g
    shadow[..., 2] = b
    shadow[..., 3] = np.rint(
        (arr[..., 3].astype(np.float32) / 255.0) * float(a_col)
    ).astype(np.uint8)
    shadow[shadow[..., 3] == 0] = 0

    shadow = shift_rgba(shadow, int(dx), int(dy))
    if blur > 0:
        shadow = premul_gaussian_blur(shadow, blur)
    if not behind:
        return shadow

    cb, ab = rgba_u8_to_float(shadow)
    cs, a_s = rgba_u8_to_float(arr)
    out_c, out_a = blend_over(cb, ab, cs, a_s, "normal")
    return float_to_rgba_u8(out_c, out_a)


def normal_map_from_height(heightmap: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Compute a tangent-space normal map RGBA uint8 from a 2D heightmap or RGBA image."""
    if heightmap.ndim == 3 and heightmap.shape[2] == 4:
        rgb = heightmap[..., :3].astype(np.float32) / 255.0
        a = heightmap[..., 3].astype(np.float32) / 255.0
        h_f = (0.30 * rgb[..., 0] + 0.59 * rgb[..., 1] + 0.11 * rgb[..., 2]) * a
        out_alpha = heightmap[..., 3]
    elif heightmap.ndim == 2:
        h_f = heightmap.astype(np.float32)
        if h_f.max() > 1.0:
            h_f = h_f / 255.0
        out_alpha = np.full(heightmap.shape, 255, dtype=np.uint8)
    else:
        raise ValueError(f"Expected (H, W) or (H, W, 4) heightmap, got shape {heightmap.shape}")

    pad = np.pad(h_f, 1, mode="edge")
    # Sobel gradients
    gx = (
        (pad[:-2, 2:] + 2.0 * pad[1:-1, 2:] + pad[2:, 2:])
        - (pad[:-2, :-2] + 2.0 * pad[1:-1, :-2] + pad[2:, :-2])
    ) * (0.25 * float(strength))
    gy = (
        (pad[2:, :-2] + 2.0 * pad[2:, 1:-1] + pad[2:, 2:])
        - (pad[:-2, :-2] + 2.0 * pad[:-2, 1:-1] + pad[:-2, 2:])
    ) * (0.25 * float(strength))

    nx = -gx
    ny = -gy
    nz = np.ones_like(h_f, dtype=np.float32)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= length
    ny /= length
    nz /= length

    out = np.empty((*h_f.shape, 4), dtype=np.uint8)
    out[..., 0] = np.rint((nx * 0.5 + 0.5) * 255.0).astype(np.uint8)
    out[..., 1] = np.rint((ny * 0.5 + 0.5) * 255.0).astype(np.uint8)
    out[..., 2] = np.rint((nz * 0.5 + 0.5) * 255.0).astype(np.uint8)
    out[..., 3] = out_alpha
    return out


def relight_2d(
    albedo: np.ndarray,
    normal_map: np.ndarray,
    light_dir: tuple[float, float, float] = (0.4, -0.5, 0.75),
    light_color: ColorLike = (255, 245, 230),
    ambient: float = 0.25,
) -> np.ndarray:
    """Lambertian 2D relighting of `albedo` using tangent-space `normal_map`."""
    lx, ly, lz = (float(v) for v in light_dir)
    l_len = max(1e-6, math.sqrt(lx * lx + ly * ly + lz * lz))
    L = np.array([lx / l_len, ly / l_len, lz / l_len], dtype=np.float32)

    N = (normal_map[..., :3].astype(np.float32) / 255.0) * 2.0 - 1.0
    n_len = np.maximum(1e-6, np.linalg.norm(N, axis=-1, keepdims=True))
    N = N / n_len

    ndotl = np.clip(np.sum(N * L.reshape(1, 1, 3), axis=-1, keepdims=True), 0.0, 1.0)
    lr, lg, lb, _ = parse_color(light_color)
    l_rgb = np.array([lr / 255.0, lg / 255.0, lb / 255.0], dtype=np.float32).reshape(1, 1, 3)

    alb_rgb = albedo[..., :3].astype(np.float32) / 255.0
    lit = alb_rgb * (float(ambient) + (1.0 - float(ambient)) * ndotl * l_rgb)

    out = np.empty_like(albedo, dtype=np.uint8)
    out[..., :3] = np.rint(np.clip(lit, 0.0, 1.0) * 255.0).astype(np.uint8)
    out[..., 3] = albedo[..., 3]
    out[out[..., 3] == 0] = 0
    return out


def offset_wrap(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Toroidal seamless wrap shift by (dx, dy)."""
    return np.ascontiguousarray(np.roll(arr, shift=(int(dy), int(dx)), axis=(0, 1)))


def _mirror_x(arr: np.ndarray, cx: float) -> np.ndarray:
    w = arr.shape[1]
    xs = np.arange(w, dtype=np.float32)
    src_x = np.rint(2.0 * cx - 1.0 - xs).astype(np.int32)
    valid = (src_x >= 0) & (src_x < w)
    out = np.zeros_like(arr)
    out[:, valid] = arr[:, src_x[valid]]
    return out


def _mirror_y(arr: np.ndarray, cy: float) -> np.ndarray:
    h = arr.shape[0]
    ys = np.arange(h, dtype=np.float32)
    src_y = np.rint(2.0 * cy - 1.0 - ys).astype(np.int32)
    valid = (src_y >= 0) & (src_y < h)
    out = np.zeros_like(arr)
    out[valid, :] = arr[src_y[valid], :]
    return out


def _composite_under_existing(base: np.ndarray, overlay: np.ndarray) -> np.ndarray:
    cb, ab = rgba_u8_to_float(overlay)
    cs, a_s = rgba_u8_to_float(base)
    c, a = blend_over(cb, ab, cs, a_s, "normal")
    return float_to_rgba_u8(c, a)


def apply_symmetry(arr: np.ndarray, symmetry: Symmetry | str) -> np.ndarray:
    """Apply mirror/quad/radial symmetry onto `arr` and return the symmetric RGBA result."""
    if isinstance(symmetry, str):
        sym = Symmetry(mode=symmetry)  # type: ignore[arg-type]
    else:
        sym = symmetry

    if sym.mode == "none":
        return arr.copy()

    h, w = arr.shape[0], arr.shape[1]
    cx = sym.cx if sym.cx is not None else w / 2.0
    cy = sym.cy if sym.cy is not None else h / 2.0

    if sym.mode == "vertical":
        return _composite_under_existing(arr, _mirror_x(arr, cx))
    if sym.mode == "horizontal":
        return _composite_under_existing(arr, _mirror_y(arr, cy))
    if sym.mode == "quad":
        tmp = _composite_under_existing(arr, _mirror_x(arr, cx))
        return _composite_under_existing(tmp, _mirror_y(tmp, cy))
    if sym.mode == "radial":
        out = arr.copy()
        pil = Image.fromarray(arr, mode="RGBA")
        segs = max(2, int(sym.radial_segments))
        for k in range(1, segs):
            angle = 360.0 * k / segs
            rot = np.asarray(
                pil.rotate(angle, resample=Image.Resampling.NEAREST, center=(cx, cy)),
                dtype=np.uint8,
            )
            out = _composite_under_existing(out, rot)
        return out
    raise ValueError(f"Unknown symmetry mode: {sym.mode!r}")


def _premul_rotate(arr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Premultiplied-alpha smooth rotation with zero dark fringes."""
    premul = to_premul(arr)
    planes = [
        Image.fromarray(premul[..., ch], mode="F").rotate(
            angle_deg, resample=Image.Resampling.BICUBIC, expand=True
        )
        for ch in range(4)
    ]
    w_out, h_out = planes[0].size
    rot = np.empty((h_out, w_out, 4), dtype=np.float32)
    for ch, pl in enumerate(planes):
        rot[..., ch] = np.asarray(pl, dtype=np.float32)
    rot[..., 3] = np.clip(rot[..., 3], 0.0, 1.0)
    rot[..., :3] = np.clip(rot[..., :3], 0.0, rot[..., 3:4])
    return from_premul(rot)


def stamp(
    dst: np.ndarray,
    brush: np.ndarray,
    x: int,
    y: int,
    *,
    opacity: float = 1.0,
    blend_mode: BlendMode = "normal",
    scale: float = 1.0,
    angle_deg: float = 0.0,
    pixel_art: bool = False,
    anchor: Literal["center", "top_left"] = "center",
) -> np.ndarray:
    """Stamp `brush` onto `dst` at (x, y) using W3C compositing (in-place)."""
    if brush.ndim != 3 or brush.shape[2] != 4:
        raise ValueError(f"brush must be (H, W, 4) RGBA uint8, got {brush.shape}")
    src = brush.copy()
    bh, bw = src.shape[0], src.shape[1]

    if abs(scale - 1.0) > 1e-6:
        nw = max(1, int(round(bw * scale)))
        nh = max(1, int(round(bh * scale)))
        src = premul_resize(src, nw, nh, resample="nearest" if pixel_art else "lanczos")

    if abs(angle_deg % 360.0) > 1e-6:
        src = rotsprite(src, angle_deg, expand=True) if pixel_art else _premul_rotate(src, angle_deg)

    sh, sw = src.shape[0], src.shape[1]
    dx = int(round(x - sw / 2.0)) if anchor == "center" else int(round(x))
    dy = int(round(y - sh / 2.0)) if anchor == "center" else int(round(y))

    dh, dw = dst.shape[0], dst.shape[1]
    x0 = max(0, dx)
    y0 = max(0, dy)
    x1 = min(dw, dx + sw)
    y1 = min(dh, dy + sh)
    if x0 >= x1 or y0 >= y1:
        return dst

    sx0 = x0 - dx
    sy0 = y0 - dy
    src_patch = src[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
    dst_patch = dst[y0:y1, x0:x1]

    cb, ab = rgba_u8_to_float(dst_patch)
    cs, a_s = rgba_u8_to_float(src_patch)
    a_s = a_s * np.float32(max(0.0, min(1.0, opacity)))
    out_c, out_a = blend_over(cb, ab, cs, a_s, blend_mode)
    dst[y0:y1, x0:x1] = float_to_rgba_u8(out_c, out_a)
    return dst


def _find_default_ttf() -> Path | None:
    """Locate a reliable default TTF font (e.g. Matplotlib's bundled DejaVuSans)."""
    try:
        import matplotlib

        mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if mpl_ttf.is_file():
            return mpl_ttf
    except Exception:
        pass
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ):
        cand = Path(p)
        if cand.is_file():
            return cand
    return None


def measure_text(
    text: str,
    *,
    font_path: str | None = None,
    font: str | None = None,
    size: int = 16,
    scale: int = 1,
    letter_spacing: float = 0.0,
    line_spacing: float = 0.0,
    font_registry: FontRegistry | None = None,
) -> dict[str, Any]:
    """Measure exact typographic metrics and tight ink bounding box for text.

    Supports both TrueType/OpenType fonts (via `freetype-py`) and built-in/BDF
    bitmap fonts (when `font="5x7"` / `"8x8"` / `.bdf` is passed).

    Returns a dict with:
      - `width`, `height`: layout bounding box in pixels
      - `ink_bbox`: `[x0, y0, x1, y1]` tight ink box relative to `(0, 0)` (or `[0, 0, 0, 0]` if empty)
      - `ink_width`, `ink_height`: tight rendered ink dimensions
      - `ascent`, `descent`, `line_height`, `baseline_y`
      - `lines`: per-line advance widths
    """
    reg = font_registry or _DEFAULT_FONT_REGISTRY
    lines = text.split("\n")

    if font is not None:
        bf = reg.get_bitmap_font(font)
        sc = max(1, int(scale))
        step_x = (bf.width + 1) * sc + float(letter_spacing)
        line_h = (bf.height + 2) * sc + float(line_spacing)
        if not text:
            return {
                "width": 0.0,
                "height": 0.0,
                "ink_bbox": [0.0, 0.0, 0.0, 0.0],
                "ink_width": 0.0,
                "ink_height": 0.0,
                "ascent": float(bf.height * sc),
                "descent": 0.0,
                "line_height": float(line_h),
                "baseline_y": float(bf.height * sc),
                "lines": [],
            }
        min_x = float("inf")
        min_y = float("inf")
        max_x = float("-inf")
        max_y = float("-inf")
        line_widths: list[float] = []
        for row_idx, line in enumerate(lines):
            y_off = row_idx * line_h
            pen_x = 0.0
            for ci, ch in enumerate(line):
                glyph = bf.render_glyph(ch)
                ys, xs = np.nonzero(glyph)
                if len(xs) > 0:
                    gx0 = pen_x + float(xs.min()) * sc
                    gx1 = pen_x + float(xs.max() + 1) * sc
                    gy0 = y_off + float(ys.min()) * sc
                    gy1 = y_off + float(ys.max() + 1) * sc
                    min_x = min(min_x, gx0)
                    max_x = max(max_x, gx1)
                    min_y = min(min_y, gy0)
                    max_y = max(max_y, gy1)
                pen_x += (bf.width * sc) if ci == len(line) - 1 else step_x
            line_widths.append(pen_x)
        has_ink = min_x < float("inf")
        ink_bbox = [min_x, min_y, max_x, max_y] if has_ink else [0.0, 0.0, 0.0, 0.0]
        total_w = max(line_widths, default=0.0)
        total_h = max(0.0, (len(lines) - 1) * line_h + bf.height * sc)
        return {
            "width": float(total_w),
            "height": float(total_h),
            "ink_bbox": [float(v) for v in ink_bbox],
            "ink_width": float(ink_bbox[2] - ink_bbox[0]),
            "ink_height": float(ink_bbox[3] - ink_bbox[1]),
            "ascent": float(bf.height * sc),
            "descent": 0.0,
            "line_height": float(line_h),
            "baseline_y": float(bf.height * sc),
            "lines": [float(v) for v in line_widths],
        }

    resolved = reg.resolve_scalable_font_path(font_path) if font_path else _find_default_ttf()
    if resolved is None:
        return measure_text(
            text,
            font="8x8",
            scale=max(1, int(size) // 8),
            letter_spacing=letter_spacing,
            line_spacing=line_spacing,
            font_registry=reg,
        )

    import freetype

    face = freetype.Face(str(resolved))
    face.set_pixel_sizes(0, max(1, int(size)))
    ascent = float(face.size.ascender) / 64.0
    descent = float(-face.size.descender) / 64.0
    base_line_h = float(face.size.height) / 64.0
    if base_line_h <= 0.0:
        base_line_h = ascent + descent
    line_h = base_line_h + float(line_spacing)

    if not text:
        return {
            "width": 0.0,
            "height": 0.0,
            "ink_bbox": [0.0, 0.0, 0.0, 0.0],
            "ink_width": 0.0,
            "ink_height": 0.0,
            "ascent": ascent,
            "descent": descent,
            "line_height": line_h,
            "baseline_y": ascent,
            "lines": [],
        }

    has_kerning = bool(face.has_kerning)
    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")
    line_widths = []

    for row_idx, line in enumerate(lines):
        baseline_y = ascent + row_idx * line_h
        pen_x = 0.0
        prev_idx = 0
        for ci, ch in enumerate(line):
            glyph_idx = face.get_char_index(ch)
            if has_kerning and prev_idx and glyph_idx:
                kern = face.get_kerning(prev_idx, glyph_idx)
                pen_x += float(kern.x) / 64.0
            face.load_char(ch, freetype.FT_LOAD_RENDER)
            slot = face.glyph
            bm = slot.bitmap
            if bm.width > 0 and bm.rows > 0:
                gx0 = pen_x + float(slot.bitmap_left)
                gy0 = baseline_y - float(slot.bitmap_top)
                gx1 = gx0 + float(bm.width)
                gy1 = gy0 + float(bm.rows)
                min_x = min(min_x, gx0)
                max_x = max(max_x, gx1)
                min_y = min(min_y, gy0)
                max_y = max(max_y, gy1)
            pen_x += float(slot.advance.x) / 64.0
            if ci < len(line) - 1:
                pen_x += float(letter_spacing)
            prev_idx = glyph_idx
        line_widths.append(pen_x)

    has_ink = min_x < float("inf")
    ink_bbox = [min_x, min_y, max_x, max_y] if has_ink else [0.0, 0.0, 0.0, 0.0]
    total_w = max(max(line_widths, default=0.0), ink_bbox[2] - min(0.0, ink_bbox[0]))
    total_h = max(0.0, (len(lines) - 1) * line_h + ascent + descent)
    return {
        "width": float(total_w),
        "height": float(total_h),
        "ink_bbox": [float(v) for v in ink_bbox],
        "ink_width": float(ink_bbox[2] - ink_bbox[0]),
        "ink_height": float(ink_bbox[3] - ink_bbox[1]),
        "ascent": ascent,
        "descent": descent,
        "line_height": line_h,
        "baseline_y": ascent,
        "lines": [float(v) for v in line_widths],
    }


def draw_text(
    arr: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: ColorLike,
    *,
    font_path: str | None = None,
    size: int = 16,
    antialiased: bool = True,
    letter_spacing: float = 0.0,
    palette: PaletteLike | None = None,
    font_registry: FontRegistry | None = None,
) -> np.ndarray:
    """Render TrueType/OpenType text onto `arr` in-place with exact straight-alpha blending."""
    rgba = parse_color(color, palette)
    reg = font_registry or _DEFAULT_FONT_REGISTRY
    resolved = reg.resolve_scalable_font_path(font_path) if font_path else _find_default_ttf()
    if resolved is None:
        return draw_pixel_text(
            arr, text, x, y, rgba, font="8x8", scale=max(1, size // 8), font_registry=reg
        )

    pil_font = ImageFont.truetype(str(resolved), size=int(size))
    h, w = arr.shape[0], arr.shape[1]
    mask_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask_img)
    if abs(float(letter_spacing)) <= 1e-6:
        draw.text((int(x), int(y)), text, fill=255, font=pil_font)
    else:
        metrics = measure_text(
            text, font_path=str(resolved), size=size, letter_spacing=letter_spacing, font_registry=reg
        )
        line_h = metrics["line_height"]
        for row_idx, line in enumerate(text.split("\n")):
            pen_x = float(x)
            pen_y = float(y) + row_idx * line_h
            for ch in line:
                draw.text((int(round(pen_x)), int(round(pen_y))), ch, fill=255, font=pil_font)
                adv = pil_font.getlength(ch)
                pen_x += float(adv) + float(letter_spacing)
    mask_arr = np.asarray(mask_img, dtype=np.uint8)
    if not antialiased:
        mask_arr = np.where(mask_arr >= 128, np.uint8(255), np.uint8(0))

    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    overlay[..., 0] = rgba[0]
    overlay[..., 1] = rgba[1]
    overlay[..., 2] = rgba[2]
    overlay[..., 3] = np.rint(
        (mask_arr.astype(np.float32) / 255.0) * float(rgba[3])
    ).astype(np.uint8)

    cb, ab = rgba_u8_to_float(arr)
    cs, a_s = rgba_u8_to_float(overlay)
    out_c, out_a = blend_over(cb, ab, cs, a_s, "normal")
    arr[:] = float_to_rgba_u8(out_c, out_a)
    return arr
