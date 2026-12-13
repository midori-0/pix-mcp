"""Pixel-art primitives, cleanup, Scale2x, RotSprite, dithering, OKLCH ramps, and pixel text."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from coloraide import Color
from PIL import Image
from scipy import ndimage

from pix_mcp.assets.fonts import FontRegistry
from pix_mcp.model import RGBA

from .color import ColorLike, PaletteLike, parse_color, resolve_palette_rgba, rgb_to_oklab

DitherMethod = Literal["bayer2", "bayer4", "bayer8", "floyd", "atkinson", "sierra"]

_DEFAULT_FONT_REGISTRY = FontRegistry()


def _set_px(arr: np.ndarray, x: int, y: int, rgba: RGBA) -> None:
    h, w = arr.shape[0], arr.shape[1]
    if 0 <= x < w and 0 <= y < h:
        arr[y, x] = rgba


def pixel_line(
    arr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: ColorLike,
    *,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Draw a crisp 1px Bresenham line in-place on `arr` and return `arr`."""
    rgba = parse_color(color, palette)
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    h, w = arr.shape[0], arr.shape[1]
    while True:
        if 0 <= x0 < w and 0 <= y0 < h:
            arr[y0, x0] = rgba
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
    return arr


def _hline(arr: np.ndarray, x0: int, x1: int, y: int, rgba: RGBA) -> None:
    h, w = arr.shape[0], arr.shape[1]
    if not 0 <= y < h:
        return
    lo = max(0, min(x0, x1))
    hi = min(w - 1, max(x0, x1))
    if lo <= hi:
        arr[y, lo : hi + 1] = rgba


def pixel_circle(
    arr: np.ndarray,
    cx: int,
    cy: int,
    r: int,
    color: ColorLike,
    *,
    fill: bool = False,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Draw a crisp midpoint pixel circle (outline or filled) in-place on `arr`."""
    rgba = parse_color(color, palette)
    cx, cy, r = int(round(cx)), int(round(cy)), int(round(r))
    if r < 0:
        return arr
    if r == 0:
        _set_px(arr, cx, cy, rgba)
        return arr

    x = r
    y = 0
    err = 1 - r
    while x >= y:
        if fill:
            _hline(arr, cx - x, cx + x, cy + y, rgba)
            _hline(arr, cx - x, cx + x, cy - y, rgba)
            _hline(arr, cx - y, cx + y, cy + x, rgba)
            _hline(arr, cx - y, cx + y, cy - x, rgba)
        else:
            for px, py in (
                (cx + x, cy + y),
                (cx + y, cy + x),
                (cx - y, cy + x),
                (cx - x, cy + y),
                (cx - x, cy - y),
                (cx - y, cy - x),
                (cx + y, cy - x),
                (cx + x, cy - y),
            ):
                _set_px(arr, px, py, rgba)
        y += 1
        if err < 0:
            err += 2 * y + 1
        else:
            x -= 1
            err += 2 * (y - x) + 1
    return arr


def pixel_ellipse(
    arr: np.ndarray,
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    color: ColorLike,
    *,
    fill: bool = False,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Draw a crisp midpoint pixel ellipse (outline or filled) in-place on `arr`."""
    rgba = parse_color(color, palette)
    cx, cy, rx, ry = int(round(cx)), int(round(cy)), int(round(rx)), int(round(ry))
    if rx < 0 or ry < 0:
        return arr
    if rx == 0 and ry == 0:
        _set_px(arr, cx, cy, rgba)
        return arr
    if rx == 0:
        return pixel_line(arr, cx, cy - ry, cx, cy + ry, rgba)
    if ry == 0:
        return pixel_line(arr, cx - rx, cy, cx + rx, cy, rgba)

    rx2 = rx * rx
    ry2 = ry * ry
    two_rx2 = 2 * rx2
    two_ry2 = 2 * ry2

    x = 0
    y = ry
    px = 0
    py = two_rx2 * y

    def plot4(ix: int, iy: int) -> None:
        if fill:
            _hline(arr, cx - ix, cx + ix, cy + iy, rgba)
            _hline(arr, cx - ix, cx + ix, cy - iy, rgba)
        else:
            _set_px(arr, cx + ix, cy + iy, rgba)
            _set_px(arr, cx - ix, cy + iy, rgba)
            _set_px(arr, cx + ix, cy - iy, rgba)
            _set_px(arr, cx - ix, cy - iy, rgba)

    # Region 1
    p = round(ry2 - (rx2 * ry) + (0.25 * rx2))
    while px < py:
        plot4(x, y)
        x += 1
        px += two_ry2
        if p < 0:
            p += ry2 + px
        else:
            y -= 1
            py -= two_rx2
            p += ry2 + px - py

    # Region 2
    p = round(ry2 * (x + 0.5) * (x + 0.5) + rx2 * (y - 1) * (y - 1) - rx2 * ry2)
    while y >= 0:
        plot4(x, y)
        y -= 1
        py -= two_rx2
        if p > 0:
            p += rx2 - py
        else:
            x += 1
            px += two_ry2
            p += rx2 - py + px

    return arr


def pixel_polygon(
    arr: np.ndarray,
    points: Sequence[tuple[float, float]],
    color: ColorLike,
    *,
    fill: bool = False,
    closed: bool = True,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Draw a crisp 1px polygon outline or scanline-filled polygon in-place on `arr`."""
    rgba = parse_color(color, palette)
    pts = [(int(round(p[0])), int(round(p[1]))) for p in points]
    n = len(pts)
    if n == 0:
        return arr
    if n == 1:
        _set_px(arr, pts[0][0], pts[0][1], rgba)
        return arr

    if fill and n >= 3:
        h, w = arr.shape[0], arr.shape[1]
        ys = [p[1] for p in pts]
        y_min = max(0, min(ys))
        y_max = min(h - 1, max(ys))
        for y in range(y_min, y_max + 1):
            nodes: list[float] = []
            j = n - 1
            for i in range(n):
                xi, yi = pts[i]
                xj, yj = pts[j]
                if (yi <= y < yj) or (yj <= y < yi):
                    x_int = xi + (y - yi) * (xj - xi) / (yj - yi)
                    nodes.append(x_int)
                j = i
            nodes.sort()
            for k in range(0, len(nodes) - 1, 2):
                x_start = max(0, int(math.ceil(nodes[k])))
                x_end = min(w - 1, int(math.floor(nodes[k + 1])))
                if x_start <= x_end:
                    arr[y, x_start : x_end + 1] = rgba

    # Draw crisp boundary edges
    edge_count = n if closed else n - 1
    for i in range(edge_count):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        pixel_line(arr, x0, y0, x1, y1, rgba)
    return arr


def pixel_bezier(
    arr: np.ndarray,
    points: Sequence[tuple[float, float]],
    color: ColorLike,
    *,
    steps: int | None = None,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Draw a crisp 1px Bezier curve of arbitrary degree (quadratic, cubic, etc.) in-place."""
    rgba = parse_color(color, palette)
    ctrl = np.asarray(points, dtype=np.float64)
    if ctrl.ndim != 2 or ctrl.shape[1] != 2 or len(ctrl) == 0:
        raise ValueError("points must be a non-empty sequence of (x, y) coordinates.")
    if len(ctrl) == 1:
        _set_px(arr, int(round(ctrl[0, 0])), int(round(ctrl[0, 1])), rgba)
        return arr

    # Estimate arc length from control polygon for dense step count
    if steps is None:
        poly_len = float(np.sum(np.hypot(np.diff(ctrl[:, 0]), np.diff(ctrl[:, 1]))))
        steps = max(16, int(math.ceil(poly_len * 3.0)))

    # De Casteljau evaluation
    ts = np.linspace(0.0, 1.0, steps + 1)
    sampled: list[tuple[int, int]] = []
    for t in ts:
        work = ctrl.copy()
        for k in range(1, len(ctrl)):
            work[:-k] = (1.0 - t) * work[:-k] + t * work[1 : len(ctrl) - k + 1]
        pt = (int(round(work[0, 0])), int(round(work[0, 1])))
        if not sampled or sampled[-1] != pt:
            sampled.append(pt)

    for i in range(len(sampled) - 1):
        pixel_line(arr, sampled[i][0], sampled[i][1], sampled[i + 1][0], sampled[i + 1][1], rgba)
    if len(sampled) == 1:
        _set_px(arr, sampled[0][0], sampled[0][1], rgba)
    return arr


def outline(
    arr: np.ndarray,
    color: ColorLike,
    *,
    connectivity: Literal[4, 8] = 4,
    inside: bool = False,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Return a copy of `arr` with a 1px morphological outline around (or inside) opaque pixels."""
    rgba = parse_color(color, palette)
    opaque = arr[..., 3] > 0
    if connectivity == 4:
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    elif connectivity == 8:
        struct = np.ones((3, 3), dtype=bool)
    else:
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")

    out = arr.copy()
    if inside:
        eroded = ndimage.binary_erosion(opaque, structure=struct, border_value=False)
        border = opaque & ~eroded
    else:
        dilated = ndimage.binary_dilation(opaque, structure=struct, border_value=False)
        border = dilated & ~opaque

    out[border] = rgba
    return out


def cleanup_orphans(
    arr: np.ndarray,
    max_island_size: int = 1,
    *,
    connectivity: Literal[4, 8] = 8,
) -> np.ndarray:
    """Remove isolated stray pixel islands of size <= max_island_size by majority neighbor fill."""
    if max_island_size < 1:
        return arr.copy()

    h, w = arr.shape[0], arr.shape[1]
    out = arr.copy()
    struct = (
        np.ones((3, 3), dtype=bool)
        if connectivity == 8
        else np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    )

    # Pack RGBA to uint32 for fast exact color comparison
    packed = (
        out[..., 0].astype(np.uint32)
        | (out[..., 1].astype(np.uint32) << 8)
        | (out[..., 2].astype(np.uint32) << 16)
        | (out[..., 3].astype(np.uint32) << 24)
    )
    opaque = out[..., 3] > 0
    unique_colors = np.unique(packed[opaque])

    # Identify all orphan islands first, then replace from original neighbor context
    replacements: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    offsets = (
        [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        if connectivity == 8
        else [(-1, 0), (1, 0), (0, -1), (0, 1)]
    )

    for col in unique_colors:
        mask = packed == col
        labeled, num = ndimage.label(mask, structure=struct)
        if num == 0:
            continue
        sizes = np.bincount(labeled.ravel())
        small_labels = np.nonzero((sizes > 0) & (sizes <= max_island_size))[0]
        small_labels = small_labels[small_labels != 0]
        for lbl in small_labels:
            ys, xs = np.nonzero(labeled == lbl)
            # Gather external neighbor colors
            nb_counts: dict[int, int] = {}
            island_set = set(zip(ys.tolist(), xs.tolist()))
            for y_i, x_i in island_set:
                for dy, dx in offsets:
                    ny, nx = y_i + dy, x_i + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        if (ny, nx) not in island_set:
                            v = int(packed[ny, nx])
                            nb_counts[v] = nb_counts.get(v, 0) + 1
                    else:
                        nb_counts[0] = nb_counts.get(0, 0) + 1
            if not nb_counts:
                best_col = 0
            else:
                # Prefer highest count; break ties toward transparent (0)
                best_col = max(nb_counts.items(), key=lambda kv: (kv[1], kv[0] == 0))[0]
            rgba = np.array(
                [
                    best_col & 0xFF,
                    (best_col >> 8) & 0xFF,
                    (best_col >> 16) & 0xFF,
                    (best_col >> 24) & 0xFF,
                ],
                dtype=np.uint8,
            )
            replacements.append((ys, xs, rgba))

    for ys, xs, rgba in replacements:
        out[ys, xs] = rgba
    return out


def scale2x(arr: np.ndarray) -> np.ndarray:
    """Exact AdvMAME2x / EPX pixel-art 2x upscaling (zero color blending)."""
    h, w, c = arr.shape
    padded = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    P = padded[1 : h + 1, 1 : w + 1]
    A = padded[0:h, 1 : w + 1]  # top
    B = padded[1 : h + 1, 2 : w + 2]  # right
    C = padded[1 : h + 1, 0:w]  # left
    D = padded[2 : h + 2, 1 : w + 1]  # bottom

    def eq(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.all(x == y, axis=-1, keepdims=True)

    c_eq_a = eq(C, A)
    c_ne_d = ~eq(C, D)
    a_ne_b = ~eq(A, B)
    a_eq_b = eq(A, B)
    b_ne_d = ~eq(B, D)
    d_eq_c = eq(D, C)
    d_ne_b = ~eq(D, B)
    b_eq_d = eq(B, D)
    a_ne_c = ~c_eq_a

    p1 = np.where(c_eq_a & c_ne_d & a_ne_b, C, P)
    p2 = np.where(a_eq_b & a_ne_c & b_ne_d, B, P)
    p3 = np.where(d_eq_c & d_ne_b & a_ne_c, C, P)
    p4 = np.where(b_eq_d & a_ne_b & ~d_eq_c, B, P)

    out = np.empty((h * 2, w * 2, c), dtype=arr.dtype)
    out[0::2, 0::2] = p1
    out[0::2, 1::2] = p2
    out[1::2, 0::2] = p3
    out[1::2, 1::2] = p4
    return out


def rotsprite(arr: np.ndarray, angle_deg: float, *, expand: bool = False) -> np.ndarray:
    """Pixel-art-preserving RotSprite rotation: Scale2x (8x) -> nearest rotate -> downsample."""
    angle_mod = angle_deg % 360.0
    if abs(angle_mod) < 1e-9:
        return arr.copy()
    if abs(angle_mod - 90.0) < 1e-9:
        return np.ascontiguousarray(np.rot90(arr, k=1))
    if abs(angle_mod - 180.0) < 1e-9:
        return np.ascontiguousarray(np.rot90(arr, k=2))
    if abs(angle_mod - 270.0) < 1e-9:
        return np.ascontiguousarray(np.rot90(arr, k=3))

    up = scale2x(scale2x(scale2x(arr)))  # 8x crisp upsample
    pil_up = Image.fromarray(up, mode="RGBA")
    rot_up = pil_up.rotate(angle_deg, resample=Image.Resampling.NEAREST, expand=expand)
    rot_arr = np.asarray(rot_up, dtype=np.uint8)
    # Sample center of each 8x8 block to preserve crisp nearest pixel colors
    target_w = max(1, (rot_arr.shape[1] + 4) // 8) if expand else arr.shape[1]
    target_h = max(1, (rot_arr.shape[0] + 4) // 8) if expand else arr.shape[0]
    down = rot_up.resize((target_w, target_h), resample=Image.Resampling.NEAREST)
    return np.asarray(down, dtype=np.uint8)


# ---- Dithering (Ordered Bayer + Error Diffusion) ----

_BAYER2 = np.array([[0, 2], [3, 1]], dtype=np.float32) / 4.0 - 0.5
_BAYER4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)


def _make_bayer8() -> np.ndarray:
    b4 = ((_BAYER4 + 0.5) * 16.0).astype(np.int32)
    b8 = np.block([[4 * b4, 4 * b4 + 2], [4 * b4 + 3, 4 * b4 + 1]]).astype(np.float32)
    return b8 / 64.0 - 0.5


_BAYER8 = _make_bayer8()

_DIFFUSION_KERNELS: dict[str, list[tuple[int, int, float]]] = {
    "floyd": [
        (0, 1, 7.0 / 16.0),
        (1, -1, 3.0 / 16.0),
        (1, 0, 5.0 / 16.0),
        (1, 1, 1.0 / 16.0),
    ],
    "atkinson": [
        (0, 1, 1.0 / 8.0),
        (0, 2, 1.0 / 8.0),
        (1, -1, 1.0 / 8.0),
        (1, 0, 1.0 / 8.0),
        (1, 1, 1.0 / 8.0),
        (2, 0, 1.0 / 8.0),
    ],
    "sierra": [
        (0, 1, 5.0 / 32.0),
        (0, 2, 3.0 / 32.0),
        (1, -2, 2.0 / 32.0),
        (1, -1, 4.0 / 32.0),
        (1, 0, 5.0 / 32.0),
        (1, 1, 4.0 / 32.0),
        (1, 2, 2.0 / 32.0),
        (2, -1, 2.0 / 32.0),
        (2, 0, 3.0 / 32.0),
        (2, 1, 2.0 / 32.0),
    ],
}


def dither(
    arr: np.ndarray,
    palette: PaletteLike,
    method: DitherMethod = "bayer4",
    *,
    strength: float = 1.0,
) -> np.ndarray:
    """Dither an RGBA image onto `palette` using ordered Bayer or error-diffusion methods."""
    pal_rgba = resolve_palette_rgba(palette)
    pal_u8 = np.asarray(pal_rgba, dtype=np.uint8)
    pal_rgb_f = pal_u8[:, :3].astype(np.float32)
    pal_lab = rgb_to_oklab(pal_u8[:, :3])

    h, w = arr.shape[0], arr.shape[1]
    out = np.zeros_like(arr, dtype=np.uint8)
    alpha = arr[..., 3]
    opaque = alpha > 0

    if not np.any(opaque):
        return out

    if method in ("bayer2", "bayer4", "bayer8"):
        mat = {"bayer2": _BAYER2, "bayer4": _BAYER4, "bayer8": _BAYER8}[method]
        mh, mw = mat.shape
        tiled = np.tile(mat, ((h + mh - 1) // mh, (w + mw - 1) // mw))[:h, :w]
        # Estimate adaptive spread from palette density
        spread = np.float32(max(24.0, 255.0 / max(2.0, len(pal_rgba) ** (1.0 / 3.0))) * strength)
        biased = np.clip(
            arr[..., :3].astype(np.float32) + tiled[..., None] * spread, 0.0, 255.0
        ).astype(np.uint8)
        ys, xs = np.nonzero(opaque)
        pix_lab = rgb_to_oklab(biased[ys, xs])
        # Vectorized chunked nearest OKLab lookup
        idxs = np.empty(len(ys), dtype=np.int32)
        chunk = 32768
        for start in range(0, len(ys), chunk):
            end = min(start + chunk, len(ys))
            diff = pix_lab[start:end, None, :] - pal_lab[None, :, :]
            idxs[start:end] = np.argmin(np.sum(diff * diff, axis=-1), axis=-1)
        out[ys, xs, :3] = pal_u8[idxs, :3]
        out[ys, xs, 3] = alpha[ys, xs]
        return out

    if method not in _DIFFUSION_KERNELS:
        raise ValueError(
            f"Unsupported dither method {method!r}. "
            "Valid: 'bayer2', 'bayer4', 'bayer8', 'floyd', 'atkinson', 'sierra'."
        )

    kernel = _DIFFUSION_KERNELS[method]
    work = arr[..., :3].astype(np.float32).copy()
    # Weighted sRGB perceptual squared distance for fast per-pixel error diffusion
    weights = np.array([2.0, 4.0, 3.0], dtype=np.float32)
    str_f = np.float32(strength)

    for y in range(h):
        row_a = alpha[y]
        for x in range(w):
            if row_a[x] == 0:
                continue
            old = np.clip(work[y, x], 0.0, 255.0)
            diff = pal_rgb_f - old
            best = int(np.argmin(np.sum(diff * diff * weights, axis=-1)))
            chosen = pal_rgb_f[best]
            out[y, x, :3] = pal_u8[best, :3]
            out[y, x, 3] = row_a[x]
            err = (old - chosen) * str_f
            for dy, dx, weight in kernel:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and alpha[ny, nx] > 0:
                    work[ny, nx] += err * weight
    return out


def ramp(
    base_color: ColorLike,
    steps: int = 5,
    *,
    shadow_hue_shift: float = -20.0,
    highlight_hue_shift: float = 15.0,
    light_range: tuple[float, float] = (0.18, 0.90),
    palette: PaletteLike | None = None,
) -> list[RGBA]:
    """Generate an OKLCH hue-shifted shading ramp from shadow to highlight."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    r, g, b, a = parse_color(base_color, palette)
    base_oklch = Color("srgb", [r / 255.0, g / 255.0, b / 255.0]).convert("oklch")
    base_l, base_c, base_h = base_oklch.coords()
    if math.isnan(base_h):
        base_h = 0.0

    l_lo, l_hi = float(light_range[0]), float(light_range[1])
    if steps == 1:
        return [(r, g, b, a)]

    result: list[RGBA] = []
    for i in range(steps):
        t = i / (steps - 1)  # 0.0 = deepest shadow, 1.0 = brightest highlight
        l_val = l_lo + t * (l_hi - l_lo)
        # Signed position relative to midpoint (-1 shadow .. 0 mid .. +1 highlight)
        s = (t - 0.5) * 2.0
        if s < 0:
            h_shift = shadow_hue_shift * (-s)
            # Slightly richer chroma in mid-shadows, tapering near deep shadow
            c_factor = 0.75 + 0.25 * (1.0 + s)
        else:
            h_shift = highlight_hue_shift * s
            # Taper chroma slightly toward bright highlights
            c_factor = 1.0 - 0.35 * s
        c_val = max(0.0, base_c * c_factor)
        h_val = (base_h + h_shift) % 360.0
        col = Color("oklch", [l_val, c_val, h_val]).convert("srgb").fit("srgb")
        sr, sg, sb = col.coords()
        result.append(
            (
                int(round(max(0.0, min(1.0, sr)) * 255)),
                int(round(max(0.0, min(1.0, sg)) * 255)),
                int(round(max(0.0, min(1.0, sb)) * 255)),
                a,
            )
        )
    return result


def draw_pixel_text(
    arr: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: ColorLike,
    *,
    font: str = "8x8",
    scale: int = 1,
    spacing: int = 1,
    line_spacing: int = 2,
    palette: PaletteLike | None = None,
    font_registry: FontRegistry | None = None,
) -> np.ndarray:
    """Draw crisp bitmap pixel text onto `arr` in-place using built-in 5x7/8x8 or BDF fonts."""
    if scale < 1:
        raise ValueError("scale must be >= 1")
    rgba = parse_color(color, palette)
    reg = font_registry or _DEFAULT_FONT_REGISTRY
    bm_font = reg.get_bitmap_font(font)

    h, w = arr.shape[0], arr.shape[1]
    cur_y = int(y)
    step_x = (bm_font.width + int(spacing)) * int(scale)
    step_y = (bm_font.height + int(line_spacing)) * int(scale)

    for line in text.splitlines():
        cur_x = int(x)
        for ch in line:
            glyph = bm_font.render_glyph(ch)
            if scale > 1:
                glyph = np.repeat(np.repeat(glyph, scale, axis=0), scale, axis=1)
            gh, gw = glyph.shape
            # Clip glyph rect against canvas bounds
            y0 = max(0, cur_y)
            y1 = min(h, cur_y + gh)
            x0 = max(0, cur_x)
            x1 = min(w, cur_x + gw)
            if y0 < y1 and x0 < x1:
                sub = glyph[y0 - cur_y : y1 - cur_y, x0 - cur_x : x1 - cur_x]
                arr[y0:y1, x0:x1][sub] = rgba
            cur_x += step_x
        cur_y += step_y

    return arr
