"""Seamless toroidal procedural noise and PBR material map synthesis (`pix.ops`)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import ndimage

from .color import ColorLike, PaletteLike, parse_color

VoronoiMetric = Literal["euclidean", "manhattan", "chebyshev"]
VoronoiMode = Literal["f1", "f2", "f2_minus_f1", "cell_id", "all"]


def _as_height_f32(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize (H, W) or (H, W, 4) input into float32 height in [0, 1] and uint8 alpha."""
    arr = np.asarray(field)
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = arr[..., :3].astype(np.float32) * np.float32(1.0 / 255.0)
        a = arr[..., 3].astype(np.float32) * np.float32(1.0 / 255.0)
        h = (
            np.float32(0.30) * rgb[..., 0]
            + np.float32(0.59) * rgb[..., 1]
            + np.float32(0.11) * rgb[..., 2]
        ) * a
        return h.astype(np.float32, copy=False), arr[..., 3].astype(np.uint8, copy=True)
    if arr.ndim == 3 and arr.shape[2] == 3:
        rgb = arr.astype(np.float32)
        if float(rgb.max()) > 1.0:
            rgb = rgb * np.float32(1.0 / 255.0)
        h = (
            np.float32(0.30) * rgb[..., 0]
            + np.float32(0.59) * rgb[..., 1]
            + np.float32(0.11) * rgb[..., 2]
        )
        return np.clip(h, 0.0, 1.0).astype(np.float32), np.full(arr.shape[:2], 255, dtype=np.uint8)
    if arr.ndim == 2:
        h = arr.astype(np.float32)
        if float(h.max()) > 1.0:
            h = h * np.float32(1.0 / 255.0)
        return np.clip(h, 0.0, 1.0).astype(np.float32), np.full(arr.shape, 255, dtype=np.uint8)
    raise ValueError(f"Expected 2D heightmap or RGB/RGBA array, got shape {arr.shape}")


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * np.float32(6.0) - np.float32(15.0)) + np.float32(10.0))


def periodic_perlin(
    width: int,
    height: int,
    *,
    freq_x: int = 4,
    freq_y: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Exact C2-continuous toroidal 2D Perlin gradient noise in float32 [0.0, 1.0]."""
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Dimensions must be > 0, got {(w, h)}")
    px = max(1, int(round(freq_x)))
    py = max(1, int(round(freq_y if freq_y is not None else freq_x)))

    rng = np.random.default_rng(int(seed))
    angles = rng.uniform(0.0, 2.0 * np.pi, size=(py, px)).astype(np.float32)
    gx = np.cos(angles)
    gy = np.sin(angles)

    xs = (np.arange(w, dtype=np.float32) / np.float32(w)) * np.float32(px)
    ys = (np.arange(h, dtype=np.float32) / np.float32(h)) * np.float32(py)
    xg, yg = np.meshgrid(xs, ys)

    x0 = np.floor(xg).astype(np.int32)
    y0 = np.floor(yg).astype(np.int32)
    xf = xg - x0
    yf = yg - y0

    ix0 = x0 % px
    iy0 = y0 % py
    ix1 = (ix0 + 1) % px
    iy1 = (iy0 + 1) % py

    d00 = gx[iy0, ix0] * xf + gy[iy0, ix0] * yf
    d10 = gx[iy0, ix1] * (xf - np.float32(1.0)) + gy[iy0, ix1] * yf
    d01 = gx[iy1, ix0] * xf + gy[iy1, ix0] * (yf - np.float32(1.0))
    d11 = gx[iy1, ix1] * (xf - np.float32(1.0)) + gy[iy1, ix1] * (yf - np.float32(1.0))

    u = _fade(xf)
    v = _fade(yf)
    nx0 = d00 + u * (d10 - d00)
    nx1 = d01 + u * (d11 - d01)
    val = nx0 + v * (nx1 - nx0)

    # Theoretical 2D gradient noise bounds are [-sqrt(0.5), +sqrt(0.5)]
    out = np.clip(val * np.float32(0.70710678) + np.float32(0.5), np.float32(0.0), np.float32(1.0))
    return out.astype(np.float32, copy=False)


def periodic_fbm(
    width: int,
    height: int,
    *,
    octaves: int = 5,
    freq_x: int = 4,
    freq_y: int | None = None,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    seed: int = 0,
    normalize: bool = True,
) -> np.ndarray:
    """Seamless multi-octave toroidal fBm in float32 [0.0, 1.0]."""
    oct_n = max(1, int(octaves))
    base_fx = max(1, int(round(freq_x)))
    base_fy = max(1, int(round(freq_y if freq_y is not None else freq_x)))

    acc = np.zeros((int(height), int(width)), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    for i in range(oct_n):
        scale = float(lacunarity) ** i
        fx = max(1, int(round(base_fx * scale)))
        fy = max(1, int(round(base_fy * scale)))
        layer = periodic_perlin(width, height, freq_x=fx, freq_y=fy, seed=int(seed) + i * 7919)
        acc += np.float32(amp) * layer
        amp_sum += amp
        amp *= float(gain)

    out = acc / np.float32(max(1e-6, amp_sum))
    if normalize:
        lo = float(out.min())
        hi = float(out.max())
        if hi - lo > 1e-6:
            out = (out - np.float32(lo)) / np.float32(hi - lo)
    return np.clip(out, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)


def periodic_ridged(
    width: int,
    height: int,
    *,
    octaves: int = 5,
    freq_x: int = 4,
    freq_y: int | None = None,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    sharpness: float = 2.0,
    seed: int = 0,
) -> np.ndarray:
    """Seamless toroidal ridged multifractal noise in float32 [0.0, 1.0]."""
    oct_n = max(1, int(octaves))
    base_fx = max(1, int(round(freq_x)))
    base_fy = max(1, int(round(freq_y if freq_y is not None else freq_x)))

    acc = np.zeros((int(height), int(width)), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    sharp = np.float32(max(0.1, float(sharpness)))
    for i in range(oct_n):
        scale = float(lacunarity) ** i
        fx = max(1, int(round(base_fx * scale)))
        fy = max(1, int(round(base_fy * scale)))
        n = periodic_perlin(width, height, freq_x=fx, freq_y=fy, seed=int(seed) + i * 104729)
        ridge = np.power(np.clip(np.float32(1.0) - np.abs(n * np.float32(2.0) - np.float32(1.0)), 0.0, 1.0), sharp)
        acc += np.float32(amp) * ridge
        amp_sum += amp
        amp *= float(gain)

    out = acc / np.float32(max(1e-6, amp_sum))
    lo = float(out.min())
    hi = float(out.max())
    if hi - lo > 1e-6:
        out = (out - np.float32(lo)) / np.float32(hi - lo)
    return np.clip(out, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)


def periodic_voronoi(
    width: int,
    height: int,
    *,
    cells_x: int = 6,
    cells_y: int | None = None,
    jitter: float = 0.85,
    metric: VoronoiMetric = "euclidean",
    mode: VoronoiMode = "f2_minus_f1",
    seed: int = 0,
) -> np.ndarray | dict[str, np.ndarray]:
    """Seamless toroidal Worley/Voronoi noise on a wrapped (cells_x, cells_y) grid."""
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Dimensions must be > 0, got {(w, h)}")
    cx = max(1, int(round(cells_x)))
    cy = max(1, int(round(cells_y if cells_y is not None else cells_x)))
    jit = float(np.clip(jitter, 0.0, 1.0))

    rng = np.random.default_rng(int(seed))
    # Feature point offset within each cell in [0.5 - jit/2, 0.5 + jit/2]
    off_x = (0.5 + (rng.random((cy, cx)) - 0.5) * jit).astype(np.float32)
    off_y = (0.5 + (rng.random((cy, cx)) - 0.5) * jit).astype(np.float32)
    cell_vals = rng.random((cy, cx)).astype(np.float32)

    xs = (np.arange(w, dtype=np.float32) / np.float32(w)) * np.float32(cx)
    ys = (np.arange(h, dtype=np.float32) / np.float32(h)) * np.float32(cy)
    xg, yg = np.meshgrid(xs, ys)

    base_ix = np.floor(xg).astype(np.int32)
    base_iy = np.floor(yg).astype(np.int32)
    fx = xg - base_ix
    fy = yg - base_iy

    f1 = np.full((h, w), np.float32(1e9), dtype=np.float32)
    f2 = np.full((h, w), np.float32(1e9), dtype=np.float32)
    best_id = np.zeros((h, w), dtype=np.float32)

    for dy in (-1, 0, 1):
        ny = (base_iy + dy) % cy
        for dx in (-1, 0, 1):
            nx = (base_ix + dx) % cx
            px = np.float32(dx) + off_x[ny, nx] - fx
            py = np.float32(dy) + off_y[ny, nx] - fy
            if metric == "euclidean":
                dist = np.sqrt(px * px + py * py)
            elif metric == "manhattan":
                dist = np.abs(px) + np.abs(py)
            elif metric == "chebyshev":
                dist = np.maximum(np.abs(px), np.abs(py))
            else:
                raise ValueError(
                    f"Unsupported Voronoi metric {metric!r}. Use euclidean, manhattan, or chebyshev."
                )

            closer_1 = dist < f1
            closer_2 = (~closer_1) & (dist < f2)
            f2 = np.where(closer_1, f1, np.where(closer_2, dist, f2))
            f1 = np.where(closer_1, dist, f1)
            best_id = np.where(closer_1, cell_vals[ny, nx], best_id)

    def _norm01(a: np.ndarray) -> np.ndarray:
        lo, hi = float(a.min()), float(a.max())
        if hi - lo <= 1e-6:
            return np.zeros_like(a, dtype=np.float32)
        return ((a - np.float32(lo)) / np.float32(hi - lo)).astype(np.float32)

    f1_n = _norm01(f1)
    f2_n = _norm01(f2)
    edge_n = _norm01(np.maximum(f2 - f1, np.float32(0.0)))

    if mode == "f1":
        return f1_n
    if mode == "f2":
        return f2_n
    if mode == "f2_minus_f1":
        return edge_n
    if mode == "cell_id":
        return best_id
    if mode == "all":
        return {
            "f1": f1_n,
            "f2": f2_n,
            "f2_minus_f1": edge_n,
            "cell_id": best_id,
        }
    raise ValueError(
        f"Unsupported Voronoi mode {mode!r}. Use f1, f2, f2_minus_f1, cell_id, or all."
    )


def wrap_sobel(field: np.ndarray, *, wrap: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Compute toroidal (or edge-clamped) Sobel gradients `(gx, gy)` for a 2D heightfield."""
    h_f, _ = _as_height_f32(field)
    pad_mode = "wrap" if wrap else "edge"
    pad = np.pad(h_f, 1, mode=pad_mode)
    gx = (
        (pad[:-2, 2:] + np.float32(2.0) * pad[1:-1, 2:] + pad[2:, 2:])
        - (pad[:-2, :-2] + np.float32(2.0) * pad[1:-1, :-2] + pad[2:, :-2])
    ) * np.float32(0.25)
    gy = (
        (pad[2:, :-2] + np.float32(2.0) * pad[2:, 1:-1] + pad[2:, 2:])
        - (pad[:-2, :-2] + np.float32(2.0) * pad[:-2, 1:-1] + pad[:-2, 2:])
    ) * np.float32(0.25)
    return gx.astype(np.float32, copy=False), gy.astype(np.float32, copy=False)


def height_to_normal(
    height: np.ndarray,
    *,
    strength: float = 2.0,
    wrap: bool = True,
    flip_y: bool = False,
) -> np.ndarray:
    """Compute a seamless tangent-space normal map `(H, W, 4)` uint8 from a heightfield.

    `flip_y=False` produces OpenGL normals (+Y green); `flip_y=True` produces DirectX normals.
    """
    h_f, out_alpha = _as_height_f32(height)
    gx, gy = wrap_sobel(h_f, wrap=wrap)
    s = np.float32(strength)
    nx = -gx * s
    ny = (gy if flip_y else -gy) * s
    nz = np.ones_like(h_f, dtype=np.float32)
    inv_len = np.float32(1.0) / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    out = np.empty((*h_f.shape, 4), dtype=np.uint8)
    out[..., 0] = np.rint((nx * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0)).astype(np.uint8)
    out[..., 1] = np.rint((ny * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0)).astype(np.uint8)
    out[..., 2] = np.rint((nz * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0)).astype(np.uint8)
    out[..., 3] = out_alpha
    return out


def cavity_ao(
    height: np.ndarray,
    *,
    radius: float = 4.0,
    strength: float = 1.5,
    wrap: bool = True,
) -> np.ndarray:
    """Compute multi-scale toroidal cavity ambient occlusion in float32 [0.0, 1.0]."""
    h_f, _ = _as_height_f32(height)
    mode = "wrap" if wrap else "nearest"
    r = max(0.5, float(radius))
    occ = np.zeros_like(h_f, dtype=np.float32)
    weights = ((0.5, 0.45), (1.0, 0.35), (2.2, 0.20))
    for scale, w in weights:
        local = ndimage.gaussian_filter(h_f, sigma=r * scale, mode=mode).astype(np.float32)
        depth = np.maximum(np.float32(0.0), local - h_f)
        occ += np.float32(w) * depth
    ao = np.float32(1.0) - np.clip(occ * np.float32(strength * 3.0), np.float32(0.0), np.float32(1.0))
    return np.clip(ao, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)


def curvature_map(
    height: np.ndarray,
    *,
    radius: float = 1.5,
    strength: float = 2.0,
    wrap: bool = True,
) -> np.ndarray:
    """Compute toroidal mean curvature map in float32 [0.0, 1.0] (0.5 flat, <0.5 concave, >0.5 convex)."""
    h_f, _ = _as_height_f32(height)
    mode = "wrap" if wrap else "nearest"
    blurred = ndimage.gaussian_filter(h_f, sigma=max(0.25, float(radius)), mode=mode).astype(np.float32)
    diff = (h_f - blurred) * np.float32(strength * 2.5)
    return np.clip(np.float32(0.5) + diff, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)


def height_to_pbr(
    height: np.ndarray,
    *,
    base_color: ColorLike = (140, 136, 130),
    crevice_color: ColorLike = (48, 44, 40),
    edge_color: ColorLike = (188, 184, 176),
    normal_strength: float = 3.0,
    roughness_base: float = 0.65,
    roughness_range: float = 0.25,
    metallic: float | np.ndarray = 0.0,
    ao_radius: float = 4.0,
    ao_strength: float = 1.5,
    wrap: bool = True,
    flip_y: bool = False,
    palette: PaletteLike | None = None,
) -> dict[str, np.ndarray]:
    """Synthesize a coherent PBR material map set (`albedo`, `normal`, `roughness`, `metallic`, `height`, `ao`, `curvature`)."""
    h_f, out_alpha = _as_height_f32(height)
    h, w = h_f.shape

    normal = height_to_normal(h_f, strength=normal_strength, wrap=wrap, flip_y=flip_y)
    ao = cavity_ao(h_f, radius=ao_radius, strength=ao_strength, wrap=wrap)
    curv = curvature_map(h_f, radius=max(1.0, ao_radius * 0.4), strength=2.0, wrap=wrap)

    base_rgb = np.array(parse_color(base_color, palette)[:3], dtype=np.float32) / np.float32(255.0)
    crev_rgb = np.array(parse_color(crevice_color, palette)[:3], dtype=np.float32) / np.float32(255.0)
    edge_rgb = np.array(parse_color(edge_color, palette)[:3], dtype=np.float32) / np.float32(255.0)

    # Blend crevice darkening where AO is low and edge highlights where curvature > 0.5
    crev_w = np.clip(np.float32(1.0) - ao, np.float32(0.0), np.float32(1.0))[..., None]
    edge_w = np.clip((curv - np.float32(0.5)) * np.float32(2.0), np.float32(0.0), np.float32(1.0))[..., None]

    albedo_f = base_rgb.reshape(1, 1, 3) * (np.float32(0.85) + np.float32(0.25) * h_f[..., None])
    albedo_f = albedo_f * (np.float32(1.0) - crev_w) + crev_rgb.reshape(1, 1, 3) * crev_w
    albedo_f = albedo_f * (np.float32(1.0) - edge_w * np.float32(0.45)) + edge_rgb.reshape(1, 1, 3) * (
        edge_w * np.float32(0.45)
    )

    albedo = np.empty((h, w, 4), dtype=np.uint8)
    albedo[..., :3] = np.rint(np.clip(albedo_f, 0.0, 1.0) * 255.0).astype(np.uint8)
    albedo[..., 3] = out_alpha

    # Roughness: higher in recessed cavities, smoother on raised worn edges
    rough = (
        np.float32(roughness_base)
        + np.float32(roughness_range) * (np.float32(0.5) - curv)
        + np.float32(roughness_range * 0.5) * (np.float32(1.0) - ao)
    )
    rough = np.clip(rough, np.float32(0.02), np.float32(1.0)).astype(np.float32)

    if isinstance(metallic, np.ndarray):
        metal, _ = _as_height_f32(metallic)
    else:
        metal = np.full((h, w), np.float32(np.clip(float(metallic), 0.0, 1.0)), dtype=np.float32)

    return {
        "albedo": albedo,
        "normal": normal,
        "roughness": rough,
        "metallic": metal,
        "height": h_f,
        "ao": ao,
        "curvature": curv,
    }
