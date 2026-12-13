"""Universal color parsing and perceptual OKLab palette matching/snapping."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import ImageColor

from pix_mcp.assets.palettes import get_palette_preset
from pix_mcp.model import RGBA, PaletteEntry

ColorLike = str | int | Sequence[int] | np.ndarray | PaletteEntry
PaletteLike = str | Sequence[PaletteEntry | ColorLike]


def _clamp_u8(v: int | np.integer[Any]) -> int:
    iv = int(v)
    if not 0 <= iv <= 255:
        raise ValueError(f"Color channel {iv} out of range 0..255.")
    return iv


def _extract_palette_entries(palette: PaletteLike | None) -> list[PaletteEntry]:
    if palette is None:
        return []
    if isinstance(palette, str):
        return get_palette_preset(palette)
    entries: list[PaletteEntry] = []
    for item in palette:
        if isinstance(item, PaletteEntry):
            entries.append(item)
        else:
            entries.append(PaletteEntry(rgba=parse_color(item)))
    return entries


def parse_color(value: ColorLike, palette: PaletteLike | None = None) -> RGBA:
    """Universal color parser accepting hex, RGB/RGBA tuples, CSS names, swatch names, or indices."""
    if isinstance(value, PaletteEntry):
        return value.rgba

    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        entries = _extract_palette_entries(palette)
        idx = int(value)
        if not entries:
            raise ValueError(
                f"Cannot resolve integer palette index {idx}: no palette provided/set."
            )
        if not 0 <= idx < len(entries):
            raise IndexError(
                f"Palette index {idx} out of range (palette has {len(entries)} entries)."
            )
        return entries[idx].rgba

    if isinstance(value, str):
        s = value.strip()
        low = s.lower()
        if low == "transparent":
            return (0, 0, 0, 0)

        # Check palette swatch name first when a palette is supplied
        if palette is not None:
            entries = _extract_palette_entries(palette)
            for entry in entries:
                if entry.name is not None and entry.name.lower() == low:
                    return entry.rgba

        # Hex formats: #rgb, #rgba, #rrggbb, #rrggbbaa
        if s.startswith("#"):
            h = s[1:]
            if len(h) == 3:
                return (
                    int(h[0] * 2, 16),
                    int(h[1] * 2, 16),
                    int(h[2] * 2, 16),
                    255,
                )
            if len(h) == 4:
                return (
                    int(h[0] * 2, 16),
                    int(h[1] * 2, 16),
                    int(h[2] * 2, 16),
                    int(h[3] * 2, 16),
                )
            if len(h) == 6:
                return (
                    int(h[0:2], 16),
                    int(h[2:4], 16),
                    int(h[4:6], 16),
                    255,
                )
            if len(h) == 8:
                return (
                    int(h[0:2], 16),
                    int(h[2:4], 16),
                    int(h[4:6], 16),
                    int(h[6:8], 16),
                )
            raise ValueError(f"Invalid hex color string: {value!r}")

        # CSS / X11 named colors via Pillow ImageColor
        try:
            rgba = ImageColor.getcolor(s, "RGBA")
            return (int(rgba[0]), int(rgba[1]), int(rgba[2]), int(rgba[3]))
        except ValueError as exc:
            raise ValueError(f"Unrecognized color string: {value!r}") from exc

    if isinstance(value, np.ndarray):
        flat = value.ravel().tolist()
        value = flat

    if isinstance(value, (tuple, list)):
        if len(value) == 3:
            return (_clamp_u8(value[0]), _clamp_u8(value[1]), _clamp_u8(value[2]), 255)
        if len(value) == 4:
            return (
                _clamp_u8(value[0]),
                _clamp_u8(value[1]),
                _clamp_u8(value[2]),
                _clamp_u8(value[3]),
            )
        raise ValueError(f"Color sequence must have 3 or 4 elements, got {len(value)}")

    raise TypeError(f"Unsupported color value of type {type(value).__name__}: {value!r}")


def resolve_palette_rgba(palette: PaletteLike) -> list[RGBA]:
    """Convert preset name, PaletteEntry list, or color list into list[RGBA]."""
    entries = _extract_palette_entries(palette)
    if not entries:
        raise ValueError("Palette must contain at least one color.")
    return [e.rgba for e in entries]


def rgb_to_oklab(rgb_u8: np.ndarray) -> np.ndarray:
    """Vectorized exact sRGB uint8 (..., 3) -> OKLab float32 (..., 3)."""
    srgb = rgb_u8.astype(np.float32) * np.float32(1.0 / 255.0)
    # Exact IEC 61966-2-1 sRGB -> linear sRGB
    lin = np.where(
        srgb <= np.float32(0.04045),
        srgb / np.float32(12.92),
        np.power((srgb + np.float32(0.055)) / np.float32(1.055), np.float32(2.4)),
    )
    r = lin[..., 0]
    g = lin[..., 1]
    b = lin[..., 2]

    l = np.float32(0.4122214708) * r + np.float32(0.5363325363) * g + np.float32(0.0514459929) * b
    m = np.float32(0.2119034982) * r + np.float32(0.6806995451) * g + np.float32(0.1073969566) * b
    s = np.float32(0.0883024619) * r + np.float32(0.2817188376) * g + np.float32(0.6299787005) * b

    l_ = np.cbrt(np.maximum(l, np.float32(0.0)))
    m_ = np.cbrt(np.maximum(m, np.float32(0.0)))
    s_ = np.cbrt(np.maximum(s, np.float32(0.0)))

    L = (
        np.float32(0.2104542553) * l_
        + np.float32(0.7936177850) * m_
        - np.float32(0.0040720468) * s_
    )
    a = (
        np.float32(1.9779984951) * l_
        - np.float32(2.4285922050) * m_
        + np.float32(0.4505937099) * s_
    )
    b_ch = (
        np.float32(0.0259040371) * l_
        + np.float32(0.7827717662) * m_
        - np.float32(0.8086757660) * s_
    )
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32, copy=False)


def nearest_palette_indices(
    rgba_u8: np.ndarray, palette_rgba: Sequence[RGBA]
) -> np.ndarray:
    """Map an (N, 4) uint8 array of opaque/translucent pixels to nearest OKLab palette index."""
    pal_arr = np.asarray(palette_rgba, dtype=np.uint8)  # (P, 4)
    pal_lab = rgb_to_oklab(pal_arr[:, :3])  # (P, 3)
    all_opaque = bool(np.all(pal_arr[:, 3] == 255))

    pix_lab = rgb_to_oklab(rgba_u8[:, :3])  # (N, 3)

    # Chunk to bound peak memory on large canvases (e.g. 2048x2048)
    n = pix_lab.shape[0]
    out = np.empty(n, dtype=np.int32)
    chunk = 65536
    if all_opaque:
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            diff = pix_lab[start:end, None, :] - pal_lab[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1)
            out[start:end] = np.argmin(dist2, axis=-1)
    else:
        pal_a = pal_arr[:, 3].astype(np.float32) * np.float32(1.0 / 255.0)
        pix_a = rgba_u8[:, 3].astype(np.float32) * np.float32(1.0 / 255.0)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            diff = pix_lab[start:end, None, :] - pal_lab[None, :, :]
            da = pix_a[start:end, None] - pal_a[None, :]
            dist2 = np.sum(diff * diff, axis=-1) + da * da
            out[start:end] = np.argmin(dist2, axis=-1)
    return out


def snap_pixels_to_palette(
    arr: np.ndarray,
    palette: PaletteLike,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Snap pixels with alpha > 0 (and optional boolean mask) to nearest OKLab palette color.

    Preserves pixel alpha when all palette entries are opaque (a == 255).
    """
    pal_rgba = resolve_palette_rgba(palette)
    pal_arr = np.asarray(pal_rgba, dtype=np.uint8)
    all_opaque = bool(np.all(pal_arr[:, 3] == 255))

    out = arr.copy()
    active = out[..., 3] > 0
    if mask is not None:
        active = active & mask
    if not np.any(active):
        return out

    ys, xs = np.nonzero(active)
    pixels = out[ys, xs]
    idxs = nearest_palette_indices(pixels, pal_rgba)
    if all_opaque:
        out[ys, xs, :3] = pal_arr[idxs, :3]
    else:
        out[ys, xs] = pal_arr[idxs]
    return out
