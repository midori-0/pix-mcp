"""Exact palette-indexed image construction for indexed PNG and transparent GIF export."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

from pix_mcp.model import RGBA
from pix_mcp.ops.color import nearest_palette_indices


def build_shared_palette(
    frames: Sequence[np.ndarray],
    doc_palette: Sequence[RGBA] | None = None,
    *,
    alpha_threshold: int = 128,
    max_opaque_colors: int = 255,
) -> tuple[list[tuple[int, int, int]], int | None]:
    """Build a unified RGB palette (<=256 entries) and optional transparent index across frames."""
    has_transparency = any(bool(np.any(f[..., 3] < alpha_threshold)) for f in frames)
    limit = min(max_opaque_colors, 255 if has_transparency else 256)

    rgb_colors: list[tuple[int, int, int]] = []
    if doc_palette:
        seen: set[tuple[int, int, int]] = set()
        for r, g, b, a in doc_palette:
            if a < alpha_threshold:
                continue
            rgb = (int(r), int(g), int(b))
            if rgb not in seen:
                seen.add(rgb)
                rgb_colors.append(rgb)
                if len(rgb_colors) >= limit:
                    break
    else:
        # Collect unique opaque pixels across all frames
        chunks = [f[f[..., 3] >= alpha_threshold][:, :3] for f in frames]
        non_empty = [c for c in chunks if len(c) > 0]
        if non_empty:
            all_rgb = np.concatenate(non_empty, axis=0)
            uniq = np.unique(all_rgb, axis=0)
            if len(uniq) <= limit:
                rgb_colors = [(int(r), int(g), int(b)) for r, g, b in uniq]
            else:
                strip = Image.fromarray(all_rgb.reshape(1, -1, 3), mode="RGB")
                quant = strip.quantize(colors=limit, method=Image.Quantize.MEDIANCUT)
                raw = quant.getpalette() or []
                used = sorted(set(np.asarray(quant).ravel().tolist()))
                rgb_colors = [
                    (raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2])
                    for i in used
                    if i * 3 + 2 < len(raw)
                ][:limit]

    if not rgb_colors:
        rgb_colors = [(0, 0, 0)]

    trans_idx: int | None = None
    if has_transparency:
        trans_idx = len(rgb_colors)
        rgb_colors.append((0, 0, 0))

    return rgb_colors, trans_idx


def rgba_to_indexed_pil(
    arr: np.ndarray,
    rgb_palette: Sequence[tuple[int, int, int]],
    trans_idx: int | None,
    *,
    alpha_threshold: int = 128,
) -> Image.Image:
    """Convert an (H, W, 4) RGBA uint8 array to a mode-'P' PIL Image with exact palette."""
    h, w = arr.shape[0], arr.shape[1]
    opaque_count = len(rgb_palette) - (1 if trans_idx is not None else 0)
    opaque_rgba = [(r, g, b, 255) for r, g, b in rgb_palette[:opaque_count]]

    # Build fast exact RGB -> index dict
    exact_map: dict[tuple[int, int, int], int] = {
        rgb: idx for idx, rgb in enumerate(rgb_palette[:opaque_count])
    }

    indices = np.full((h, w), trans_idx if trans_idx is not None else 0, dtype=np.uint8)
    opaque_mask = arr[..., 3] >= alpha_threshold
    if np.any(opaque_mask) and opaque_rgba:
        ys, xs = np.nonzero(opaque_mask)
        pixels = arr[ys, xs]
        out_idx = np.empty(len(ys), dtype=np.uint8)
        unmatched_pos: list[int] = []
        for i in range(len(ys)):
            key = (int(pixels[i, 0]), int(pixels[i, 1]), int(pixels[i, 2]))
            found = exact_map.get(key)
            if found is not None:
                out_idx[i] = found
            else:
                unmatched_pos.append(i)
        if unmatched_pos:
            nearest = nearest_palette_indices(pixels[unmatched_pos], opaque_rgba)
            for pos, n_idx in zip(unmatched_pos, nearest.tolist()):
                out_idx[pos] = n_idx
        indices[ys, xs] = out_idx

    flat_pal: list[int] = []
    for r, g, b in rgb_palette:
        flat_pal.extend((r, g, b))
    flat_pal.extend([0] * (256 * 3 - len(flat_pal)))

    p_img = Image.fromarray(indices, mode="P")
    p_img.putpalette(flat_pal)
    if trans_idx is not None:
        p_img.info["transparency"] = trans_idx
    return p_img
