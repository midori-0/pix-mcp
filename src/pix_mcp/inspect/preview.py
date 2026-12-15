"""Bidirectional smart auto-scaling visual inspection renderer for pix-mcp."""

from __future__ import annotations

import io
import math
from typing import Literal

import numpy as np
from PIL import Image

from pix_mcp.engine import (
    BlobResolver,
    blend_over,
    composite_frame,
    composite_layer_isolated,
    composite_onion_skin,
    float_to_rgba_u8,
    premul_resize,
    rgba_u8_to_float,
)
from pix_mcp.io.exporter import resolve_frame_sequence
from pix_mcp.model import Document
from pix_mcp.ops.primitives import draw_pixel_text

InspectMode = Literal[
    "composite",
    "layer",
    "layers_sheet",
    "filmstrip",
    "onion_skin",
    "palette",
    "tiled_2x2",
    "diff",
]


def _make_checkerboard(h: int, w: int, tile: int = 8) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    parity = ((yy // tile) + (xx // tile)) & 1
    out = np.empty((h, w, 4), dtype=np.uint8)
    light = np.array([208, 208, 208, 255], dtype=np.uint8)
    dark = np.array([164, 164, 164, 255], dtype=np.uint8)
    out[parity == 0] = light
    out[parity == 1] = dark
    return out


def _over_checkerboard(arr: np.ndarray, tile: int = 8) -> np.ndarray:
    bg = _make_checkerboard(arr.shape[0], arr.shape[1], tile=tile)
    cb, ab = rgba_u8_to_float(bg)
    cs, a_s = rgba_u8_to_float(arr)
    c, a = blend_over(cb, ab, cs, a_s, "normal")
    return float_to_rgba_u8(c, a)


def _smart_scale_rgba(
    arr: np.ndarray,
    *,
    scale: int | None = None,
    max_dim: int = 1024,
) -> tuple[np.ndarray, float]:
    """Bidirectional smart auto-scaling:
    - Explicit scale >= 1: nearest-neighbor integer scaling.
    - Small pixel art (max(w, h) <= 256): nearest-neighbor integer upscale toward ~512px (<= max_dim).
    - Large illustrations (max(w, h) > max_dim): premultiplied-Lanczos downscale to fit max_dim.
    Returns (scaled_rgba, effective_scale_factor).
    """
    h, w = arr.shape[0], arr.shape[1]
    longest = max(h, w)
    if longest == 0:
        return arr, 1.0

    if scale is not None:
        s = int(scale)
        if s < 1:
            raise ValueError(f"scale must be >= 1, got {s}")
        if s == 1:
            return arr.copy(), 1.0
        return premul_resize(arr, w * s, h * s, resample="nearest"), float(s)

    if longest <= 256:
        target = min(512, max_dim)
        factor = max(1, min(max_dim // longest, max(1, int(round(target / longest)))))
        if factor == 1:
            return arr.copy(), 1.0
        return premul_resize(arr, w * factor, h * factor, resample="nearest"), float(factor)

    if longest > max_dim:
        ratio = float(max_dim) / float(longest)
        new_w = max(1, int(round(w * ratio)))
        new_h = max(1, int(round(h * ratio)))
        return premul_resize(arr, new_w, new_h, resample="lanczos"), ratio

    return arr.copy(), 1.0


def _nice_grid_stride(eff_scale: float) -> int:
    """Choose a clean source-pixel stride so gridlines remain legible and uncluttered."""
    if eff_scale >= 4.0:
        return 1
    for step in (2, 4, 8, 16, 32, 64, 128, 256):
        if step * eff_scale >= 12.0:
            return step
    return 512


def _nice_ruler_step(src_span: int, eff_scale: float) -> int:
    for step in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        if step * eff_scale >= 36.0:
            return step
    return max(1, src_span // 4)


def _overlay_grid(
    arr: np.ndarray,
    src_w: int,
    src_h: int,
    eff_scale: float,
) -> np.ndarray:
    """Blend subtle crisp gridlines onto `arr` aligned with source pixel boundaries."""
    out = arr.copy()
    h, w = out.shape[0], out.shape[1]
    stride = _nice_grid_stride(eff_scale)

    grid_alpha = 0.28
    # Draw alternating contrast lines (dark subtle line)
    for sx in range(stride, src_w, stride):
        px = int(round(sx * eff_scale))
        if 0 <= px < w:
            out[:, px, :3] = np.rint(
                out[:, px, :3].astype(np.float32) * (1.0 - grid_alpha) + 32.0 * grid_alpha
            ).astype(np.uint8)
    for sy in range(stride, src_h, stride):
        py = int(round(sy * eff_scale))
        if 0 <= py < h:
            out[py, :, :3] = np.rint(
                out[py, :, :3].astype(np.float32) * (1.0 - grid_alpha) + 32.0 * grid_alpha
            ).astype(np.uint8)
    return out


def _add_ruler(
    arr: np.ndarray,
    src_w: int,
    src_h: int,
    eff_scale: float,
    *,
    origin_x: int = 0,
    origin_y: int = 0,
) -> np.ndarray:
    """Attach clean dark top/left coordinate rulers with crisp 5x7 pixel-font labels."""
    h, w = arr.shape[0], arr.shape[1]
    top_margin = 16
    max_y_label = str(origin_y + src_h)
    left_margin = max(24, len(max_y_label) * 6 + 8)

    out = np.zeros((h + top_margin, w + left_margin, 4), dtype=np.uint8)
    out[:, :] = (28, 30, 38, 255)
    out[top_margin:, left_margin:] = arr

    # Subtle divider lines
    out[top_margin - 1, :] = (72, 76, 92, 255)
    out[:, left_margin - 1] = (72, 76, 92, 255)

    step_x = _nice_ruler_step(src_w, eff_scale)
    for sx in range(0, src_w, step_x):
        px = left_margin + int(round(sx * eff_scale))
        if px >= out.shape[1] - 4:
            break
        out[top_margin - 4 : top_margin, px] = (180, 190, 210, 255)
        draw_pixel_text(out, str(origin_x + sx), px + 2, 4, (220, 226, 238, 255), font="5x7", scale=1)

    step_y = _nice_ruler_step(src_h, eff_scale)
    for sy in range(0, src_h, step_y):
        py = top_margin + int(round(sy * eff_scale))
        if py >= out.shape[0] - 4:
            break
        out[py, left_margin - 4 : left_margin] = (180, 190, 210, 255)
        lbl = str(origin_y + sy)
        tx = max(2, left_margin - 6 - len(lbl) * 6)
        draw_pixel_text(out, lbl, tx, py + 2, (220, 226, 238, 255), font="5x7", scale=1)

    return out


def _crop_region(
    arr: np.ndarray,
    region_x: int | None,
    region_y: int | None,
    region_w: int | None,
    region_h: int | None,
) -> tuple[np.ndarray, int, int]:
    if region_x is None and region_y is None and region_w is None and region_h is None:
        return arr, 0, 0
    h, w = arr.shape[0], arr.shape[1]
    x0 = max(0, min(w - 1, int(region_x or 0)))
    y0 = max(0, min(h - 1, int(region_y or 0)))
    cw = (w - x0) if region_w is None else max(1, int(region_w))
    ch = (h - y0) if region_h is None else max(1, int(region_h))
    x1 = min(w, x0 + cw)
    y1 = min(h, y0 + ch)
    return arr[y0:y1, x0:x1].copy(), x0, y0


def _render_labeled_2d_grid(
    tiles: list[tuple[str, np.ndarray]],
    *,
    max_dim: int = 1024,
    checkerboard: bool = True,
) -> np.ndarray:
    """Arrange labeled tiles in an automatic 2D grid (ceil(sqrt(N)) cols), capped to max_dim."""
    n = len(tiles)
    if n == 0:
        canvas = np.full((64, 160, 4), (30, 32, 40, 255), dtype=np.uint8)
        draw_pixel_text(canvas, "(empty)", 12, 26, (200, 200, 210, 255), font="5x7")
        return canvas

    cols = max(1, math.ceil(math.sqrt(n)))
    rows = max(1, math.ceil(n / cols))

    header_h = 16
    pad = 6
    src_h, src_w = tiles[0][1].shape[0], tiles[0][1].shape[1]

    # Budget per tile so entire grid stays strictly <= max_dim on both axes
    avail_w = max(16, (max_dim - pad * (cols + 1)) // cols)
    avail_h = max(16, (max_dim - pad * (rows + 1)) // rows - header_h)

    if src_w <= avail_w and src_h <= avail_h and max(src_w, src_h) <= 256:
        # Integer nearest-neighbor upscale within tile budget
        int_scale = max(1, min(avail_w // max(1, src_w), avail_h // max(1, src_h)))
        tile_w = src_w * int_scale
        tile_h = src_h * int_scale
        resample_mode: Literal["nearest", "lanczos"] = "nearest"
    else:
        ratio = min(avail_w / max(1, src_w), avail_h / max(1, src_h), 1.0)
        tile_w = max(1, int(round(src_w * ratio)))
        tile_h = max(1, int(round(src_h * ratio)))
        resample_mode = "lanczos"

    cell_w = max(tile_w, 48)
    cell_h = tile_h + header_h

    # Ensure total grid never exceeds max_dim even if cell_w floor bumped width
    total_w = cols * cell_w + (cols + 1) * pad
    total_h = rows * cell_h + (rows + 1) * pad
    if total_w > max_dim:
        cell_w = max(16, (max_dim - (cols + 1) * pad) // cols)
        tile_w = min(tile_w, cell_w)
        total_w = cols * cell_w + (cols + 1) * pad

    grid_img = np.full((total_h, total_w, 4), (24, 26, 34, 255), dtype=np.uint8)

    for idx, (label, arr) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + pad)

        # Cell background + border
        grid_img[y0 : y0 + cell_h, x0 : x0 + cell_w] = (38, 41, 52, 255)
        # Header label (truncated cleanly to cell width)
        max_chars = max(1, (cell_w - 6) // 6)
        short_lbl = label[:max_chars]
        draw_pixel_text(
            grid_img, short_lbl, x0 + 3, y0 + 4, (230, 235, 245, 255), font="5x7", scale=1
        )

        # Tile image centered horizontally in cell below header
        scaled = premul_resize(arr, tile_w, tile_h, resample=resample_mode)
        if checkerboard:
            scaled = _over_checkerboard(scaled, tile=6)
        tx = x0 + (cell_w - tile_w) // 2
        ty = y0 + header_h
        grid_img[ty : ty + tile_h, tx : tx + tile_w] = scaled

    return grid_img


def _render_palette_sheet(doc: Document, *, max_dim: int = 1024) -> np.ndarray:
    entries = doc.palette
    if not entries:
        canvas = np.full((64, 240, 4), (28, 30, 38, 255), dtype=np.uint8)
        draw_pixel_text(canvas, "No palette set", 12, 26, (210, 215, 225, 255), font="5x7")
        return canvas

    n = len(entries)
    cols = max(1, min(8, math.ceil(math.sqrt(n))))
    rows = max(1, math.ceil(n / cols))
    pad = 6
    swatch_w = min(96, max(48, (max_dim - (cols + 1) * pad) // cols))
    swatch_h = min(56, max(36, (max_dim - (rows + 1) * pad) // rows))

    total_w = cols * swatch_w + (cols + 1) * pad
    total_h = rows * swatch_h + (rows + 1) * pad
    sheet = np.full((total_h, total_w, 4), (24, 26, 34, 255), dtype=np.uint8)

    for idx, entry in enumerate(entries):
        r, c = divmod(idx, cols)
        x0 = pad + c * (swatch_w + pad)
        y0 = pad + r * (swatch_h + pad)
        rgba = entry.rgba
        color_h = swatch_h - 14
        if rgba[3] < 255:
            patch = np.full((color_h, swatch_w, 4), rgba, dtype=np.uint8)
            sheet[y0 : y0 + color_h, x0 : x0 + swatch_w] = _over_checkerboard(patch, tile=4)
        else:
            sheet[y0 : y0 + color_h, x0 : x0 + swatch_w] = rgba

        # Label bar below swatch
        sheet[y0 + color_h : y0 + swatch_h, x0 : x0 + swatch_w] = (38, 41, 52, 255)
        hex_str = f"#{rgba[0]:02x}{rgba[1]:02x}{rgba[2]:02x}"
        lbl = f"{idx}:{hex_str}"
        max_chars = max(1, (swatch_w - 4) // 6)
        draw_pixel_text(
            sheet, lbl[:max_chars], x0 + 2, y0 + color_h + 3, (225, 230, 240, 255), font="5x7"
        )

    return sheet


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _render_diff_triptych(
    before_arr: np.ndarray,
    after_arr: np.ndarray,
    *,
    before_label: str = "Before",
    max_dim: int = 1024,
    checkerboard: bool = True,
) -> np.ndarray:
    """Render a 3-panel horizontal comparison: Before | After | Amplified Diff Heatmap."""
    bh, bw = before_arr.shape[0], before_arr.shape[1]
    ah, aw = after_arr.shape[0], after_arr.shape[1]
    h = max(bh, ah)
    w = max(bw, aw)

    b_pad = np.zeros((h, w, 4), dtype=np.uint8)
    a_pad = np.zeros((h, w, 4), dtype=np.uint8)
    b_pad[:bh, :bw] = before_arr
    a_pad[:ah, :aw] = after_arr

    delta = np.max(np.abs(b_pad.astype(np.int16) - a_pad.astype(np.int16)), axis=-1)
    changed = delta > 0
    changed_pct = 100.0 * float(np.count_nonzero(changed)) / float(max(1, h * w))

    # Build amplified diff heatmap over dimmed context of `after`
    after_luma = (
        0.30 * a_pad[..., 0].astype(np.float32)
        + 0.59 * a_pad[..., 1].astype(np.float32)
        + 0.11 * a_pad[..., 2].astype(np.float32)
    ) * (a_pad[..., 3].astype(np.float32) / 255.0)
    base_gray = np.clip(after_luma * 0.35 + 22.0, 18.0, 110.0).astype(np.uint8)

    heatmap = np.empty((h, w, 4), dtype=np.uint8)
    heatmap[..., 0] = base_gray
    heatmap[..., 1] = base_gray
    heatmap[..., 2] = base_gray
    heatmap[..., 3] = 255

    if np.any(changed):
        mag = np.clip(delta[changed].astype(np.float32) / 255.0 * 3.0, 0.0, 1.0)
        # Magenta -> bright yellow-white intensity ramp
        heatmap[changed, 0] = 255
        heatmap[changed, 1] = np.rint(40.0 + mag * 215.0).astype(np.uint8)
        heatmap[changed, 2] = np.rint(210.0 * (1.0 - mag * 0.75)).astype(np.uint8)
        heatmap[changed, 3] = 255

    panels = [
        (before_label, b_pad, checkerboard),
        ("After (Current)", a_pad, checkerboard),
        (f"Diff ({changed_pct:.1f}%)", heatmap, False),
    ]

    pad = 6
    header_h = 16
    cols = 3
    avail_w = max(32, (max_dim - pad * (cols + 1)) // cols)
    avail_h = max(32, max_dim - header_h - 2 * pad)

    if w <= avail_w and h <= avail_h and max(w, h) <= 256:
        int_scale = max(1, min(avail_w // max(1, w), avail_h // max(1, h)))
        tile_w, tile_h = w * int_scale, h * int_scale
        resample_mode: Literal["nearest", "lanczos"] = "nearest"
    else:
        ratio = min(avail_w / max(1, w), avail_h / max(1, h), 1.0)
        tile_w = max(1, int(round(w * ratio)))
        tile_h = max(1, int(round(h * ratio)))
        resample_mode = "lanczos"

    cell_w = max(tile_w, 96)
    total_w = cols * cell_w + (cols + 1) * pad
    if total_w > max_dim:
        cell_w = max(32, (max_dim - (cols + 1) * pad) // cols)
        tile_w = min(tile_w, cell_w)
        total_w = cols * cell_w + (cols + 1) * pad
    cell_h = tile_h + header_h
    total_h = cell_h + 2 * pad

    out = np.full((total_h, total_w, 4), (24, 26, 34, 255), dtype=np.uint8)
    for idx, (label, panel_arr, use_cb) in enumerate(panels):
        x0 = pad + idx * (cell_w + pad)
        y0 = pad
        out[y0 : y0 + cell_h, x0 : x0 + cell_w] = (38, 41, 52, 255)
        max_chars = max(1, (cell_w - 6) // 6)
        draw_pixel_text(out, label[:max_chars], x0 + 3, y0 + 4, (230, 235, 245, 255), font="5x7", scale=1)
        scaled = premul_resize(panel_arr, tile_w, tile_h, resample=resample_mode)
        if use_cb:
            scaled = _over_checkerboard(scaled, tile=6)
        tx = x0 + (cell_w - tile_w) // 2
        ty = y0 + header_h
        out[ty : ty + tile_h, tx : tx + tile_w] = scaled
    return out


def render_inspect_image(
    doc: Document,
    resolver: BlobResolver,
    *,
    mode: InspectMode = "composite",
    frame: int | None = None,
    layer_id: str | None = None,
    tag: str | None = None,
    scale: int | None = None,
    max_dim: int = 1024,
    grid: bool = False,
    ruler: bool = False,
    checkerboard: bool = True,
    include_reference: bool = True,
    region_x: int | None = None,
    region_y: int | None = None,
    region_w: int | None = None,
    region_h: int | None = None,
    compare_doc: Document | None = None,
    compare_label: str = "Before",
) -> tuple[bytes, int, int]:
    """Render visual inspection PNG bytes plus output (width, height)."""
    max_dim = max(64, int(max_dim))

    if mode == "palette":
        arr = _render_palette_sheet(doc, max_dim=max_dim)
        return _encode_png(arr), arr.shape[1], arr.shape[0]

    if mode == "diff":
        if compare_doc is None:
            raise ValueError(
                "mode='diff' requires a previous Undo state or `compare_checkpoint` to compare against."
            )
        fidx = 0 if frame is None else int(frame)
        after_arr = composite_frame(doc, fidx, resolver, include_reference=include_reference)
        before_fidx = min(fidx, len(compare_doc.frames) - 1)
        before_arr = composite_frame(
            compare_doc, before_fidx, resolver, include_reference=include_reference
        )
        triptych = _render_diff_triptych(
            before_arr,
            after_arr,
            before_label=compare_label,
            max_dim=max_dim,
            checkerboard=checkerboard,
        )
        return _encode_png(triptych), triptych.shape[1], triptych.shape[0]

    if mode == "filmstrip":
        seq = resolve_frame_sequence(doc, tag=tag)
        tiles: list[tuple[str, np.ndarray]] = []
        for fidx in seq:
            comp = composite_frame(doc, fidx, resolver, include_reference=include_reference)
            lbl = f"#{fidx} {doc.frames[fidx].duration_ms}ms"
            tiles.append((lbl, comp))
        arr = _render_labeled_2d_grid(tiles, max_dim=max_dim, checkerboard=checkerboard)
        return _encode_png(arr), arr.shape[1], arr.shape[0]

    if mode == "layers_sheet":
        fidx = 0 if frame is None else int(frame)
        doc.get_frame(fidx)
        tiles = []
        for lyr in doc.layers:
            if lyr.kind in ("group", "adjustment"):
                continue
            if lyr.kind == "reference" and not include_reference:
                continue
            iso = composite_layer_isolated(doc, lyr.id, fidx, resolver, include_reference=include_reference)
            vis_tag = "" if lyr.visible else "[H] "
            mode_tag = "" if lyr.blend_mode == "normal" else f" [{lyr.blend_mode[:3]}]"
            tiles.append((f"{vis_tag}{lyr.name}{mode_tag}", iso))
        arr = _render_labeled_2d_grid(tiles, max_dim=max_dim, checkerboard=checkerboard)
        return _encode_png(arr), arr.shape[1], arr.shape[0]

    # Single-canvas modes: composite, layer, onion_skin, tiled_2x2
    fidx = 0 if frame is None else int(frame)
    if mode == "composite":
        raw = composite_frame(doc, fidx, resolver, include_reference=include_reference)
    elif mode == "tiled_2x2":
        base_tile = composite_frame(doc, fidx, resolver, include_reference=include_reference)
        raw = np.tile(base_tile, (2, 2, 1))
    elif mode == "layer":
        target = doc.find_layer(layer_id)
        raw = composite_layer_isolated(doc, target.id, fidx, resolver, include_reference=True)
    elif mode == "onion_skin":
        raw = composite_onion_skin(doc, fidx, resolver, include_reference=include_reference)
    else:
        raise ValueError(f"Unsupported inspect mode: {mode!r}")

    cropped, ox, oy = _crop_region(raw, region_x, region_y, region_w, region_h)
    src_h, src_w = cropped.shape[0], cropped.shape[1]

    scaled, eff_scale = _smart_scale_rgba(cropped, scale=scale, max_dim=max_dim)
    if checkerboard:
        scaled = _over_checkerboard(scaled, tile=8)
    if grid:
        scaled = _overlay_grid(scaled, src_w, src_h, eff_scale)
    if ruler:
        scaled = _add_ruler(scaled, src_w, src_h, eff_scale, origin_x=ox, origin_y=oy)

    return _encode_png(scaled), scaled.shape[1], scaled.shape[0]
