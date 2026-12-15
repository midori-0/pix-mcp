"""Hierarchical W3C compositor for pix-mcp documents."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from pix_mcp.model import AdjustmentLayer, Document, GroupLayer, Layer, VectorLayer

from .blend import blend_atop, blend_over, float_to_rgba_u8, rgba_u8_to_float
from .effects import apply_adjustment_layer, apply_layer_effects, render_svg_to_rgba

BlobLookup = Callable[[str], np.ndarray]


class BlobResolver(Protocol):
    """Protocol for resolving content-addressed RGBA cels and L8 masks."""

    def get_rgba(self, blob_hash: str) -> np.ndarray: ...
    def get_mask(self, blob_hash: str) -> np.ndarray: ...


class DictBlobResolver:
    """Simple in-memory BlobResolver backed by dicts (useful in tests & worker staging)."""

    def __init__(
        self,
        rgba_blobs: dict[str, np.ndarray] | None = None,
        mask_blobs: dict[str, np.ndarray] | None = None,
    ) -> None:
        self._rgba = rgba_blobs if rgba_blobs is not None else {}
        self._mask = mask_blobs if mask_blobs is not None else {}

    def get_rgba(self, blob_hash: str) -> np.ndarray:
        return self._rgba[blob_hash]

    def get_mask(self, blob_hash: str) -> np.ndarray:
        return self._mask[blob_hash]


def shift_rgba(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift an (H, W, 4) RGBA array by (dx, dy) with transparent zero-fill."""
    if dx == 0 and dy == 0:
        return arr
    h, w, c = arr.shape
    out = np.zeros((h, w, c), dtype=arr.dtype)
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

    out[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
    return out


def _empty_float_canvas(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros((h, w, 3), dtype=np.float32),
        np.zeros((h, w, 1), dtype=np.float32),
    )


def _background_canvas(doc: Document) -> tuple[np.ndarray, np.ndarray]:
    h, w = doc.height, doc.width
    rgb, alpha = _empty_float_canvas(h, w)
    bg = doc.background_rgba()
    if bg[3] > 0:
        rgb[..., 0] = np.float32(bg[0] / 255.0)
        rgb[..., 1] = np.float32(bg[1] / 255.0)
        rgb[..., 2] = np.float32(bg[2] / 255.0)
        alpha[..., 0] = np.float32(bg[3] / 255.0)
    return rgb, alpha


def _get_mask_float(layer: Layer, resolver: BlobResolver) -> np.ndarray | None:
    if layer.mask_hash is None:
        return None
    mask = resolver.get_mask(layer.mask_hash)
    return mask.astype(np.float32)[..., None] * np.float32(1.0 / 255.0)


def _apply_layer_mask(
    alpha: np.ndarray, layer: Layer, resolver: BlobResolver
) -> np.ndarray:
    mask_f = _get_mask_float(layer, resolver)
    if mask_f is None:
        return alpha
    return alpha * mask_f


def _render_leaf_base(
    doc: Document,
    layer: Layer,
    frame_id: str,
    resolver: BlobResolver,
    group_dx: int,
    group_dy: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Render a Raster, Reference, or Vector layer base (with cel opacity & mask, before effects & layer opacity)."""
    if isinstance(layer, VectorLayer):
        if not layer.svg or not layer.svg.strip():
            return None
        arr = render_svg_to_rgba(
            layer.svg,
            doc.width,
            doc.height,
            tuple(layer.font_files),
        )
        eff_dx = group_dx + layer.offset_x
        eff_dy = group_dy + layer.offset_y
        shifted = shift_rgba(arr, eff_dx, eff_dy)
        rgb, a = rgba_u8_to_float(shifted)
        a = _apply_layer_mask(a, layer, resolver)
        return rgb, a

    if isinstance(layer, AdjustmentLayer):
        return None

    placement = doc.get_cel(layer.id, frame_id)
    if placement is None:
        return None
    blob_hash = doc.cel_contents.get(placement.cel_id)
    if blob_hash is None:
        return None

    arr = resolver.get_rgba(blob_hash)
    eff_dx = group_dx + placement.offset_x
    eff_dy = group_dy + placement.offset_y
    shifted = shift_rgba(arr, eff_dx, eff_dy)

    rgb, a = rgba_u8_to_float(shifted)
    if placement.opacity != 1.0:
        a = a * np.float32(placement.opacity)
    a = _apply_layer_mask(a, layer, resolver)
    return rgb, a


def _finalize_layer_render(
    rgb: np.ndarray, alpha: np.ndarray, layer: Layer
) -> tuple[np.ndarray, np.ndarray]:
    """Apply non-destructive layer effects and then final layer opacity."""
    if layer.effects:
        rgb, alpha = apply_layer_effects(rgb, alpha, layer.effects)
    if layer.opacity != 1.0:
        alpha = alpha * np.float32(layer.opacity)
    return rgb, alpha


def _is_passthrough_group(group: GroupLayer) -> bool:
    return (
        group.passthrough
        and group.blend_mode == "normal"
        and group.opacity == 1.0
        and group.mask_hash is None
        and not any(e.enabled for e in group.effects)
    )


def _render_group_base(
    doc: Document,
    group: GroupLayer,
    frame_id: str,
    resolver: BlobResolver,
    group_dx: int,
    group_dy: int,
    include_reference: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a GroupLayer isolated into an empty buffer with group mask (before effects & opacity)."""
    rgb, a = _empty_float_canvas(doc.height, doc.width)
    children = doc.children_of(group.id)
    rgb, a = _composite_siblings(
        doc,
        children,
        frame_id,
        resolver,
        rgb,
        a,
        group_dx + group.offset_x,
        group_dy + group.offset_y,
        include_reference=include_reference,
    )
    a = _apply_layer_mask(a, group, resolver)
    return rgb, a


def _render_layer_base_float(
    doc: Document,
    layer: Layer,
    frame_id: str,
    resolver: BlobResolver,
    group_dx: int,
    group_dy: int,
    include_reference: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    if layer.kind == "group":
        return _render_group_base(
            doc, layer, frame_id, resolver, group_dx, group_dy, include_reference
        )
    return _render_leaf_base(doc, layer, frame_id, resolver, group_dx, group_dy)


def _render_layer_isolated_float(
    doc: Document,
    layer: Layer,
    frame_id: str,
    resolver: BlobResolver,
    group_dx: int,
    group_dy: int,
    include_reference: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    base = _render_layer_base_float(
        doc, layer, frame_id, resolver, group_dx, group_dy, include_reference
    )
    if base is None:
        return None
    return _finalize_layer_render(base[0], base[1], layer)


def _composite_siblings(
    doc: Document,
    siblings: list[Layer],
    frame_id: str,
    resolver: BlobResolver,
    cb: np.ndarray,
    ab: np.ndarray,
    group_dx: int,
    group_dy: int,
    *,
    include_reference: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite sibling layers bottom-to-top, grouping consecutive clipping chains."""
    n = len(siblings)
    i = 0
    while i < n:
        base = siblings[i]
        # Gather any consecutive clipped layers above `base`
        j = i + 1
        clipped: list[Layer] = []
        while j < n and siblings[j].clip_to_below:
            clipped.append(siblings[j])
            j += 1

        # Advance index past base + its clipped chain
        i = j

        # Skip hidden or excluded base layers (hiding base also hides clipped layers)
        if not base.visible:
            continue
        if base.kind == "reference" and not include_reference:
            continue

        if isinstance(base, AdjustmentLayer):
            mask_f = _get_mask_float(base, resolver)
            cb, ab = apply_adjustment_layer(cb, ab, base, doc, mask_f)
            continue

        if not clipped:
            # No clipped layers attached: handle passthrough group directly
            if base.kind == "group" and _is_passthrough_group(base):
                cb, ab = _composite_siblings(
                    doc,
                    doc.children_of(base.id),
                    frame_id,
                    resolver,
                    cb,
                    ab,
                    group_dx + base.offset_x,
                    group_dy + base.offset_y,
                    include_reference=include_reference,
                )
            else:
                rendered = _render_layer_isolated_float(
                    doc, base, frame_id, resolver, group_dx, group_dy, include_reference
                )
                if rendered is not None:
                    src_rgb, src_a = rendered
                    cb, ab = blend_over(cb, ab, src_rgb, src_a, base.blend_mode)
        else:
            # Base layer with chained clipping masks (C -> B -> A all clip to base alpha,
            # before applying base's own effects & opacity)
            base_rendered = _render_layer_base_float(
                doc, base, frame_id, resolver, group_dx, group_dy, include_reference
            )
            if base_rendered is None:
                continue
            chain_rgb, chain_a = base_rendered
            for clip_layer in clipped:
                if not clip_layer.visible:
                    continue
                if clip_layer.kind == "reference" and not include_reference:
                    continue
                if isinstance(clip_layer, AdjustmentLayer):
                    mask_f = _get_mask_float(clip_layer, resolver)
                    chain_rgb, chain_a = apply_adjustment_layer(
                        chain_rgb, chain_a, clip_layer, doc, mask_f
                    )
                    continue
                clip_rendered = _render_layer_isolated_float(
                    doc,
                    clip_layer,
                    frame_id,
                    resolver,
                    group_dx,
                    group_dy,
                    include_reference,
                )
                if clip_rendered is None:
                    continue
                c_rgb, c_a = clip_rendered
                chain_rgb, chain_a = blend_atop(
                    chain_rgb, chain_a, c_rgb, c_a, clip_layer.blend_mode
                )
            chain_rgb, chain_a = _finalize_layer_render(chain_rgb, chain_a, base)
            cb, ab = blend_over(cb, ab, chain_rgb, chain_a, base.blend_mode)

    return cb, ab


def composite_frame(
    doc: Document,
    frame_index: int,
    resolver: BlobResolver,
    *,
    include_reference: bool = False,
    include_background: bool = True,
) -> np.ndarray:
    """Composite a full frame of `doc` to an (H, W, 4) uint8 straight-alpha RGBA array."""
    frame = doc.get_frame(frame_index)
    if include_background:
        cb, ab = _background_canvas(doc)
    else:
        cb, ab = _empty_float_canvas(doc.height, doc.width)

    top_level = doc.children_of(None)
    cb, ab = _composite_siblings(
        doc,
        top_level,
        frame.id,
        resolver,
        cb,
        ab,
        0,
        0,
        include_reference=include_reference,
    )
    return float_to_rgba_u8(cb, ab)


def composite_layer_isolated(
    doc: Document,
    layer_id: str,
    frame_index: int,
    resolver: BlobResolver,
    *,
    include_reference: bool = True,
) -> np.ndarray:
    """Render a single layer (or group subtree) isolated on transparent backdrop."""
    frame = doc.get_frame(frame_index)
    layer = doc.get_layer(layer_id)
    group_dx, group_dy = doc.effective_group_offset(layer.id)
    rendered = _render_layer_isolated_float(
        doc, layer, frame.id, resolver, group_dx, group_dy, include_reference
    )
    if rendered is None:
        return np.zeros((doc.height, doc.width, 4), dtype=np.uint8)
    return float_to_rgba_u8(*rendered)


def _tint_frame(
    rgba_u8: np.ndarray, tint_rgb: tuple[float, float, float], opacity: float
) -> tuple[np.ndarray, np.ndarray]:
    """Tint a rendered frame toward cool/warm onion-skin hue while preserving silhouette."""
    rgb, a = rgba_u8_to_float(rgba_u8)
    tint = np.array(tint_rgb, dtype=np.float32).reshape(1, 1, 3)
    # Blend original luminance with tint color so silhouette details remain legible
    luma = (
        np.float32(0.30) * rgb[..., 0:1]
        + np.float32(0.59) * rgb[..., 1:2]
        + np.float32(0.11) * rgb[..., 2:3]
    )
    tinted = np.clip(tint * (np.float32(0.45) + np.float32(0.55) * luma), 0.0, 1.0)
    return tinted, a * np.float32(opacity)


def composite_onion_skin(
    doc: Document,
    frame_index: int,
    resolver: BlobResolver,
    *,
    prev_frames: int = 2,
    next_frames: int = 2,
    include_reference: bool = True,
) -> np.ndarray:
    """Render onion-skin preview: cool-tinted past frames, active frame, warm-tinted future."""
    doc.get_frame(frame_index)  # validate index
    cb, ab = _background_canvas(doc)

    # Past frames (cool blue-cyan), furthest first
    for dist in range(prev_frames, 0, -1):
        idx = frame_index - dist
        if idx < 0:
            continue
        opacity = 0.40 / (1.5 ** (dist - 1))
        fg = composite_frame(
            doc, idx, resolver, include_reference=include_reference, include_background=False
        )
        t_rgb, t_a = _tint_frame(fg, (0.20, 0.55, 1.0), opacity)
        cb, ab = blend_over(cb, ab, t_rgb, t_a, "normal")

    # Future frames (warm orange-red), furthest first
    for dist in range(next_frames, 0, -1):
        idx = frame_index + dist
        if idx >= len(doc.frames):
            continue
        opacity = 0.40 / (1.5 ** (dist - 1))
        fg = composite_frame(
            doc, idx, resolver, include_reference=include_reference, include_background=False
        )
        t_rgb, t_a = _tint_frame(fg, (1.0, 0.35, 0.20), opacity)
        cb, ab = blend_over(cb, ab, t_rgb, t_a, "normal")

    # Active frame full opacity on top
    cur = composite_frame(
        doc, frame_index, resolver, include_reference=include_reference, include_background=False
    )
    cur_rgb, cur_a = rgba_u8_to_float(cur)
    cb, ab = blend_over(cb, ab, cur_rgb, cur_a, "normal")
    return float_to_rgba_u8(cb, ab)
