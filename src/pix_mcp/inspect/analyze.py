"""Quantitative QA analysis (`analyze-image`) for pixel art and 2D illustrations."""

from __future__ import annotations

from typing import Any

import numpy as np

from pix_mcp.engine import BlobResolver, composite_frame, composite_layer_isolated
from pix_mcp.model import Document


def _bbox_dict(arr: np.ndarray) -> dict[str, int] | None:
    ys, xs = np.nonzero(arr[..., 3] > 0)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return {"x": x0, "y": y0, "w": x1 - x0 + 1, "h": y1 - y0 + 1}


def _count_orphan_pixels(arr: np.ndarray) -> int:
    """Count isolated 1px non-transparent pixels with zero 8-connected same-color neighbors."""
    h, w = arr.shape[0], arr.shape[1]
    if h == 0 or w == 0:
        return 0
    opaque = arr[..., 3] > 0
    if not np.any(opaque):
        return 0

    packed = (
        arr[..., 0].astype(np.uint32)
        | (arr[..., 1].astype(np.uint32) << 8)
        | (arr[..., 2].astype(np.uint32) << 16)
        | (arr[..., 3].astype(np.uint32) << 24)
    )
    # Pad with sentinel value 0xFFFFFFFF00 (impossible in uint32 -> use uint64 sentinel)
    p64 = np.pad(packed.astype(np.uint64), 1, mode="constant", constant_values=np.uint64(1 << 40))
    center = p64[1 : h + 1, 1 : w + 1]
    has_same_neighbor = np.zeros((h, w), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = p64[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
            has_same_neighbor |= nb == center
    return int(np.sum(opaque & ~has_same_neighbor))


def _mirror_similarity(arr: np.ndarray, flipped: np.ndarray) -> float:
    active = (arr[..., 3] > 0) | (flipped[..., 3] > 0)
    if not np.any(active):
        return 1.0
    diff = np.abs(arr[active].astype(np.float32) - flipped[active].astype(np.float32)) / 255.0
    return round(float(1.0 - np.mean(diff)), 4)


def _seam_similarity(edge_a: np.ndarray, edge_b: np.ndarray) -> float:
    if edge_a.size == 0:
        return 1.0
    diff = np.abs(edge_a.astype(np.float32) - edge_b.astype(np.float32)) / 255.0
    return round(float(1.0 - np.mean(diff)), 4)


def analyze_document_frame(
    doc: Document,
    resolver: BlobResolver,
    *,
    frame: int | None = None,
    layer_id: str | None = None,
) -> dict[str, Any]:
    """Compute quantitative QA metrics for a document frame or isolated layer."""
    fidx = 0 if frame is None else int(frame)
    doc.get_frame(fidx)

    if layer_id is not None:
        target_layer = doc.find_layer(layer_id)
        arr = composite_layer_isolated(doc, target_layer.id, fidx, resolver, include_reference=True)
        scope = f"layer:{target_layer.id}"
    else:
        arr = composite_frame(doc, fidx, resolver, include_reference=False)
        scope = "composite"

    h, w = arr.shape[0], arr.shape[1]
    total_px = max(1, h * w)
    opaque_mask = arr[..., 3] > 0
    opaque_count = int(np.sum(opaque_mask))
    coverage_pct = round(100.0 * opaque_count / total_px, 2)

    # Unique colors & top 16 colors
    top_colors: list[dict[str, Any]] = []
    unique_color_count = 0
    out_of_palette_count = 0

    if opaque_count > 0:
        opaque_px = arr[opaque_mask]
        packed = (
            opaque_px[:, 0].astype(np.uint32)
            | (opaque_px[:, 1].astype(np.uint32) << 8)
            | (opaque_px[:, 2].astype(np.uint32) << 16)
            | (opaque_px[:, 3].astype(np.uint32) << 24)
        )
        uniq_vals, counts = np.unique(packed, return_counts=True)
        unique_color_count = int(len(uniq_vals))
        order = np.argsort(-counts)[:16]
        for idx in order:
            val = int(uniq_vals[idx])
            cnt = int(counts[idx])
            r = val & 0xFF
            g = (val >> 8) & 0xFF
            b = (val >> 16) & 0xFF
            a = (val >> 24) & 0xFF
            hex_str = f"#{r:02x}{g:02x}{b:02x}" if a == 255 else f"#{r:02x}{g:02x}{b:02x}{a:02x}"
            top_colors.append(
                {
                    "hex": hex_str,
                    "rgba": [r, g, b, a],
                    "count": cnt,
                    "pct": round(100.0 * cnt / opaque_count, 2),
                }
            )

        if doc.palette:
            pal_rgb_packed = {
                (e.rgba[0] | (e.rgba[1] << 8) | (e.rgba[2] << 16)) for e in doc.palette
            }
            rgb_packed = packed & np.uint32(0x00FFFFFF)
            in_pal = np.isin(rgb_packed, list(pal_rgb_packed))
            out_of_palette_count = int(np.sum(~in_pal))

    # Per-layer bounds
    per_layer_bounds: list[dict[str, Any]] = []
    for lyr in doc.layers:
        if lyr.kind == "group":
            continue
        iso = composite_layer_isolated(doc, lyr.id, fidx, resolver, include_reference=True)
        l_opaque = int(np.sum(iso[..., 3] > 0))
        per_layer_bounds.append(
            {
                "layer_id": lyr.id,
                "name": lyr.name,
                "kind": lyr.kind,
                "visible": lyr.visible,
                "bounding_box": _bbox_dict(iso),
                "coverage_pct": round(100.0 * l_opaque / total_px, 2),
            }
        )

    orphan_pixel_count = _count_orphan_pixels(arr)

    # Symmetry scores (left-right horizontal mirror & top-bottom vertical mirror)
    h_sym = _mirror_similarity(arr, arr[:, ::-1])
    v_sym = _mirror_similarity(arr, arr[::-1, :])

    # Tileability scores (left/right edge seam & top/bottom edge seam)
    lr_seam = _seam_similarity(arr[:, 0], arr[:, -1])
    tb_seam = _seam_similarity(arr[0, :], arr[-1, :])

    return {
        "image_id": doc.id,
        "frame": fidx,
        "scope": scope,
        "dimensions": {"width": w, "height": h},
        "bounding_box": _bbox_dict(arr),
        "per_layer_bounds": per_layer_bounds,
        "non_transparent_pixels": opaque_count,
        "coverage_pct": coverage_pct,
        "unique_color_count": unique_color_count,
        "top_colors": top_colors,
        "palette_defined": bool(doc.palette),
        "out_of_palette_count": out_of_palette_count,
        "orphan_pixel_count": orphan_pixel_count,
        "symmetry_score": {
            "horizontal": h_sym,
            "vertical": v_sym,
        },
        "tileability_score": {
            "left_right": lr_seam,
            "top_bottom": tb_seam,
            "overall": round((lr_seam + tb_seam) / 2.0, 4),
        },
    }
