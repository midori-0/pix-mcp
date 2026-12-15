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


def _visual_balance_metrics(arr: np.ndarray, bbox: dict[str, int] | None) -> dict[str, Any]:
    """Compute weighted alpha center-of-mass, center offset, and canvas margins."""
    h, w = arr.shape[0], arr.shape[1]
    a = arr[..., 3].astype(np.float32)
    total_a = float(a.sum())
    if total_a <= 0.0 or bbox is None:
        return {
            "center_of_mass": None,
            "center_offset": None,
            "margins": {"top": h, "bottom": h, "left": w, "right": w},
            "aspect_fill_ratio": {"x": 0.0, "y": 0.0},
        }
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    com_x = float(((xx + 0.5) * a).sum() / total_a)
    com_y = float(((yy + 0.5) * a).sum() / total_a)
    nx = com_x / max(1.0, float(w))
    ny = com_y / max(1.0, float(h))
    return {
        "center_of_mass": {"x": round(com_x, 2), "y": round(com_y, 2)},
        "center_offset": {"dx": round(nx - 0.5, 4), "dy": round(ny - 0.5, 4)},
        "margins": {
            "left": bbox["x"],
            "right": w - (bbox["x"] + bbox["w"]),
            "top": bbox["y"],
            "bottom": h - (bbox["y"] + bbox["h"]),
        },
        "aspect_fill_ratio": {
            "x": round(bbox["w"] / max(1.0, float(w)), 4),
            "y": round(bbox["h"] / max(1.0, float(h)), 4),
        },
    }


def _contrast_metrics(arr: np.ndarray) -> dict[str, Any]:
    """Compute WCAG 2.1 relative luminance range and contrast ratio across opaque pixels."""
    opaque = arr[..., 3] > 0
    if not np.any(opaque):
        return {
            "min_luminance": 0.0,
            "max_luminance": 0.0,
            "mean_luminance": 0.0,
            "dynamic_range": 0.0,
            "wcag_contrast_ratio": 1.0,
            "passes_aa_large": False,
            "passes_aa_normal": False,
            "passes_aaa": False,
        }
    rgb = arr[opaque, :3].astype(np.float32) / np.float32(255.0)
    lin = np.where(
        rgb <= np.float32(0.04045),
        rgb / np.float32(12.92),
        np.power((rgb + np.float32(0.055)) / np.float32(1.055), np.float32(2.4)),
    )
    lum = (
        np.float32(0.2126) * lin[:, 0]
        + np.float32(0.7152) * lin[:, 1]
        + np.float32(0.0722) * lin[:, 2]
    )
    l_min = float(lum.min())
    l_max = float(lum.max())
    l_mean = float(lum.mean())
    p5, p95 = np.percentile(lum, [5, 95])
    ratio = (l_max + 0.05) / (l_min + 0.05)
    return {
        "min_luminance": round(l_min, 4),
        "max_luminance": round(l_max, 4),
        "mean_luminance": round(l_mean, 4),
        "dynamic_range": round(float(p95 - p5), 4),
        "wcag_contrast_ratio": round(float(ratio), 2),
        "passes_aa_large": bool(ratio >= 3.0),
        "passes_aa_normal": bool(ratio >= 4.5),
        "passes_aaa": bool(ratio >= 7.0),
    }


def _pixel_art_qa_metrics(arr: np.ndarray) -> dict[str, Any]:
    """Detect pixel-art jaggies (L-corner doubles & staircase breaks) and color-boundary banding."""
    h, w = arr.shape[0], arr.shape[1]
    if h < 4 or w < 4:
        return {"jaggies_count": 0, "double_corners": 0, "banding_score": 0.0}

    opaque = arr[..., 3] > 0
    if not np.any(opaque):
        return {"jaggies_count": 0, "double_corners": 0, "banding_score": 0.0}

    # 1. Extract silhouette boundary pixels (opaque pixels touching at least one 4-neighbor transparent pixel)
    pad_op = np.pad(opaque, 1, mode="constant", constant_values=False)
    n_up = pad_op[:-2, 1:-1]
    n_dn = pad_op[2:, 1:-1]
    n_lt = pad_op[1:-1, :-2]
    n_rt = pad_op[1:-1, 2:]
    boundary = opaque & (~n_up | ~n_dn | ~n_lt | ~n_rt)

    # Double-pixel diagonal corners ("fat L-jaggies") on 1px silhouette contours:
    # A boundary pixel that has BOTH a horizontal and vertical boundary neighbor AND
    # the opposite diagonal is transparent while the inner diagonal is ALSO a boundary pixel
    # or forms a 1px stair-step L-bump on an open contour.
    pb = np.pad(boundary, 1, mode="constant", constant_values=False)
    b_up = pb[:-2, 1:-1]
    b_dn = pb[2:, 1:-1]
    b_lt = pb[1:-1, :-2]
    b_rt = pb[1:-1, 2:]
    b_ul = pb[:-2, :-2]
    b_ur = pb[:-2, 2:]
    b_dl = pb[2:, :-2]
    b_dr = pb[2:, 2:]

    # A clean orthogonal box corner has an interior solid diagonal; a diagonal stroke jaggy
    # has a 2-neighbor L-elbow where the diagonal between the two arms is empty/boundary
    # AND the outer opposite diagonal is empty, while continuing diagonally beyond the arm.
    elbow_ul = boundary & b_up & b_lt & (~b_dn) & (~b_rt) & (~pad_op[2:, 2:]) & (b_ur | b_dl)
    elbow_ur = boundary & b_up & b_rt & (~b_dn) & (~b_lt) & (~pad_op[2:, :-2]) & (b_ul | b_dr)
    elbow_dl = boundary & b_dn & b_lt & (~b_up) & (~b_rt) & (~pad_op[:-2, 2:]) & (b_ul | b_dr)
    elbow_dr = boundary & b_dn & b_rt & (~b_up) & (~b_lt) & (~pad_op[:-2, :-2]) & (b_ur | b_dl)
    double_corners = int(np.sum(elbow_ul | elbow_ur | elbow_dl | elbow_dr))

    # 2. Color-transition banding score:
    # Detect parallel color-change edges 1px apart ("hugged" bands / pillow shading)
    packed = (
        arr[..., 0].astype(np.uint32)
        | (arr[..., 1].astype(np.uint32) << 8)
        | (arr[..., 2].astype(np.uint32) << 16)
        | (arr[..., 3].astype(np.uint32) << 24)
    )
    # Horizontal color transitions between (x, x+1) within opaque area
    h_edge = (packed[:, :-1] != packed[:, 1:]) & opaque[:, :-1] & opaque[:, 1:]
    v_edge = (packed[:-1, :] != packed[1:, :]) & opaque[:-1, :] & opaque[1:, :]

    # Two parallel horizontal color boundaries separated by 1px vertically (runs of >= 3)
    h_hug = h_edge[:, :-1] & h_edge[:, 1:]
    v_hug = v_edge[:-1, :] & v_edge[1:, :]

    # Require vertical run >= 3 for h_hug and horizontal run >= 3 for v_hug so single corners aren't flagged
    h_band_px = int(np.sum(h_hug[:-2, :] & h_hug[1:-1, :] & h_hug[2:, :])) if h_hug.shape[0] >= 3 else 0
    v_band_px = int(np.sum(v_hug[:, :-2] & v_hug[:, 1:-1] & v_hug[:, 2:])) if v_hug.shape[1] >= 3 else 0

    total_edges = int(np.sum(h_edge)) + int(np.sum(v_edge))
    banding_score = round(
        min(1.0, float(h_band_px + v_band_px) / float(max(1, total_edges))), 4
    )

    return {
        "jaggies_count": double_corners,
        "double_corners": double_corners,
        "banding_score": banding_score,
    }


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
        if lyr.kind in ("group", "adjustment"):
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

    bbox = _bbox_dict(arr)

    return {
        "image_id": doc.id,
        "frame": fidx,
        "scope": scope,
        "dimensions": {"width": w, "height": h},
        "bounding_box": bbox,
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
        "visual_balance": _visual_balance_metrics(arr, bbox),
        "contrast": _contrast_metrics(arr),
        "pixel_art_qa": _pixel_art_qa_metrics(arr),
    }
