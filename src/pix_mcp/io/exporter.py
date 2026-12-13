"""Image, animation, layers, and spritesheet export with Aseprite-compatible JSON metadata."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import orjson
from PIL import Image
from rectpack import newPacker

from pix_mcp import __version__
from pix_mcp.engine import (
    BlobResolver,
    composite_frame,
    composite_layer_isolated,
    premul_resize,
)
from pix_mcp.model import Document, sanitize_slug
from pix_mcp.storage.blobs import atomic_write_bytes
from pix_mcp.storage.paths import validate_io_path

from .indexed import build_shared_palette, rgba_to_indexed_pil

ExportFormat = Literal["png", "gif", "webp", "apng", "spritesheet", "layers"]
SheetLayout = Literal["horizontal", "vertical", "grid", "packed"]


def resolve_frame_sequence(
    doc: Document,
    *,
    frame: int | None = None,
    tag: str | None = None,
) -> list[int]:
    """Resolve ordered frame indices for single-frame, named tag (w/ direction), or all frames."""
    if frame is not None:
        doc.get_frame(int(frame))
        return [int(frame)]
    if tag is not None:
        matched = next((t for t in doc.tags if t.name == tag), None)
        if matched is None:
            available = [t.name for t in doc.tags]
            raise KeyError(f"Tag {tag!r} not found. Available tags: {available}")
        fwd = list(range(matched.start_frame, matched.end_frame + 1))
        if matched.direction == "forward":
            return fwd
        if matched.direction == "reverse":
            return list(reversed(fwd))
        if matched.direction == "ping_pong":
            if len(fwd) <= 2:
                return fwd
            return fwd + list(reversed(fwd[1:-1]))
        raise ValueError(f"Unsupported tag direction: {matched.direction!r}")
    return list(range(len(doc.frames)))


def _scale_rgba(arr: np.ndarray, scale: int) -> np.ndarray:
    if scale == 1:
        return arr
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    h, w = arr.shape[0], arr.shape[1]
    return premul_resize(arr, w * scale, h * scale, resample="nearest")


def _trim_bbox(arr: np.ndarray) -> tuple[int, int, int, int, bool]:
    """Return tight non-transparent bounding box (x, y, w, h, trimmed) for `arr`."""
    h, w = arr.shape[0], arr.shape[1]
    ys, xs = np.nonzero(arr[..., 3] > 0)
    if len(xs) == 0:
        return (0, 0, 1, 1, True)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    trimmed = not (x0 == 0 and y0 == 0 and x1 == w and y1 == h)
    return (x0, y0, x1 - x0, y1 - y0, trimmed)


def _pack_rectangles(
    rects: list[tuple[int, int, int]], padding: int
) -> tuple[int, int, dict[int, tuple[int, int]]]:
    """Pack `(rid, w, h)` rectangles via rectpack into a compact bin with `padding`."""
    if not rects:
        return 1, 1, {}
    max_w = max(w + padding for _, w, _ in rects)
    max_h = max(h + padding for _, _, h in rects)
    total_area = sum((w + padding) * (h + padding) for _, w, h in rects)
    side = max(max_w, max_h, int(math.ceil(math.sqrt(total_area * 1.25))))

    for attempt in range(20):
        bin_w = side + (attempt * max(16, max_w // 2))
        bin_h = side + (attempt * max(16, max_h // 2))
        packer = newPacker(rotation=False)
        for rid, rw, rh in rects:
            packer.add_rect(rw + padding, rh + padding, rid=rid)
        packer.add_bin(bin_w, bin_h)
        packer.pack()
        placed = packer.rect_list()
        if len(placed) == len(rects):
            placements: dict[int, tuple[int, int]] = {}
            used_w = 0
            used_h = 0
            for _bin_idx, x, y, pw, ph, rid in placed:
                placements[int(rid)] = (int(x), int(y))
                used_w = max(used_w, int(x + pw - padding))
                used_h = max(used_h, int(y + ph - padding))
            return max(1, used_w), max(1, used_h), placements
        side = int(math.ceil(side * 1.35))

    raise RuntimeError("Failed to pack spritesheet rectangles.")


def _export_spritesheet(
    doc: Document,
    frame_indices: list[int],
    rendered: list[np.ndarray],
    out_path: Path,
    *,
    layout: SheetLayout,
    padding: int,
    indexed: bool,
    metadata_json: bool,
    scale: int,
) -> dict[str, Any]:
    n = len(rendered)
    src_h, src_w = rendered[0].shape[0], rendered[0].shape[1]
    pad = max(0, int(padding))

    frames_meta: dict[str, Any] = {}
    if layout == "packed":
        trimmed_crops: list[tuple[int, int, int, int, bool, np.ndarray]] = []
        rect_inputs: list[tuple[int, int, int]] = []
        for idx, arr in enumerate(rendered):
            tx, ty, tw, th, is_trimmed = _trim_bbox(arr)
            crop = arr[ty : ty + th, tx : tx + tw]
            trimmed_crops.append((tx, ty, tw, th, is_trimmed, crop))
            rect_inputs.append((idx, tw, th))

        sheet_w, sheet_h, placements = _pack_rectangles(rect_inputs, pad)
        sheet = np.zeros((sheet_h, sheet_w, 4), dtype=np.uint8)
        for idx, (tx, ty, tw, th, is_trimmed, crop) in enumerate(trimmed_crops):
            px, py = placements[idx]
            sheet[py : py + th, px : px + tw] = crop
            f_idx = frame_indices[idx]
            key = f"{doc.id}_{idx}.png"
            frames_meta[key] = {
                "frame": {"x": px, "y": py, "w": tw, "h": th},
                "rotated": False,
                "trimmed": is_trimmed,
                "spriteSourceSize": {"x": tx, "y": ty, "w": tw, "h": th},
                "sourceSize": {"w": src_w, "h": src_h},
                "duration": doc.frames[f_idx].duration_ms,
            }
    else:
        if layout == "horizontal":
            cols, rows = n, 1
        elif layout == "vertical":
            cols, rows = 1, n
        elif layout == "grid":
            cols = max(1, math.ceil(math.sqrt(n)))
            rows = max(1, math.ceil(n / cols))
        else:
            raise ValueError(f"Unsupported spritesheet layout: {layout!r}")

        sheet_w = cols * src_w + max(0, cols - 1) * pad
        sheet_h = rows * src_h + max(0, rows - 1) * pad
        sheet = np.zeros((sheet_h, sheet_w, 4), dtype=np.uint8)
        for idx, arr in enumerate(rendered):
            r, c = divmod(idx, cols)
            px = c * (src_w + pad)
            py = r * (src_h + pad)
            sheet[py : py + src_h, px : px + src_w] = arr
            f_idx = frame_indices[idx]
            key = f"{doc.id}_{idx}.png"
            frames_meta[key] = {
                "frame": {"x": px, "y": py, "w": src_w, "h": src_h},
                "rotated": False,
                "trimmed": False,
                "spriteSourceSize": {"x": 0, "y": 0, "w": src_w, "h": src_h},
                "sourceSize": {"w": src_w, "h": src_h},
                "duration": doc.frames[f_idx].duration_ms,
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if indexed:
        doc_pal = [p.rgba for p in doc.palette] if doc.palette else None
        rgb_pal, trans_idx = build_shared_palette([sheet], doc_pal)
        p_img = rgba_to_indexed_pil(sheet, rgb_pal, trans_idx)
        save_kwargs: dict[str, Any] = {"format": "PNG"}
        if trans_idx is not None:
            save_kwargs["transparency"] = trans_idx
        p_img.save(out_path, **save_kwargs)
    else:
        Image.fromarray(sheet, mode="RGBA").save(out_path, format="PNG")

    meta_path: Path | None = None
    if metadata_json:
        meta_path = out_path.with_suffix(".json")
        slices_meta: list[dict[str, Any]] = []
        for sl in doc.slices:
            key_entry: dict[str, Any] = {
                "frame": 0,
                "bounds": {
                    "x": sl.x * scale,
                    "y": sl.y * scale,
                    "w": sl.w * scale,
                    "h": sl.h * scale,
                },
            }
            if sl.nine_slice is not None:
                l_in, t_in, r_in, b_in = sl.nine_slice
                key_entry["center"] = {
                    "x": l_in * scale,
                    "y": t_in * scale,
                    "w": max(0, (sl.w - l_in - r_in) * scale),
                    "h": max(0, (sl.h - t_in - b_in) * scale),
                }
            if sl.pivot is not None:
                key_entry["pivot"] = {"x": sl.pivot[0] * scale, "y": sl.pivot[1] * scale}
            slices_meta.append({"name": sl.name, "keys": [key_entry]})

        ase_meta = {
            "frames": frames_meta,
            "meta": {
                "app": "pix-mcp",
                "version": __version__,
                "image": out_path.name,
                "format": "I8" if indexed else "RGBA8888",
                "size": {"w": sheet_w, "h": sheet_h},
                "scale": str(scale),
                "frameTags": [
                    {
                        "name": t.name,
                        "from": t.start_frame,
                        "to": t.end_frame,
                        "direction": t.direction,
                    }
                    for t in doc.tags
                ],
                "slices": slices_meta,
            },
        }
        atomic_write_bytes(
            meta_path, orjson.dumps(ase_meta, option=orjson.OPT_INDENT_2)
        )

    return {
        "image_id": doc.id,
        "format": "spritesheet",
        "layout": layout,
        "path": str(out_path),
        "metadata_path": str(meta_path) if meta_path else None,
        "width": sheet_w,
        "height": sheet_h,
        "frame_count": n,
        "indexed": indexed,
    }


def export_document(
    doc: Document,
    resolver: BlobResolver,
    path: str | Path,
    *,
    allowed_io_dirs: list[Path] | None = None,
    format: ExportFormat = "png",
    scale: int = 1,
    frame: int | None = None,
    tag: str | None = None,
    layout: SheetLayout = "packed",
    padding: int = 0,
    indexed: bool = False,
    include_reference: bool = False,
    metadata_json: bool = True,
) -> dict[str, Any]:
    """Export document to PNG, GIF (disposal=2), WebP, APNG, spritesheet (+JSON), or layers."""
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")

    out_path = validate_io_path(path, allowed_io_dirs, must_exist=False)

    if format == "layers":
        fidx = 0 if frame is None else int(frame)
        doc.get_frame(fidx)
        target_layers = [
            l
            for l in doc.layers
            if l.kind != "group"
            and l.visible
            and (include_reference or l.kind != "reference")
        ]
        if out_path.suffix.lower() == ".png":
            out_dir = out_path.parent
            prefix = out_path.stem
        else:
            out_dir = out_path
            prefix = doc.id
        out_dir.mkdir(parents=True, exist_ok=True)
        exported_files: list[str] = []
        for idx, lyr in enumerate(target_layers):
            arr = composite_layer_isolated(doc, lyr.id, fidx, resolver, include_reference=include_reference)
            arr = _scale_rgba(arr, scale)
            slug = sanitize_slug(lyr.name)
            fpath = out_dir / f"{prefix}_{idx:02d}_{slug}.png"
            validate_io_path(fpath, allowed_io_dirs, must_exist=False)
            Image.fromarray(arr, mode="RGBA").save(fpath, format="PNG")
            exported_files.append(str(fpath))
        return {
            "image_id": doc.id,
            "format": "layers",
            "frame": fidx,
            "files": exported_files,
            "count": len(exported_files),
        }

    if format == "png":
        fidx = 0 if frame is None else int(frame)
        arr = _scale_rgba(
            composite_frame(doc, fidx, resolver, include_reference=include_reference), scale
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if indexed:
            doc_pal = [p.rgba for p in doc.palette] if doc.palette else None
            rgb_pal, trans_idx = build_shared_palette([arr], doc_pal)
            p_img = rgba_to_indexed_pil(arr, rgb_pal, trans_idx)
            save_kwargs: dict[str, Any] = {"format": "PNG"}
            if trans_idx is not None:
                save_kwargs["transparency"] = trans_idx
            p_img.save(out_path, **save_kwargs)
        else:
            Image.fromarray(arr, mode="RGBA").save(out_path, format="PNG")
        return {
            "image_id": doc.id,
            "format": "png",
            "path": str(out_path),
            "width": arr.shape[1],
            "height": arr.shape[0],
            "frame": fidx,
            "indexed": indexed,
        }

    # Multi-frame formats: gif, webp, apng, spritesheet
    frame_indices = resolve_frame_sequence(doc, frame=frame, tag=tag)
    rendered = [
        _scale_rgba(
            composite_frame(doc, idx, resolver, include_reference=include_reference), scale
        )
        for idx in frame_indices
    ]
    durations = [doc.frames[idx].duration_ms for idx in frame_indices]

    if format == "spritesheet":
        return _export_spritesheet(
            doc,
            frame_indices,
            rendered,
            out_path,
            layout=layout,
            padding=padding,
            indexed=indexed,
            metadata_json=metadata_json,
            scale=scale,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "gif":
        doc_pal = [p.rgba for p in doc.palette] if doc.palette else None
        rgb_pal, trans_idx = build_shared_palette(rendered, doc_pal)
        p_frames = [rgba_to_indexed_pil(arr, rgb_pal, trans_idx) for arr in rendered]
        gif_kwargs: dict[str, Any] = {
            "format": "GIF",
            "save_all": True,
            "append_images": p_frames[1:],
            "duration": durations,
            "loop": 0,
            "disposal": 2,
            "optimize": False,
        }
        if trans_idx is not None:
            gif_kwargs["transparency"] = trans_idx
        p_frames[0].save(out_path, **gif_kwargs)
        return {
            "image_id": doc.id,
            "format": "gif",
            "path": str(out_path),
            "width": rendered[0].shape[1],
            "height": rendered[0].shape[0],
            "frame_count": len(rendered),
            "durations_ms": durations,
            "disposal": 2,
            "has_transparency": trans_idx is not None,
        }

    if format == "webp":
        pil_frames = [Image.fromarray(arr, mode="RGBA") for arr in rendered]
        pil_frames[0].save(
            out_path,
            format="WEBP",
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations,
            loop=0,
            lossless=True,
            background=(0, 0, 0, 0),
        )
        return {
            "image_id": doc.id,
            "format": "webp",
            "path": str(out_path),
            "width": rendered[0].shape[1],
            "height": rendered[0].shape[0],
            "frame_count": len(rendered),
            "durations_ms": durations,
        }

    if format == "apng":
        pil_frames = [Image.fromarray(arr, mode="RGBA") for arr in rendered]
        pil_frames[0].save(
            out_path,
            format="PNG",
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations,
            loop=0,
            disposal=1,
            blend=0,
        )
        return {
            "image_id": doc.id,
            "format": "apng",
            "path": str(out_path),
            "width": rendered[0].shape[1],
            "height": rendered[0].shape[0],
            "frame_count": len(rendered),
            "durations_ms": durations,
        }

    raise ValueError(f"Unsupported export format: {format!r}")
