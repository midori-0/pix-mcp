"""Image and animation import (PNG, animated GIF, animated WebP, APNG)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageSequence

from pix_mcp.model import (
    CelPlacement,
    Document,
    Frame,
    RasterLayer,
    VectorLayer,
    cel_key,
    new_cel_id,
    sanitize_slug,
)
from pix_mcp.storage import DocumentStore, hash_rgba, validate_io_path

from .aseprite import read_aseprite
from .psd import read_psd


def _extract_frames_from_pil(img: Image.Image) -> tuple[list[np.ndarray], list[int]]:
    """Extract all RGBA uint8 frames and durations (ms) from static or animated PIL Image."""
    frames: list[np.ndarray] = []
    durations: list[int] = []
    for fr in ImageSequence.Iterator(img):
        # Force frame decode first so lazy plugins (e.g. WebP) populate fr.info["duration"]
        fr.load()
        dur = fr.info.get("duration")
        if dur is None:
            dur = img.info.get("duration", 100)
        dur_ms = max(1, int(round(float(dur)))) if dur else 100
        rgba = np.asarray(fr.convert("RGBA"), dtype=np.uint8).copy()
        # Normalize fully transparent pixels to canonical (0, 0, 0, 0)
        rgba[rgba[..., 3] == 0] = 0
        frames.append(rgba)
        durations.append(dur_ms)
    return frames, durations


_SVG_DIM_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)")


def _parse_svg_dimensions(svg_text: str) -> tuple[int, int]:
    """Infer integer (width, height) from root <svg> width/height or viewBox attributes."""
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return (512, 512)

    def _num(val: str | None) -> float | None:
        if not val or "%" in val:
            return None
        m = _SVG_DIM_RE.match(val)
        return float(m.group(1)) if m else None

    w = _num(root.attrib.get("width"))
    h = _num(root.attrib.get("height"))
    if w is not None and h is not None and w > 0 and h > 0:
        return (max(1, int(round(w))), max(1, int(round(h))))

    vb = root.attrib.get("viewBox")
    if vb:
        parts = re.split(r"[\s,]+", vb.strip())
        if len(parts) == 4:
            try:
                vw, vh = float(parts[2]), float(parts[3])
                if vw > 0 and vh > 0:
                    return (max(1, int(round(vw))), max(1, int(round(vh))))
            except ValueError:
                pass
    return (512, 512)


async def _import_svg_file(
    store: DocumentStore,
    resolved: Path,
    *,
    image_id: str | None,
    layer_name: str | None,
    name: str | None,
) -> dict[str, Any]:
    svg_text = resolved.read_text(encoding="utf-8")
    src_w, src_h = _parse_svg_dimensions(svg_text)

    if image_id is None:
        store.validate_canvas_dimensions(src_w, src_h)
        doc_name = name or resolved.stem
        existing = set(store.list_ids())
        if store.storage_dir.is_dir():
            existing |= {p.name for p in store.storage_dir.iterdir() if p.is_dir()}
        doc_id = sanitize_slug(doc_name, existing)
        v_layer = VectorLayer(name=layer_name or "Vector 1", svg=svg_text)
        frm = Frame(duration_ms=100)
        doc = Document(
            id=doc_id,
            name=doc_name,
            width=src_w,
            height=src_h,
            layers=[v_layer],
            frames=[frm],
            active_layer_id=v_layer.id,
        )
        async with store.worker_lock:
            store.register_external_document(doc, {})
        return {
            "image_id": doc_id,
            "name": doc_name,
            "created": True,
            "format": "svg",
            "width": src_w,
            "height": src_h,
            "frame_count": 1,
            "layer_id": v_layer.id,
            "layer_name": v_layer.name,
            "layer_kind": "vector",
        }

    rec = store.get_record(image_id)
    async with rec.lock:
        updated = rec.doc.clone()
        target_name = layer_name or resolved.stem
        existing_vec = next(
            (l for l in updated.layers if isinstance(l, VectorLayer) and l.name == target_name),
            None,
        )
        if existing_vec is not None:
            existing_vec.svg = svg_text
            target = existing_vec
        else:
            if len(updated.layers) >= store.config.max_layers:
                raise ValueError(f"Cannot exceed max_layers ({store.config.max_layers}).")
            target = VectorLayer(name=target_name, svg=svg_text)
            updated.layers.append(target)
        store.commit_mutation(rec, updated, label=f"import-svg:{resolved.name}")
        return {
            "image_id": rec.doc.id,
            "created": False,
            "format": "svg",
            "layer_id": target.id,
            "layer_name": target.name,
            "layer_kind": "vector",
            "imported_size": [src_w, src_h],
            "canvas_size": [updated.width, updated.height],
        }


async def import_image_file(
    store: DocumentStore,
    path: str | Path,
    *,
    image_id: str | None = None,
    layer_name: str | None = None,
    frame: int = 0,
    name: str | None = None,
) -> dict[str, Any]:
    """Import PNG/GIF/WebP/APNG/SVG as a new document or into an existing document layer/frame."""
    resolved = validate_io_path(path, store.config.allowed_io_dirs, must_exist=True)

    if resolved.suffix.lower() == ".svg":
        return await _import_svg_file(
            store, resolved, image_id=image_id, layer_name=layer_name, name=name
        )

    if resolved.suffix.lower() in (".ase", ".aseprite", ".psd"):
        if image_id is not None:
            raise ValueError(
                f"Importing multi-layer {resolved.suffix} files creates a new document; omit image_id."
            )
        doc_name = name or resolved.stem
        existing = set(store.list_ids())
        if store.storage_dir.is_dir():
            existing |= {p.name for p in store.storage_dir.iterdir() if p.is_dir()}
        doc_id = sanitize_slug(doc_name, existing)
        if resolved.suffix.lower() == ".psd":
            doc, rgba_blobs = read_psd(resolved, doc_id=doc_id, name=doc_name)
            fmt_label = "psd"
        else:
            doc, rgba_blobs = read_aseprite(resolved, doc_id=doc_id, name=doc_name)
            fmt_label = "aseprite"
        store.validate_document_limits(doc)
        async with store.worker_lock:
            store.register_external_document(doc, rgba_blobs)
        return {
            "image_id": doc.id,
            "name": doc.name,
            "created": True,
            "format": fmt_label,
            "width": doc.width,
            "height": doc.height,
            "layer_count": len(doc.layers),
            "frame_count": len(doc.frames),
            "tag_count": len(doc.tags),
            "slice_count": len(doc.slices),
        }

    with Image.open(resolved) as img:
        raw_frames, durations = _extract_frames_from_pil(img)

    if not raw_frames:
        raise ValueError(f"No frames could be decoded from {resolved}")

    src_h, src_w = raw_frames[0].shape[0], raw_frames[0].shape[1]

    # Case A: Create a brand-new document preserving all frames and durations
    if image_id is None:
        store.validate_canvas_dimensions(src_w, src_h)
        if len(raw_frames) > store.config.max_frames:
            raise ValueError(
                f"Imported image has {len(raw_frames)} frames, exceeding max_frames "
                f"({store.config.max_frames})."
            )
        doc_name = name or resolved.stem
        existing = set(store.list_ids())
        if store.storage_dir.is_dir():
            existing |= {p.name for p in store.storage_dir.iterdir() if p.is_dir()}
        doc_id = sanitize_slug(doc_name, existing)

        lyr = RasterLayer(name=layer_name or "Layer 1")
        frames_models: list[Frame] = []
        cel_contents: dict[str, str] = {}
        cels: dict[str, CelPlacement] = {}
        rgba_blobs: dict[str, np.ndarray] = {}

        for arr, dur in zip(raw_frames, durations):
            frm = Frame(duration_ms=dur)
            frames_models.append(frm)
            bhash = hash_rgba(arr)
            rgba_blobs[bhash] = arr
            cid = new_cel_id()
            cel_contents[cid] = bhash
            cels[cel_key(lyr.id, frm.id)] = CelPlacement(cel_id=cid)

        doc = Document(
            id=doc_id,
            name=doc_name,
            width=src_w,
            height=src_h,
            layers=[lyr],
            frames=frames_models,
            cel_contents=cel_contents,
            cels=cels,
            active_layer_id=lyr.id,
        )
        async with store.worker_lock:
            store.register_external_document(doc, rgba_blobs)
        return {
            "image_id": doc_id,
            "name": doc_name,
            "created": True,
            "width": src_w,
            "height": src_h,
            "frame_count": len(frames_models),
            "durations_ms": durations,
            "layer_id": lyr.id,
            "layer_name": lyr.name,
        }

    # Case B: Import into an existing document at (layer_name, frame)
    rec = store.get_record(image_id)
    async with rec.lock:
        updated = rec.doc.clone()
        frm = updated.get_frame(int(frame))

        target_layer: RasterLayer | None = None
        if layer_name is not None:
            for lyr in updated.layers:
                if lyr.name == layer_name and lyr.kind in ("raster", "reference"):
                    target_layer = lyr  # type: ignore[assignment]
                    break
            if target_layer is None:
                if len(updated.layers) >= store.config.max_layers:
                    raise ValueError(f"Cannot exceed max_layers ({store.config.max_layers}).")
                target_layer = RasterLayer(name=layer_name)
                updated.layers.append(target_layer)
                empty = np.zeros((updated.height, updated.width, 4), dtype=np.uint8)
                empty_hash = rec.blobs.put_rgba(empty)
                for f_item in updated.frames:
                    cid = new_cel_id()
                    updated.cel_contents[cid] = empty_hash
                    updated.set_cel(target_layer.id, f_item.id, CelPlacement(cel_id=cid))
        else:
            found = updated.find_layer(None)
            if found.kind not in ("raster", "reference"):
                raise TypeError(
                    f"Active layer has kind={found.kind!r}; pass layer_name to import raster pixels."
                )
            target_layer = found  # type: ignore[assignment]

        # Fit imported frame 0 into canvas (top-left, clipped if larger, zero-padded if smaller)
        src = raw_frames[0]
        canvas_arr = np.zeros((updated.height, updated.width, 4), dtype=np.uint8)
        copy_h = min(updated.height, src.shape[0])
        copy_w = min(updated.width, src.shape[1])
        canvas_arr[:copy_h, :copy_w] = src[:copy_h, :copy_w]

        bhash = rec.blobs.put_rgba(canvas_arr)
        ncid = new_cel_id()
        updated.cel_contents[ncid] = bhash
        existing_pl = updated.get_cel(target_layer.id, frm.id)
        if existing_pl is not None:
            existing_pl.cel_id = ncid
        else:
            updated.set_cel(target_layer.id, frm.id, CelPlacement(cel_id=ncid))

        store.commit_mutation(rec, updated, label=f"import-image:{resolved.name}")
        return {
            "image_id": rec.doc.id,
            "created": False,
            "layer_id": target_layer.id,
            "layer_name": target_layer.name,
            "frame": int(frame),
            "imported_size": [src_w, src_h],
            "canvas_size": [updated.width, updated.height],
            "clipped": src_w > updated.width or src_h > updated.height,
        }
