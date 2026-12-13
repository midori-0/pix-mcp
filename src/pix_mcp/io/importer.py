"""Image and animation import (PNG, animated GIF, animated WebP, APNG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageSequence

from pix_mcp.model import (
    CelPlacement,
    Document,
    Frame,
    RasterLayer,
    cel_key,
    new_cel_id,
    sanitize_slug,
)
from pix_mcp.storage import DocumentStore, hash_rgba, validate_io_path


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


async def import_image_file(
    store: DocumentStore,
    path: str | Path,
    *,
    image_id: str | None = None,
    layer_name: str | None = None,
    frame: int = 0,
    name: str | None = None,
) -> dict[str, Any]:
    """Import PNG/GIF/WebP/APNG as a new document or into an existing document layer/frame."""
    resolved = validate_io_path(path, store.config.allowed_io_dirs, must_exist=True)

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
                if lyr.name == layer_name and lyr.kind != "group":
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
            if found.kind == "group":
                raise TypeError("Active layer is a GroupLayer; pass layer_name to import.")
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
