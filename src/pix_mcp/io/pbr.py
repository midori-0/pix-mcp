"""PBR material pack exporter (individual PNG maps + channel-packed ORM + JSON descriptor)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import orjson
from PIL import Image

from pix_mcp import __version__
from pix_mcp.engine import (
    BlobResolver,
    composite_frame,
    composite_layer_isolated,
    premul_resize,
)
from pix_mcp.model import Document, MaterialRole
from pix_mcp.storage.blobs import atomic_write_bytes
from pix_mcp.storage.paths import validate_io_path

_GRAYSCALE_ROLES: frozenset[str] = frozenset({"roughness", "metallic", "height", "ao"})
_EXPORT_ROLE_ORDER: tuple[MaterialRole, ...] = (
    "albedo",
    "normal",
    "roughness",
    "metallic",
    "height",
    "ao",
    "emissive",
)


def _scale_rgba(arr: np.ndarray, scale: int) -> np.ndarray:
    if scale == 1:
        return arr
    h, w = arr.shape[0], arr.shape[1]
    return premul_resize(arr, w * scale, h * scale, resample="nearest")


def _rgba_to_luma_u8(arr: np.ndarray) -> np.ndarray:
    rgb = arr[..., :3].astype(np.float32)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.rint(np.clip(luma, 0.0, 255.0)).astype(np.uint8)


def _render_role_map(
    doc: Document,
    role: MaterialRole,
    frame: int,
    resolver: BlobResolver,
    *,
    include_reference: bool,
) -> np.ndarray | None:
    """Render all layers tagged with `material_role == role` (even if hidden during albedo preview)."""
    tagged = [
        l
        for l in doc.layers
        if l.material_role == role and l.kind not in ("group", "adjustment")
    ]
    if not tagged:
        if role == "albedo":
            return composite_frame(doc, frame, resolver, include_reference=include_reference)
        return None
    if len(tagged) == 1:
        return composite_layer_isolated(doc, tagged[0].id, frame, resolver, include_reference=True)

    # Composite multiple layers sharing the same material_role in z-order
    sub_doc = doc.clone()
    tagged_ids = {l.id for l in tagged}
    for l in sub_doc.layers:
        if l.kind == "group":
            l.visible = True
        else:
            l.visible = l.id in tagged_ids
    sub_doc.background = "transparent"
    return composite_frame(sub_doc, frame, resolver, include_reference=True, include_background=False)


def export_pbr_pack(
    doc: Document,
    resolver: BlobResolver,
    path: str | Path,
    *,
    allowed_io_dirs: list[Path] | None = None,
    frame: int = 0,
    scale: int = 1,
    include_reference: bool = False,
) -> dict[str, Any]:
    """Export PBR channel maps, channel-packed ORM (`R=AO, G=Roughness, B=Metallic`), and `_pbr.json`."""
    doc.get_frame(frame)
    out_path = validate_io_path(path, allowed_io_dirs, must_exist=False)

    if out_path.suffix.lower() in (".json", ".png"):
        out_dir = out_path.parent
        prefix = out_path.stem
        for suffix in ("_pbr", "_albedo", "_orm"):
            if prefix.endswith(suffix) and len(prefix) > len(suffix):
                prefix = prefix[: -len(suffix)]
                break
    else:
        out_dir = out_path
        prefix = doc.id

    out_dir.mkdir(parents=True, exist_ok=True)

    maps_written: dict[str, str] = {}
    channel_l8: dict[str, np.ndarray] = {}
    out_w = doc.width * scale
    out_h = doc.height * scale

    for role in _EXPORT_ROLE_ORDER:
        arr = _render_role_map(doc, role, frame, resolver, include_reference=include_reference)
        if arr is None:
            continue
        arr = _scale_rgba(arr, scale)
        out_h, out_w = arr.shape[0], arr.shape[1]
        fpath = out_dir / f"{prefix}_{role}.png"
        validate_io_path(fpath, allowed_io_dirs, must_exist=False)

        if role in _GRAYSCALE_ROLES:
            l8 = _rgba_to_luma_u8(arr)
            channel_l8[role] = l8
            Image.fromarray(l8, mode="L").save(fpath, format="PNG")
        else:
            Image.fromarray(arr, mode="RGBA").save(fpath, format="PNG")
        maps_written[role] = str(fpath)

    # Channel-packed ORM texture (R=AO, G=Roughness, B=Metallic)
    orm_path: Path | None = None
    if any(k in channel_l8 for k in ("ao", "roughness", "metallic")):
        orm = np.empty((out_h, out_w, 3), dtype=np.uint8)
        orm[..., 0] = channel_l8.get("ao", np.full((out_h, out_w), 255, dtype=np.uint8))
        orm[..., 1] = channel_l8.get("roughness", np.full((out_h, out_w), 128, dtype=np.uint8))
        orm[..., 2] = channel_l8.get("metallic", np.zeros((out_h, out_w), dtype=np.uint8))
        orm_path = out_dir / f"{prefix}_orm.png"
        validate_io_path(orm_path, allowed_io_dirs, must_exist=False)
        Image.fromarray(orm, mode="RGB").save(orm_path, format="PNG")
        maps_written["orm"] = str(orm_path)

    desc_path = out_dir / f"{prefix}_pbr.json"
    validate_io_path(desc_path, allowed_io_dirs, must_exist=False)
    descriptor = {
        "app": "pix-mcp",
        "version": __version__,
        "image_id": doc.id,
        "name": doc.name,
        "width": out_w,
        "height": out_h,
        "frame": frame,
        "scale": scale,
        "normal_convention": "opengl",
        "orm_channels": {"r": "ao", "g": "roughness", "b": "metallic"},
        "maps": {k: Path(v).name for k, v in maps_written.items()},
    }
    atomic_write_bytes(desc_path, orjson.dumps(descriptor, option=orjson.OPT_INDENT_2))

    return {
        "image_id": doc.id,
        "format": "pbr",
        "descriptor_path": str(desc_path),
        "orm_path": str(orm_path) if orm_path else None,
        "maps": maps_written,
        "width": out_w,
        "height": out_h,
        "frame": frame,
    }
