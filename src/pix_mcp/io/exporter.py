"""Image, animation, layers, and spritesheet export with Aseprite-compatible JSON metadata."""

from __future__ import annotations

import base64
import io
import math
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Literal
from xml.sax.saxutils import escape as xml_escape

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
from pix_mcp.model import Document, GroupLayer, Layer, VectorLayer, sanitize_slug
from pix_mcp.storage.blobs import atomic_write_bytes
from pix_mcp.storage.paths import validate_io_path

from .aseprite import write_aseprite
from .indexed import build_shared_palette, rgba_to_indexed_pil
from .pbr import export_pbr_pack
from .psd import write_psd

ExportFormat = Literal[
    "png",
    "gif",
    "webp",
    "apng",
    "spritesheet",
    "layers",
    "svg",
    "ico",
    "pbr",
    "mp4",
    "webm",
    "aseprite",
    "psd",
]
SheetLayout = Literal["horizontal", "vertical", "grid", "packed"]

_SVG_NS = "http://www.w3.org/2000/svg"
_XLINK_NS = "http://www.w3.org/1999/xlink"
_CSS_BLEND_MAP: dict[str, str] = {
    "normal": "normal",
    "multiply": "multiply",
    "screen": "screen",
    "overlay": "overlay",
    "darken": "darken",
    "lighten": "lighten",
    "add": "plus-lighter",
    "subtract": "difference",
    "soft_light": "soft-light",
    "hard_light": "hard-light",
    "difference": "difference",
    "exclusion": "exclusion",
    "hue": "hue",
    "saturation": "saturation",
    "color": "color",
    "luminosity": "luminosity",
}
_SVG_ID_ATTR_RE = re.compile(r'\bid="([^"]+)"')
_SVG_URL_REF_RE = re.compile(r"url\(#([^)]+)\)")
_SVG_HREF_REF_RE = re.compile(r'((?:xlink:)?href=")#([^"]+)(")')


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


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _prefix_svg_ids(snippet: str, prefix: str) -> str:
    """Namespace internal SVG element IDs and references to avoid cross-layer collisions."""
    ids = set(_SVG_ID_ATTR_RE.findall(snippet))
    if not ids:
        return snippet

    def repl_id(m: re.Match[str]) -> str:
        return f'id="{prefix}{m.group(1)}"'

    def repl_url(m: re.Match[str]) -> str:
        ref = m.group(1)
        return f"url(#{prefix}{ref})" if ref in ids else m.group(0)

    def repl_href(m: re.Match[str]) -> str:
        ref = m.group(2)
        return f"{m.group(1)}#{prefix}{ref}{m.group(3)}" if ref in ids else m.group(0)

    out = _SVG_ID_ATTR_RE.sub(repl_id, snippet)
    out = _SVG_URL_REF_RE.sub(repl_url, out)
    out = _SVG_HREF_REF_RE.sub(repl_href, out)
    return out


def _serialize_vector_layer_svg(layer: VectorLayer, doc_w: int, doc_h: int) -> str:
    """Convert a VectorLayer's SVG content into an embeddable <g>...</g> snippet."""
    raw = (layer.svg or "").strip()
    if not raw:
        return ""
    ET.register_namespace("", _SVG_NS)
    ET.register_namespace("xlink", _XLINK_NS)
    root = ET.fromstring(raw)

    inner_parts: list[str] = []
    if _strip_ns(root.tag) == "svg":
        for child in root:
            s = ET.tostring(child, encoding="unicode")
            # Strip redundant default xmlns declarations on child elements
            s = s.replace(f' xmlns="{_SVG_NS}"', "")
            inner_parts.append(s)
        vb = root.attrib.get("viewBox")
        inner = "\n".join(inner_parts)
    else:
        inner = ET.tostring(root, encoding="unicode").replace(f' xmlns="{_SVG_NS}"', "")
        vb = None

    inner = _prefix_svg_ids(inner, f"{layer.id}_")

    if vb:
        content = (
            f'<svg x="0" y="0" width="{doc_w}" height="{doc_h}" '
            f'viewBox="{xml_escape(vb)}">\n{inner}\n</svg>'
        )
    else:
        content = inner

    attrs = [f'id="{xml_escape(layer.id)}"', f'data-name="{xml_escape(layer.name)}"']
    if layer.opacity < 1.0:
        attrs.append(f'opacity="{layer.opacity:.4f}"')
    if layer.offset_x or layer.offset_y:
        attrs.append(f'transform="translate({layer.offset_x},{layer.offset_y})"')
    if layer.blend_mode != "normal":
        css_bm = _CSS_BLEND_MAP.get(layer.blend_mode, "normal")
        attrs.append(f'style="mix-blend-mode:{css_bm}"')
    return f"<g {' '.join(attrs)}>\n{content}\n</g>"


def _export_svg(
    doc: Document,
    resolver: BlobResolver,
    out_path: Path,
    *,
    frame: int,
    scale: int,
    include_reference: bool,
) -> dict[str, Any]:
    """Export document as standalone SVG preserving VectorLayers natively and embedding raster layers."""
    doc.get_frame(frame)
    out_w = doc.width * scale
    out_h = doc.height * scale
    vector_count = 0
    raster_count = 0

    def render_nodes(siblings: list[Layer]) -> list[str]:
        nonlocal vector_count, raster_count
        parts: list[str] = []
        for lyr in siblings:
            if not lyr.visible:
                continue
            if lyr.kind == "reference" and not include_reference:
                continue
            if lyr.kind == "adjustment":
                continue
            if isinstance(lyr, GroupLayer):
                children_xml = render_nodes(doc.children_of(lyr.id))
                if not children_xml:
                    continue
                g_attrs = [f'id="{xml_escape(lyr.id)}"', f'data-name="{xml_escape(lyr.name)}"']
                if lyr.opacity < 1.0:
                    g_attrs.append(f'opacity="{lyr.opacity:.4f}"')
                if lyr.offset_x or lyr.offset_y:
                    g_attrs.append(f'transform="translate({lyr.offset_x},{lyr.offset_y})"')
                if lyr.blend_mode != "normal":
                    css_bm = _CSS_BLEND_MAP.get(lyr.blend_mode, "normal")
                    g_attrs.append(f'style="mix-blend-mode:{css_bm}"')
                parts.append(f"<g {' '.join(g_attrs)}>\n" + "\n".join(children_xml) + "\n</g>")
            elif isinstance(lyr, VectorLayer):
                snippet = _serialize_vector_layer_svg(lyr, doc.width, doc.height)
                if snippet:
                    parts.append(snippet)
                    vector_count += 1
            else:
                arr = composite_layer_isolated(
                    doc, lyr.id, frame, resolver, include_reference=include_reference
                )
                if not np.any(arr[..., 3] > 0):
                    continue
                buf = io.BytesIO()
                Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                styles: list[str] = []
                if scale > 1:
                    styles.append("image-rendering:pixelated")
                if lyr.blend_mode != "normal":
                    styles.append(f"mix-blend-mode:{_CSS_BLEND_MAP.get(lyr.blend_mode, 'normal')}")
                style_attr = f' style="{";".join(styles)}"' if styles else ""
                parts.append(
                    f'<image id="{xml_escape(lyr.id)}" data-name="{xml_escape(lyr.name)}" '
                    f'x="0" y="0" width="{doc.width}" height="{doc.height}" '
                    f'href="data:image/png;base64,{b64}"{style_attr}/>'
                )
                raster_count += 1
        return parts

    body_parts: list[str] = []
    bg = doc.background_rgba()
    if bg[3] > 0:
        a_f = bg[3] / 255.0
        body_parts.append(
            f'<rect width="{doc.width}" height="{doc.height}" '
            f'fill="rgba({bg[0]},{bg[1]},{bg[2]},{a_f:.4f})"/>'
        )
    body_parts.extend(render_nodes(doc.children_of(None)))

    svg_doc = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="{_SVG_NS}" xmlns:xlink="{_XLINK_NS}" '
        f'width="{out_w}" height="{out_h}" viewBox="0 0 {doc.width} {doc.height}">\n'
        + "\n".join(body_parts)
        + "\n</svg>\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(out_path, svg_doc.encode("utf-8"))
    return {
        "image_id": doc.id,
        "format": "svg",
        "path": str(out_path),
        "width": out_w,
        "height": out_h,
        "frame": frame,
        "vector_layers": vector_count,
        "embedded_raster_layers": raster_count,
    }


def _export_ico(
    doc: Document,
    resolver: BlobResolver,
    out_path: Path,
    *,
    frame: int,
    include_reference: bool,
    sizes: tuple[int, ...] = (16, 32, 48, 64, 128, 256),
) -> dict[str, Any]:
    """Export a multi-resolution `.ico` bundle with premultiplied-alpha downscaling."""
    arr = composite_frame(doc, frame, resolver, include_reference=include_reference)
    h, w = arr.shape[0], arr.shape[1]
    if h != w:
        side = max(h, w)
        sq = np.zeros((side, side, 4), dtype=np.uint8)
        ox = (side - w) // 2
        oy = (side - h) // 2
        sq[oy : oy + h, ox : ox + w] = arr
    else:
        sq = arr

    sorted_sizes = sorted(set(int(s) for s in sizes if 1 <= int(s) <= 256))
    pil_imgs: list[Image.Image] = []
    for s in sorted_sizes:
        resample = "lanczos" if sq.shape[0] >= s else "nearest"
        resized = premul_resize(sq, s, s, resample=resample)
        pil_imgs.append(Image.fromarray(resized, mode="RGBA"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    pil_imgs[-1].save(
        buf,
        format="ICO",
        sizes=[(s, s) for s in sorted_sizes],
        append_images=pil_imgs[:-1],
    )
    atomic_write_bytes(out_path, buf.getvalue())
    return {
        "image_id": doc.id,
        "format": "ico",
        "path": str(out_path),
        "sizes": sorted_sizes,
        "frame": frame,
    }


def _export_video(
    doc: Document,
    rendered: list[np.ndarray],
    durations_ms: list[int],
    out_path: Path,
    *,
    fmt: Literal["mp4", "webm"],
) -> dict[str, Any]:
    """Encode animation directly via ffmpeg stdin rawvideo pipe (zero temp frame files)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"Exporting {fmt.upper()} video requires `ffmpeg` on PATH."
        )
    if not rendered:
        raise ValueError("Cannot export video with zero frames.")

    h, w = rendered[0].shape[0], rendered[0].shape[1]
    # Compute clean integer base tick so variable frame durations preserve exact timing
    tick_ms = durations_ms[0]
    for d in durations_ms[1:]:
        tick_ms = math.gcd(tick_ms, max(1, int(d)))
    # Clamp fps into a sane playback range [1..60]
    raw_fps = 1000.0 / max(1, tick_ms)
    if raw_fps > 60.0:
        fps = 60.0
        tick_ms = int(round(1000.0 / fps))
    elif raw_fps < 1.0:
        fps = 1.0
        tick_ms = 1000
    else:
        fps = raw_fps

    # Prepare video frames (flatten alpha onto opaque bg for MP4; preserve alpha for WebM)
    out_w, out_h = w, h
    bg = doc.background_rgba()
    bg_rgb = np.array(
        [bg[0], bg[1], bg[2]] if bg[3] > 0 else [0, 0, 0],
        dtype=np.float32,
    ).reshape(1, 1, 3)

    if fmt == "mp4":
        # H.264 yuv420p requires even width and height
        pad_w = w + (w % 2)
        pad_h = h + (h % 2)
        out_w, out_h = pad_w, pad_h

    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
    ]
    if fmt == "mp4":
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(out_path),
            ]
        )
    else:
        cmd.extend(
            [
                "-c:v",
                "libvpx-vp9",
                "-crf",
                "24",
                "-b:v",
                "0",
                "-auto-alt-ref",
                "0",
                "-pix_fmt",
                "yuva420p",
                "-f",
                "webm",
                str(out_path),
            ]
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    total_video_frames = 0
    try:
        for arr, dur in zip(rendered, durations_ms):
            frame_arr = arr
            if fmt == "mp4":
                # Flatten alpha over opaque background for yuv420p
                a = frame_arr[..., 3:4].astype(np.float32) * np.float32(1.0 / 255.0)
                rgb = frame_arr[..., :3].astype(np.float32) * a + bg_rgb * (np.float32(1.0) - a)
                flat = np.empty((out_h, out_w, 4), dtype=np.uint8)
                flat[..., :3] = bg_rgb.astype(np.uint8)
                flat[..., 3] = 255
                flat[:h, :w, :3] = np.rint(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)
                frame_bytes = np.ascontiguousarray(flat).tobytes()
            else:
                frame_bytes = np.ascontiguousarray(frame_arr).tobytes()

            repeats = max(1, int(round(max(1, int(dur)) / max(1.0, 1000.0 / fps))))
            for _ in range(repeats):
                proc.stdin.write(frame_bytes)
                total_video_frames += 1
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait(timeout=120)
        if ret != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg {fmt} export failed (exit {ret}): {err_msg}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    return {
        "image_id": doc.id,
        "format": fmt,
        "path": str(out_path),
        "width": out_w,
        "height": out_h,
        "frame_count": len(rendered),
        "encoded_frames": total_video_frames,
        "fps": round(fps, 3),
        "durations_ms": durations_ms,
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
    """Export document to PNG, GIF (disposal=2), WebP, APNG, spritesheet (+JSON), layers, SVG, or ICO."""
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")

    out_path = validate_io_path(path, allowed_io_dirs, must_exist=False)

    if format == "svg":
        fidx = 0 if frame is None else int(frame)
        return _export_svg(
            doc,
            resolver,
            out_path,
            frame=fidx,
            scale=scale,
            include_reference=include_reference,
        )

    if format == "ico":
        fidx = 0 if frame is None else int(frame)
        return _export_ico(
            doc,
            resolver,
            out_path,
            frame=fidx,
            include_reference=include_reference,
        )

    if format == "aseprite":
        return write_aseprite(doc, resolver, out_path, include_reference=include_reference or True)

    if format == "psd":
        fidx = 0 if frame is None else int(frame)
        return write_psd(
            doc, resolver, out_path, frame=fidx, include_reference=include_reference
        )

    if format == "pbr":
        fidx = 0 if frame is None else int(frame)
        return export_pbr_pack(
            doc,
            resolver,
            out_path,
            allowed_io_dirs=allowed_io_dirs,
            frame=fidx,
            scale=scale,
            include_reference=include_reference,
        )

    if format == "layers":
        fidx = 0 if frame is None else int(frame)
        doc.get_frame(fidx)
        target_layers = [
            l
            for l in doc.layers
            if l.kind not in ("group", "adjustment")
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

    if format in ("mp4", "webm"):
        return _export_video(doc, rendered, durations, out_path, fmt=format)

    raise ValueError(f"Unsupported export format: {format!r}")
