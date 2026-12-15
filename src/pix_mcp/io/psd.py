"""Pure-Python Adobe Photoshop (`.psd`) multi-layer RGBA reader and writer.

Supports PackBits RLE + raw compression, nested groups (`lsct`), all 16 blend modes,
opacity, visibility, clipping masks, alpha-lock (`flags` bit 0), Unicode layer names (`luni`),
and Merged Image Data composite preview for OS/Photoshop/Krita/GIMP/Photopea compatibility.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pix_mcp.engine import BlobResolver, composite_frame, composite_layer_isolated
from pix_mcp.model import (
    BlendMode,
    CelPlacement,
    Document,
    Frame,
    GroupLayer,
    Layer,
    RasterLayer,
    cel_key,
    new_cel_id,
)
from pix_mcp.storage.blobs import atomic_write_bytes
from pix_mcp.storage.hashing import hash_rgba

_BLEND_TO_PSD: dict[BlendMode, bytes] = {
    "normal": b"norm",
    "multiply": b"mul ",
    "screen": b"scrn",
    "overlay": b"over",
    "darken": b"dark",
    "lighten": b"lite",
    "add": b"lddg",
    "subtract": b"fsub",
    "soft_light": b"sLit",
    "hard_light": b"hLit",
    "difference": b"diff",
    "exclusion": b"smud",
    "hue": b"hue ",
    "saturation": b"sat ",
    "color": b"colr",
    "luminosity": b"lum ",
}

_PSD_TO_BLEND: dict[bytes, BlendMode] = {
    b"norm": "normal",
    b"pass": "normal",
    b"mul ": "multiply",
    b"scrn": "screen",
    b"over": "overlay",
    b"dark": "darken",
    b"lite": "lighten",
    b"lddg": "add",
    b"fsub": "subtract",
    b"sLit": "soft_light",
    b"hLit": "hard_light",
    b"diff": "difference",
    b"smud": "exclusion",
    b"hue ": "hue",
    b"sat ": "saturation",
    b"colr": "color",
    b"lum ": "luminosity",
}


def packbits_encode_row(row: bytes) -> bytes:
    """Encode a single scanline using Apple/Adobe PackBits RLE."""
    n = len(row)
    if n == 0:
        return b""
    out = bytearray()
    i = 0
    while i < n:
        # Check for run of >= 3 identical bytes
        run_len = 1
        while i + run_len < n and run_len < 128 and row[i + run_len] == row[i]:
            run_len += 1
        if run_len >= 3:
            out.append((257 - run_len) & 0xFF)
            out.append(row[i])
            i += run_len
            continue

        # Collect literal bytes until next run of >= 3 or max 128
        lit_start = i
        i += 1
        while i < n and (i - lit_start) < 128:
            if i + 2 < n and row[i] == row[i + 1] == row[i + 2]:
                break
            i += 1
        lit_len = i - lit_start
        out.append(lit_len - 1)
        out.extend(row[lit_start:i])
    return bytes(out)


def packbits_decode_row(data: bytes, expected_len: int) -> bytes:
    """Decode a single PackBits RLE scanline."""
    out = bytearray()
    pos = 0
    n = len(data)
    while pos < n and len(out) < expected_len:
        header = data[pos]
        pos += 1
        if header == 128:
            continue  # no-op
        if header < 128:
            count = header + 1
            out.extend(data[pos : pos + count])
            pos += count
        else:
            count = 257 - header
            if pos >= n:
                break
            out.extend(bytes([data[pos]]) * count)
            pos += 1
    if len(out) < expected_len:
        out.extend(b"\x00" * (expected_len - len(out)))
    return bytes(out[:expected_len])


def _encode_channel_rle(plane: np.ndarray) -> bytes:
    """Encode a 2D uint8 channel plane with PSD compression=1 (PackBits RLE)."""
    h, w = plane.shape
    if h == 0 or w == 0:
        return struct.pack(">H", 0)
    rows: list[bytes] = []
    counts: list[int] = []
    for y in range(h):
        enc = packbits_encode_row(plane[y].tobytes())
        rows.append(enc)
        counts.append(len(enc))
    return struct.pack(">H", 1) + struct.pack(f">{h}H", *counts) + b"".join(rows)


def _decode_channel_data(buf: bytes, offset: int, length: int, h: int, w: int) -> np.ndarray:
    """Decode a PSD layer channel (compression 0=raw or 1=PackBits RLE) into (h, w) uint8."""
    if h == 0 or w == 0 or length < 2:
        return np.zeros((h, w), dtype=np.uint8)
    (comp,) = struct.unpack_from(">H", buf, offset)
    pos = offset + 2
    if comp == 0:
        raw = buf[pos : pos + h * w]
        if len(raw) < h * w:
            raw = raw + b"\x00" * (h * w - len(raw))
        return np.frombuffer(raw, dtype=np.uint8).reshape((h, w)).copy()
    if comp == 1:
        counts = struct.unpack_from(f">{h}H", buf, pos)
        pos += h * 2
        out = np.empty((h, w), dtype=np.uint8)
        for y, c_len in enumerate(counts):
            dec = packbits_decode_row(buf[pos : pos + c_len], w)
            out[y] = np.frombuffer(dec, dtype=np.uint8)
            pos += c_len
        return out
    raise ValueError(f"Unsupported PSD channel compression mode: {comp}")


def _pascal_string_padded4(name: str) -> bytes:
    raw = name.encode("latin-1", errors="replace")[:255]
    out = bytes([len(raw)]) + raw
    rem = len(out) % 4
    if rem:
        out += b"\x00" * (4 - rem)
    return out


def _additional_layer_block(key: bytes, payload: bytes) -> bytes:
    padded = payload + (b"\x00" if len(payload) % 2 else b"")
    return b"8BIM" + key + struct.pack(">I", len(padded)) + padded


def _luni_block(name: str) -> bytes:
    utf16 = name.encode("utf-16-be")
    char_count = len(utf16) // 2
    return _additional_layer_block(b"luni", struct.pack(">I", char_count) + utf16)


@dataclass
class _PsdLayerEntry:
    name: str
    top: int
    left: int
    bottom: int
    right: int
    blend_4cc: bytes
    opacity: int
    clipping: int
    flags: int
    channels: list[tuple[int, bytes]]  # (channel_id, encoded_channel_bytes)
    extra_blocks: bytes


def _build_psd_records(
    doc: Document,
    siblings: list[Layer],
    frame: int,
    resolver: BlobResolver,
    *,
    include_reference: bool,
) -> list[_PsdLayerEntry]:
    """Build bottom-to-top PSD layer records (emitting closing `lsct=3` divider before children)."""
    records: list[_PsdLayerEntry] = []
    empty_ch = struct.pack(">H", 0)
    empty_channels = [(-1, empty_ch), (0, empty_ch), (1, empty_ch), (2, empty_ch)]

    for lyr in siblings:
        if lyr.kind == "adjustment":
            continue
        if lyr.kind == "reference" and not include_reference:
            continue

        if isinstance(lyr, GroupLayer):
            # 1. Bottom closing divider (`</Layer group>`, lsct type=3)
            div_blocks = _luni_block("</Layer group>") + _additional_layer_block(
                b"lsct", struct.pack(">I", 3)
            )
            records.append(
                _PsdLayerEntry(
                    name="</Layer group>",
                    top=0,
                    left=0,
                    bottom=0,
                    right=0,
                    blend_4cc=b"norm",
                    opacity=255,
                    clipping=0,
                    flags=0x18,  # bit 3 + bit 4 (divider has irrelevant pixels)
                    channels=empty_channels,
                    extra_blocks=div_blocks,
                )
            )
            # 2. Group children bottom-to-top
            records.extend(
                _build_psd_records(
                    doc,
                    doc.children_of(lyr.id),
                    frame,
                    resolver,
                    include_reference=include_reference,
                )
            )
            # 3. Top group folder header (`lsct` type=1 open folder)
            grp_bm = b"pass" if (lyr.passthrough and lyr.blend_mode == "normal") else _BLEND_TO_PSD.get(lyr.blend_mode, b"norm")
            lsct_payload = struct.pack(">I", 1) + b"8BIM" + grp_bm
            grp_blocks = _luni_block(lyr.name) + _additional_layer_block(b"lsct", lsct_payload)
            flags = 0x18
            if not lyr.visible:
                flags |= 0x02
            records.append(
                _PsdLayerEntry(
                    name=lyr.name,
                    top=0,
                    left=0,
                    bottom=0,
                    right=0,
                    blend_4cc=b"norm" if grp_bm == b"pass" else grp_bm,
                    opacity=int(round(max(0.0, min(1.0, lyr.opacity)) * 255.0)),
                    clipping=1 if lyr.clip_to_below else 0,
                    flags=flags,
                    channels=empty_channels,
                    extra_blocks=grp_blocks,
                )
            )
            continue

        # Leaf layer (raster, vector, reference): render isolated WITHOUT layer opacity
        # so layer.opacity lives cleanly in the PSD opacity byte!
        sub_doc = doc.clone()
        target = sub_doc.get_layer(lyr.id)
        target.opacity = 1.0
        target.visible = True
        arr = composite_layer_isolated(sub_doc, lyr.id, frame, resolver, include_reference=True)

        ys, xs = np.nonzero(arr[..., 3] > 0)
        if len(xs) == 0:
            top, left, bottom, right = 0, 0, 0, 0
            ch_list = empty_channels
        else:
            left, right = int(xs.min()), int(xs.max()) + 1
            top, bottom = int(ys.min()), int(ys.max()) + 1
            crop = arr[top:bottom, left:right]
            ch_list = [
                (-1, _encode_channel_rle(crop[..., 3])),
                (0, _encode_channel_rle(crop[..., 0])),
                (1, _encode_channel_rle(crop[..., 1])),
                (2, _encode_channel_rle(crop[..., 2])),
            ]

        flags = 0
        if lyr.alpha_lock:
            flags |= 0x01
        if not lyr.visible:
            flags |= 0x02
        extra = _luni_block(lyr.name)
        if lyr.locked:
            extra += _additional_layer_block(b"lspf", struct.pack(">I", 0x80000000))

        records.append(
            _PsdLayerEntry(
                name=lyr.name,
                top=top,
                left=left,
                bottom=bottom,
                right=right,
                blend_4cc=_BLEND_TO_PSD.get(lyr.blend_mode, b"norm"),
                opacity=int(round(max(0.0, min(1.0, lyr.opacity)) * 255.0)),
                clipping=1 if lyr.clip_to_below else 0,
                flags=flags,
                channels=ch_list,
                extra_blocks=extra,
            )
        )
    return records


def write_psd(
    doc: Document,
    resolver: BlobResolver,
    path: str | Path,
    *,
    frame: int = 0,
    include_reference: bool = False,
) -> dict[str, Any]:
    """Serialize frame `frame` of `doc` into a multi-layer RGBA Adobe Photoshop `.psd` file."""
    doc.get_frame(frame)
    entries = _build_psd_records(
        doc,
        doc.children_of(None),
        frame,
        resolver,
        include_reference=include_reference,
    )

    # 1. File Header (26 bytes)
    header = struct.pack(
        ">4sH6sHIIHH",
        b"8BPS",
        1,
        b"\x00" * 6,
        4,  # RGBA
        doc.height,
        doc.width,
        8,  # 8-bit
        3,  # RGB color mode
    )

    # 2. Color Mode Data (empty) + 3. Image Resources (empty)
    color_mode_sec = struct.pack(">I", 0)
    image_res_sec = struct.pack(">I", 0)

    # 4. Layer and Mask Info Section
    layer_rec_parts: list[bytes] = []
    chan_data_parts: list[bytes] = []
    for rec in entries:
        extra_payload = (
            struct.pack(">I", 0)  # mask data length = 0
            + struct.pack(">I", 0)  # blending ranges length = 0
            + _pascal_string_padded4(rec.name)
            + rec.extra_blocks
        )
        ch_headers = b"".join(struct.pack(">hI", cid, len(cdata)) for cid, cdata in rec.channels)
        layer_rec_parts.append(
            struct.pack(">iiiiH", rec.top, rec.left, rec.bottom, rec.right, len(rec.channels))
            + ch_headers
            + b"8BIM"
            + rec.blend_4cc
            + struct.pack(">BBBBI", rec.opacity, rec.clipping, rec.flags, 0, len(extra_payload))
            + extra_payload
        )
        for _cid, cdata in rec.channels:
            chan_data_parts.append(cdata)

    # Negative layer count indicates the first alpha channel in merged composite is transparency
    layer_info_body = (
        struct.pack(">h", -len(entries)) + b"".join(layer_rec_parts) + b"".join(chan_data_parts)
    )
    if len(layer_info_body) % 2:
        layer_info_body += b"\x00"

    layer_and_mask_body = (
        struct.pack(">I", len(layer_info_body))
        + layer_info_body
        + struct.pack(">I", 0)  # Global layer mask info length = 0
    )
    layer_and_mask_sec = struct.pack(">I", len(layer_and_mask_body)) + layer_and_mask_body

    # 5. Merged Image Data Section (PackBits RLE planar R, G, B, A)
    merged = composite_frame(doc, frame, resolver, include_reference=include_reference)
    # PSD merged image RLE stores ALL row byte counts across all 4 channels first, then row data
    all_counts: list[int] = []
    all_rows: list[bytes] = []
    for ch in (0, 1, 2, 3):
        plane = merged[..., ch]
        for y in range(doc.height):
            enc = packbits_encode_row(plane[y].tobytes())
            all_counts.append(len(enc))
            all_rows.append(enc)
    merged_sec = (
        struct.pack(">H", 1)
        + struct.pack(f">{len(all_counts)}H", *all_counts)
        + b"".join(all_rows)
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(
        out_path,
        header + color_mode_sec + image_res_sec + layer_and_mask_sec + merged_sec,
    )
    return {
        "image_id": doc.id,
        "format": "psd",
        "path": str(out_path),
        "width": doc.width,
        "height": doc.height,
        "frame": frame,
        "layer_records": len(entries),
    }


def read_psd(
    path: str | Path,
    *,
    doc_id: str,
    name: str,
) -> tuple[Document, dict[str, np.ndarray]]:
    """Parse an 8-bit RGB/RGBA `.psd` file into a multi-layer `(Document, rgba_blobs)` pair."""
    data = Path(path).read_bytes()
    if len(data) < 26:
        raise ValueError("File too small to be a valid PSD file.")

    sig, version, _res, channels, height, width, depth, color_mode = struct.unpack_from(
        ">4sH6sHIIHH", data, 0
    )
    if sig != b"8BPS" or version != 1:
        raise ValueError(f"Unsupported PSD signature/version: {sig!r}, v{version}")
    if color_mode != 3:
        raise ValueError(f"Only RGB color mode (3) PSD files are supported, got mode {color_mode}")
    if depth != 8:
        raise ValueError(f"Only 8-bit PSD files are supported, got {depth}-bit")

    pos = 26
    # Skip Color Mode Data & Image Resources
    (cm_len,) = struct.unpack_from(">I", data, pos)
    pos += 4 + cm_len
    (res_len,) = struct.unpack_from(">I", data, pos)
    pos += 4 + res_len

    # Layer and Mask Information Section
    (lm_len,) = struct.unpack_from(">I", data, pos)
    pos += 4
    lm_end = pos + lm_len

    parsed_records: list[dict[str, Any]] = []
    if lm_len >= 4:
        (li_len,) = struct.unpack_from(">I", data, pos)
        pos += 4
        if li_len >= 2:
            (raw_count,) = struct.unpack_from(">h", data, pos)
            pos += 2
            n_layers = abs(raw_count)

            # Parse layer headers
            for _ in range(n_layers):
                top, left, bottom, right, n_ch = struct.unpack_from(">iiiiH", data, pos)
                pos += 18
                ch_meta: list[tuple[int, int]] = []
                for _c in range(n_ch):
                    cid, clen = struct.unpack_from(">hI", data, pos)
                    pos += 6
                    ch_meta.append((cid, clen))
                bm_sig, bm_4cc, opacity, clipping, flags, _fill, extra_len = struct.unpack_from(
                    ">4s4sBBBBI", data, pos
                )
                pos += 16
                extra_end = pos + extra_len

                # Skip layer mask data & blending ranges
                (mask_len,) = struct.unpack_from(">I", data, pos)
                pos += 4 + mask_len
                (br_len,) = struct.unpack_from(">I", data, pos)
                pos += 4 + br_len

                # Pascal name padded to 4 bytes
                name_len = data[pos]
                layer_name = data[pos + 1 : pos + 1 + name_len].decode("latin-1", errors="replace")
                padded_len = (1 + name_len + 3) & ~3
                pos += padded_len

                # Parse Additional Layer Information blocks (luni, lsct, lspf)
                lsct_type: int | None = None
                lsct_blend: bytes | None = None
                locked = False
                while pos + 12 <= extra_end:
                    tag_sig = data[pos : pos + 4]
                    if tag_sig not in (b"8BIM", b"8B64"):
                        break
                    key = data[pos + 4 : pos + 8]
                    (blen,) = struct.unpack_from(">I", data, pos + 8)
                    bdata = data[pos + 12 : min(extra_end, pos + 12 + blen)]
                    pos += 12 + blen + (blen % 2)

                    if key == b"luni" and len(bdata) >= 4:
                        (ucount,) = struct.unpack_from(">I", bdata, 0)
                        u_str = bdata[4 : 4 + ucount * 2].decode("utf-16-be", errors="replace").rstrip("\x00")
                        if u_str:
                            layer_name = u_str
                    elif key in (b"lsct", b"lsdk") and len(bdata) >= 4:
                        (lsct_type,) = struct.unpack_from(">I", bdata, 0)
                        if len(bdata) >= 12 and bdata[4:8] == b"8BIM":
                            lsct_blend = bdata[8:12]
                    elif key == b"lspf" and len(bdata) >= 4:
                        (pflags,) = struct.unpack_from(">I", bdata, 0)
                        locked = bool(pflags & 0x80000000)

                pos = extra_end
                parsed_records.append(
                    {
                        "name": layer_name or "Layer",
                        "top": top,
                        "left": left,
                        "bottom": bottom,
                        "right": right,
                        "ch_meta": ch_meta,
                        "blend_4cc": bm_4cc,
                        "opacity": float(opacity) / 255.0,
                        "clipping": bool(clipping),
                        "alpha_lock": bool(flags & 0x01),
                        "visible": not bool(flags & 0x02),
                        "locked": locked,
                        "lsct_type": lsct_type,
                        "lsct_blend": lsct_blend,
                    }
                )

            # Decode channel image data for each layer in the exact same order
            for rec in parsed_records:
                lh = max(0, rec["bottom"] - rec["top"])
                lw = max(0, rec["right"] - rec["left"])
                planes: dict[int, np.ndarray] = {}
                for cid, clen in rec["ch_meta"]:
                    planes[cid] = _decode_channel_data(data, pos, clen, lh, lw)
                    pos += clen
                rec["planes"] = planes

    # Reconstruct nested GroupLayer hierarchy from bottom-to-top PSD records
    # Stack frames: each open group holds a placeholder GroupLayer until its top header arrives
    layers: list[Layer] = []
    rgba_blobs: dict[str, np.ndarray] = {}
    cel_contents: dict[str, str] = {}
    cels: dict[str, CelPlacement] = {}
    frm = Frame(duration_ms=100)

    empty = np.zeros((height, width, 4), dtype=np.uint8)
    empty_hash = hash_rgba(empty)
    rgba_blobs[empty_hash] = empty

    group_stack: list[GroupLayer] = []

    for rec in parsed_records:
        lsct = rec["lsct_type"]
        if lsct == 3:
            # Bottom closing divider -> start new group scope (will be named at matching lsct 1/2)
            parent_id = group_stack[-1].id if group_stack else None
            grp = GroupLayer(name="Group", parent_id=parent_id)
            layers.append(grp)
            group_stack.append(grp)
            continue
        if lsct in (1, 2):
            # Top group folder header -> finalize group at top of stack
            if group_stack:
                grp = group_stack.pop()
                grp.name = rec["name"] or "Group"
                grp.visible = rec["visible"]
                grp.opacity = rec["opacity"]
                grp.clip_to_below = rec["clipping"]
                grp.locked = rec["locked"]
                eff_bm = rec["lsct_blend"] or rec["blend_4cc"]
                grp.passthrough = eff_bm == b"pass"
                grp.blend_mode = _PSD_TO_BLEND.get(eff_bm, "normal")
            continue

        parent_id = group_stack[-1].id if group_stack else None
        lyr = RasterLayer(
            name=rec["name"] or f"Layer {len(layers) + 1}",
            visible=rec["visible"],
            opacity=rec["opacity"],
            blend_mode=_PSD_TO_BLEND.get(rec["blend_4cc"], "normal"),
            clip_to_below=rec["clipping"],
            alpha_lock=rec["alpha_lock"],
            locked=rec["locked"],
            parent_id=parent_id,
        )
        layers.append(lyr)

        top, left, bottom, right = rec["top"], rec["left"], rec["bottom"], rec["right"]
        lh, lw = max(0, bottom - top), max(0, right - left)
        planes = rec["planes"]
        canvas = np.zeros((height, width, 4), dtype=np.uint8)
        if lh > 0 and lw > 0:
            crop = np.empty((lh, lw, 4), dtype=np.uint8)
            crop[..., 0] = planes.get(0, np.zeros((lh, lw), dtype=np.uint8))
            crop[..., 1] = planes.get(1, np.zeros((lh, lw), dtype=np.uint8))
            crop[..., 2] = planes.get(2, np.zeros((lh, lw), dtype=np.uint8))
            crop[..., 3] = planes.get(-1, np.full((lh, lw), 255, dtype=np.uint8))

            src_x0 = max(0, -left)
            src_y0 = max(0, -top)
            dst_x0 = max(0, left)
            dst_y0 = max(0, top)
            copy_w = min(lw - src_x0, width - dst_x0)
            copy_h = min(lh - src_y0, height - dst_y0)
            if copy_w > 0 and copy_h > 0:
                canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = crop[
                    src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
                ]
            canvas[canvas[..., 3] == 0] = 0

        bhash = hash_rgba(canvas)
        rgba_blobs[bhash] = canvas
        cid = new_cel_id()
        cel_contents[cid] = bhash
        cels[cel_key(lyr.id, frm.id)] = CelPlacement(cel_id=cid)

    # Fallback: flat PSD with 0 layer records -> decode Merged Image Data section!
    if not layers and lm_end + 2 <= len(data):
        pos = lm_end
        (comp,) = struct.unpack_from(">H", data, pos)
        pos += 2
        merged_planes: list[np.ndarray] = []
        n_ch = min(4, channels)
        if comp == 0:
            for _ in range(n_ch):
                raw = data[pos : pos + height * width]
                pos += height * width
                merged_planes.append(np.frombuffer(raw, dtype=np.uint8).reshape((height, width)).copy())
        elif comp == 1:
            total_rows = channels * height
            counts = struct.unpack_from(f">{total_rows}H", data, pos)
            pos += total_rows * 2
            idx = 0
            for ch in range(channels):
                plane = np.empty((height, width), dtype=np.uint8)
                for y in range(height):
                    c_len = counts[idx]
                    idx += 1
                    dec = packbits_decode_row(data[pos : pos + c_len], width)
                    plane[y] = np.frombuffer(dec, dtype=np.uint8)
                    pos += c_len
                if ch < 4:
                    merged_planes.append(plane)
        if len(merged_planes) >= 3:
            canvas = np.empty((height, width, 4), dtype=np.uint8)
            canvas[..., 0] = merged_planes[0]
            canvas[..., 1] = merged_planes[1]
            canvas[..., 2] = merged_planes[2]
            canvas[..., 3] = (
                merged_planes[3] if len(merged_planes) >= 4 else np.full((height, width), 255, dtype=np.uint8)
            )
            lyr = RasterLayer(name="Background")
            layers = [lyr]
            bhash = hash_rgba(canvas)
            rgba_blobs[bhash] = canvas
            cid = new_cel_id()
            cel_contents[cid] = bhash
            cels[cel_key(lyr.id, frm.id)] = CelPlacement(cel_id=cid)

    if not layers:
        lyr = RasterLayer(name="Layer 1")
        layers = [lyr]
        cid = new_cel_id()
        cel_contents[cid] = empty_hash
        cels[cel_key(lyr.id, frm.id)] = CelPlacement(cel_id=cid)

    active_id = next((l.id for l in layers if l.kind == "raster"), layers[0].id)
    doc = Document(
        id=doc_id,
        name=name,
        width=width,
        height=height,
        layers=layers,
        frames=[frm],
        cel_contents=cel_contents,
        cels=cels,
        active_layer_id=active_id,
    )
    return doc, rgba_blobs
