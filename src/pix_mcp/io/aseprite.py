"""Pure-Python native Aseprite (`.ase` / `.aseprite`) binary reader and writer.

Supports RGBA/Grayscale/Indexed import, layers, nested groups, all 16 blend modes,
opacity, visibility, lock/reference flags, frames + durations, compressed & linked cels,
frame tags (forward/reverse/ping_pong), palettes, and slices (9-slice & pivot).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from pix_mcp.engine import BlobResolver, composite_layer_isolated
from pix_mcp.model import (
    RGBA,
    BlendMode,
    CelPlacement,
    Document,
    Frame,
    GroupLayer,
    Layer,
    PaletteEntry,
    RasterLayer,
    ReferenceLayer,
    Slice,
    Tag,
    TagDirection,
    cel_key,
    new_cel_id,
)
from pix_mcp.storage.blobs import atomic_write_bytes
from pix_mcp.storage.hashing import hash_rgba

_ASE_MAGIC = 0xA5E0
_FRAME_MAGIC = 0xF1FA

_CHUNK_OLD_PALETTE = 0x0004
_CHUNK_LAYER = 0x2004
_CHUNK_CEL = 0x2005
_CHUNK_TAGS = 0x2018
_CHUNK_PALETTE = 0x2019
_CHUNK_SLICE = 0x2022

_BLEND_TO_ASE: dict[BlendMode, int] = {
    "normal": 0,
    "multiply": 1,
    "screen": 2,
    "overlay": 3,
    "darken": 4,
    "lighten": 5,
    "hard_light": 8,
    "soft_light": 9,
    "difference": 10,
    "exclusion": 11,
    "hue": 12,
    "saturation": 13,
    "color": 14,
    "luminosity": 15,
    "add": 16,
    "subtract": 17,
}

_ASE_TO_BLEND: dict[int, BlendMode] = {
    0: "normal",
    1: "multiply",
    2: "screen",
    3: "overlay",
    4: "darken",
    5: "lighten",
    6: "lighten",  # color_dodge fallback
    7: "darken",   # color_burn fallback
    8: "hard_light",
    9: "soft_light",
    10: "difference",
    11: "exclusion",
    12: "hue",
    13: "saturation",
    14: "color",
    15: "luminosity",
    16: "add",
    17: "subtract",
}

_DIR_TO_ASE: dict[TagDirection, int] = {
    "forward": 0,
    "reverse": 1,
    "ping_pong": 2,
}

_ASE_TO_DIR: dict[int, TagDirection] = {
    0: "forward",
    1: "reverse",
    2: "ping_pong",
    3: "ping_pong",  # ping-pong reverse fallback
}


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<H", len(raw)) + raw


def _unpack_string(buf: bytes, offset: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<H", buf, offset)
    start = offset + 2
    end = start + length
    return buf[start:end].decode("utf-8", errors="replace"), end


def _wrap_chunk(chunk_type: int, payload: bytes) -> bytes:
    return struct.pack("<IH", len(payload) + 6, chunk_type) + payload


def _flatten_layers_for_ase(doc: Document) -> list[tuple[Layer, int]]:
    """Order layers in Aseprite depth-first hierarchy order `(layer, child_level)`."""
    ordered: list[tuple[Layer, int]] = []

    def visit(parent_id: str | None, depth: int) -> None:
        for lyr in doc.children_of(parent_id):
            if lyr.kind == "adjustment":
                continue
            ordered.append((lyr, depth))
            if lyr.kind == "group":
                visit(lyr.id, depth + 1)

    visit(None, 0)
    return ordered


def write_aseprite(
    doc: Document,
    resolver: BlobResolver,
    path: str | Path,
    *,
    include_reference: bool = True,
) -> dict[str, Any]:
    """Serialize `doc` to a native Aseprite `.aseprite` RGBA32 file."""
    ordered_layers = _flatten_layers_for_ase(doc)
    if not include_reference:
        ordered_layers = [(l, d) for l, d in ordered_layers if l.kind != "reference"]

    layer_idx_map = {l.id: idx for idx, (l, _) in enumerate(ordered_layers)}
    frame_bytes_list: list[bytes] = []

    # Track first frame index & tight crop origin `(fidx, trim_x0, trim_y0)` for true linked cels
    emitted_cels: dict[tuple[str, str], tuple[int, int, int]] = {}

    for fidx, frame in enumerate(doc.frames):
        chunks: list[bytes] = []

        if fidx == 0:
            # 1. Palette chunk (0x2019)
            if doc.palette:
                pal_size = len(doc.palette)
                p_parts = [struct.pack("<III8s", pal_size, 0, pal_size - 1, b"\x00" * 8)]
                for entry in doc.palette:
                    r, g, b, a = entry.rgba
                    if entry.name:
                        p_parts.append(struct.pack("<HBBBB", 1, r, g, b, a) + _pack_string(entry.name))
                    else:
                        p_parts.append(struct.pack("<HBBBB", 0, r, g, b, a))
                chunks.append(_wrap_chunk(_CHUNK_PALETTE, b"".join(p_parts)))

            # 2. Layer chunks (0x2004)
            for lyr, depth in ordered_layers:
                flags = 0
                if lyr.visible:
                    flags |= 1
                if not lyr.locked:
                    flags |= 2
                if lyr.kind == "reference":
                    flags |= 64
                layer_type = 1 if lyr.kind == "group" else 0
                bm = _BLEND_TO_ASE.get(lyr.blend_mode, 0)
                op_byte = int(round(max(0.0, min(1.0, lyr.opacity)) * 255.0))
                payload = (
                    struct.pack(
                        "<HHHHHHB3s",
                        flags,
                        layer_type,
                        depth,
                        0,
                        0,
                        bm,
                        op_byte,
                        b"\x00\x00\x00",
                    )
                    + _pack_string(lyr.name)
                )
                chunks.append(_wrap_chunk(_CHUNK_LAYER, payload))

            # 3. Tags chunk (0x2018)
            if doc.tags:
                t_parts = [struct.pack("<H8s", len(doc.tags), b"\x00" * 8)]
                for tag in doc.tags:
                    direction = _DIR_TO_ASE.get(tag.direction, 0)
                    t_parts.append(
                        struct.pack(
                            "<HHBH6sBBBB",
                            tag.start_frame,
                            tag.end_frame,
                            direction,
                            0,
                            b"\x00" * 6,
                            0,
                            0,
                            0,
                            0,
                        )
                        + _pack_string(tag.name)
                    )
                chunks.append(_wrap_chunk(_CHUNK_TAGS, b"".join(t_parts)))

            # 4. Slice chunks (0x2022)
            for sl in doc.slices:
                s_flags = 0
                if sl.nine_slice is not None:
                    s_flags |= 1
                if sl.pivot is not None:
                    s_flags |= 2
                s_parts = [
                    struct.pack("<III", 1, s_flags, 0),
                    _pack_string(sl.name),
                    struct.pack("<IiiII", 0, sl.x, sl.y, sl.w, sl.h),
                ]
                if sl.nine_slice is not None:
                    l_in, t_in, r_in, b_in = sl.nine_slice
                    cw = max(0, sl.w - l_in - r_in)
                    ch = max(0, sl.h - t_in - b_in)
                    s_parts.append(struct.pack("<iiII", l_in, t_in, cw, ch))
                if sl.pivot is not None:
                    s_parts.append(struct.pack("<ii", sl.pivot[0], sl.pivot[1]))
                chunks.append(_wrap_chunk(_CHUNK_SLICE, b"".join(s_parts)))

        # 5. Cel chunks (0x2005) for every non-group layer in this frame
        for lyr, _depth in ordered_layers:
            if lyr.kind == "group":
                continue
            l_idx = layer_idx_map[lyr.id]

            if lyr.kind == "vector":
                arr = composite_layer_isolated(doc, lyr.id, fidx, resolver, include_reference=True)
                ox, oy = 0, 0
                cel_op = 255
                cel_key_pair: tuple[str, str] | None = None
            else:
                pl = doc.get_cel(lyr.id, frame.id)
                if pl is None:
                    continue
                cel_key_pair = (lyr.id, pl.cel_id)
                ox, oy = pl.offset_x, pl.offset_y
                cel_op = int(round(max(0.0, min(1.0, pl.opacity)) * 255.0))
                if cel_key_pair in emitted_cels:
                    linked_fidx, trim_x0, trim_y0 = emitted_cels[cel_key_pair]
                    cel_payload = struct.pack(
                        "<HhhBHH5sH",
                        l_idx,
                        ox + trim_x0,
                        oy + trim_y0,
                        cel_op,
                        1,  # Linked cel
                        0,
                        b"\x00" * 5,
                        linked_fidx,
                    )
                    chunks.append(_wrap_chunk(_CHUNK_CEL, cel_payload))
                    continue
                bhash = doc.cel_contents.get(pl.cel_id)
                if bhash is None:
                    continue
                arr = resolver.get_rgba(bhash)

            ys, xs = np.nonzero(arr[..., 3] > 0)
            if len(xs) == 0:
                continue
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            crop = np.ascontiguousarray(arr[y0:y1, x0:x1], dtype=np.uint8)
            cw, ch = crop.shape[1], crop.shape[0]
            compressed = zlib.compress(crop.tobytes(), level=6)
            cel_payload = (
                struct.pack(
                    "<HhhBHH5sHH",
                    l_idx,
                    ox + x0,
                    oy + y0,
                    cel_op,
                    2,  # Compressed image
                    0,
                    b"\x00" * 5,
                    cw,
                    ch,
                )
                + compressed
            )
            chunks.append(_wrap_chunk(_CHUNK_CEL, cel_payload))
            if cel_key_pair is not None:
                emitted_cels[cel_key_pair] = (fidx, x0, y0)

        n_chunks = len(chunks)
        body = b"".join(chunks)
        old_n = n_chunks if n_chunks <= 0xFFFF else 0xFFFF
        frame_hdr = struct.pack(
            "<IHHH2sI",
            16 + len(body),
            _FRAME_MAGIC,
            old_n,
            max(1, min(65535, int(frame.duration_ms))),
            b"\x00\x00",
            n_chunks,
        )
        frame_bytes_list.append(frame_hdr + body)

    frames_blob = b"".join(frame_bytes_list)
    total_size = 128 + len(frames_blob)
    grid_w, grid_h = doc.tile_size if doc.tile_size else (16, 16)
    first_dur = doc.frames[0].duration_ms if doc.frames else 100
    header = struct.pack(
        "<IHHHHHIHII B3sHBBhhHH84s",
        total_size,
        _ASE_MAGIC,
        len(doc.frames),
        doc.width,
        doc.height,
        32,  # RGBA32
        1,   # Valid layer opacity flag
        max(1, min(65535, int(first_dur))),
        0,
        0,
        0,
        b"\x00\x00\x00",
        len(doc.palette),
        1,
        1,
        0,
        0,
        grid_w,
        grid_h,
        b"\x00" * 84,
    )
    assert len(header) == 128
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(out_path, header + frames_blob)
    return {
        "image_id": doc.id,
        "format": "aseprite",
        "path": str(out_path),
        "width": doc.width,
        "height": doc.height,
        "layer_count": len(ordered_layers),
        "frame_count": len(doc.frames),
        "tag_count": len(doc.tags),
        "slice_count": len(doc.slices),
    }


def _decode_ase_pixels(
    raw: bytes,
    w: int,
    h: int,
    color_depth: int,
    palette: list[RGBA],
    transparent_index: int,
) -> np.ndarray:
    if color_depth == 32:
        return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)).copy()
    if color_depth == 16:
        ga = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 2))
        out = np.empty((h, w, 4), dtype=np.uint8)
        out[..., 0] = ga[..., 0]
        out[..., 1] = ga[..., 0]
        out[..., 2] = ga[..., 0]
        out[..., 3] = ga[..., 1]
        return out
    if color_depth == 8:
        idx = np.frombuffer(raw, dtype=np.uint8).reshape((h, w))
        lut = np.zeros((256, 4), dtype=np.uint8)
        for i, rgba in enumerate(palette[:256]):
            lut[i] = rgba
        if 0 <= transparent_index < 256:
            lut[transparent_index] = (0, 0, 0, 0)
        return lut[idx].copy()
    raise ValueError(f"Unsupported Aseprite color depth: {color_depth}")


def read_aseprite(
    path: str | Path,
    *,
    doc_id: str,
    name: str,
) -> tuple[Document, dict[str, np.ndarray]]:
    """Parse an `.ase`/`.aseprite` file into a `(Document, rgba_blobs)` pair."""
    data = Path(path).read_bytes()
    if len(data) < 128:
        raise ValueError("File too small to be a valid Aseprite file.")

    (
        _file_size,
        magic,
        n_frames,
        width,
        height,
        color_depth,
        _flags,
        header_speed,
        _z1,
        _z2,
        transparent_index,
        _ign,
        _num_colors,
        _pw,
        _ph,
        _gx,
        _gy,
        grid_w,
        grid_h,
        _res,
    ) = struct.unpack_from("<IHHHHHIHIIB3sHBBhhHH84s", data, 0)

    if magic != _ASE_MAGIC:
        raise ValueError(f"Invalid Aseprite magic: {magic:#x} (expected {_ASE_MAGIC:#x})")
    if width <= 0 or height <= 0 or n_frames <= 0:
        raise ValueError(f"Invalid Aseprite dimensions/frames: {width}x{height}, {n_frames} frames")

    offset = 128
    palette_entries: list[PaletteEntry] = []
    layers: list[Layer] = []
    # Track group stack by child_level for parent_id assignment
    group_stack: list[tuple[int, str]] = []
    frames: list[Frame] = []
    tags: list[Tag] = []
    slices: list[Slice] = []
    # Raw cels per frame: list of dicts parsed before pixel decode (so palette is populated first)
    raw_cels: list[tuple[int, int, int, int, int, int, Any]] = []

    for fidx in range(n_frames):
        if offset + 16 > len(data):
            break
        f_size, f_magic, old_chunks, f_dur, _res2, new_chunks = struct.unpack_from(
            "<IHHH2sI", data, offset
        )
        if f_magic != _FRAME_MAGIC:
            raise ValueError(f"Invalid Aseprite frame {fidx} magic: {f_magic:#x}")
        n_chunks = new_chunks if new_chunks != 0 else old_chunks
        dur_ms = max(1, int(f_dur if f_dur > 0 else (header_speed or 100)))
        frames.append(Frame(duration_ms=dur_ms))

        chunk_off = offset + 16
        frame_end = min(len(data), offset + f_size)
        for _ in range(n_chunks):
            if chunk_off + 6 > frame_end:
                break
            c_size, c_type = struct.unpack_from("<IH", data, chunk_off)
            c_data = data[chunk_off + 6 : min(frame_end, chunk_off + c_size)]
            chunk_off += max(6, c_size)

            if c_type == _CHUNK_PALETTE and len(c_data) >= 20:
                pal_size, first_idx, last_idx, _ = struct.unpack_from("<III8s", c_data, 0)
                while len(palette_entries) < max(pal_size, last_idx + 1):
                    palette_entries.append(PaletteEntry(rgba=(0, 0, 0, 255)))
                pos = 20
                for pi in range(first_idx, last_idx + 1):
                    if pos + 6 > len(c_data):
                        break
                    eflags, r, g, b, a = struct.unpack_from("<HBBBB", c_data, pos)
                    pos += 6
                    ename: str | None = None
                    if eflags & 1:
                        ename, pos = _unpack_string(c_data, pos)
                    palette_entries[pi] = PaletteEntry(rgba=(r, g, b, a), name=ename)

            elif c_type == _CHUNK_OLD_PALETTE and not palette_entries and len(c_data) >= 2:
                (n_packets,) = struct.unpack_from("<H", c_data, 0)
                pos = 2
                c_idx = 0
                for _p in range(n_packets):
                    if pos + 2 > len(c_data):
                        break
                    skip, count = struct.unpack_from("<BB", c_data, pos)
                    pos += 2
                    c_idx += skip
                    real_count = 256 if count == 0 else count
                    while len(palette_entries) < c_idx + real_count:
                        palette_entries.append(PaletteEntry(rgba=(0, 0, 0, 255)))
                    for _k in range(real_count):
                        if pos + 3 > len(c_data):
                            break
                        r, g, b = struct.unpack_from("<BBB", c_data, pos)
                        pos += 3
                        palette_entries[c_idx] = PaletteEntry(rgba=(r, g, b, 255))
                        c_idx += 1

            elif c_type == _CHUNK_LAYER and len(c_data) >= 16:
                l_flags, l_type, child_level, _dw, _dh, bm_code, op_b, _r3 = struct.unpack_from(
                    "<HHHHHHB3s", c_data, 0
                )
                l_name, _ = _unpack_string(c_data, 16)
                l_name = l_name or f"Layer {len(layers) + 1}"

                while group_stack and group_stack[-1][0] >= child_level:
                    group_stack.pop()
                parent_id = group_stack[-1][1] if group_stack else None

                visible = bool(l_flags & 1)
                locked = not bool(l_flags & 2)
                is_ref = bool(l_flags & 64)
                blend_mode = _ASE_TO_BLEND.get(bm_code, "normal")
                opacity = float(op_b) / 255.0

                lyr: Layer
                if l_type == 1:
                    lyr = GroupLayer(
                        name=l_name,
                        visible=visible,
                        locked=locked,
                        opacity=opacity,
                        blend_mode=blend_mode,
                        parent_id=parent_id,
                    )
                    group_stack.append((child_level, lyr.id))
                elif is_ref:
                    lyr = ReferenceLayer(
                        name=l_name,
                        visible=visible,
                        locked=locked,
                        opacity=opacity,
                        blend_mode=blend_mode,
                        parent_id=parent_id,
                    )
                else:
                    lyr = RasterLayer(
                        name=l_name,
                        visible=visible,
                        locked=locked,
                        opacity=opacity,
                        blend_mode=blend_mode,
                        parent_id=parent_id,
                    )
                layers.append(lyr)

            elif c_type == _CHUNK_CEL and len(c_data) >= 16:
                l_idx, cx, cy, op_b, cel_type, _zidx, _r5 = struct.unpack_from("<HhhBHH5s", c_data, 0)
                if cel_type == 1 and len(c_data) >= 18:
                    (linked_frame,) = struct.unpack_from("<H", c_data, 16)
                    raw_cels.append((fidx, l_idx, cx, cy, op_b, 1, linked_frame))
                elif cel_type in (0, 2) and len(c_data) >= 20:
                    cw, ch = struct.unpack_from("<HH", c_data, 16)
                    pix_data = c_data[20:] if cel_type == 0 else zlib.decompress(c_data[20:])
                    raw_cels.append((fidx, l_idx, cx, cy, op_b, 2, (cw, ch, pix_data)))

            elif c_type == _CHUNK_TAGS and len(c_data) >= 10:
                (n_tags,) = struct.unpack_from("<H", c_data, 0)
                pos = 10
                for _t in range(n_tags):
                    if pos + 19 > len(c_data):
                        break
                    t_from, t_to, t_dir = struct.unpack_from("<HHB", c_data, pos)
                    pos += 17  # 2+2+1+2+6+3+1
                    t_name, pos = _unpack_string(c_data, pos)
                    if t_name:
                        tags.append(
                            Tag(
                                name=t_name,
                                start_frame=min(t_from, max(0, n_frames - 1)),
                                end_frame=min(t_to, max(0, n_frames - 1)),
                                direction=_ASE_TO_DIR.get(t_dir, "forward"),
                            )
                        )

            elif c_type == _CHUNK_SLICE and len(c_data) >= 14:
                n_keys, s_flags, _res_s = struct.unpack_from("<III", c_data, 0)
                s_name, pos = _unpack_string(c_data, 12)
                if n_keys > 0 and pos + 20 <= len(c_data):
                    _fnum, sx, sy, sw, sh = struct.unpack_from("<IiiII", c_data, pos)
                    pos += 20
                    nine: tuple[int, int, int, int] | None = None
                    piv: tuple[int, int] | None = None
                    if (s_flags & 1) and pos + 16 <= len(c_data):
                        cx9, cy9, cw9, ch9 = struct.unpack_from("<iiII", c_data, pos)
                        pos += 16
                        nine = (
                            max(0, cx9),
                            max(0, cy9),
                            max(0, sw - cx9 - cw9),
                            max(0, sh - cy9 - ch9),
                        )
                    if (s_flags & 2) and pos + 8 <= len(c_data):
                        px, py = struct.unpack_from("<ii", c_data, pos)
                        piv = (px, py)
                    if s_name and sw > 0 and sh > 0:
                        slices.append(
                            Slice(name=s_name, x=sx, y=sy, w=sw, h=sh, nine_slice=nine, pivot=piv)
                        )

        offset += max(16, f_size)

    if not layers:
        layers = [RasterLayer(name="Layer 1")]
    if not frames:
        frames = [Frame(duration_ms=100)]

    pal_rgba = [p.rgba for p in palette_entries]
    rgba_blobs: dict[str, np.ndarray] = {}
    cel_contents: dict[str, str] = {}
    cels: dict[str, CelPlacement] = {}

    empty = np.zeros((height, width, 4), dtype=np.uint8)
    empty_hash = hash_rgba(empty)
    rgba_blobs[empty_hash] = empty

    # Track raw cel origins `(cx, cy)` per (layer_id, frame_id) so linked cels recover exact delta offsets
    raw_origins: dict[tuple[str, str], tuple[int, int]] = {}

    # Place decoded cels onto canvas buffers and preserve linked cels
    for fidx, l_idx, cx, cy, op_b, cel_type, payload in raw_cels:
        if not (0 <= l_idx < len(layers)) or not (0 <= fidx < len(frames)):
            continue
        lyr = layers[l_idx]
        if lyr.kind == "group":
            continue
        frm = frames[fidx]
        cel_op = float(op_b) / 255.0

        if cel_type == 1:
            linked_fidx = int(payload)
            if 0 <= linked_fidx < len(frames):
                src_fid = frames[linked_fidx].id
                src_pl = cels.get(cel_key(lyr.id, src_fid))
                if src_pl is not None:
                    orig_x, orig_y = raw_origins.get((lyr.id, src_fid), (0, 0))
                    cels[cel_key(lyr.id, frm.id)] = CelPlacement(
                        cel_id=src_pl.cel_id,
                        offset_x=cx - orig_x,
                        offset_y=cy - orig_y,
                        opacity=cel_op,
                    )
                    continue
        else:
            cw, ch, pix_data = payload
            decoded = _decode_ase_pixels(pix_data, cw, ch, color_depth, pal_rgba, transparent_index)
            canvas = np.zeros((height, width, 4), dtype=np.uint8)
            src_x0 = max(0, -cx)
            src_y0 = max(0, -cy)
            dst_x0 = max(0, cx)
            dst_y0 = max(0, cy)
            copy_w = min(cw - src_x0, width - dst_x0)
            copy_h = min(ch - src_y0, height - dst_y0)
            if copy_w > 0 and copy_h > 0:
                canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = decoded[
                    src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
                ]
            canvas[canvas[..., 3] == 0] = 0
            bhash = hash_rgba(canvas)
            rgba_blobs[bhash] = canvas
            cid = new_cel_id()
            cel_contents[cid] = bhash
            cels[cel_key(lyr.id, frm.id)] = CelPlacement(cel_id=cid, opacity=cel_op)
            raw_origins[(lyr.id, frm.id)] = (cx, cy)

    # Ensure every non-group layer has a cel on every frame
    for lyr in layers:
        if lyr.kind == "group":
            continue
        for frm in frames:
            k = cel_key(lyr.id, frm.id)
            if k not in cels:
                cid = new_cel_id()
                cel_contents[cid] = empty_hash
                cels[k] = CelPlacement(cel_id=cid)

    active_id = next((l.id for l in layers if l.kind == "raster"), layers[0].id)
    doc = Document(
        id=doc_id,
        name=name,
        width=width,
        height=height,
        palette=palette_entries,
        tile_size=(grid_w, grid_h) if grid_w > 0 and grid_h > 0 else None,
        slices=slices,
        layers=layers,
        frames=frames,
        cel_contents=cel_contents,
        cels=cels,
        tags=tags,
        active_layer_id=active_id,
    )
    return doc, rgba_blobs
