"""Length-prefixed binary IPC framing (orjson header + raw uint8 NumPy blobs)."""

from __future__ import annotations

import asyncio
import struct
from typing import IO, Any

import numpy as np
import orjson

_HEADER_STRUCT = struct.Struct("!II")  # (json_len, blob_count)
_BLOB_META_STRUCT = struct.Struct("!IBIII")  # (key_len, mode_byte, h, w, data_len)
_MODE_RGBA = 0
_MODE_MASK = 1


def encode_message(
    header: dict[str, Any],
    rgba_blobs: dict[str, np.ndarray] | None = None,
    mask_blobs: dict[str, np.ndarray] | None = None,
) -> bytes:
    """Serialize a JSON header + optional raw uint8 RGBA/L8 arrays into a single binary frame."""
    header_bytes = orjson.dumps(header, option=orjson.OPT_SERIALIZE_NUMPY)
    rgba = rgba_blobs or {}
    masks = mask_blobs or {}
    total_blobs = len(rgba) + len(masks)

    parts: list[bytes] = [_HEADER_STRUCT.pack(len(header_bytes), total_blobs), header_bytes]

    for key, arr in rgba.items():
        contig = np.ascontiguousarray(arr, dtype=np.uint8)
        if contig.ndim != 3 or contig.shape[2] != 4:
            raise ValueError(f"Expected (H, W, 4) RGBA array for {key!r}, got {contig.shape}")
        key_b = key.encode("utf-8")
        raw = contig.tobytes()
        parts.append(
            _BLOB_META_STRUCT.pack(len(key_b), _MODE_RGBA, contig.shape[0], contig.shape[1], len(raw))
        )
        parts.append(key_b)
        parts.append(raw)

    for key, arr in masks.items():
        contig = np.ascontiguousarray(arr, dtype=np.uint8)
        if contig.ndim != 2:
            raise ValueError(f"Expected (H, W) mask array for {key!r}, got {contig.shape}")
        key_b = key.encode("utf-8")
        raw = contig.tobytes()
        parts.append(
            _BLOB_META_STRUCT.pack(len(key_b), _MODE_MASK, contig.shape[0], contig.shape[1], len(raw))
        )
        parts.append(key_b)
        parts.append(raw)

    return b"".join(parts)


def _read_exact_sync(stream: IO[bytes], n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("IPC stream closed unexpectedly.")
        buf.extend(chunk)
    return bytes(buf)


def read_message_sync(
    stream: IO[bytes],
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Synchronously read one framed message inside the worker subprocess."""
    head = _read_exact_sync(stream, _HEADER_STRUCT.size)
    json_len, blob_count = _HEADER_STRUCT.unpack(head)
    header = orjson.loads(_read_exact_sync(stream, json_len))

    rgba_blobs: dict[str, np.ndarray] = {}
    mask_blobs: dict[str, np.ndarray] = {}
    for _ in range(blob_count):
        meta = _read_exact_sync(stream, _BLOB_META_STRUCT.size)
        key_len, mode_byte, h, w, data_len = _BLOB_META_STRUCT.unpack(meta)
        key = _read_exact_sync(stream, key_len).decode("utf-8")
        raw = _read_exact_sync(stream, data_len)
        if mode_byte == _MODE_RGBA:
            rgba_blobs[key] = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)).copy()
        elif mode_byte == _MODE_MASK:
            mask_blobs[key] = np.frombuffer(raw, dtype=np.uint8).reshape((h, w)).copy()
        else:
            raise ValueError(f"Unknown IPC blob mode byte: {mode_byte}")
    return header, rgba_blobs, mask_blobs


def write_message_sync(
    stream: IO[bytes],
    header: dict[str, Any],
    rgba_blobs: dict[str, np.ndarray] | None = None,
    mask_blobs: dict[str, np.ndarray] | None = None,
) -> None:
    """Synchronously write one framed message inside the worker subprocess."""
    data = encode_message(header, rgba_blobs, mask_blobs)
    stream.write(data)
    stream.flush()


async def read_message_async(
    reader: asyncio.StreamReader,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Asynchronously read one framed message in the parent MCP server."""
    try:
        head = await reader.readexactly(_HEADER_STRUCT.size)
        json_len, blob_count = _HEADER_STRUCT.unpack(head)
        header = orjson.loads(await reader.readexactly(json_len))

        rgba_blobs: dict[str, np.ndarray] = {}
        mask_blobs: dict[str, np.ndarray] = {}
        for _ in range(blob_count):
            meta = await reader.readexactly(_BLOB_META_STRUCT.size)
            key_len, mode_byte, h, w, data_len = _BLOB_META_STRUCT.unpack(meta)
            key = (await reader.readexactly(key_len)).decode("utf-8")
            raw = await reader.readexactly(data_len)
            if mode_byte == _MODE_RGBA:
                rgba_blobs[key] = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)).copy()
            elif mode_byte == _MODE_MASK:
                mask_blobs[key] = np.frombuffer(raw, dtype=np.uint8).reshape((h, w)).copy()
            else:
                raise ValueError(f"Unknown IPC blob mode byte: {mode_byte}")
        return header, rgba_blobs, mask_blobs
    except asyncio.IncompleteReadError as exc:
        raise EOFError("Worker IPC pipe closed unexpectedly.") from exc
