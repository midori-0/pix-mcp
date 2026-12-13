"""Domain-separated content hashing for RGBA cels and 8-bit grayscale masks."""

from __future__ import annotations

import hashlib
import re

import numpy as np

_HEX_HASH_RE = re.compile(r"^[0-9a-f]{32,128}$")


def validate_blob_hash(blob_hash: str) -> str:
    """Validate that a blob hash is strictly lowercase hex (safe for filenames)."""
    if not isinstance(blob_hash, str) or not _HEX_HASH_RE.match(blob_hash):
        raise ValueError(f"Invalid blob hash: {blob_hash!r}")
    return blob_hash


def hash_rgba(arr: np.ndarray) -> str:
    """Compute domain-separated blake2b hash for an (H, W, 4) uint8 RGBA array."""
    if arr.ndim != 3 or arr.shape[2] != 4 or arr.dtype != np.uint8:
        raise ValueError(
            f"Expected (H, W, 4) uint8 array for RGBA hash, got shape={arr.shape}, dtype={arr.dtype}"
        )
    contig = np.ascontiguousarray(arr)
    h, w = contig.shape[0], contig.shape[1]
    hasher = hashlib.blake2b()
    hasher.update(f"rgba:{h}x{w}:".encode("ascii"))
    hasher.update(memoryview(contig))
    return hasher.hexdigest()


def hash_mask(arr: np.ndarray) -> str:
    """Compute domain-separated blake2b hash for an (H, W) uint8 grayscale mask."""
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(
            f"Expected (H, W) uint8 array for mask hash, got shape={arr.shape}, dtype={arr.dtype}"
        )
    contig = np.ascontiguousarray(arr)
    h, w = contig.shape[0], contig.shape[1]
    hasher = hashlib.blake2b()
    hasher.update(f"l8:{h}x{w}:".encode("ascii"))
    hasher.update(memoryview(contig))
    return hasher.hexdigest()
