"""Content-addressed PNG blob store with hot LRU + cold zlib cache and atomic disk writes."""

from __future__ import annotations

import os
import secrets
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from .hashing import hash_mask, hash_rgba, validate_blob_hash

BlobMode = Literal["rgba", "l8"]


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to `path` via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_save_png(path: Path, img: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "wb") as f:
            img.save(f, format="PNG", compress_level=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class DocumentBlobStore:
    """Content-addressed immutable blob store for a single document.

    Implements `BlobResolver` (`get_rgba`, `get_mask`) for direct use by the compositor.
    """

    def __init__(
        self,
        blobs_dir: Path,
        *,
        hot_cache_limit: int = 128,
        cold_cache_limit: int = 512,
    ) -> None:
        self.blobs_dir = blobs_dir
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self._hot_limit = hot_cache_limit
        self._cold_limit = cold_cache_limit
        # Hot cache: hash -> read-only np.ndarray
        self._hot: OrderedDict[str, np.ndarray] = OrderedDict()
        # Cold cache: hash -> (shape, compressed_bytes)
        self._cold: OrderedDict[str, tuple[tuple[int, ...], bytes]] = OrderedDict()

    def blob_path(self, blob_hash: str) -> Path:
        validate_blob_hash(blob_hash)
        return self.blobs_dir / f"{blob_hash}.png"

    def exists(self, blob_hash: str) -> bool:
        validate_blob_hash(blob_hash)
        return (
            blob_hash in self._hot
            or blob_hash in self._cold
            or self.blob_path(blob_hash).is_file()
        )

    def _cache_put(self, blob_hash: str, arr: np.ndarray) -> np.ndarray:
        ro = np.ascontiguousarray(arr).copy()
        ro.flags.writeable = False
        self._cold.pop(blob_hash, None)
        self._hot[blob_hash] = ro
        self._hot.move_to_end(blob_hash)
        while len(self._hot) > self._hot_limit:
            old_hash, old_arr = self._hot.popitem(last=False)
            self._cold[old_hash] = (old_arr.shape, zlib.compress(old_arr.tobytes(), level=1))
            self._cold.move_to_end(old_hash)
            while len(self._cold) > self._cold_limit:
                self._cold.popitem(last=False)
        return ro

    def _cache_get(self, blob_hash: str) -> np.ndarray | None:
        if blob_hash in self._hot:
            self._hot.move_to_end(blob_hash)
            return self._hot[blob_hash]
        if blob_hash in self._cold:
            shape, zbytes = self._cold.pop(blob_hash)
            raw = zlib.decompress(zbytes)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
            return self._cache_put(blob_hash, arr)
        return None

    def put_rgba(self, arr: np.ndarray) -> str:
        """Store an (H, W, 4) uint8 RGBA array and return its domain-separated hash."""
        blob_hash = hash_rgba(arr)
        path = self.blob_path(blob_hash)
        if not path.is_file():
            img = Image.fromarray(np.ascontiguousarray(arr), mode="RGBA")
            _atomic_save_png(path, img)
        if blob_hash not in self._hot:
            self._cache_put(blob_hash, arr)
        return blob_hash

    def put_mask(self, arr: np.ndarray) -> str:
        """Store an (H, W) uint8 grayscale mask array and return its domain-separated hash."""
        blob_hash = hash_mask(arr)
        path = self.blob_path(blob_hash)
        if not path.is_file():
            img = Image.fromarray(np.ascontiguousarray(arr), mode="L")
            _atomic_save_png(path, img)
        if blob_hash not in self._hot:
            self._cache_put(blob_hash, arr)
        return blob_hash

    def get_rgba(self, blob_hash: str) -> np.ndarray:
        """Retrieve a read-only (H, W, 4) uint8 RGBA array by hash."""
        validate_blob_hash(blob_hash)
        cached = self._cache_get(blob_hash)
        if cached is not None:
            if cached.ndim != 3 or cached.shape[2] != 4:
                raise ValueError(f"Blob {blob_hash} has shape {cached.shape}, expected RGBA")
            return cached

        path = self.blob_path(blob_hash)
        if not path.is_file():
            raise FileNotFoundError(f"Missing RGBA blob {blob_hash} at {path}")
        with Image.open(path) as img:
            arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
        return self._cache_put(blob_hash, arr)

    def get_mask(self, blob_hash: str) -> np.ndarray:
        """Retrieve a read-only (H, W) uint8 grayscale mask by hash."""
        validate_blob_hash(blob_hash)
        cached = self._cache_get(blob_hash)
        if cached is not None:
            if cached.ndim != 2:
                raise ValueError(f"Blob {blob_hash} has shape {cached.shape}, expected 2D mask")
            return cached

        path = self.blob_path(blob_hash)
        if not path.is_file():
            raise FileNotFoundError(f"Missing mask blob {blob_hash} at {path}")
        with Image.open(path) as img:
            arr = np.asarray(img.convert("L"), dtype=np.uint8)
        return self._cache_put(blob_hash, arr)

    def list_disk_hashes(self) -> set[str]:
        if not self.blobs_dir.is_dir():
            return set()
        return {p.stem for p in self.blobs_dir.glob("*.png") if p.is_file()}

    def gc(self, live_hashes: set[str]) -> int:
        """Remove unreferenced blobs from disk and memory caches. Caller must hold locks."""
        removed = 0
        for h in list(self._hot.keys()):
            if h not in live_hashes:
                del self._hot[h]
        for h in list(self._cold.keys()):
            if h not in live_hashes:
                del self._cold[h]
        if self.blobs_dir.is_dir():
            for p in self.blobs_dir.glob("*.png"):
                if p.stem not in live_hashes:
                    try:
                        p.unlink(missing_ok=True)
                        removed += 1
                    except OSError:
                        pass
        return removed
