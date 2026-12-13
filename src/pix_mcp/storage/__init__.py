"""Storage, hashing, persistence, history, and path guardrails for pix-mcp."""

from .blobs import DocumentBlobStore, atomic_write_bytes
from .hashing import hash_mask, hash_rgba, validate_blob_hash
from .paths import (
    ServerConfig,
    default_storage_dir,
    safe_checkpoint_path,
    safe_doc_dir,
    validate_io_path,
)
from .store import CheckpointRecord, DocumentRecord, DocumentStore, HistoryEntry

__all__ = [
    "CheckpointRecord",
    "DocumentBlobStore",
    "DocumentRecord",
    "DocumentStore",
    "HistoryEntry",
    "ServerConfig",
    "atomic_write_bytes",
    "default_storage_dir",
    "hash_mask",
    "hash_rgba",
    "safe_checkpoint_path",
    "safe_doc_dir",
    "validate_blob_hash",
    "validate_io_path",
]
