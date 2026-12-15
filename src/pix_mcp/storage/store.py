"""Persistent DocumentStore with atomic manifests, checkpoints, Undo/Redo, and race-free GC."""

from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import orjson
from pydantic import BaseModel

from pix_mcp.model import (
    RGBA,
    Document,
    PaletteEntry,
    sanitize_slug,
    validate_safe_id,
)

from .blobs import DocumentBlobStore, atomic_write_bytes
from .paths import ServerConfig, safe_checkpoint_path, safe_doc_dir

logger = logging.getLogger(__name__)


class CheckpointRecord(BaseModel):
    name: str
    note: str | None = None
    created_at: str
    document: Document


@dataclass
class HistoryEntry:
    label: str
    document: Document


@dataclass
class DocumentRecord:
    doc: Document
    doc_dir: Path
    blobs: DocumentBlobStore
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    undo_stack: list[HistoryEntry] = field(default_factory=list)
    redo_stack: list[HistoryEntry] = field(default_factory=list)


class DocumentStore:
    """Manages all open documents, locking, atomic disk persistence, checkpoints, and GC."""

    def __init__(self, config: ServerConfig | None = None) -> None:
        self.config = config or ServerConfig()
        self.storage_dir = self.config.storage_dir.expanduser().resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.worker_lock = asyncio.Lock()
        self._records: dict[str, DocumentRecord] = {}
        self._change_listeners: list[Callable[[str, str], None]] = []

    def add_change_listener(self, callback: Callable[[str, str], None]) -> None:
        if callback not in self._change_listeners:
            self._change_listeners.append(callback)

    def remove_change_listener(self, callback: Callable[[str, str], None]) -> None:
        if callback in self._change_listeners:
            self._change_listeners.remove(callback)

    def _notify_change(self, image_id: str, event: str) -> None:
        for cb in list(self._change_listeners):
            try:
                cb(image_id, event)
            except Exception as exc:
                logger.debug("Change listener error for %s (%s): %s", image_id, event, exc)

    def load_existing(self) -> list[str]:
        """Auto-discover and load all persisted documents from storage_dir."""
        loaded: list[str] = []
        if not self.storage_dir.is_dir():
            return loaded
        for entry in sorted(self.storage_dir.iterdir()):
            if not entry.is_dir():
                continue
            manifest_path = entry / "manifest.json"
            if not manifest_path.is_file():
                continue
            try:
                validate_safe_id(entry.name, "image_id")
                raw = manifest_path.read_bytes()
                doc = Document.model_validate(orjson.loads(raw))
                if doc.id != entry.name:
                    logger.warning(
                        "Skipping %s: manifest id %r does not match directory name.",
                        manifest_path,
                        doc.id,
                    )
                    continue
                blobs = DocumentBlobStore(entry / "blobs")
                self._records[doc.id] = DocumentRecord(doc=doc, doc_dir=entry, blobs=blobs)
                loaded.append(doc.id)
            except Exception as exc:
                logger.warning("Failed to load document from %s: %s", entry, exc)
        return loaded

    def list_ids(self) -> list[str]:
        return sorted(self._records.keys())

    def get_record(self, image_id: str) -> DocumentRecord:
        validate_safe_id(image_id, "image_id")
        rec = self._records.get(image_id)
        if rec is None:
            available = self.list_ids()
            raise KeyError(
                f"Image {image_id!r} not found. Available images: {available}"
            )
        return rec

    def find_record(self, id_or_name: str) -> DocumentRecord:
        """Resolve an open document by exact ID first, then exact name."""
        if id_or_name in self._records:
            return self._records[id_or_name]
        matches = [rec for rec in self._records.values() if rec.doc.name == id_or_name]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            ids = [m.doc.id for m in matches]
            raise ValueError(
                f"Ambiguous image name {id_or_name!r} matches multiple images: {ids}. Use image_id."
            )
        available = [f"{r.doc.id} ({r.doc.name})" for r in self._records.values()]
        raise KeyError(f"Image {id_or_name!r} not found. Available images: {available}")

    def all_records(self) -> dict[str, DocumentRecord]:
        return dict(self._records)

    def _persist_manifest(self, record: DocumentRecord) -> None:
        manifest_path = record.doc_dir / "manifest.json"
        payload = orjson.dumps(
            record.doc.model_dump(mode="json"),
            option=orjson.OPT_INDENT_2,
        )
        atomic_write_bytes(manifest_path, payload)

    def flush_all(self) -> None:
        """Synchronously flush all open manifests (for SIGTERM/SIGINT/atexit)."""
        for rec in list(self._records.values()):
            try:
                self._persist_manifest(rec)
            except Exception as exc:
                logger.error("Failed to flush manifest for %s: %s", rec.doc.id, exc)

    def validate_canvas_dimensions(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Canvas dimensions must be > 0, got {width}x{height}.")
        cap = self.config.max_canvas_dim
        if width > cap or height > cap:
            raise ValueError(
                f"Canvas dimensions {width}x{height} exceed max_canvas_dim ({cap})."
            )

    def validate_document_limits(self, doc: Document) -> None:
        self.validate_canvas_dimensions(doc.width, doc.height)
        if len(doc.layers) > self.config.max_layers:
            raise ValueError(
                f"Layer count {len(doc.layers)} exceeds max_layers ({self.config.max_layers})."
            )
        if len(doc.frames) > self.config.max_frames:
            raise ValueError(
                f"Frame count {len(doc.frames)} exceeds max_frames ({self.config.max_frames})."
            )

    def create_document(
        self,
        *,
        name: str,
        width: int,
        height: int,
        background: Literal["transparent"] | RGBA = "transparent",
        palette: list[PaletteEntry] | None = None,
        palette_lock: bool = False,
        tile_size: tuple[int, int] | None = None,
        doc_id: str | None = None,
    ) -> DocumentRecord:
        """Create and persist a new document with Frame 0 and 'Layer 1'."""
        self.validate_canvas_dimensions(width, height)
        if doc_id is not None:
            validate_safe_id(doc_id, "image_id")
            if doc_id in self._records:
                raise ValueError(f"Image id {doc_id!r} already exists.")
            resolved_id = doc_id
        else:
            existing = set(self._records.keys())
            if self.storage_dir.is_dir():
                existing |= {p.name for p in self.storage_dir.iterdir() if p.is_dir()}
            resolved_id = sanitize_slug(name, existing)

        doc_dir = safe_doc_dir(self.storage_dir, resolved_id)
        doc_dir.mkdir(parents=True, exist_ok=True)
        (doc_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

        blobs = DocumentBlobStore(doc_dir / "blobs")
        empty_arr = np.zeros((height, width, 4), dtype=np.uint8)
        empty_hash = blobs.put_rgba(empty_arr)

        doc = Document.create_default(
            doc_id=resolved_id,
            name=name,
            width=width,
            height=height,
            empty_blob_hash=empty_hash,
            background=background,
            palette=palette,
            palette_lock=palette_lock,
            tile_size=tile_size,
        )
        record = DocumentRecord(doc=doc, doc_dir=doc_dir, blobs=blobs)
        self._persist_manifest(record)
        self._records[resolved_id] = record
        self._notify_change(resolved_id, "create")
        return record

    def register_external_document(
        self,
        doc: Document,
        rgba_blobs: dict[str, np.ndarray],
        mask_blobs: dict[str, np.ndarray] | None = None,
    ) -> DocumentRecord:
        """Atomically persist a freshly created document (e.g. from run-script or import)."""
        self.validate_document_limits(doc)
        validate_safe_id(doc.id, "image_id")
        if doc.id in self._records:
            raise ValueError(f"Image id {doc.id!r} already exists.")

        doc_dir = safe_doc_dir(self.storage_dir, doc.id)
        doc_dir.mkdir(parents=True, exist_ok=True)
        (doc_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

        blobs = DocumentBlobStore(doc_dir / "blobs")
        # Write all immutable blobs FIRST before manifest
        for bhash, arr in rgba_blobs.items():
            actual = blobs.put_rgba(arr)
            if actual != bhash:
                raise ValueError(f"RGBA blob hash mismatch: expected {bhash}, got {actual}")
        if mask_blobs:
            for bhash, arr in mask_blobs.items():
                actual = blobs.put_mask(arr)
                if actual != bhash:
                    raise ValueError(f"Mask blob hash mismatch: expected {bhash}, got {actual}")

        doc.prune_unused_cel_contents()
        doc.touch()
        record = DocumentRecord(doc=doc, doc_dir=doc_dir, blobs=blobs)
        self._persist_manifest(record)
        self._records[doc.id] = record
        self._notify_change(doc.id, "create")
        return record

    def commit_mutation(
        self,
        record: DocumentRecord,
        new_doc: Document,
        *,
        label: str = "edit",
    ) -> None:
        """Commit an updated Document manifest, pushing prior state onto Undo and saving atomically.

        Caller must have already written any new blobs to `record.blobs` and hold `record.lock`.
        """
        self.validate_document_limits(new_doc)
        new_doc.prune_unused_cel_contents()
        new_doc.touch()

        prior = record.doc.clone()
        record.undo_stack.append(HistoryEntry(label=label, document=prior))
        if len(record.undo_stack) > self.config.undo_depth:
            del record.undo_stack[: len(record.undo_stack) - self.config.undo_depth]
        record.redo_stack.clear()

        record.doc = new_doc
        self._persist_manifest(record)
        self._notify_change(record.doc.id, label)

    async def undo(self, image_id: str, steps: int = 1) -> dict[str, Any]:
        if steps < 1:
            raise ValueError("steps must be >= 1")
        rec = self.get_record(image_id)
        async with rec.lock:
            applied = 0
            labels: list[str] = []
            while applied < steps and rec.undo_stack:
                entry = rec.undo_stack.pop()
                rec.redo_stack.append(HistoryEntry(label=entry.label, document=rec.doc.clone()))
                rec.doc = entry.document
                labels.append(entry.label)
                applied += 1
            if applied > 0:
                rec.doc.touch()
                self._persist_manifest(rec)
                self._notify_change(image_id, "undo")
            return {
                "image_id": image_id,
                "steps_undone": applied,
                "labels": labels,
                "undo_remaining": len(rec.undo_stack),
                "redo_remaining": len(rec.redo_stack),
            }

    async def redo(self, image_id: str, steps: int = 1) -> dict[str, Any]:
        if steps < 1:
            raise ValueError("steps must be >= 1")
        rec = self.get_record(image_id)
        async with rec.lock:
            applied = 0
            labels: list[str] = []
            while applied < steps and rec.redo_stack:
                entry = rec.redo_stack.pop()
                rec.undo_stack.append(HistoryEntry(label=entry.label, document=rec.doc.clone()))
                rec.doc = entry.document
                labels.append(entry.label)
                applied += 1
            if applied > 0:
                rec.doc.touch()
                self._persist_manifest(rec)
                self._notify_change(image_id, "redo")
            return {
                "image_id": image_id,
                "steps_redone": applied,
                "labels": labels,
                "undo_remaining": len(rec.undo_stack),
                "redo_remaining": len(rec.redo_stack),
            }

    async def save_checkpoint(
        self, image_id: str, name: str, note: str | None = None
    ) -> dict[str, Any]:
        rec = self.get_record(image_id)
        async with rec.lock:
            cp_path = safe_checkpoint_path(rec.doc_dir, name)
            cp = CheckpointRecord(
                name=name,
                note=note,
                created_at=datetime.now(UTC).isoformat(),
                document=rec.doc.clone(),
            )
            payload = orjson.dumps(cp.model_dump(mode="json"), option=orjson.OPT_INDENT_2)
            atomic_write_bytes(cp_path, payload)
            return {
                "image_id": image_id,
                "checkpoint": name,
                "note": note,
                "created_at": cp.created_at,
            }

    def list_checkpoints(self, image_id: str) -> list[dict[str, Any]]:
        rec = self.get_record(image_id)
        cp_dir = rec.doc_dir / "checkpoints"
        if not cp_dir.is_dir():
            return []
        result: list[dict[str, Any]] = []
        for p in sorted(cp_dir.glob("*.json")):
            try:
                cp = CheckpointRecord.model_validate(orjson.loads(p.read_bytes()))
                result.append(
                    {"name": cp.name, "note": cp.note, "created_at": cp.created_at}
                )
            except Exception as exc:
                logger.warning("Skipping corrupt checkpoint %s: %s", p, exc)
        return result

    async def restore_checkpoint(self, image_id: str, name: str) -> dict[str, Any]:
        """Restore a checkpoint, pushing the pre-restore state onto the Undo stack."""
        rec = self.get_record(image_id)
        async with rec.lock:
            cp_path = safe_checkpoint_path(rec.doc_dir, name)
            if not cp_path.is_file():
                available = [c["name"] for c in self.list_checkpoints(image_id)]
                raise KeyError(
                    f"Checkpoint {name!r} not found for {image_id!r}. Available: {available}"
                )
            cp = CheckpointRecord.model_validate(orjson.loads(cp_path.read_bytes()))
            restored_doc = cp.document.clone()
            # Ensure all referenced blobs exist
            for h in restored_doc.referenced_blob_hashes():
                if not rec.blobs.exists(h):
                    raise FileNotFoundError(
                        f"Checkpoint {name!r} references missing blob {h}"
                    )
            self.commit_mutation(rec, restored_doc, label=f"restore-checkpoint:{name}")
            return {
                "image_id": image_id,
                "restored": name,
                "undo_remaining": len(rec.undo_stack),
                "redo_remaining": len(rec.redo_stack),
            }

    def delete_checkpoint_sync(self, rec: DocumentRecord, name: str) -> bool:
        """Delete a named checkpoint file (caller holds rec.lock)."""
        cp_path = safe_checkpoint_path(rec.doc_dir, name)
        if not cp_path.is_file():
            return False
        cp_path.unlink()
        return True

    def _compute_live_hashes(self, rec: DocumentRecord) -> set[str]:
        live = set(rec.doc.referenced_blob_hashes())
        for entry in rec.undo_stack:
            live |= entry.document.referenced_blob_hashes()
        for entry in rec.redo_stack:
            live |= entry.document.referenced_blob_hashes()
        cp_dir = rec.doc_dir / "checkpoints"
        if cp_dir.is_dir():
            for p in cp_dir.glob("*.json"):
                try:
                    cp = CheckpointRecord.model_validate(orjson.loads(p.read_bytes()))
                    live |= cp.document.referenced_blob_hashes()
                except Exception as exc:
                    logger.warning("Failed to read checkpoint %s during GC: %s", p, exc)
        return live

    async def gc_document(self, image_id: str) -> int:
        """Race-free blob garbage collection acquiring both worker_lock and document lock."""
        async with self.worker_lock:
            rec = self.get_record(image_id)
            async with rec.lock:
                live = self._compute_live_hashes(rec)
                return rec.blobs.gc(live)

    async def delete_document(self, image_id: str) -> dict[str, Any]:
        """Race-free document deletion acquiring both worker_lock and document lock."""
        async with self.worker_lock:
            rec = self.get_record(image_id)
            async with rec.lock:
                del self._records[image_id]
                shutil.rmtree(rec.doc_dir, ignore_errors=False)
                self._notify_change(image_id, "delete")
                return {"deleted": image_id}
