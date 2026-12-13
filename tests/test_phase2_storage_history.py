"""Phase 2 tests: Content-addressed storage, persistence, history, GC, and path guardrails."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pix_mcp.model import CelPlacement, Frame
from pix_mcp.storage import (
    DocumentBlobStore,
    DocumentStore,
    ServerConfig,
    hash_mask,
    hash_rgba,
    safe_checkpoint_path,
    safe_doc_dir,
    validate_io_path,
)


def _solid_rgba(h: int, w: int, rgba: tuple[int, int, int, int]) -> np.ndarray:
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[..., :] = rgba
    return arr


def test_domain_separated_hashing_never_collides() -> None:
    """Identical byte payloads with different shape or mode MUST produce distinct hashes."""
    raw = np.arange(16 * 4, dtype=np.uint8)

    rgba_4x4 = raw.reshape(4, 4, 4)
    rgba_2x8 = raw.reshape(2, 8, 4)
    rgba_8x2 = raw.reshape(8, 2, 4)
    l8_4x16 = raw.reshape(4, 16)
    l8_8x8 = raw.reshape(8, 8)
    l8_16x4 = raw.reshape(16, 4)

    # All six arrays have the exact same raw bytes
    assert rgba_4x4.tobytes() == rgba_2x8.tobytes() == l8_4x16.tobytes() == l8_8x8.tobytes()

    hashes = {
        hash_rgba(rgba_4x4),
        hash_rgba(rgba_2x8),
        hash_rgba(rgba_8x2),
        hash_mask(l8_4x16),
        hash_mask(l8_8x8),
        hash_mask(l8_16x4),
    }
    assert len(hashes) == 6


def test_blob_store_cache_tiers_and_readonly(tmp_path: Path) -> None:
    """Hot cache -> cold zlib cache -> disk reload all return identical read-only arrays."""
    store = DocumentBlobStore(tmp_path / "blobs", hot_cache_limit=2, cold_cache_limit=2)
    arrays = [_solid_rgba(8, 8, (i * 40, i * 20, 100, 255)) for i in range(6)]
    hashes = [store.put_rgba(a) for a in arrays]

    # Force cache eviction & verify every blob reloads cleanly from hot/cold/disk
    for expected, h in zip(arrays, hashes):
        got = store.get_rgba(h)
        assert not got.flags.writeable
        np.testing.assert_array_equal(got, expected)

    # Mask round-trip
    mask = np.arange(64, dtype=np.uint8).reshape(8, 8)
    mh = store.put_mask(mask)
    got_mask = store.get_mask(mh)
    assert not got_mask.flags.writeable
    np.testing.assert_array_equal(got_mask, mask)


async def test_atomic_reload_fidelity_and_structural_sharing(tmp_path: Path) -> None:
    """Manifest, blobs, masks, linked cels, and checkpoints survive full restart with sharing."""
    cfg = ServerConfig(storage_dir=tmp_path / "store")
    store = DocumentStore(cfg)
    rec = store.create_document(name="Hero Walk", width=16, height=16)
    assert rec.doc.id == "hero_walk"

    # Paint pixels and add a second frame linked to the SAME cel_id
    painted = _solid_rgba(16, 16, (255, 80, 40, 255))
    mask = np.full((16, 16), 200, dtype=np.uint8)
    p_hash = rec.blobs.put_rgba(painted)
    m_hash = rec.blobs.put_mask(mask)

    updated = rec.doc.clone()
    layer_id = updated.layers[0].id
    frame0_id = updated.frames[0].id
    cel_id = updated.get_cel(layer_id, frame0_id).cel_id  # type: ignore[union-attr]
    updated.cel_contents[cel_id] = p_hash
    updated.layers[0].mask_hash = m_hash

    frame1 = Frame(id="frm_1", duration_ms=150)
    updated.frames.append(frame1)
    updated.set_cel(layer_id, frame1.id, CelPlacement(cel_id=cel_id, offset_x=2, offset_y=-1))
    store.commit_mutation(rec, updated, label="paint-and-link")

    # Save checkpoint: should NOT duplicate any blob files on disk
    blobs_before_cp = rec.blobs.list_disk_hashes()
    await store.save_checkpoint("hero_walk", "base_pose", note="Initial walk frame")
    blobs_after_cp = rec.blobs.list_disk_hashes()
    assert blobs_after_cp == blobs_before_cp
    # Only 3 blobs total: initial empty, painted RGBA, and mask (NOT duplicated per frame or checkpoint)
    assert len(blobs_after_cp) == 3

    # Restart simulation: brand new DocumentStore auto-discovers from disk
    store2 = DocumentStore(cfg)
    loaded = store2.load_existing()
    assert loaded == ["hero_walk"]
    rec2 = store2.get_record("hero_walk")
    assert rec2.doc == rec.doc
    np.testing.assert_array_equal(rec2.blobs.get_rgba(p_hash), painted)
    np.testing.assert_array_equal(rec2.blobs.get_mask(m_hash), mask)
    cps = store2.list_checkpoints("hero_walk")
    assert len(cps) == 1 and cps[0]["name"] == "base_pose" and cps[0]["note"] == "Initial walk frame"


async def test_restore_checkpoint_is_undoable_and_undo_redo_branching(tmp_path: Path) -> None:
    """restore-checkpoint pushes pre-restore state onto Undo; editing after undo clears Redo."""
    cfg = ServerConfig(storage_dir=tmp_path / "store", undo_depth=5)
    store = DocumentStore(cfg)
    rec = store.create_document(name="Sprite", width=8, height=8)
    lid = rec.doc.layers[0].id
    fid = rec.doc.frames[0].id
    cid = rec.doc.get_cel(lid, fid).cel_id  # type: ignore[union-attr]

    def paint_and_commit(rgba: tuple[int, int, int, int], label: str) -> str:
        arr = _solid_rgba(8, 8, rgba)
        h = rec.blobs.put_rgba(arr)
        nxt = rec.doc.clone()
        nxt.cel_contents[cid] = h
        store.commit_mutation(rec, nxt, label=label)
        return h

    h_red = paint_and_commit((255, 0, 0, 255), "red")
    await store.save_checkpoint(rec.doc.id, "v1_red")

    h_green = paint_and_commit((0, 255, 0, 255), "green")
    h_blue = paint_and_commit((0, 0, 255, 255), "blue")
    assert rec.doc.cel_contents[cid] == h_blue

    # Restore v1_red: current becomes red, and Undo MUST bring us back to blue!
    res = await store.restore_checkpoint(rec.doc.id, "v1_red")
    assert rec.doc.cel_contents[cid] == h_red
    assert res["undo_remaining"] == 4

    await store.undo(rec.doc.id, steps=1)
    assert rec.doc.cel_contents[cid] == h_blue

    # Undo one more step to green, then branch with yellow -> redo stack MUST clear
    await store.undo(rec.doc.id, steps=1)
    assert rec.doc.cel_contents[cid] == h_green
    assert len(rec.redo_stack) == 2

    h_yellow = paint_and_commit((255, 255, 0, 255), "yellow")
    assert rec.doc.cel_contents[cid] == h_yellow
    assert len(rec.redo_stack) == 0

    redo_res = await store.redo(rec.doc.id, steps=1)
    assert redo_res["steps_redone"] == 0
    assert rec.doc.cel_contents[cid] == h_yellow


async def test_race_free_gc_preserves_live_undo_redo_and_checkpoints(tmp_path: Path) -> None:
    """GC removes unreferenced blobs while preserving current, Undo, Redo, and checkpoint blobs."""
    cfg = ServerConfig(storage_dir=tmp_path / "store")
    store = DocumentStore(cfg)
    rec = store.create_document(name="GC Test", width=8, height=8)
    lid = rec.doc.layers[0].id
    fid = rec.doc.frames[0].id
    cid = rec.doc.get_cel(lid, fid).cel_id  # type: ignore[union-attr]

    def set_color(rgba: tuple[int, int, int, int], label: str) -> str:
        h = rec.blobs.put_rgba(_solid_rgba(8, 8, rgba))
        nxt = rec.doc.clone()
        nxt.cel_contents[cid] = h
        store.commit_mutation(rec, nxt, label=label)
        return h

    h_cp = set_color((10, 20, 30, 255), "cp")
    await store.save_checkpoint(rec.doc.id, "saved_cp")

    h_undo = set_color((40, 50, 60, 255), "undo_target")
    h_curr = set_color((70, 80, 90, 255), "curr")
    h_redo = set_color((100, 110, 120, 255), "redo_target")
    await store.undo(rec.doc.id, steps=1)  # curr is now h_curr; h_redo is in redo_stack

    # Write an orphan blob directly into blobs store (unreferenced by anything)
    h_orphan = rec.blobs.put_rgba(_solid_rgba(8, 8, (250, 250, 250, 255)))
    assert rec.blobs.blob_path(h_orphan).is_file()

    removed = await store.gc_document(rec.doc.id)
    assert removed == 1
    assert not rec.blobs.blob_path(h_orphan).is_file()
    # Every live/undo/redo/checkpoint blob must still exist!
    for live_h in (h_cp, h_undo, h_curr, h_redo):
        assert rec.blobs.blob_path(live_h).is_file()

    # Simulate restart (in-memory Undo/Redo gone, only current + checkpoint live)
    store2 = DocumentStore(cfg)
    store2.load_existing()
    removed2 = await store2.gc_document(rec.doc.id)
    # Initial empty + h_undo + h_redo are no longer live, so all 3 get collected!
    assert removed2 == 3
    rec2 = store2.get_record(rec.doc.id)
    assert rec2.blobs.blob_path(h_cp).is_file()
    assert rec2.blobs.blob_path(h_curr).is_file()
    assert not rec2.blobs.blob_path(h_undo).is_file()
    assert not rec2.blobs.blob_path(h_redo).is_file()


async def test_path_traversal_symlink_escape_and_delete(tmp_path: Path) -> None:
    """Reject traversal, symlink escapes outside allowed_io_dirs, and verify delete_document."""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    secret = outside / "secret.png"
    secret.write_bytes(b"secret")

    # Legitimate file inside allowed
    ok_file = allowed / "ok.png"
    ok_file.write_bytes(b"ok")
    assert validate_io_path(ok_file, [allowed], must_exist=True) == ok_file.resolve()

    # Direct traversal outside allowed
    with pytest.raises(PermissionError):
        validate_io_path(allowed / ".." / "outside" / "secret.png", [allowed])

    # Symlink inside allowed pointing outside allowed MUST be rejected
    evil_link = allowed / "evil.png"
    evil_link.symlink_to(secret)
    with pytest.raises(PermissionError):
        validate_io_path(evil_link, [allowed], must_exist=True)

    # Symlink directory inside allowed pointing outside allowed MUST be rejected for writes too
    evil_dir_link = allowed / "escape_dir"
    evil_dir_link.symlink_to(outside)
    with pytest.raises(PermissionError):
        validate_io_path(evil_dir_link / "new_export.png", [allowed], must_exist=False)

    # NUL byte rejected
    with pytest.raises(ValueError):
        validate_io_path("foo\x00bar.png", [allowed])

    # safe_doc_dir & safe_checkpoint_path reject traversal
    for bad in ("../etc", "a/b", "..", "x\\y", "foo:bar"):
        with pytest.raises(ValueError):
            safe_doc_dir(tmp_path / "store", bad)
        with pytest.raises(ValueError):
            safe_checkpoint_path(tmp_path / "store" / "doc", bad)

    # delete_document removes both memory record and disk directory
    store = DocumentStore(ServerConfig(storage_dir=tmp_path / "store"))
    rec = store.create_document(name="Temp", width=4, height=4)
    doc_dir = rec.doc_dir
    assert doc_dir.is_dir()
    await store.delete_document(rec.doc.id)
    assert not doc_dir.exists()
    assert store.list_ids() == []
