"""Stage 5 tests: Native .aseprite/.psd round-trip interop and tileset/autotile tooling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pix_mcp.engine import DictBlobResolver, composite_frame
from pix_mcp.io import export_document, import_image_file
from pix_mcp.model import Document, PaletteEntry
from pix_mcp.ops import OpsNamespace
from pix_mcp.sdk import DocumentHandle, ReadOnlyDiskBlobStore, StagedDocument
from pix_mcp.storage import DocumentStore, ServerConfig, hash_rgba


def _make_doc(width: int = 32, height: int = 32) -> tuple[DocumentHandle, StagedDocument]:
    empty = np.zeros((height, width, 4), dtype=np.uint8)
    eh = hash_rgba(empty)
    store = ReadOnlyDiskBlobStore(None)
    store.put_memory_rgba(eh, empty)
    doc = Document.create_default(
        doc_id="interop_test", name="Interop", width=width, height=height, empty_blob_hash=eh
    )
    staged = StagedDocument(doc, store, is_new_document=True)
    return DocumentHandle(staged), staged


@pytest.mark.asyncio
async def test_aseprite_full_roundtrip_layers_groups_linked_cels_tags_slices_palette(
    tmp_path: Path,
) -> None:
    cfg = ServerConfig(storage_dir=tmp_path / "store", allowed_io_dirs=[tmp_path])
    store = DocumentStore(cfg)

    doc, staged = _make_doc(32, 32)
    doc.set_tile_size(16, 16)
    doc.set_palette(
        colors=[
            PaletteEntry(rgba=(20, 20, 30, 255), name="Ink"),
            PaletteEntry(rgba=(230, 70, 50, 255), name="Crimson"),
            PaletteEntry(rgba=(60, 180, 240, 255), name="Sky"),
        ]
    )
    base = doc.layer(0)
    base.name = "Body"
    base.array[8:20, 8:20] = (230, 70, 50, 255)

    grp = doc.add_layer("FX", kind="group")
    glow = doc.add_layer("Glow", parent=grp, blend_mode="screen", opacity=0.75)
    glow.array[10:18, 10:18] = (60, 180, 240, 255)

    ref = doc.add_layer("SketchRef", kind="reference")
    ref.array[0:4, 0:4] = (20, 20, 30, 255)

    doc.add_frame(duration_ms=120, duplicate_from=0)
    doc.add_frame(duration_ms=80, duplicate_from=0)
    # Linked cel animation with offset shift across frames 0..2
    doc.tween_offset(base, 0, 2, (0, 0), (6, -4), link_source_cel=True)

    doc.set_tag("walk", 0, 2, direction="ping_pong")
    doc.set_slice("btn", 4, 4, 24, 16, nine_slice=(3, 2, 3, 2), pivot=(12, 8))

    committed = staged.commit()
    resolver = DictBlobResolver(committed.new_rgba_blobs, committed.new_mask_blobs)

    ase_path = tmp_path / "hero.aseprite"
    exp = export_document(
        committed.doc, resolver, ase_path, allowed_io_dirs=[tmp_path], format="aseprite"
    )
    assert exp["format"] == "aseprite"
    assert exp["frame_count"] == 3
    assert exp["tag_count"] == 1
    assert exp["slice_count"] == 1

    # Import back through import_image_file
    imp = await import_image_file(store, ase_path)
    assert imp["format"] == "aseprite"
    assert imp["frame_count"] == 3
    assert imp["tag_count"] == 1
    assert imp["slice_count"] == 1

    rec = store.get_record(imp["image_id"])
    reloaded = rec.doc
    assert [f.duration_ms for f in reloaded.frames] == [100, 120, 80]
    assert reloaded.tags[0].name == "walk" and reloaded.tags[0].direction == "ping_pong"
    assert reloaded.slices[0].name == "btn"
    assert reloaded.slices[0].nine_slice == (3, 2, 3, 2)
    assert reloaded.slices[0].pivot == (12, 8)
    assert len(reloaded.palette) == 3 and reloaded.palette[1].name == "Crimson"

    # Hierarchy & layer flags preserved
    fx_grp = reloaded.find_layer("FX")
    glow_l = reloaded.find_layer("Glow")
    ref_l = reloaded.find_layer("SketchRef")
    assert fx_grp.kind == "group"
    assert glow_l.parent_id == fx_grp.id
    assert glow_l.blend_mode == "screen"
    assert abs(glow_l.opacity - 0.75) < 0.01
    assert ref_l.kind == "reference"

    # Linked cels on Body remained linked across all 3 frames!
    body_l = reloaded.find_layer("Body")
    body_cel_ids = {reloaded.get_cel(body_l.id, f.id).cel_id for f in reloaded.frames}  # type: ignore[union-attr]
    assert len(body_cel_ids) == 1

    # Pixel-for-pixel composite match across every single frame!
    for fidx in range(3):
        orig_comp = composite_frame(committed.doc, fidx, resolver)
        new_comp = composite_frame(reloaded, fidx, rec.blobs)
        assert np.array_equal(orig_comp, new_comp), f"Mismatch on frame {fidx}"


@pytest.mark.asyncio
async def test_psd_full_roundtrip_and_pillow_compatibility(tmp_path: Path) -> None:
    cfg = ServerConfig(storage_dir=tmp_path / "store", allowed_io_dirs=[tmp_path])
    store = DocumentStore(cfg)

    doc, staged = _make_doc(48, 36)
    base = doc.layer(0)
    base.name = "Base"
    base.array[6:30, 8:40] = (200, 120, 60, 255)
    base.alpha_lock = True

    clip = doc.add_layer("ハイライト ✨", blend_mode="multiply", opacity=0.8, clip_to_below=True)
    clip.array[12:24, 12:36] = (100, 180, 240, 255)

    grp = doc.add_layer("Details", kind="group", passthrough=False)
    dot = doc.add_layer("Dot", parent=grp, blend_mode="screen")
    dot.array[14:22, 18:26] = (255, 255, 100, 255)

    hidden = doc.add_layer("HiddenGuide", visible=False)
    hidden.array[0:6, 0:6] = (255, 0, 255, 255)

    committed = staged.commit()
    resolver = DictBlobResolver(committed.new_rgba_blobs, committed.new_mask_blobs)

    psd_path = tmp_path / "artwork.psd"
    exp = export_document(
        committed.doc, resolver, psd_path, allowed_io_dirs=[tmp_path], format="psd"
    )
    assert exp["format"] == "psd"
    assert psd_path.is_file()

    # Third-party Pillow PSD parser opens our PSD Merged Image Data cleanly!
    orig_comp = composite_frame(committed.doc, 0, resolver)
    with Image.open(psd_path) as pil_psd:
        assert pil_psd.size == (48, 36)
        pil_rgba = np.asarray(pil_psd.convert("RGBA"), dtype=np.uint8)
        assert np.array_equal(pil_rgba[18, 22], orig_comp[18, 22])

    # Import back into pix-mcp preserving all layers, groups, clipping, unicode name, blend modes!
    imp = await import_image_file(store, psd_path)
    assert imp["format"] == "psd"
    rec = store.get_record(imp["image_id"])
    reloaded = rec.doc

    r_base = reloaded.find_layer("Base")
    r_clip = reloaded.find_layer("ハイライト ✨")
    r_grp = reloaded.find_layer("Details")
    r_dot = reloaded.find_layer("Dot")
    r_hidden = reloaded.find_layer("HiddenGuide")

    assert r_base.alpha_lock is True
    assert r_clip.clip_to_below is True
    assert r_clip.blend_mode == "multiply"
    assert abs(r_clip.opacity - 0.8) < 0.01
    assert r_grp.kind == "group" and r_grp.passthrough is False
    assert r_dot.parent_id == r_grp.id and r_dot.blend_mode == "screen"
    assert r_hidden.visible is False

    new_comp = composite_frame(reloaded, 0, rec.blobs)
    # Allow ±1 rounding from 8-bit opacity byte quantization (0.8 * 255 = 204 exact here!)
    assert np.max(np.abs(orig_comp.astype(np.int16) - new_comp.astype(np.int16))) <= 1


def test_tileset_slice_assemble_seams_and_autotile_preview() -> None:
    ops = OpsNamespace()

    # Build 16 distinct 8x8 tiles (solid color encoded by tile index)
    tiles: list[np.ndarray] = []
    for i in range(16):
        t = np.zeros((8, 8, 4), dtype=np.uint8)
        t[:] = (16 * i, 255 - 12 * i, 80 + 8 * i, 255)
        tiles.append(t)

    atlas = ops.assemble_tileset(tiles, cols=4, padding=2, margin=1)
    assert atlas.shape == (1 * 2 + 4 * 8 + 3 * 2, 1 * 2 + 4 * 8 + 3 * 2, 4)

    sliced = ops.slice_tileset(atlas, 8, 8, margin=1, spacing=2)
    assert len(sliced) == 16
    for a, b in zip(tiles, sliced):
        assert np.array_equal(a, b)

    # Seam validation: solid tiles are self-seamless; mismatched edge tile is flagged
    ok_report = ops.validate_tileset_seams(tiles[:4])
    assert ok_report["all_seamless"] is True and ok_report["max_delta"] == 0.0

    bad_tile = tiles[0].copy()
    bad_tile[:, -1] = (255, 255, 255, 255)  # hard white right edge vs dark left edge
    bad_report = ops.validate_tileset_seams([bad_tile])
    assert bad_report["all_seamless"] is False
    assert len(bad_report["flagged_seams"]) == 1
    assert bad_report["flagged_seams"][0]["edge_a"] == "right"

    # 4-bit autotile bitmask preview (N=1, E=2, S=4, W=8)
    terrain = [
        [1, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ]
    preview = ops.preview_autotile_map(tiles, terrain, mode="bitmask4")
    assert preview.shape == (24, 24, 4)
    # (0,0) has E+S -> mask 2+4 = 6 -> tiles[6]
    assert np.array_equal(preview[0:8, 0:8], tiles[6])
    # (1,1) has N+E+S+W -> mask 15 -> tiles[15]
    assert np.array_equal(preview[8:16, 8:16], tiles[15])
    # (0,2) is empty -> transparent
    assert preview[0, 16, 3] == 0
