"""Phase 4 tests: Linked cels, palettes, animated GIF/WebP/APNG, indexed PNG, and spritesheets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import orjson
import pytest
from PIL import Image

from pix_mcp.assets import get_palette_preset
from pix_mcp.engine import composite_frame
from pix_mcp.io import export_document, import_image_file, resolve_frame_sequence
from pix_mcp.runner import WorkerManager
from pix_mcp.storage import DocumentStore, ServerConfig


@pytest.fixture
async def io_env(tmp_path: Path):
    io_dir = tmp_path / "io"
    io_dir.mkdir()
    cfg = ServerConfig(
        storage_dir=tmp_path / "store",
        allowed_io_dirs=[io_dir],
    )
    store = DocumentStore(cfg)
    worker = WorkerManager(cfg)
    await worker.ensure_started()
    try:
        yield store, worker, io_dir
    finally:
        await worker.shutdown()


async def test_linked_cel_propagates_pixels_keeps_independent_offsets_until_unlink(io_env) -> None:
    store, worker, _ = io_env
    rec = store.create_document(name="Tween", width=12, height=12)

    # Frame 0 draws a red pixel at (2, 2); Frame 1 links to Frame 0 with offset (4, 3) & opacity 0.5
    res1 = await worker.execute_script(
        store,
        code="""\
lyr = doc.layer()
lyr.array[2, 2] = (255, 0, 0, 255)
doc.add_frame(duplicate_from=0, link_layers=[lyr])
doc.frame = 1
lyr.offset = (4, 3)
lyr.cel_opacity = 0.5
""",
        image_id=rec.doc.id,
    )
    assert res1.status == "ok"

    # Now edit Frame 0 pixel from red to cyan -> Frame 1 MUST reflect cyan at (6, 5) with alpha ~128!
    res2 = await worker.execute_script(
        store,
        code="""\
doc.frame = 0
doc.layer().array[2, 2] = (0, 255, 255, 255)
""",
        image_id=rec.doc.id,
    )
    assert res2.status == "ok"

    f0 = composite_frame(rec.doc, 0, rec.blobs)
    f1 = composite_frame(rec.doc, 1, rec.blobs)
    np.testing.assert_array_equal(f0[2, 2], [0, 255, 255, 255])
    np.testing.assert_array_equal(f1[2, 2], [0, 0, 0, 0])
    np.testing.assert_array_equal(f1[5, 6], [0, 255, 255, 128])

    # Unlink Frame 1, repaint Frame 1 green -> Frame 0 MUST stay cyan!
    res3 = await worker.execute_script(
        store,
        code="""\
lyr = doc.layer()
doc.unlink_cel(lyr, frame=1)
doc.frame = 1
lyr.array[2, 2] = (0, 255, 0, 255)
""",
        image_id=rec.doc.id,
    )
    assert res3.status == "ok"
    f0_after = composite_frame(rec.doc, 0, rec.blobs)
    f1_after = composite_frame(rec.doc, 1, rec.blobs)
    np.testing.assert_array_equal(f0_after[2, 2], [0, 255, 255, 255])
    np.testing.assert_array_equal(f1_after[5, 6], [0, 255, 0, 128])


async def test_animated_gif_disposal2_transparency_and_webp_apng_roundtrip(io_env) -> None:
    store, worker, io_dir = io_env
    rec = store.create_document(name="Bounce", width=16, height=16)

    # 3 frames with distinct durations, moving opaque & semi-transparent pixels on transparent canvas
    res = await worker.execute_script(
        store,
        code="""\
doc.update_frame(0, 80)
doc.add_frame(duration_ms=140)
doc.add_frame(duration_ms=200)
lyr = doc.layer()

doc.frame = 0
lyr.array[2:5, 2:5] = (255, 0, 0, 255)
lyr.array[12, 2] = (255, 255, 0, 128)  # 8-bit translucent for WebP/APNG check

doc.frame = 1
lyr.array[2:5, 7:10] = (0, 255, 0, 255)

doc.frame = 2
lyr.array[2:5, 11:14] = (0, 0, 255, 255)
""",
        image_id=rec.doc.id,
    )
    assert res.status == "ok"

    # 1. Animated GIF round-trip (must preserve disposal=2 transparency with ZERO ghosting!)
    gif_path = io_dir / "bounce.gif"
    gif_info = export_document(
        rec.doc, rec.blobs, gif_path, allowed_io_dirs=[io_dir], format="gif"
    )
    assert gif_info["disposal"] == 2
    assert gif_info["frame_count"] == 3
    assert gif_info["has_transparency"] is True

    imp_gif = await import_image_file(store, gif_path, name="Bounce GIF Import")
    assert imp_gif["frame_count"] == 3
    assert imp_gif["durations_ms"] == [80, 140, 200]
    gif_rec = store.get_record(imp_gif["image_id"])

    g0 = composite_frame(gif_rec.doc, 0, gif_rec.blobs)
    g1 = composite_frame(gif_rec.doc, 1, gif_rec.blobs)
    g2 = composite_frame(gif_rec.doc, 2, gif_rec.blobs)
    np.testing.assert_array_equal(g0[3, 3], [255, 0, 0, 255])
    # Frame 1 MUST have alpha==0 at (3, 3) (proving disposal=2 cleared frame 0!)
    np.testing.assert_array_equal(g1[3, 3], [0, 0, 0, 0])
    np.testing.assert_array_equal(g1[3, 8], [0, 255, 0, 255])
    # Frame 2 MUST have alpha==0 at both (3, 3) and (3, 8)
    np.testing.assert_array_equal(g2[3, 3], [0, 0, 0, 0])
    np.testing.assert_array_equal(g2[3, 8], [0, 0, 0, 0])
    np.testing.assert_array_equal(g2[3, 12], [0, 0, 255, 255])

    # 2. Animated WebP lossless round-trip (preserves full 8-bit alpha & exact durations)
    webp_path = io_dir / "bounce.webp"
    export_document(rec.doc, rec.blobs, webp_path, allowed_io_dirs=[io_dir], format="webp")
    imp_webp = await import_image_file(store, webp_path, name="Bounce WebP Import")
    assert imp_webp["frame_count"] == 3
    assert imp_webp["durations_ms"] == [80, 140, 200]
    webp_rec = store.get_record(imp_webp["image_id"])
    w0 = composite_frame(webp_rec.doc, 0, webp_rec.blobs)
    np.testing.assert_array_equal(w0[12, 2], [255, 255, 0, 128])
    w1 = composite_frame(webp_rec.doc, 1, webp_rec.blobs)
    np.testing.assert_array_equal(w1[3, 3], [0, 0, 0, 0])

    # 3. Animated APNG round-trip (preserves full 8-bit alpha & exact durations)
    apng_path = io_dir / "bounce.apng"
    export_document(rec.doc, rec.blobs, apng_path, allowed_io_dirs=[io_dir], format="apng")
    imp_apng = await import_image_file(store, apng_path, name="Bounce APNG Import")
    assert imp_apng["frame_count"] == 3
    assert imp_apng["durations_ms"] == [80, 140, 200]
    apng_rec = store.get_record(imp_apng["image_id"])
    a0 = composite_frame(apng_rec.doc, 0, apng_rec.blobs)
    np.testing.assert_array_equal(a0[12, 2], [255, 255, 0, 128])


async def test_exact_indexed_png_export_and_layer_import(io_env) -> None:
    store, worker, io_dir = io_env
    pico = get_palette_preset("pico8")
    rec = store.create_document(name="Indexed", width=8, height=8, palette=pico)

    await worker.execute_script(
        store,
        code="""\
lyr = doc.layer()
lyr.array[1, 1] = pix.color("red")       # pico8 index 8 -> (255, 0, 77, 255)
lyr.array[2, 2] = pix.color("blue")      # pico8 index 12 -> (41, 173, 255, 255)
lyr.array[3, 3] = pix.color("yellow")    # pico8 index 10 -> (255, 236, 39, 255)
""",
        image_id=rec.doc.id,
    )

    out_png = io_dir / "indexed.png"
    info = export_document(
        rec.doc, rec.blobs, out_png, allowed_io_dirs=[io_dir], format="png", indexed=True
    )
    assert info["indexed"] is True

    with Image.open(out_png) as pil:
        assert pil.mode == "P"
        rgba = np.asarray(pil.convert("RGBA"), dtype=np.uint8)
        np.testing.assert_array_equal(rgba[0, 0], [0, 0, 0, 0])
        np.testing.assert_array_equal(rgba[1, 1], [255, 0, 77, 255])
        np.testing.assert_array_equal(rgba[2, 2], [41, 173, 255, 255])
        np.testing.assert_array_equal(rgba[3, 3], [255, 236, 39, 255])

    # Import PNG back into an existing document as a new layer
    imp_res = await import_image_file(
        store, out_png, image_id=rec.doc.id, layer_name="Imported Layer", frame=0
    )
    assert imp_res["created"] is False
    assert imp_res["layer_name"] == "Imported Layer"
    assert len(rec.doc.layers) == 2


async def test_packed_spritesheet_json_rects_match_non_empty_pixels(io_env) -> None:
    store, worker, io_dir = io_env
    rec = store.create_document(name="Hero", width=24, height=24)

    await worker.execute_script(
        store,
        code="""\
doc.update_frame(0, 100)
doc.add_frame(duration_ms=120)
doc.add_frame(duration_ms=150)
lyr = doc.layer()

doc.frame = 0
lyr.array[4:10, 2:8] = (255, 0, 0, 255)     # 6x6 at (x=2, y=4)

doc.frame = 1
lyr.array[10:20, 12:17] = (0, 255, 0, 255)  # 5x10 at (x=12, y=10)

doc.frame = 2
lyr.array[1:4, 15:23] = (0, 0, 255, 255)    # 8x3 at (x=15, y=1)

doc.set_tag("walk", 0, 2, direction="ping_pong")
doc.set_slice("body", 2, 4, 10, 12, nine_slice=(1, 1, 1, 1), pivot=(5, 11))
""",
        image_id=rec.doc.id,
    )

    # Verify ping_pong tag expansion
    assert resolve_frame_sequence(rec.doc, tag="walk") == [0, 1, 2, 1]

    sheet_png = io_dir / "hero_sheet.png"
    res = export_document(
        rec.doc,
        rec.blobs,
        sheet_png,
        allowed_io_dirs=[io_dir],
        format="spritesheet",
        layout="packed",
        padding=2,
        metadata_json=True,
    )
    assert res["layout"] == "packed"
    meta_path = Path(res["metadata_path"])
    assert meta_path.is_file()

    sheet_arr = np.asarray(Image.open(sheet_png).convert("RGBA"), dtype=np.uint8)
    meta = orjson.loads(meta_path.read_bytes())

    assert meta["meta"]["size"] == {"w": sheet_arr.shape[1], "h": sheet_arr.shape[0]}
    assert meta["meta"]["frameTags"] == [
        {"name": "walk", "from": 0, "to": 2, "direction": "ping_pong"}
    ]
    assert len(meta["meta"]["slices"]) == 1
    assert meta["meta"]["slices"][0]["name"] == "body"

    # Every packed rect in JSON MUST pixel-for-pixel match the actual non-empty trimmed frame!
    for fidx in range(3):
        orig = composite_frame(rec.doc, fidx, rec.blobs)
        fmeta = meta["frames"][f"hero_{fidx}.png"]
        fr = fmeta["frame"]
        ss = fmeta["spriteSourceSize"]
        assert fmeta["trimmed"] is True

        expected_crop = orig[ss["y"] : ss["y"] + ss["h"], ss["x"] : ss["x"] + ss["w"]]
        actual_crop = sheet_arr[fr["y"] : fr["y"] + fr["h"], fr["x"] : fr["x"] + fr["w"]]
        np.testing.assert_array_equal(actual_crop, expected_crop)
        # Confirm it is tightly trimmed (non-empty edges)
        assert np.any(actual_crop[0, :, 3] > 0)
        assert np.any(actual_crop[-1, :, 3] > 0)
        assert np.any(actual_crop[:, 0, 3] > 0)
        assert np.any(actual_crop[:, -1, 3] > 0)

    # Also test layers export
    layers_dir = io_dir / "exported_layers"
    l_res = export_document(
        rec.doc, rec.blobs, layers_dir, allowed_io_dirs=[io_dir], format="layers"
    )
    assert l_res["count"] == 1
    assert Path(l_res["files"][0]).is_file()
