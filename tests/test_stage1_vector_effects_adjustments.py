"""Stage 1 tests: VectorLayer, .svg/.ico export, SVG import, measure_text, LayerEffects, AdjustmentLayer, and resize writability bugfix."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import orjson
import pytest
from PIL import Image

from pix_mcp.engine import DictBlobResolver, premul_resize, render_svg_to_rgba
from pix_mcp.io import export_document, import_image_file
from pix_mcp.model import Document
from pix_mcp.ops import OpsNamespace, draw_text, measure_text
from pix_mcp.sdk import DocumentHandle, ReadOnlyDiskBlobStore, StagedDocument
from pix_mcp.storage import DocumentStore, ServerConfig, hash_rgba


def _make_doc_handle(width: int = 64, height: int = 64) -> tuple[DocumentHandle, StagedDocument]:
    empty = np.zeros((height, width, 4), dtype=np.uint8)
    eh = hash_rgba(empty)
    store = ReadOnlyDiskBlobStore(None)
    store.put_memory_rgba(eh, empty)
    doc = Document.create_default(
        doc_id="stage1_test", name="Stage 1", width=width, height=height, empty_blob_hash=eh
    )
    staged = StagedDocument(doc, store, is_new_document=True)
    return DocumentHandle(staged), staged


def test_premul_resize_nearest_and_canvas_resize_are_writable() -> None:
    """Regression test: Pillow 13 + NumPy 2 nearest resize must return writable buffers."""
    src = np.zeros((16, 16, 4), dtype=np.uint8)
    src[4:12, 4:12] = (255, 0, 0, 255)
    resized = premul_resize(src, 32, 32, resample="nearest")
    assert resized.flags.writeable
    resized[0, 0] = (0, 255, 0, 255)

    doc, _ = _make_doc_handle(16, 16)
    doc.layer(0).array[4:12, 4:12] = (255, 0, 0, 255)
    doc.resize_canvas(32, 32, resample="nearest")
    arr = doc.layer(0).array
    assert arr.flags.writeable
    arr[0, 0] = (10, 20, 30, 255)
    assert tuple(doc.layer(0).array[0, 0]) == (10, 20, 30, 255)

    doc.crop(0, 0, 24, 24)
    assert doc.layer(0).array.flags.writeable
    doc.layer(0).array[1, 1] = (40, 50, 60, 255)


def test_backwards_compatible_v1_manifest_loading() -> None:
    """Existing persisted manifests lacking `effects` and `material_role` must still validate."""
    legacy_payload = {
        "schema_version": 1,
        "id": "legacy_doc",
        "name": "Legacy",
        "width": 16,
        "height": 16,
        "layers": [
            {
                "id": "lyr_12345678",
                "name": "Layer 1",
                "kind": "raster",
                "visible": True,
                "opacity": 1.0,
                "blend_mode": "normal",
            }
        ],
        "frames": [{"id": "frm_12345678", "duration_ms": 100}],
        "cel_contents": {},
        "cels": {},
    }
    doc = Document.model_validate(legacy_payload)
    assert doc.layers[0].effects == []
    assert doc.layers[0].material_role == "none"


def test_vector_layer_render_resize_aspect_and_rasterize() -> None:
    doc, staged = _make_doc_handle(64, 64)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<circle cx="50" cy="50" r="40" fill="#ff3300"/>'
        "</svg>"
    )
    vec = doc.add_vector_layer("Logo", svg)
    assert vec.kind == "vector"

    comp = doc.composite()
    assert comp.shape == (64, 64, 4)
    # Center of circle is solid red-orange
    assert comp[32, 32, 0] > 240 and comp[32, 32, 3] == 255
    # Corner is transparent
    assert comp[0, 0, 3] == 0

    # Non-square viewBox (2:1) must still render cleanly into exact (64, 64, 4) canvas
    wide_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50">'
        '<rect width="100" height="50" fill="#0066ff"/>'
        "</svg>"
    )
    wide = doc.add_vector_layer("Banner", wide_svg)
    comp_wide = doc.composite()
    assert comp_wide.shape == (64, 64, 4)
    assert comp_wide[32, 32, 2] > 240
    # Top edge should be transparent because 2:1 is centered vertically (y=16..48)
    assert comp_wide[2, 32, 3] == 0
    doc.delete_layer(wide)

    # Offset shifts vector output
    vec.offset = (10, 0)
    shifted = doc.composite()
    assert shifted[32, 42, 0] > 240

    # Resize canvas crisply re-renders vector at new resolution
    vec.offset = (0, 0)
    doc.resize_canvas(256, 256, resample="lanczos")
    hi = doc.composite()
    assert hi.shape == (256, 256, 4)
    assert hi[128, 128, 0] > 240 and hi[128, 128, 3] == 255

    # Round-trip JSON serialization
    committed = staged.commit()
    reloaded = Document.model_validate(orjson.loads(orjson.dumps(committed.doc.model_dump(mode="json"))))
    assert reloaded.layers[1].kind == "vector"
    assert reloaded.layers[1].svg == svg

    # Rasterize converts in-place into RasterLayer preserving pixels
    with pytest.raises(TypeError, match="rasterize"):
        _ = vec.array
    vec.rasterize()
    assert vec.kind == "raster"
    assert vec.array.shape == (256, 256, 4)
    assert vec.array[128, 128, 0] > 240


@pytest.mark.asyncio
async def test_svg_and_ico_export_and_svg_import(tmp_path: Path) -> None:
    cfg = ServerConfig(storage_dir=tmp_path / "store", allowed_io_dirs=[tmp_path])
    store = DocumentStore(cfg)

    doc, staged = _make_doc_handle(128, 128)
    doc.layer(0).array[10:30, 10:30] = (0, 200, 80, 255)
    # Two vector layers with colliding gradient IDs `id="g1"`
    svg1 = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<defs><linearGradient id="g1"><stop offset="0%" stop-color="#ff0000"/>'
        '<stop offset="100%" stop-color="#ffff00"/></linearGradient></defs>'
        '<circle cx="50" cy="50" r="35" fill="url(#g1)"/></svg>'
    )
    svg2 = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<defs><linearGradient id="g1"><stop offset="0%" stop-color="#0000ff"/>'
        '<stop offset="100%" stop-color="#00ffff"/></linearGradient></defs>'
        '<rect x="60" y="60" width="30" height="30" fill="url(#g1)"/></svg>'
    )
    doc.add_vector_layer("CircleVec", svg1)
    doc.add_vector_layer("RectVec", svg2)

    committed = staged.commit()
    resolver = DictBlobResolver(committed.new_rgba_blobs, committed.new_mask_blobs)

    svg_path = tmp_path / "out.svg"
    res_svg = export_document(
        committed.doc, resolver, svg_path, allowed_io_dirs=[tmp_path], format="svg", scale=2
    )
    assert res_svg["vector_layers"] == 2
    assert res_svg["embedded_raster_layers"] == 1
    assert res_svg["width"] == 256 and res_svg["height"] == 256

    svg_text = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert root.attrib["width"] == "256"
    # Gradient IDs were uniquely prefixed so both gradients coexist
    assert svg_text.count('id="g1"') == 0
    assert svg_text.count("_g1") >= 4
    # Re-render exported SVG through resvg_py to ensure valid rendering
    rerendered = render_svg_to_rgba(svg_text, 128, 128)
    assert rerendered.shape == (128, 128, 4)
    assert np.any(rerendered[..., 3] > 0)

    # Export multi-resolution .ico
    ico_path = tmp_path / "icon.ico"
    res_ico = export_document(
        committed.doc, resolver, ico_path, allowed_io_dirs=[tmp_path], format="ico"
    )
    assert res_ico["sizes"] == [16, 32, 48, 64, 128, 256]
    with Image.open(ico_path) as ico_img:
        assert sorted(ico_img.info["sizes"]) == [
            (16, 16),
            (32, 32),
            (48, 48),
            (64, 64),
            (128, 128),
            (256, 256),
        ]

    # Import SVG as a new VectorLayer document
    imp = await import_image_file(store, svg_path)
    assert imp["created"] is True
    assert imp["layer_kind"] == "vector"
    assert imp["width"] == 256 and imp["height"] == 256
    rec = store.get_record(imp["image_id"])
    assert rec.doc.layers[0].kind == "vector"

    # Import SVG into existing document as a new VectorLayer
    imp2 = await import_image_file(store, svg_path, image_id=imp["image_id"], layer_name="OverlayVec")
    assert imp2["created"] is False
    assert imp2["layer_kind"] == "vector"
    assert len(store.get_record(imp["image_id"]).doc.layers) == 2


def test_measure_text_ttf_and_bitmap() -> None:
    ops = OpsNamespace()
    m1 = ops.measure_text("Hello", size=24)
    m2 = ops.measure_text("Hello", size=24, letter_spacing=4.0)
    assert m1["width"] > 0 and m1["height"] > 0
    assert m1["ink_width"] > 0 and m1["ink_height"] > 0
    assert m2["width"] > m1["width"] + 12.0  # 4 gaps * 4px spacing

    m_multi = measure_text("Line 1\nLine 2", size=20)
    assert len(m_multi["lines"]) == 2
    assert m_multi["height"] > m1["height"]

    m_empty = measure_text("", size=20)
    assert m_empty["width"] == 0.0 and m_empty["ink_width"] == 0.0

    # Bitmap font metrics
    mb = measure_text("ABC", font="8x8", scale=2)
    assert mb["width"] == pytest.approx((8 + 1) * 2 * 2 + 8 * 2)
    assert mb["height"] == pytest.approx(16.0)
    assert mb["ink_width"] > 0

    # draw_text with letter_spacing renders without error
    canvas = np.zeros((64, 256, 4), dtype=np.uint8)
    draw_text(canvas, "PIX", 10, 10, "#ffffff", size=24, letter_spacing=5.0)
    assert np.any(canvas[..., 3] > 0)


def test_non_destructive_layer_effects_and_clipping_interaction() -> None:
    doc, _ = _make_doc_handle(64, 64)
    base = doc.layer(0)
    base.array[20:44, 20:44] = (200, 40, 40, 255)

    # 1. Outside outline adds border around box without mutating cel pixels
    base.add_effect("outline", color="#00ff00", thickness=2, connectivity=4, position="outside")
    comp = doc.composite()
    assert tuple(comp[19, 30]) == (0, 255, 0, 255)  # outside outline
    assert tuple(comp[30, 30]) == (200, 40, 40, 255)  # interior intact
    assert base.array[19, 30, 3] == 0  # source pixels untouched

    # 2. Removing outline restores clean edges
    base.remove_effect("outline")
    assert doc.composite()[19, 30, 3] == 0

    # 3. Drop shadow + clipped shading layer: clipped layer must NOT paint onto drop shadow
    base.add_effect("drop_shadow", dx=8, dy=8, blur=0.0, color=(0, 0, 0, 200))
    shade = doc.add_layer("Shade", clip_to_below=True)
    shade.array[:] = (0, 0, 255, 255)
    comp_sh = doc.composite()
    # Inside base square -> painted blue by clipped shade layer
    assert tuple(comp_sh[30, 30]) == (0, 0, 255, 255)
    # In drop shadow region (x=48, y=48) -> pure black shadow, NOT blue!
    assert comp_sh[48, 48, 2] == 0 and comp_sh[48, 48, 3] == 200

    # 4. Outer glow, inner shadow, color overlay, and opacity scaling
    base.clear_effects()
    doc.delete_layer(shade)
    base.add_effect("color_overlay", color=(0, 200, 0, 255), opacity=1.0)
    assert tuple(doc.composite()[30, 30]) == (0, 200, 0, 255)

    base.add_effect("inner_shadow", dx=4, dy=4, blur=0.0, color=(0, 0, 0, 255))
    assert tuple(doc.composite()[21, 21]) == (0, 0, 0, 255)  # top-left inner shadow
    assert tuple(doc.composite()[35, 35]) == (0, 200, 0, 255)  # center unaffected

    base.clear_effects()
    base.add_effect("outer_glow", color=(255, 255, 0, 255), radius=3.0, strength=2.0)
    comp_glow = doc.composite()
    assert comp_glow[17, 30, 3] > 0 and comp_glow[17, 30, 0] > 200

    # Fading layer opacity fades both content and glow together
    base.opacity = 0.5
    comp_half = doc.composite()
    assert 120 <= comp_half[30, 30, 3] <= 135
    assert comp_half[17, 30, 3] < comp_glow[17, 30, 3]

    # 5. GroupLayer with effects automatically renders isolated with effect on group
    base.opacity = 1.0
    base.clear_effects()
    grp = doc.add_layer("HeroGroup", kind="group", passthrough=True)
    child = doc.add_layer("Dot", parent=grp)
    child.array[5:10, 5:10] = (255, 255, 255, 255)
    grp.add_effect("outline", color=(255, 0, 255, 255), thickness=1)
    comp_grp = doc.composite()
    assert tuple(comp_grp[4, 7]) == (255, 0, 255, 255)


def test_adjustment_layers_all_kinds_clipping_groups_and_masks() -> None:
    doc, _ = _make_doc_handle(32, 32)
    doc.set_background((40, 40, 40, 255))
    bg_obj = doc.layer(0)
    bg_obj.array[4:28, 4:28] = (200, 80, 40, 255)

    # 1. Standalone Invert adjustment with mask on right half only
    inv = doc.add_adjustment_layer("InvertHalf", "invert")
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[:, 16:] = 255
    inv.mask = mask
    comp = doc.composite()
    assert tuple(comp[10, 10]) == (200, 80, 40, 255)  # left unmasked
    assert tuple(comp[10, 20]) == (55, 175, 215, 255)  # right inverted
    doc.delete_layer(inv)

    # 2. Clipped HSL adjustment affects ONLY base layer, not background
    hsl = doc.add_adjustment_layer("HueShift", "hsl", hue_shift=180.0, clip_to_below=True)
    comp_clip = doc.composite()
    assert tuple(comp_clip[0, 0]) == (40, 40, 40, 255)  # background untouched
    # Reddish-orange shifted 180° becomes cyan-blue (B > R)
    assert comp_clip[10, 10, 2] > comp_clip[10, 10, 0]
    doc.delete_layer(hsl)

    # 3. Remaining adjustment kinds run cleanly and transform pixels
    for kind, params in [
        ("levels", {"in_black": 20, "in_white": 200, "gamma": 1.2}),
        ("brightness_contrast", {"brightness": 0.2, "contrast": 0.3}),
        ("gradient_map", {"colors": ["#000044", "#ffaa00", "#ffffff"]}),
        ("posterize", {"levels": 3}),
        ("dither", {"colors": ["#000000", "#ffffff"], "method": "bayer4"}),
    ]:
        adj = doc.add_adjustment_layer(f"Adj_{kind}", kind, params=params)
        out = doc.composite()
        assert out.shape == (32, 32, 4)
        assert not np.array_equal(out[10, 10], np.array([200, 80, 40, 255], dtype=np.uint8))
        doc.delete_layer(adj)

    # 4. Isolated group scopes AdjustmentLayer strictly to its children
    grp = doc.add_layer("Isolated", kind="group", passthrough=False)
    child = doc.add_layer("Box", parent=grp)
    child.array[0:8, 0:8] = (200, 100, 50, 255)
    doc.add_adjustment_layer("GrpInv", "invert", parent=grp)
    comp_iso = doc.composite()
    assert tuple(comp_iso[2, 2]) == (55, 155, 205, 255)  # child inside group inverted
    assert tuple(comp_iso[20, 20]) == (200, 80, 40, 255)  # outside group untouched!


def test_material_role_and_set_material_map() -> None:
    doc, _ = _make_doc_handle(32, 32)
    hmap = np.linspace(0.0, 1.0, 32 * 32, dtype=np.float32).reshape(32, 32)
    h_lyr = doc.set_material_map("height", hmap)
    assert h_lyr.material_role == "height"
    assert h_lyr.visible is False  # data maps default hidden so they don't cover albedo
    assert h_lyr.array[0, 0, 0] == 0 and h_lyr.array[31, 31, 0] == 255

    # Updating same role reuses the existing layer
    h_lyr2 = doc.set_material_map("height", np.full((32, 32), 0.5, dtype=np.float32))
    assert h_lyr2.id == h_lyr.id
    assert h_lyr2.array[10, 10, 0] == 128

    albedo = doc.set_material_map("albedo", np.full((32, 32, 3), 180, dtype=np.uint8))
    assert albedo.visible is True
    assert albedo.material_role == "albedo"
