"""Phase 3 tests: Isolated warm worker, pix/doc SDK, commit guards, and pix.ops."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pix_mcp.assets import get_palette_preset
from pix_mcp.ops import (
    aa_draw,
    apply_symmetry,
    cleanup_orphans,
    dither,
    draw_pixel_text,
    drop_shadow,
    flood_fill,
    gradient,
    normal_map_from_height,
    outline,
    parse_color,
    pixel_bezier,
    pixel_circle,
    pixel_line,
    pixel_polygon,
    ramp,
    relight_2d,
    rotsprite,
    scale2x,
    stamp,
)
from pix_mcp.runner import WorkerManager
from pix_mcp.storage import DocumentStore, ServerConfig


@pytest.fixture
async def env(tmp_path: Path):
    cfg = ServerConfig(storage_dir=tmp_path / "store", default_timeout_s=10)
    store = DocumentStore(cfg)
    worker = WorkerManager(cfg)
    await worker.ensure_started()
    try:
        yield store, worker
    finally:
        await worker.shutdown()


# ---- Worker Isolation, Rollback, Timeout & Crash Recovery ----


async def test_exception_rollback_returns_line_snippet_and_preserves_state(env) -> None:
    store, worker = env
    rec = store.create_document(name="Rollback", width=8, height=8)
    orig_doc = rec.doc.clone()

    code = """\
print("before boom")
doc.layer().array[:, :] = (255, 0, 0, 255)
x = 1 / 0
"""
    res = await worker.execute_script(store, code=code, image_id=rec.doc.id)
    assert res.status == "error"
    assert res.error_type == "ZeroDivisionError"
    assert res.line_number == 3
    assert res.source_snippet is not None and ">>> 3 | x = 1 / 0" in res.source_snippet
    assert "ZeroDivisionError" in (res.traceback or "")
    assert "before boom" in res.stdout

    # Server state & Undo stack MUST be 100% untouched
    assert rec.doc == orig_doc
    assert len(rec.undo_stack) == 0


async def test_timeout_sigkill_and_auto_respawn(env) -> None:
    store, worker = env
    rec = store.create_document(name="TimeoutDoc", width=8, height=8)
    orig_pid = worker.worker_pid
    assert orig_pid is not None

    # Mutate pixel then hang forever -> SIGKILL after 1s
    hang_code = """\
doc.layer().array[0, 0] = (255, 0, 0, 255)
while True:
    pass
"""
    res = await worker.execute_script(store, code=hang_code, image_id=rec.doc.id, timeout_s=1)
    assert res.status == "timeout"
    assert "SIGKILL" in (res.error or "")
    assert worker.worker_pid is not None and worker.worker_pid != orig_pid
    assert len(rec.undo_stack) == 0

    # Very next call on freshly respawned warm worker MUST succeed cleanly
    ok = await worker.execute_script(
        store,
        code="doc.layer().array[1, 1] = (0, 255, 0, 255)\nresult = int(doc.layer().array[1, 1, 1])",
        image_id=rec.doc.id,
    )
    assert ok.status == "ok"
    assert ok.result == 255
    assert ok.changed is True
    # Confirm pixel (0, 0) from aborted hang script stayed transparent, (1, 1) is green
    lid = rec.doc.layers[0].id
    fid = rec.doc.frames[0].id
    bhash = rec.doc.cel_contents[rec.doc.get_cel(lid, fid).cel_id]  # type: ignore[union-attr]
    arr = rec.blobs.get_rgba(bhash)
    np.testing.assert_array_equal(arr[0, 0], [0, 0, 0, 0])
    np.testing.assert_array_equal(arr[1, 1], [0, 255, 0, 255])


async def test_worker_crash_recovery(env) -> None:
    store, worker = env
    rec = store.create_document(name="CrashDoc", width=8, height=8)
    orig_pid = worker.worker_pid

    crash_res = await worker.execute_script(
        store,
        code="import os\ndoc.layer().array[0, 0] = (1, 2, 3, 255)\nos._exit(42)",
        image_id=rec.doc.id,
    )
    assert crash_res.status == "crashed"
    assert worker.worker_pid != orig_pid
    assert len(rec.undo_stack) == 0

    next_res = await worker.execute_script(store, code="result = 123", image_id=None)
    assert next_res.status == "ok" and next_res.result == 123


async def test_cross_document_ref_and_compute_creation_mode(env) -> None:
    store, worker = env
    # Create doc A via run-script(image_id=None)
    create_code = """\
d = pix.create_image("Source Tile", 8, 8)
d.layer().array[:, :] = pix.color("#33aa66")
d.meta["anchor"] = [4, 7]
result = d.id
"""
    res_a = await worker.execute_script(store, code=create_code, image_id=None)
    assert res_a.status == "ok" and res_a.created is True
    assert res_a.image_id == "source_tile"

    # Create doc B and read pixels + meta from doc A via pix.ref()
    rec_b = store.create_document(name="Target", width=8, height=8)
    ref_code = """\
src = pix.ref("Source Tile")
comp = src.composite(0)
assert not comp.flags.writeable
doc.layer().array[:, :] = comp
result = {"anchor": src.meta["anchor"], "px": comp[0, 0].tolist()}
"""
    res_b = await worker.execute_script(store, code=ref_code, image_id=rec_b.doc.id)
    assert res_b.status == "ok"
    assert res_b.result == {"anchor": [4, 7], "px": [0x33, 0xAA, 0x66, 255]}


# ---- Per-cel_id Staging & Commit Guards ----


async def test_per_cel_id_staging_reflects_linked_edits_mid_script(env) -> None:
    store, worker = env
    rec = store.create_document(name="Linked", width=8, height=8)

    code = """\
lyr = doc.layer()
f1 = doc.add_frame(duplicate_from=0, link_layers=[lyr])
doc.frame = 0
lyr.array[2, 3] = (200, 100, 50, 255)
doc.frame = 1
mid_read = lyr.array[2, 3].tolist()
lyr.offset = (2, -1)
result = {"mid_read": mid_read, "f0_offset": None}
doc.frame = 0
result["f0_offset"] = list(lyr.offset)
"""
    res = await worker.execute_script(store, code=code, image_id=rec.doc.id)
    assert res.status == "ok"
    assert res.result["mid_read"] == [200, 100, 50, 255]
    assert res.result["f0_offset"] == [0, 0]
    assert set(res.modified_frames) == {0, 1}


async def test_commit_guards_locked_selection_alpha_lock_palette_lock_and_resize(env) -> None:
    store, worker = env
    rec = store.create_document(
        name="Guards",
        width=8,
        height=8,
        palette=get_palette_preset("pico8"),
    )

    # 1. Live lock check: locked layer returns read-only array, unlocking mid-script allows edits
    res_lock = await worker.execute_script(
        store,
        code="""\
lyr = doc.layer()
lyr.locked = True
assert not lyr.array.flags.writeable
try:
    lyr.array[0, 0] = (255, 0, 0, 255)
    raised = False
except ValueError:
    raised = True
lyr.locked = False
assert lyr.array.flags.writeable
lyr.array[0, 0] = (255, 0, 77, 255)
result = raised
""",
        image_id=rec.doc.id,
    )
    assert res_lock.status == "ok" and res_lock.result is True

    # 2. Feathered selection guard (premultiplied lerp — zero dark halo!) + ignore_selection
    # Setup: clear layer, set feathered selection mask: x<4 is 0, x==4..5 is 128, x>=6 is 255
    await worker.execute_script(
        store,
        code="""\
doc.layer().clear()
sel = np.zeros((8, 8), dtype=np.uint8)
sel[:, 4:6] = 128
sel[:, 6:8] = 255
doc.selection = sel
""",
        image_id=rec.doc.id,
    )

    # Paint solid white across entire canvas -> selection guard must apply premultiplied blend!
    res_sel = await worker.execute_script(
        store,
        code="doc.layer().array[:, :] = (255, 255, 255, 255)",
        image_id=rec.doc.id,
    )
    assert res_sel.status == "ok"
    lid = rec.doc.layers[0].id
    fid = rec.doc.frames[0].id
    arr = rec.blobs.get_rgba(rec.doc.cel_contents[rec.doc.get_cel(lid, fid).cel_id])  # type: ignore[union-attr]
    # Outside selection (x=0): stayed transparent!
    np.testing.assert_array_equal(arr[0, 0], [0, 0, 0, 0])
    # Feathered 128 over transparent black: pure white RGB (255,255,255) with alpha 128 (ZERO dark halo!)
    np.testing.assert_array_equal(arr[0, 4], [255, 255, 255, 128])
    # Full selection (x=7): solid white!
    np.testing.assert_array_equal(arr[0, 7], [255, 255, 255, 255])

    # with doc.ignore_selection(): bypasses active selection cleanly
    await worker.execute_script(
        store,
        code="""\
with doc.ignore_selection():
    doc.layer().array[0, 0] = (255, 0, 0, 255)
""",
        image_id=rec.doc.id,
    )
    arr2 = rec.blobs.get_rgba(rec.doc.cel_contents[rec.doc.get_cel(lid, fid).cel_id])  # type: ignore[union-attr]
    np.testing.assert_array_equal(arr2[0, 0], [255, 0, 0, 255])

    # 3. Combined deterministic order: selection (128) -> alpha_lock -> palette_lock!
    # Setup: strict 2-color opaque palette (Red, Blue) + palette_lock=True + alpha_lock=True
    # Pixel (2, 4) has half-alpha Red (255, 0, 0, 128), pixel (2, 0) is transparent (0, 0, 0, 0)
    await worker.execute_script(
        store,
        code="""\
doc.set_palette(colors=["#ff0000", "#0000ff"], palette_lock=True)
doc.clear_selection()
lyr = doc.layer()
lyr.alpha_lock = False
lyr.clear()
lyr.array[2, 4] = (255, 0, 0, 128)
lyr.alpha_lock = True
sel = np.zeros((8, 8), dtype=np.uint8)
sel[:, 4:8] = 128
doc.selection = sel
""",
        image_id=rec.doc.id,
    )
    # Now paint pure Blue across the whole canvas:
    # - (2, 0): transparent before -> alpha_lock keeps (0,0,0,0)
    # - (2, 4): selection 128 blends Red + Blue -> purple (128, 0, 128, 128),
    #           alpha_lock preserves alpha 128,
    #           palette_lock snaps purple strictly back to Red or Blue while preserving alpha 128!
    res_combo = await worker.execute_script(
        store,
        code="doc.layer().array[:, :] = (0, 0, 255, 255)",
        image_id=rec.doc.id,
    )
    assert res_combo.status == "ok"
    arr3 = rec.blobs.get_rgba(rec.doc.cel_contents[rec.doc.get_cel(lid, fid).cel_id])  # type: ignore[union-attr]
    np.testing.assert_array_equal(arr3[2, 0], [0, 0, 0, 0])
    px_2_4 = tuple(int(v) for v in arr3[2, 4])
    assert px_2_4[3] == 128  # alpha_lock + opaque-palette alpha preservation!
    assert px_2_4[:3] in {(255, 0, 0), (0, 0, 255)}  # ZERO off-palette purple escaped!

    # 4. Canvas resize & crop inside a script cleanly resets baselines without shape mismatch!
    res_resize = await worker.execute_script(
        store,
        code="""\
doc.palette_lock = False
doc.layer().alpha_lock = False
doc.resize_canvas(16, 16, anchor="center")
doc.layer().array[15, 15] = (10, 20, 30, 255)
result = [doc.width, doc.height]
""",
        image_id=rec.doc.id,
    )
    assert res_resize.status == "ok" and res_resize.result == [16, 16]
    assert rec.doc.width == 16 and rec.doc.height == 16


async def test_layer_from_pil_mode_conversion_and_validation(env) -> None:
    store, worker = env
    rec = store.create_document(name="PilTest", width=8, height=6)

    code = """\
# RGB auto-conversion
rgb_img = Image.new("RGB", (8, 6), (12, 34, 56))
doc.layer().from_pil(rgb_img)
p_rgb = doc.layer().array[0, 0].tolist()

# L (grayscale) auto-conversion
l_img = Image.new("L", (8, 6), 200)
doc.layer().from_pil(l_img)
p_l = doc.layer().array[0, 0].tolist()

# Wrong size must raise ValueError
try:
    doc.layer().from_pil(Image.new("RGBA", (4, 4), (0, 0, 0, 255)))
    bad_raised = False
except ValueError:
    bad_raised = True

result = {"rgb": p_rgb, "l": p_l, "bad_raised": bad_raised}
"""
    res = await worker.execute_script(store, code=code, image_id=rec.doc.id)
    assert res.status == "ok"
    assert res.result == {
        "rgb": [12, 34, 56, 255],
        "l": [200, 200, 200, 255],
        "bad_raised": True,
    }


# ---- Unit Tests for pix.color & pix.ops ----


def test_universal_color_parser() -> None:
    pico = get_palette_preset("pico8")
    assert parse_color("#f08") == (255, 0, 136, 255)
    assert parse_color("#f084") == (255, 0, 136, 68)
    assert parse_color("#1d2b53") == (0x1D, 0x2B, 0x53, 255)
    assert parse_color("#1d2b5380") == (0x1D, 0x2B, 0x53, 0x80)
    assert parse_color((10, 20, 30)) == (10, 20, 30, 255)
    assert parse_color((10, 20, 30, 40)) == (10, 20, 30, 40)
    assert parse_color("transparent") == (0, 0, 0, 0)
    assert parse_color("coral") == (255, 127, 80, 255)
    assert parse_color("red", palette=pico) == (255, 0, 77, 255)  # pico8 swatch name
    assert parse_color(8, palette=pico) == (255, 0, 77, 255)  # pico8 index 8


def test_ops_rotsprite_scale2x_outline_cleanup_dither_ramp_aa_text() -> None:
    # 1. Scale2x & RotSprite preserve exact input palette (zero blended colors)
    sprite = np.zeros((12, 12, 4), dtype=np.uint8)
    sprite[3:9, 4:8] = (255, 0, 77, 255)
    sprite[4:6, 5:7] = (255, 236, 39, 255)
    allowed_colors = {(0, 0, 0, 0), (255, 0, 77, 255), (255, 236, 39, 255)}

    up = scale2x(sprite)
    assert up.shape == (24, 24, 4)
    assert set(map(tuple, up.reshape(-1, 4).tolist())).issubset(allowed_colors)

    rot = rotsprite(sprite, 33.0)
    assert rot.shape == sprite.shape
    rot_colors = set(map(tuple, rot.reshape(-1, 4).tolist()))
    assert rot_colors.issubset(allowed_colors)
    assert (255, 0, 77, 255) in rot_colors

    # 2. Outline (4-conn vs 8-conn, outside vs inside)
    dot = np.zeros((7, 7, 4), dtype=np.uint8)
    dot[3, 3] = (255, 255, 255, 255)
    o4 = outline(dot, "#000000", connectivity=4)
    o8 = outline(dot, "#000000", connectivity=8)
    assert int(np.sum(o4[..., 3] > 0)) == 5  # center + 4 cardinal
    assert int(np.sum(o8[..., 3] > 0)) == 9  # center + 8 surrounding
    sq = np.zeros((7, 7, 4), dtype=np.uint8)
    sq[1:6, 1:6] = (255, 0, 0, 255)
    oi = outline(sq, "#00ff00", connectivity=4, inside=True)
    np.testing.assert_array_equal(oi[1, 1], [0, 255, 0, 255])
    np.testing.assert_array_equal(oi[3, 3], [255, 0, 0, 255])

    # 3. Orphan cleanup removes stray 1px dot while keeping connected block
    noisy = sq.copy()
    noisy[0, 0] = (0, 0, 255, 255)  # stray 1px floating orphan
    noisy[3, 3] = (0, 0, 255, 255)  # stray 1px speckle inside red square
    cleaned = cleanup_orphans(noisy, max_island_size=1)
    np.testing.assert_array_equal(cleaned[0, 0], [0, 0, 0, 0])
    np.testing.assert_array_equal(cleaned[3, 3], [255, 0, 0, 255])

    # 4. Dither: all 6 methods strictly stay in palette & preserve alpha==0
    grad = gradient(16, 16, "#102040", "#f0e080", mode="linear")
    grad[0, 0] = (0, 0, 0, 0)
    pal = [(0, 0, 0, 255), (255, 0, 77, 255), (41, 173, 255, 255), (255, 241, 232, 255)]
    pal_set = set(pal) | {(0, 0, 0, 0)}
    for method in ("bayer2", "bayer4", "bayer8", "floyd", "atkinson", "sierra"):
        d = dither(grad, pal, method=method)  # type: ignore[arg-type]
        np.testing.assert_array_equal(d[0, 0], [0, 0, 0, 0])
        got_colors = set(map(tuple, d.reshape(-1, 4).tolist()))
        assert got_colors.issubset(pal_set), f"Method {method} produced off-palette colors"

    # 5. OKLCH ramp: monotonically ascending lightness + handles gray cleanly
    r_col = ramp("#cc4433", steps=5)
    assert len(r_col) == 5
    lumas = [0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2] for c in r_col]
    assert lumas == sorted(lumas) and lumas[0] < lumas[-1]
    r_gray = ramp("#808080", steps=4)
    assert len(r_gray) == 4

    # 6. aa_draw: white circle on transparent has smooth AA edge & zero dark halo
    canvas = np.zeros((32, 32, 4), dtype=np.uint8)
    aa_draw(canvas, lambda img, dr: dr.ellipse((16, 16, 112, 112), fill=(255, 255, 255, 255)), supersample=4)
    semi = (canvas[..., 3] > 10) & (canvas[..., 3] < 245)
    assert np.any(semi)
    assert np.all(canvas[semi, :3] >= 253)

    # 7. Built-in zero-dependency pixel fonts 5x7 & 8x8
    txt_canvas = np.zeros((32, 80, 4), dtype=np.uint8)
    draw_pixel_text(txt_canvas, "HI 42!", 2, 2, "#00ff88", font="5x7", scale=1)
    assert int(np.sum(txt_canvas[..., 3] > 0)) > 20
    txt_canvas2 = np.zeros((32, 120, 4), dtype=np.uint8)
    draw_pixel_text(txt_canvas2, "PIX", 2, 2, "#ffaa00", font="8x8", scale=2)
    assert int(np.sum(txt_canvas2[..., 3] > 0)) > 80

    # 8. Primitives, flood_fill, symmetry, drop_shadow, normal map + relight, stamp
    prim = np.zeros((24, 24, 4), dtype=np.uint8)
    pixel_line(prim, 1, 1, 10, 5, "#ffffff")
    pixel_circle(prim, 12, 12, 5, "#ff0000", fill=False)
    flood_fill(prim, 12, 12, "#00ff00")
    np.testing.assert_array_equal(prim[12, 12], [0, 255, 0, 255])
    pixel_polygon(prim, [(2, 18), (8, 18), (5, 22)], "#0000ff", fill=True)
    pixel_bezier(prim, [(1, 20), (10, 2), (22, 20)], "#ffff00")

    sym = apply_symmetry(prim, "vertical")
    assert sym.shape == prim.shape
    sh = drop_shadow(prim, dx=2, dy=2, blur=1.5)
    assert sh.shape == prim.shape
    nm = normal_map_from_height(prim, strength=2.0)
    lit = relight_2d(prim, nm)
    assert lit.shape == prim.shape

    dst = np.zeros((32, 32, 4), dtype=np.uint8)
    stamp(dst, sprite, 16, 16, opacity=0.8, scale=1.5, angle_deg=25.0, pixel_art=False)
    assert np.any(dst[..., 3] > 0)
