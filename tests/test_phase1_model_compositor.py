"""Phase 1 tests: Domain model integrity & exact W3C compositor."""

from __future__ import annotations

import numpy as np
import pytest

from pix_mcp.engine import (
    DictBlobResolver,
    blend_over,
    composite_frame,
    composite_layer_isolated,
    composite_onion_skin,
    premul_gaussian_blur,
    premul_lerp,
    premul_resize,
    premul_sharpen,
)
from pix_mcp.model import (
    ALL_BLEND_MODES,
    CelPlacement,
    Document,
    Frame,
    GroupLayer,
    RasterLayer,
    ReferenceLayer,
    cel_key,
    sanitize_slug,
    validate_safe_id,
)


def _solid(h: int, w: int, rgba: tuple[int, int, int, int]) -> np.ndarray:
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[..., :] = rgba
    return arr


def _make_two_layer_doc(
    bg_rgba: tuple[int, int, int, int],
    fg_rgba: tuple[int, int, int, int],
    blend_mode: str = "normal",
    fg_opacity: float = 1.0,
) -> tuple[Document, DictBlobResolver]:
    h, w = 4, 4
    l_bg = RasterLayer(id="lyr_bg", name="BG")
    l_fg = RasterLayer(
        id="lyr_fg", name="FG", blend_mode=blend_mode, opacity=fg_opacity  # type: ignore[arg-type]
    )
    frame = Frame(id="frm_0", duration_ms=100)
    doc = Document(
        id="blend_test",
        name="Blend Test",
        width=w,
        height=h,
        layers=[l_bg, l_fg],
        frames=[frame],
        cel_contents={"cel_bg": "h_bg", "cel_fg": "h_fg"},
        cels={
            cel_key("lyr_bg", "frm_0"): CelPlacement(cel_id="cel_bg"),
            cel_key("lyr_fg", "frm_0"): CelPlacement(cel_id="cel_fg"),
        },
    )
    resolver = DictBlobResolver(
        rgba_blobs={"h_bg": _solid(h, w, bg_rgba), "h_fg": _solid(h, w, fg_rgba)}
    )
    return doc, resolver


# ---- Domain Model Tests ----


def test_document_create_default_and_roundtrip() -> None:
    doc = Document.create_default(
        doc_id="hero_idle",
        name="Hero Idle",
        width=32,
        height=32,
        empty_blob_hash="empty_hash",
    )
    assert len(doc.frames) == 1
    assert doc.frames[0].duration_ms == 100
    assert len(doc.layers) == 1
    assert doc.layers[0].name == "Layer 1"
    assert doc.layers[0].kind == "raster"
    assert not hasattr(doc.layers[0], "offset_x")
    assert doc.active_layer_id == doc.layers[0].id

    # Round-trip JSON fidelity
    raw = doc.model_dump_json()
    restored = Document.model_validate_json(raw)
    assert restored == doc


def test_slug_and_id_validation() -> None:
    assert sanitize_slug("Hero Idle!") == "hero_idle"
    slug2 = sanitize_slug("Hero Idle!", existing_ids={"hero_idle"})
    assert slug2.startswith("hero_idle_")
    assert slug2 != "hero_idle"

    validate_safe_id("hero_idle-01.v2")
    for bad in ("", "../escape", "a/b", "a\\b", "a:b", "bad\x00id", ".hidden", "has space"):
        with pytest.raises(ValueError):
            validate_safe_id(bad)


def test_document_rejects_cycles_and_group_cels() -> None:
    g1 = GroupLayer(id="grp_1", name="G1", parent_id="grp_2")
    g2 = GroupLayer(id="grp_2", name="G2", parent_id="grp_1")
    with pytest.raises(ValueError, match="Cycle"):
        Document(id="cyc", name="Cyc", width=8, height=8, layers=[g1, g2])

    g = GroupLayer(id="grp_a", name="GA")
    f = Frame(id="frm_0")
    with pytest.raises(ValueError, match="cannot hold cel"):
        Document(
            id="grpc",
            name="GroupCel",
            width=8,
            height=8,
            layers=[g],
            frames=[f],
            cel_contents={"cel_1": "h1"},
            cels={cel_key("grp_a", "frm_0"): CelPlacement(cel_id="cel_1")},
        )


# ---- All 16 W3C Blend Modes ----


@pytest.mark.parametrize("mode", ALL_BLEND_MODES)
def test_all_16_blend_modes_over_transparent_zero_halo(mode: str) -> None:
    """Any blend mode composited over transparent (0,0,0,0) must equal exact source color."""
    for fg in ((255, 255, 255, 255), (200, 100, 50, 128), (10, 240, 180, 200)):
        doc, resolver = _make_two_layer_doc((0, 0, 0, 0), fg, blend_mode=mode)
        out = composite_frame(doc, 0, resolver)
        np.testing.assert_array_equal(out[0, 0], np.array(fg, dtype=np.uint8))


def _ref_w3c_lum(c: tuple[float, float, float]) -> float:
    return 0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]


def _ref_w3c_clip(c: tuple[float, float, float]) -> tuple[float, float, float]:
    l = _ref_w3c_lum(c)
    n = min(c)
    x = max(c)
    r, g, b = c
    if n < 0.0:
        r, g, b = (l + ((v - l) * l) / (l - n) for v in (r, g, b))
    if x > 1.0:
        r, g, b = (l + ((v - l) * (1.0 - l)) / (x - l) for v in (r, g, b))
    return (max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b)))


def _ref_w3c_set_lum(c: tuple[float, float, float], l: float) -> tuple[float, float, float]:
    d = l - _ref_w3c_lum(c)
    return _ref_w3c_clip((c[0] + d, c[1] + d, c[2] + d))


def _ref_w3c_sat(c: tuple[float, float, float]) -> float:
    return max(c) - min(c)


def _ref_w3c_set_sat(c: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    idx = sorted([0, 1, 2], key=lambda k: c[k])
    c_min, c_mid, c_max = c[idx[0]], c[idx[1]], c[idx[2]]
    out = [0.0, 0.0, 0.0]
    if c_max > c_min:
        out[idx[1]] = ((c_mid - c_min) * s) / (c_max - c_min)
        out[idx[2]] = s
    out[idx[0]] = 0.0
    return (out[0], out[1], out[2])


def test_all_16_blend_modes_over_opaque_exact_w3c() -> None:
    """Verify every one of the 16 W3C blend modes against scalar W3C reference math."""
    test_pairs = [
        # Covers Cb <= 0.25 and Cb > 0.25, Cs <= 0.5 and Cs > 0.5, plus ClipColor triggers
        ((40, 180, 220), (210, 60, 100)),
        ((240, 200, 30), (30, 80, 250)),
        ((128, 128, 128), (200, 50, 100)),  # grayscale backdrop
        ((200, 50, 100), (128, 128, 128)),  # grayscale source
    ]

    for bg_rgb, fg_rgb in test_pairs:
        cb = tuple(v / 255.0 for v in bg_rgb)
        cs = tuple(v / 255.0 for v in fg_rgb)

        def soft(b: float, s: float) -> float:
            d = ((16 * b - 12) * b + 4) * b if b <= 0.25 else b**0.5
            return b - (1 - 2 * s) * b * (1 - b) if s <= 0.5 else b + (2 * s - 1) * (d - b)

        def hard(b: float, s: float) -> float:
            return 2 * b * s if s <= 0.5 else 1 - 2 * (1 - b) * (1 - s)

        expected_map = {
            "normal": cs,
            "multiply": tuple(b * s for b, s in zip(cb, cs)),
            "screen": tuple(b + s - b * s for b, s in zip(cb, cs)),
            "overlay": tuple(hard(s, b) for b, s in zip(cb, cs)),
            "darken": tuple(min(b, s) for b, s in zip(cb, cs)),
            "lighten": tuple(max(b, s) for b, s in zip(cb, cs)),
            "add": tuple(min(1.0, b + s) for b, s in zip(cb, cs)),
            "subtract": tuple(max(0.0, b - s) for b, s in zip(cb, cs)),
            "soft_light": tuple(soft(b, s) for b, s in zip(cb, cs)),
            "hard_light": tuple(hard(b, s) for b, s in zip(cb, cs)),
            "difference": tuple(abs(b - s) for b, s in zip(cb, cs)),
            "exclusion": tuple(b + s - 2 * b * s for b, s in zip(cb, cs)),
            "hue": _ref_w3c_set_lum(_ref_w3c_set_sat(cs, _ref_w3c_sat(cb)), _ref_w3c_lum(cb)),
            "saturation": _ref_w3c_set_lum(
                _ref_w3c_set_sat(cb, _ref_w3c_sat(cs)), _ref_w3c_lum(cb)
            ),
            "color": _ref_w3c_set_lum(cs, _ref_w3c_lum(cb)),
            "luminosity": _ref_w3c_set_lum(cb, _ref_w3c_lum(cs)),
        }

        for mode, exp_rgb in expected_map.items():
            doc, resolver = _make_two_layer_doc((*bg_rgb, 255), (*fg_rgb, 255), blend_mode=mode)
            out = composite_frame(doc, 0, resolver)
            exp_u8 = np.array([round(max(0.0, min(1.0, v)) * 255) for v in exp_rgb] + [255])
            # Allow ±1 rounding tolerance from float32 precision
            assert np.all(np.abs(out[0, 0].astype(int) - exp_u8) <= 1), (
                f"Mode {mode} mismatch for bg={bg_rgb}, fg={fg_rgb}: got {out[0, 0]}, exp {exp_u8}"
            )


def test_semi_transparent_over_semi_transparent_exact_formula() -> None:
    """Verify W3C straight-alpha formula for partial alpha over partial alpha."""
    cb = np.array([[[0.8, 0.2, 0.1]]], dtype=np.float32)
    ab = np.array([[[0.5]]], dtype=np.float32)
    cs = np.array([[[0.2, 0.9, 0.4]]], dtype=np.float32)
    a_s = np.array([[[0.6]]], dtype=np.float32)

    out_c, out_a = blend_over(cb, ab, cs, a_s, "multiply")
    exp_a = 0.6 + 0.5 * (1.0 - 0.6)  # 0.8
    exp_c = ((1.0 - 0.5) * 0.6 * cs + (1.0 - 0.6) * 0.5 * cb + 0.6 * 0.5 * (cb * cs)) / exp_a
    np.testing.assert_allclose(out_a, exp_a, atol=1e-6)
    np.testing.assert_allclose(out_c, exp_c, atol=1e-6)


# ---- Chained Clipping Masks (C -> B -> A) ----


def test_chained_clipping_masks_c_to_b_to_a() -> None:
    """C -> B -> A all clip to base A's alpha without alpha inflation or leakage."""
    h, w = 4, 6
    arr_a = np.zeros((h, w, 4), dtype=np.uint8)
    arr_a[1:3, 1:3] = (200, 0, 0, 255)  # opaque red at cols 1..2
    arr_a[1:3, 3:5] = (200, 0, 0, 128)  # 50% alpha red at cols 3..4
    # col 0 and col 5 remain transparent (alpha 0)

    # B clips to A: green across cols 0..2 (leaks onto col 0 if unclipped!)
    arr_b = np.zeros((h, w, 4), dtype=np.uint8)
    arr_b[:, 0:3] = (0, 200, 0, 255)

    # C clips to A (above B): blue across cols 2..5 (overlaps B at col 2, covers A-only at 3..4, leaks at 5)
    arr_c = np.zeros((h, w, 4), dtype=np.uint8)
    arr_c[:, 2:6] = (0, 0, 200, 255)

    la = RasterLayer(id="la", name="A")
    lb = RasterLayer(id="lb", name="B", clip_to_below=True)
    lc = RasterLayer(id="lc", name="C", clip_to_below=True)
    f = Frame(id="f0")
    doc = Document(
        id="clip_chain",
        name="Clip Chain",
        width=w,
        height=h,
        layers=[la, lb, lc],
        frames=[f],
        cel_contents={"ca": "ha", "cb": "hb", "cc": "hc"},
        cels={
            cel_key("la", "f0"): CelPlacement(cel_id="ca"),
            cel_key("lb", "f0"): CelPlacement(cel_id="cb"),
            cel_key("lc", "f0"): CelPlacement(cel_id="cc"),
        },
    )
    res = DictBlobResolver({"ha": arr_a, "hb": arr_b, "hc": arr_c})
    out = composite_frame(doc, 0, res)

    # Outside A (col 0, col 5, row 0, row 3): must remain completely transparent!
    assert np.all(out[:, 0, 3] == 0)
    assert np.all(out[:, 5, 3] == 0)
    assert np.all(out[0, :, 3] == 0)
    assert np.all(out[3, :, 3] == 0)

    # Col 1 (inside A, covered by B only): opaque green
    np.testing.assert_array_equal(out[1, 1], [0, 200, 0, 255])
    # Col 2 (inside A, covered by B then C): C wins -> opaque blue
    np.testing.assert_array_equal(out[1, 2], [0, 0, 200, 255])
    # Col 3..4 (inside semi-transparent A, B is 0, C is opaque blue):
    # C MUST show up (clips to A, not B) and alpha MUST remain 128 (no inflation!)
    np.testing.assert_array_equal(out[1, 3], [0, 0, 200, 128])
    np.testing.assert_array_equal(out[1, 4], [0, 0, 200, 128])

    # Hiding base A hides the entire clipping chain
    doc.layers[0].visible = False
    out_hidden = composite_frame(doc, 0, res)
    assert np.all(out_hidden == 0)


# ---- Passthrough vs Isolated Groups ----


def test_passthrough_vs_isolated_groups() -> None:
    """Verify passthrough=True blends onto backdrop, while passthrough=False OR opacity<1 isolates."""
    h, w = 4, 4
    bg_arr = _solid(h, w, (200, 100, 50, 255))
    child_arr = _solid(h, w, (128, 255, 255, 255))

    def render_with_group(passthrough: bool, opacity: float) -> np.ndarray:
        l_bg = RasterLayer(id="bg", name="BG")
        grp = GroupLayer(id="grp", name="G", passthrough=passthrough, opacity=opacity)
        l_child = RasterLayer(
            id="ch", name="Child", parent_id="grp", blend_mode="multiply"
        )
        f = Frame(id="f0")
        doc = Document(
            id="grp_test",
            name="Group Test",
            width=w,
            height=h,
            layers=[l_bg, grp, l_child],
            frames=[f],
            cel_contents={"c_bg": "h_bg", "c_ch": "h_ch"},
            cels={
                cel_key("bg", "f0"): CelPlacement(cel_id="c_bg"),
                cel_key("ch", "f0"): CelPlacement(cel_id="c_ch"),
            },
        )
        res = DictBlobResolver({"h_bg": bg_arr, "h_ch": child_arr})
        return composite_frame(doc, 0, res)

    # 1. Passthrough=True, opacity=1.0: child multiply blends with BG -> R = round(200 * 128 / 255) = 100
    out_pt = render_with_group(passthrough=True, opacity=1.0)
    assert abs(int(out_pt[0, 0, 0]) - 100) <= 1
    assert out_pt[0, 0, 1] == 100
    assert out_pt[0, 0, 2] == 50

    # 2. Passthrough=False, opacity=1.0: child renders onto empty group (keeps exact child color),
    # then group composites normal at opacity 1.0 -> exact child color (128, 255, 255, 255)!
    out_iso = render_with_group(passthrough=False, opacity=1.0)
    np.testing.assert_array_equal(out_iso[0, 0], [128, 255, 255, 255])

    # 3. Passthrough=True WITH opacity=0.5: MUST isolate per W3C/spec!
    # Group isolated result is child (128, 255, 255, a=1.0) * 0.5 -> a=0.5 normal over BG (200, 100, 50)
    # Expected RGB = 0.5 * (128, 255, 255) + 0.5 * (200, 100, 50) = (164, 178, 153)
    out_pt_half = render_with_group(passthrough=True, opacity=0.5)
    assert abs(int(out_pt_half[0, 0, 0]) - 164) <= 1
    assert abs(int(out_pt_half[0, 0, 1]) - 178) <= 1
    assert abs(int(out_pt_half[0, 0, 2]) - 153) <= 1
    assert out_pt_half[0, 0, 3] == 255


# ---- Grayscale Masks, Offsets & Reference Layers ----


def test_grayscale_masks_and_group_plus_cel_offsets() -> None:
    """Verify summed nested group + cel offsets and canvas-aligned grayscale masks."""
    h, w = 10, 10
    pix = np.zeros((h, w, 4), dtype=np.uint8)
    pix[1, 1] = (255, 0, 0, 255)  # single red pixel at (x=1, y=1)

    # Mask is canvas-aligned: allow half alpha at (x=7, y=4), full at (x=7, y=5), zero elsewhere
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[4, 7] = 128

    g_outer = GroupLayer(id="g1", name="Outer", offset_x=2, offset_y=1)
    g_inner = GroupLayer(id="g2", name="Inner", parent_id="g1", offset_x=3, offset_y=-2)
    # Effective offset = (2+3+1, 1-2+4) = (6, 3) -> pixel (1, 1) lands at (x=7, y=4)
    l_fg = RasterLayer(id="fg", name="FG", parent_id="g2", mask_hash="m1")
    l_ref = ReferenceLayer(id="ref", name="Ref")
    f = Frame(id="f0")

    ref_arr = _solid(h, w, (0, 255, 0, 255))
    doc = Document(
        id="off_test",
        name="Offset Test",
        width=w,
        height=h,
        layers=[l_ref, g_outer, g_inner, l_fg],
        frames=[f],
        cel_contents={"c_fg": "h_fg", "c_ref": "h_ref"},
        cels={
            cel_key("fg", "f0"): CelPlacement(cel_id="c_fg", offset_x=1, offset_y=4),
            cel_key("ref", "f0"): CelPlacement(cel_id="c_ref"),
        },
    )
    res = DictBlobResolver(rgba_blobs={"h_fg": pix, "h_ref": ref_arr}, mask_blobs={"m1": mask})

    # Without reference layer: red pixel landed at (y=4, x=7) with mask alpha 128
    out_no_ref = composite_frame(doc, 0, res, include_reference=False)
    np.testing.assert_array_equal(out_no_ref[4, 7], [255, 0, 0, 128])
    assert out_no_ref[1, 1, 3] == 0

    # With reference layer: green background everywhere, blended with half-alpha red at (4, 7)
    out_with_ref = composite_frame(doc, 0, res, include_reference=True)
    np.testing.assert_array_equal(out_with_ref[0, 0], [0, 255, 0, 255])
    assert out_with_ref[4, 7, 0] > 120 and out_with_ref[4, 7, 1] > 120

    # Isolated single-layer render respects ancestor group offsets & mask
    iso = composite_layer_isolated(doc, "fg", 0, res)
    np.testing.assert_array_equal(iso[4, 7], [255, 0, 0, 128])


# ---- Premultiplied Resampling, Blurring, Sharpening & Lerp ----


def test_premultiplied_blur_resize_sharpen_and_lerp_zero_dark_halo() -> None:
    """White artwork on transparent black must NEVER pick up dark gray fringes."""
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    arr[8:24, 8:24] = (255, 255, 255, 255)

    # 1. Gaussian blur: every semi-transparent pixel must stay pure white RGB=(255,255,255)
    blurred = premul_gaussian_blur(arr, sigma=2.0)
    semi = (blurred[..., 3] > 5) & (blurred[..., 3] < 250)
    assert np.any(semi)
    assert np.all(blurred[semi, :3] >= 254), f"Dark halo in blur: min={blurred[semi, :3].min()}"

    # 2. Bilinear and Lanczos resize: semi-transparent antialiased edge must stay pure white
    for method in ("bilinear", "lanczos"):
        down = premul_resize(arr, 15, 15, resample=method)  # type: ignore[arg-type]
        semi_d = (down[..., 3] > 5) & (down[..., 3] < 250)
        assert np.any(semi_d)
        assert np.all(down[semi_d, :3] >= 253), (
            f"Dark halo in {method} resize: min={down[semi_d, :3].min()}"
        )

    # 3. Premultiplied lerp (feathered selection blend) between transparent black and opaque white
    pre = np.zeros((4, 4, 4), dtype=np.uint8)
    post = _solid(4, 4, (255, 255, 255, 255))
    weight = np.full((4, 4), 0.5, dtype=np.float32)
    lerped = premul_lerp(pre, post, weight)
    np.testing.assert_array_equal(lerped[0, 0], [255, 255, 255, 128])

    # 4. Premultiplied sharpen: no dark halo on white edges
    sharp = premul_sharpen(blurred, amount=1.0, radius=1.0)
    semi_s = (sharp[..., 3] > 5) & (sharp[..., 3] < 250)
    assert np.all(sharp[semi_s, :3] >= 253)


def test_onion_skin_tinting() -> None:
    """Onion skin shows cool past frame, full-color active frame, and warm future frame."""
    h, w = 8, 12
    f0_arr = np.zeros((h, w, 4), dtype=np.uint8)
    f0_arr[2:6, 1:3] = (200, 200, 200, 255)  # left (past)
    f1_arr = np.zeros((h, w, 4), dtype=np.uint8)
    f1_arr[2:6, 5:7] = (50, 220, 50, 255)  # center (active)
    f2_arr = np.zeros((h, w, 4), dtype=np.uint8)
    f2_arr[2:6, 9:11] = (200, 200, 200, 255)  # right (future)

    layer = RasterLayer(id="l0", name="Anim")
    frames = [Frame(id="f0"), Frame(id="f1"), Frame(id="f2")]
    doc = Document(
        id="onion",
        name="Onion",
        width=w,
        height=h,
        layers=[layer],
        frames=frames,
        cel_contents={"c0": "h0", "c1": "h1", "c2": "h2"},
        cels={
            cel_key("l0", "f0"): CelPlacement(cel_id="c0"),
            cel_key("l0", "f1"): CelPlacement(cel_id="c1"),
            cel_key("l0", "f2"): CelPlacement(cel_id="c2"),
        },
    )
    res = DictBlobResolver({"h0": f0_arr, "h1": f1_arr, "h2": f2_arr})
    out = composite_onion_skin(doc, 1, res)

    # Past pixel is cool (B > R) and translucent
    past_px = out[3, 2]
    assert past_px[3] > 0 and past_px[2] > past_px[0]
    # Active pixel keeps exact original green
    np.testing.assert_array_equal(out[3, 6], [50, 220, 50, 255])
    # Future pixel is warm (R > B) and translucent
    fut_px = out[3, 10]
    assert fut_px[3] > 0 and fut_px[0] > fut_px[2]
