"""Stage 2 tests: Seamless toroidal procedural noise & PBR material pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import orjson
from PIL import Image

from pix_mcp.engine import DictBlobResolver
from pix_mcp.io import export_document
from pix_mcp.model import Document
from pix_mcp.ops import OpsNamespace
from pix_mcp.sdk import DocumentHandle, ReadOnlyDiskBlobStore, StagedDocument
from pix_mcp.storage import hash_rgba


def _seam_discontinuity_ratio(field: np.ndarray) -> float:
    """Compare cross-border jump against the maximum interior 1-pixel step.

    A truly periodic toroidal field has cross-seam max jump <= ~1.1x interior max jump,
    and cross-seam second derivative comparable to interior curvature (no step edge).
    """
    f = field.astype(np.float32)
    h_max_seam = float(np.max(np.abs(f[:, 0] - f[:, -1])))
    h_max_int = float(np.max(np.abs(np.diff(f, axis=1))))
    v_max_seam = float(np.max(np.abs(f[0, :] - f[-1, :])))
    v_max_int = float(np.max(np.abs(np.diff(f, axis=0))))
    return max(h_max_seam / max(1e-6, h_max_int), v_max_seam / max(1e-6, v_max_int))


def test_toroidal_noise_ops_are_mathematically_seamless() -> None:
    ops = OpsNamespace()

    p = ops.periodic_perlin(128, 128, freq_x=4, freq_y=4, seed=42)
    assert p.shape == (128, 128) and p.dtype == np.float32
    assert 0.0 <= float(p.min()) <= float(p.max()) <= 1.0
    assert _seam_discontinuity_ratio(p) < 1.35

    fbm = ops.periodic_fbm(128, 128, octaves=5, freq_x=4, lacunarity=2.0, seed=7)
    assert fbm.shape == (128, 128) and fbm.dtype == np.float32
    assert _seam_discontinuity_ratio(fbm) < 1.35

    ridged = ops.periodic_ridged(128, 128, octaves=4, freq_x=4, sharpness=2.0, seed=13)
    assert ridged.shape == (128, 128) and ridged.dtype == np.float32
    assert _seam_discontinuity_ratio(ridged) < 1.45

    vor = ops.periodic_voronoi(128, 128, cells_x=6, cells_y=6, mode="all", seed=99)
    assert isinstance(vor, dict)
    assert set(vor.keys()) == {"f1", "f2", "f2_minus_f1", "cell_id"}
    for key in ("f1", "f2", "f2_minus_f1"):
        assert vor[key].shape == (128, 128)
        assert _seam_discontinuity_ratio(vor[key]) < 1.35

    # Manhattan and Chebyshev metrics also work cleanly
    v_man = ops.periodic_voronoi(64, 64, cells_x=4, metric="manhattan", mode="f1", seed=3)
    v_cheb = ops.periodic_voronoi(64, 64, cells_x=4, metric="chebyshev", mode="f2_minus_f1", seed=3)
    assert isinstance(v_man, np.ndarray) and isinstance(v_cheb, np.ndarray)
    assert _seam_discontinuity_ratio(v_man) < 1.4
    assert _seam_discontinuity_ratio(v_cheb) < 1.4


def test_toroidal_normal_ao_curvature_and_pbr_synthesis() -> None:
    ops = OpsNamespace()
    height = ops.periodic_fbm(128, 128, octaves=4, freq_x=4, seed=5)

    # Normal map (OpenGL vs DirectX flip_y)
    n_gl = ops.height_to_normal(height, strength=3.0, wrap=True, flip_y=False)
    n_dx = ops.height_to_normal(height, strength=3.0, wrap=True, flip_y=True)
    assert n_gl.shape == (128, 128, 4) and n_gl.dtype == np.uint8
    # Z channel is pointing out (> 128)
    assert float(n_gl[..., 2].mean()) > 180.0
    # OpenGL and DirectX Y channels are inverted around 128
    assert np.mean(np.abs((n_gl[..., 1].astype(np.int16) + n_dx[..., 1].astype(np.int16)) - 255)) < 2.0
    # Toroidal wrap check: rolling height then taking normal == taking normal then rolling!
    rolled_h = np.roll(height, shift=(37, 53), axis=(0, 1))
    n_rolled_first = ops.height_to_normal(rolled_h, strength=3.0, wrap=True)
    n_rolled_after = np.roll(n_gl, shift=(37, 53), axis=(0, 1))
    assert np.array_equal(n_rolled_first, n_rolled_after)

    # Cavity AO & Curvature toroidal roll invariance
    ao = ops.cavity_ao(height, radius=4.0, strength=1.5, wrap=True)
    ao_rolled = ops.cavity_ao(rolled_h, radius=4.0, strength=1.5, wrap=True)
    assert np.allclose(ao_rolled, np.roll(ao, shift=(37, 53), axis=(0, 1)), atol=1e-4)

    curv = ops.curvature_map(height, radius=1.5, strength=2.0, wrap=True)
    curv_rolled = ops.curvature_map(rolled_h, radius=1.5, strength=2.0, wrap=True)
    assert np.allclose(curv_rolled, np.roll(curv, shift=(37, 53), axis=(0, 1)), atol=1e-4)

    # Full height_to_pbr helper
    maps = ops.height_to_pbr(height, metallic=0.25, normal_strength=2.5)
    assert set(maps.keys()) == {
        "albedo",
        "normal",
        "roughness",
        "metallic",
        "height",
        "ao",
        "curvature",
    }
    assert maps["albedo"].shape == (128, 128, 4)
    assert np.allclose(maps["metallic"], 0.25, atol=1e-5)


def test_pbr_pack_export_orm_channels_and_descriptor(tmp_path: Path) -> None:
    ops = OpsNamespace()
    empty = np.zeros((64, 64, 4), dtype=np.uint8)
    eh = hash_rgba(empty)
    store = ReadOnlyDiskBlobStore(None)
    store.put_memory_rgba(eh, empty)
    doc = Document.create_default(
        doc_id="stone_pbr", name="Stone PBR", width=64, height=64, empty_blob_hash=eh
    )
    staged = StagedDocument(doc, store, is_new_document=True)
    handle = DocumentHandle(staged)

    height = ops.periodic_voronoi(64, 64, cells_x=4, mode="f2_minus_f1", seed=11)
    assert isinstance(height, np.ndarray)
    maps = ops.height_to_pbr(height, metallic=0.1)

    for role in ("albedo", "normal", "roughness", "metallic", "height", "ao"):
        handle.set_material_map(role, maps[role])  # type: ignore[arg-type]

    # Known exact ORM probe pixel
    handle.layer("AO").array[0, 0] = (200, 200, 200, 255)
    handle.layer("Roughness").array[0, 0] = (150, 150, 150, 255)
    handle.layer("Metallic").array[0, 0] = (50, 50, 50, 255)

    committed = staged.commit()
    resolver = DictBlobResolver(committed.new_rgba_blobs, committed.new_mask_blobs)

    out_dir = tmp_path / "pbr_export"
    res = export_document(
        committed.doc,
        resolver,
        out_dir,
        allowed_io_dirs=[tmp_path],
        format="pbr",
    )
    assert res["format"] == "pbr"
    assert res["orm_path"] is not None
    assert Path(res["descriptor_path"]).is_file()

    desc = orjson.loads(Path(res["descriptor_path"]).read_bytes())
    assert desc["orm_channels"] == {"r": "ao", "g": "roughness", "b": "metallic"}
    assert set(desc["maps"].keys()) >= {"albedo", "normal", "roughness", "metallic", "height", "ao", "orm"}

    # Verify channel-packed ORM pixel: R=AO(200), G=Roughness(150), B=Metallic(50)
    with Image.open(res["orm_path"]) as orm_img:
        assert orm_img.mode == "RGB"
        assert orm_img.size == (64, 64)
        assert orm_img.getpixel((0, 0)) == (200, 150, 50)
