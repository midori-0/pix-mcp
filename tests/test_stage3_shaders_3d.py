"""Stage 3 tests: Headless GLSL shaders (ModernGL), vectorized 2D SDFs, and 3D-to-2D mesh rasterizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from pix_mcp.ops import OpsNamespace


def test_headless_glsl_shader_uniforms_inputs_and_error_diagnostics() -> None:
    ops = OpsNamespace()

    # 1. Concise auto-header shader with uniforms (flip_y=True -> y=0 at top!)
    out = ops.shader(
        64,
        64,
        """
        void main() {
            fragColor = vec4(v_uv.x, v_uv.y, u_blue, 1.0);
        }
        """,
        uniforms={"u_blue": 0.5},
    )
    assert out.shape == (64, 64, 4) and out.dtype == np.uint8
    # Top-left: u~0, v~0 -> R near 0, G near 0, B~128
    assert out[0, 0, 0] < 10 and out[0, 0, 1] < 10 and 120 <= out[0, 0, 2] <= 135
    # Bottom-right: u~1, v~1 -> R near 255, G near 255
    assert out[63, 63, 0] > 245 and out[63, 63, 1] > 245

    # 2. Shadertoy mainImage convention + input texture sampling (inverting RGB)
    src = np.zeros((32, 32, 4), dtype=np.uint8)
    src[:, :] = (200, 50, 100, 255)
    inv = ops.shader(
        32,
        32,
        """
        void mainImage(out vec4 fragColor, in vec2 fragCoord) {
            vec2 uv = fragCoord / u_resolution;
            vec4 c = texture(u_src, uv);
            fragColor = vec4(1.0 - c.rgb, c.a);
        }
        """,
        inputs={"u_src": src},
    )
    assert inv.shape == (32, 32, 4)
    assert abs(int(inv[16, 16, 0]) - 55) <= 2
    assert abs(int(inv[16, 16, 1]) - 205) <= 2
    assert abs(int(inv[16, 16, 2]) - 155) <= 2

    # 3. Compile error yields clean numbered GLSL diagnostics
    with pytest.raises(RuntimeError, match="GLSL shader compilation failed"):
        ops.shader(16, 16, "void main() { fragColor = broken_symbol; }")


def test_pure_numpy_sdf_eval_fill_and_stroke() -> None:
    ops = OpsNamespace()
    img = ops.sdf_eval(
        64,
        64,
        lambda x, y: np.hypot(x - 32.0, y - 32.0) - 20.0,
        fill_color="#2288ff",
        stroke_color="#ffffff",
        stroke_width=3.0,
        aa_width=1.5,
    )
    assert img.shape == (64, 64, 4) and img.dtype == np.uint8
    # Center is solid blue fill
    assert tuple(img[32, 32]) == (0x22, 0x88, 0xFF, 255)
    # Perimeter (r=20 -> x=52, y=32) is white stroke
    assert img[32, 52, 0] > 220 and img[32, 52, 1] > 220 and img[32, 52, 2] > 220
    # Corner is transparent
    assert img[0, 0, 3] == 0


def test_render_mesh_primitives_passes_toon_outline_and_file_loading(tmp_path: Path) -> None:
    ops = OpsNamespace()

    # 1. Built-in torus with all 3 synchronized passes (rgba, normal, depth)
    passes = ops.render_mesh(
        "torus",
        96,
        96,
        rotation=(25.0, 40.0, 0.0),
        shading="lambert",
        base_color=(210, 140, 90, 255),
        passes="all",
    )
    assert isinstance(passes, dict)
    assert set(passes.keys()) == {"rgba", "normal", "depth"}
    rgba, normal, depth = passes["rgba"], passes["normal"], passes["depth"]
    assert rgba.shape == (96, 96, 4) and normal.shape == (96, 96, 4) and depth.shape == (96, 96)
    # Torus hole in center is transparent, ring pixels are opaque
    assert rgba[48, 48, 3] == 0
    assert np.count_nonzero(rgba[..., 3] > 0) > 1500
    # Normal pass & depth pass match RGBA silhouette exactly
    assert np.array_equal(rgba[..., 3] > 0, normal[..., 3] > 0)
    assert np.all(depth[rgba[..., 3] == 0] == 1.0)
    assert float(depth[rgba[..., 3] > 0].min()) < 0.05

    # 2. Perspective toon shading + crisp pixel-art outline + supersample
    toon = ops.render_mesh(
        "icosphere",
        64,
        64,
        projection="perspective",
        shading="toon",
        toon_steps=3,
        base_color="#44cc88",
        outline_color="#111111",
        outline_thickness=1,
        supersample=2,
    )
    assert isinstance(toon, np.ndarray)
    assert toon.shape == (64, 64, 4)
    assert toon[32, 32, 3] == 255 and toon[0, 0, 3] == 0
    # Outline color pixels exist around silhouette
    assert np.any(np.all(toon == np.array([0x11, 0x11, 0x11, 255], dtype=np.uint8), axis=-1))

    # 3. Loading real .obj file via trimesh + direct Trimesh object
    obj_path = tmp_path / "box.obj"
    box_mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    box_mesh.export(str(obj_path))
    r_file = ops.render_mesh(obj_path, 48, 48, rotation=(30.0, 45.0, 0.0))
    r_mem = ops.render_mesh(box_mesh, 48, 48, rotation=(30.0, 45.0, 0.0))
    assert np.array_equal(r_file, r_mem)
    assert r_file[24, 24, 3] == 255
