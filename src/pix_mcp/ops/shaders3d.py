"""Headless GLSL fragment shaders (ModernGL), vectorized 2D SDFs, and 3D-to-2D mesh rendering."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from pix_mcp.engine import premul_resize

from .color import ColorLike, PaletteLike, parse_color
from .primitives import outline as apply_outline

ProjectionMode = Literal["orthographic", "perspective"]
ShadingMode = Literal["lambert", "toon", "flat", "normal", "unlit"]

_GL_CTX: Any | None = None

_FULLSCREEN_VERT = """#version 330
in vec2 in_pos;
out vec2 v_uv;
uniform int u_flip_y;
void main() {
    vec2 uv = in_pos * 0.5 + 0.5;
    v_uv = (u_flip_y != 0) ? vec2(uv.x, 1.0 - uv.y) : uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""


def _get_moderngl_context() -> Any:
    """Create or reuse a headless standalone ModernGL context (EGL -> default -> OSMesa)."""
    global _GL_CTX
    if _GL_CTX is not None:
        return _GL_CTX
    try:
        import moderngl
    except ImportError as exc:
        raise RuntimeError(
            "GLSL shader execution requires `moderngl` (install with `pip install pix-mcp[3d]`)."
        ) from exc

    errors: list[str] = []
    attempts: list[dict[str, Any]] = [
        {"backend": "egl"},
        {},
        {"backend": "osmesa"},
    ]
    for kwargs in attempts:
        try:
            ctx = moderngl.create_standalone_context(**kwargs)
            _GL_CTX = ctx
            return ctx
        except Exception as exc:
            errors.append(f"{kwargs or 'default'}: {exc}")
    raise RuntimeError(
        "Failed to create headless OpenGL context via moderngl: " + "; ".join(errors)
    )


def _glsl_type_for_uniform(val: Any) -> tuple[str, Any]:
    if isinstance(val, bool):
        return "int", int(val)
    if isinstance(val, (int, np.integer)):
        return "int", int(val)
    if isinstance(val, (float, np.floating)):
        return "float", float(val)
    if isinstance(val, np.ndarray):
        flat = val.astype(np.float32)
        if flat.shape == (4, 4):
            return "mat4", tuple(flat.ravel().tolist())
        if flat.shape == (3, 3):
            return "mat3", tuple(flat.ravel().tolist())
        vals = tuple(float(v) for v in flat.ravel().tolist())
    elif isinstance(val, (tuple, list)):
        vals = tuple(float(v) for v in val)
    else:
        raise TypeError(f"Unsupported uniform value type: {type(val).__name__}")

    if len(vals) == 2:
        return "vec2", vals
    if len(vals) == 3:
        return "vec3", vals
    if len(vals) == 4:
        return "vec4", vals
    raise ValueError(f"Uniform sequence must have length 2, 3, or 4 (or 3x3/4x4 matrix), got {len(vals)}")


def _prepare_fragment_source(
    fragment_glsl: str,
    uniform_decls: dict[str, str],
    sampler_names: list[str],
) -> str:
    src = fragment_glsl.strip()
    if "#version" in src:
        return src

    header_lines = [
        "#version 330",
        "in vec2 v_uv;",
        "out vec4 fragColor;",
    ]
    # Auto-declare standard & user uniforms not already declared in user source
    for uname, gtype in uniform_decls.items():
        if not re.search(rf"\buniform\s+\w+\s+{re.escape(uname)}\b", src):
            header_lines.append(f"uniform {gtype} {uname};")
    for sname in sampler_names:
        if not re.search(rf"\buniform\s+sampler2D\s+{re.escape(sname)}\b", src):
            header_lines.append(f"uniform sampler2D {sname};")

    body = src
    if "void mainImage" in src and not re.search(r"\bvoid\s+main\s*\(", src):
        body = (
            src
            + "\nvoid main() {\n"
            + "    vec2 fragCoord = v_uv * u_resolution;\n"
            + "    mainImage(fragColor, fragCoord);\n"
            + "}\n"
        )
    return "\n".join(header_lines) + "\n" + body + "\n"


def _format_glsl_error(source: str, err: Exception) -> str:
    numbered = "\n".join(f"{i + 1:3d}: {line}" for i, line in enumerate(source.splitlines()))
    return f"GLSL shader compilation failed: {err}\n--- Fragment Shader Source ---\n{numbered}"


def shader(
    width: int,
    height: int,
    fragment_glsl: str,
    *,
    uniforms: dict[str, Any] | None = None,
    inputs: dict[str, np.ndarray] | None = None,
    flip_y: bool = True,
    repeat_inputs: bool = False,
) -> np.ndarray:
    """Execute a headless GLSL fragment shader via ModernGL and return `(H, W, 4)` uint8 RGBA.

    Auto-provides `#version 330`, `in vec2 v_uv`, `out vec4 fragColor`, and `uniform vec2 u_resolution`
    if `#version` is omitted. Also supports Shadertoy-style `void mainImage(out vec4 fragColor, in vec2 fragCoord)`.
    """
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Shader output dimensions must be > 0, got {(w, h)}")

    ctx = _get_moderngl_context()
    all_uniforms: dict[str, Any] = {"u_resolution": (float(w), float(h))}
    if uniforms:
        all_uniforms.update(uniforms)

    typed_uniforms: dict[str, tuple[str, Any]] = {
        k: _glsl_type_for_uniform(v) for k, v in all_uniforms.items()
    }
    sampler_names = list(inputs.keys()) if inputs else []
    frag_src = _prepare_fragment_source(
        fragment_glsl,
        {k: t for k, (t, _) in typed_uniforms.items()},
        sampler_names,
    )

    prog = None
    fbo = None
    color_tex = None
    vbo = None
    vao = None
    input_textures: list[Any] = []
    try:
        try:
            prog = ctx.program(vertex_shader=_FULLSCREEN_VERT, fragment_shader=frag_src)
        except Exception as exc:
            raise RuntimeError(_format_glsl_error(frag_src, exc)) from exc

        if "u_flip_y" in prog:
            prog["u_flip_y"].value = 1 if flip_y else 0
        for uname, (_, uval) in typed_uniforms.items():
            if uname in prog:
                prog[uname].value = uval

        if inputs:
            for unit, (name, raw) in enumerate(inputs.items()):
                arr = np.asarray(raw)
                if arr.ndim == 2:
                    if np.issubdtype(arr.dtype, np.floating):
                        g = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
                    else:
                        g = np.clip(arr, 0, 255).astype(np.uint8)
                    rgba = np.stack([g, g, g, np.full_like(g, 255)], axis=-1)
                elif arr.ndim == 3 and arr.shape[2] == 4:
                    rgba = np.ascontiguousarray(arr, dtype=np.uint8)
                elif arr.ndim == 3 and arr.shape[2] == 3:
                    rgba = np.empty((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
                    rgba[..., :3] = np.ascontiguousarray(arr, dtype=np.uint8)
                    rgba[..., 3] = 255
                else:
                    raise ValueError(f"Shader input {name!r} must be 2D, RGB, or RGBA, got {arr.shape}")
                ih, iw = rgba.shape[0], rgba.shape[1]
                tex = ctx.texture((iw, ih), 4, rgba.tobytes())
                tex.repeat_x = bool(repeat_inputs)
                tex.repeat_y = bool(repeat_inputs)
                tex.use(location=unit)
                input_textures.append(tex)
                if name in prog:
                    prog[name].value = unit

        color_tex = ctx.texture((w, h), 4)
        fbo = ctx.framebuffer(color_attachments=[color_tex])
        fbo.use()
        ctx.viewport = (0, 0, w, h)
        ctx.clear(0.0, 0.0, 0.0, 0.0)

        quad = np.array(
            [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
            dtype=np.float32,
        )
        vbo = ctx.buffer(quad.tobytes())
        vao = ctx.simple_vertex_array(prog, vbo, "in_pos")
        vao.render(mode=5)  # GL_TRIANGLE_STRIP

        raw_bytes = fbo.read(components=4, alignment=1)
        out = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((h, w, 4)).copy()
        if flip_y:
            out = np.ascontiguousarray(out[::-1])
        out[out[..., 3] == 0] = 0
        return out
    finally:
        for tex in input_textures:
            tex.release()
        if vao is not None:
            vao.release()
        if vbo is not None:
            vbo.release()
        if fbo is not None:
            fbo.release()
        if color_tex is not None:
            color_tex.release()
        if prog is not None:
            prog.release()


# ---- Pure-NumPy Vectorized 2D SDF Evaluator (zero GPU dependency) ----


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    span = max(1e-6, edge1 - edge0)
    t = np.clip((x - np.float32(edge0)) / np.float32(span), np.float32(0.0), np.float32(1.0))
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def sdf_eval(
    width: int,
    height: int,
    sdf_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    fill_color: ColorLike = (255, 255, 255, 255),
    stroke_color: ColorLike | None = None,
    stroke_width: float = 0.0,
    aa_width: float = 1.5,
    background: ColorLike = (0, 0, 0, 0),
    normalized: bool = False,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Evaluate a pure-NumPy 2D Signed Distance Field function into an antialiased `(H, W, 4)` RGBA array.

    `sdf_fn(x, y)` receives float32 2D grids (`x`, `y`) in pixel coords (or `[-1, 1]` if `normalized=True`)
    and returns signed distance `d` (`< 0` inside, `> 0` outside).
    """
    w, h = int(width), int(height)
    if normalized:
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        aa = float(aa_width) * (2.0 / max(1, min(w, h)))
        sw = float(stroke_width) * (2.0 / max(1, min(w, h)))
    else:
        xs = np.arange(w, dtype=np.float32) + np.float32(0.5)
        ys = np.arange(h, dtype=np.float32) + np.float32(0.5)
        aa = float(aa_width)
        sw = float(stroke_width)

    xg, yg = np.meshgrid(xs, ys)
    dist = np.asarray(sdf_fn(xg, yg), dtype=np.float32)
    if dist.shape != (h, w):
        raise ValueError(f"sdf_fn must return shape {(h, w)}, got {dist.shape}")

    half_aa = max(1e-5, aa * 0.5)
    fill_cov = (np.float32(1.0) - _smoothstep(-half_aa, half_aa, dist))[..., None]

    bg_rgba = np.array(parse_color(background, palette), dtype=np.float32) / np.float32(255.0)
    fill_rgba = np.array(parse_color(fill_color, palette), dtype=np.float32) / np.float32(255.0)

    # Start with premultiplied background
    out_a = np.full((h, w, 1), bg_rgba[3], dtype=np.float32)
    out_rgb_p = np.broadcast_to(bg_rgba[:3] * bg_rgba[3], (h, w, 3)).copy()

    # Composite fill over background
    fa = fill_cov * fill_rgba[3]
    out_rgb_p = fill_rgba[:3] * fa + out_rgb_p * (np.float32(1.0) - fa)
    out_a = fa + out_a * (np.float32(1.0) - fa)

    # Optional crisp antialiased stroke centered on d == 0
    if stroke_color is not None and sw > 0.0:
        st_rgba = np.array(parse_color(stroke_color, palette), dtype=np.float32) / np.float32(255.0)
        st_dist = np.abs(dist) - np.float32(sw * 0.5)
        st_cov = (np.float32(1.0) - _smoothstep(-half_aa, half_aa, st_dist))[..., None]
        sa = st_cov * st_rgba[3]
        out_rgb_p = st_rgba[:3] * sa + out_rgb_p * (np.float32(1.0) - sa)
        out_a = sa + out_a * (np.float32(1.0) - sa)

    nonzero = out_a > np.float32(1e-6)
    safe_a = np.where(nonzero, out_a, np.float32(1.0))
    rgb = np.where(nonzero, np.clip(out_rgb_p / safe_a, 0.0, 1.0), np.float32(0.0))

    res = np.empty((h, w, 4), dtype=np.uint8)
    res[..., :3] = np.rint(rgb * np.float32(255.0)).astype(np.uint8)
    res[..., 3:4] = np.rint(np.clip(out_a, 0.0, 1.0) * np.float32(255.0)).astype(np.uint8)
    res[res[..., 3] == 0] = 0
    return res


# ---- Pure-NumPy Vectorized 3D Mesh Rasterizer (RGBA + Normal + Depth) ----


def _builtin_primitive_mesh(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Generate clean closed triangle mesh `(vertices, faces)` for built-in 3D primitives."""
    key = name.strip().lower()
    try:
        import trimesh

        if key in ("box", "cube"):
            m = trimesh.creation.box(extents=(1.2, 1.2, 1.2))
        elif key == "sphere":
            m = trimesh.creation.uv_sphere(radius=0.75, count=(24, 24))
        elif key == "icosphere":
            m = trimesh.creation.icosphere(subdivisions=3, radius=0.75)
        elif key == "cylinder":
            m = trimesh.creation.cylinder(radius=0.55, height=1.3, sections=28)
        elif key == "cone":
            m = trimesh.creation.cone(radius=0.65, height=1.35, sections=28)
        elif key == "torus":
            m = trimesh.creation.torus(major_radius=0.6, minor_radius=0.24, major_sections=32, minor_sections=18)
        elif key == "capsule":
            m = trimesh.creation.capsule(height=0.8, radius=0.38, count=(16, 16))
        elif key == "octahedron":
            verts = np.array(
                [
                    [0.0, 0.85, 0.0],
                    [0.85, 0.0, 0.0],
                    [0.0, 0.0, 0.85],
                    [-0.85, 0.0, 0.0],
                    [0.0, 0.0, -0.85],
                    [0.0, -0.85, 0.0],
                ],
                dtype=np.float32,
            )
            faces = np.array(
                [
                    [0, 2, 1],
                    [0, 3, 2],
                    [0, 4, 3],
                    [0, 1, 4],
                    [5, 1, 2],
                    [5, 2, 3],
                    [5, 3, 4],
                    [5, 4, 1],
                ],
                dtype=np.int32,
            )
            return verts, faces
        else:
            raise ValueError(
                f"Unknown primitive {name!r}. Supported: box, cube, sphere, icosphere, cylinder, cone, torus, capsule, octahedron."
            )
        return np.asarray(m.vertices, dtype=np.float32), np.asarray(m.faces, dtype=np.int32)
    except ImportError:
        # Pure-NumPy fallback for cube and octahedron when trimesh is not installed
        if key in ("box", "cube"):
            s = 0.6
            verts = np.array(
                [
                    [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
                    [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s],
                ],
                dtype=np.float32,
            )
            faces = np.array(
                [
                    [4, 5, 6], [4, 6, 7], [1, 0, 3], [1, 3, 2],
                    [0, 4, 7], [0, 7, 3], [5, 1, 2], [5, 2, 6],
                    [3, 7, 6], [3, 6, 2], [0, 1, 5], [0, 5, 4],
                ],
                dtype=np.int32,
            )
            return verts, faces
        raise RuntimeError(
            f"Primitive {name!r} requires `trimesh` (install with `pip install pix-mcp[3d]`)."
        )


def _load_mesh(mesh_or_path: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(mesh_or_path, tuple) and len(mesh_or_path) == 2:
        verts = np.asarray(mesh_or_path[0], dtype=np.float32)
        faces = np.asarray(mesh_or_path[1], dtype=np.int32)
        return verts, faces

    if isinstance(mesh_or_path, str):
        cand = Path(mesh_or_path)
        if not cand.is_file() and cand.suffix.lower() not in (
            ".obj", ".stl", ".ply", ".glb", ".gltf", ".off"
        ):
            return _builtin_primitive_mesh(mesh_or_path)
        mesh_or_path = cand

    if isinstance(mesh_or_path, Path):
        try:
            import trimesh
        except ImportError as exc:
            raise RuntimeError(
                "Loading 3D mesh files requires `trimesh` (install with `pip install pix-mcp[3d]`)."
            ) from exc
        loaded = trimesh.load(str(mesh_or_path), force="mesh")
        if hasattr(loaded, "dump"):
            loaded = loaded.dump(concatenate=True)
        return np.asarray(loaded.vertices, dtype=np.float32), np.asarray(loaded.faces, dtype=np.int32)

    # Duck-type trimesh.Trimesh / Scene
    if hasattr(mesh_or_path, "vertices") and hasattr(mesh_or_path, "faces"):
        return (
            np.asarray(mesh_or_path.vertices, dtype=np.float32),
            np.asarray(mesh_or_path.faces, dtype=np.int32),
        )
    if hasattr(mesh_or_path, "dump"):
        merged = mesh_or_path.dump(concatenate=True)
        return np.asarray(merged.vertices, dtype=np.float32), np.asarray(merged.faces, dtype=np.int32)

    raise TypeError(
        "mesh_or_path must be a primitive name, file path, trimesh.Trimesh, or (vertices, faces) tuple."
    )


def _euler_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (mz @ my @ mx).astype(np.float32)


def _look_at_basis(
    eye: np.ndarray, target: np.ndarray, up: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fwd = target - eye
    fwd_len = float(np.linalg.norm(fwd))
    fwd = fwd / max(1e-6, fwd_len)
    right = np.cross(fwd, up)
    r_len = float(np.linalg.norm(right))
    if r_len < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        right = right / r_len
    cam_up = np.cross(right, fwd)
    return right.astype(np.float32), cam_up.astype(np.float32), fwd.astype(np.float32)


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(np.float32(1e-6), lens)).astype(np.float32)


def _rasterize_mesh_core(
    verts_world: np.ndarray,
    faces: np.ndarray,
    width: int,
    height: int,
    *,
    projection: ProjectionMode,
    camera_pos: tuple[float, float, float],
    look_at: tuple[float, float, float],
    up: tuple[float, float, float],
    fov_deg: float,
    ortho_scale: float | None,
    shading: ShadingMode,
    base_rgb: np.ndarray,
    light_dir: tuple[float, float, float],
    ambient: float,
    toon_steps: int,
    rim_strength: float,
    specular: float,
    shininess: float,
) -> dict[str, np.ndarray]:
    eye = np.array(camera_pos, dtype=np.float32)
    tgt = np.array(look_at, dtype=np.float32)
    up_v = np.array(up, dtype=np.float32)
    right, cam_up, fwd = _look_at_basis(eye, tgt, up_v)

    # Transform vertices to camera space (X right, Y up, Z forward depth > 0)
    rel = verts_world - eye[None, :]
    cx = rel @ right
    cy = rel @ cam_up
    cz = rel @ fwd
    cam_verts = np.stack([cx, cy, cz], axis=-1).astype(np.float32)

    # Vertex and face normals in camera space
    vn_world = _compute_vertex_normals(verts_world, faces)
    vn_cam = np.stack([vn_world @ right, vn_world @ cam_up, -(vn_world @ fwd)], axis=-1)
    vn_len = np.maximum(np.float32(1e-6), np.linalg.norm(vn_cam, axis=1, keepdims=True))
    vn_cam = (vn_cam / vn_len).astype(np.float32)

    aspect = float(width) / max(1.0, float(height))
    if projection == "orthographic":
        if ortho_scale is None:
            rad = float(np.max(np.linalg.norm(verts_world - tgt[None, :], axis=1)))
            half_h = max(0.25, rad * 1.18)
        else:
            half_h = max(1e-4, float(ortho_scale) * 0.5)
        half_w = half_h * aspect
        ndc_x = cx / np.float32(half_w)
        ndc_y = cy / np.float32(half_h)
        scr_x = (ndc_x * np.float32(0.5) + np.float32(0.5)) * np.float32(width)
        scr_y = (np.float32(0.5) - ndc_y * np.float32(0.5)) * np.float32(height)
        valid_v = np.ones(len(verts_world), dtype=bool)
    elif projection == "perspective":
        near = np.float32(0.05)
        f = np.float32(1.0 / math.tan(math.radians(max(5.0, min(160.0, float(fov_deg))) * 0.5)))
        valid_v = cz > near
        safe_z = np.where(valid_v, cz, near)
        ndc_x = (cx * f / np.float32(aspect)) / safe_z
        ndc_y = (cy * f) / safe_z
        scr_x = (ndc_x * np.float32(0.5) + np.float32(0.5)) * np.float32(width)
        scr_y = (np.float32(0.5) - ndc_y * np.float32(0.5)) * np.float32(height)
    else:
        raise ValueError(f"Unsupported projection {projection!r}. Use orthographic or perspective.")

    # Gather per-triangle screen coords and cull degenerate / backfacing triangles
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    x0, y0, z0 = scr_x[f0], scr_y[f0], cz[f0]
    x1, y1, z1 = scr_x[f1], scr_y[f1], cz[f1]
    x2, y2, z2 = scr_x[f2], scr_y[f2], cz[f2]

    # Screen-space signed area (Y-down: CCW front-facing in 3D maps to negative 2D area)
    area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    tri_valid = valid_v[f0] & valid_v[f1] & valid_v[f2] & (area < np.float32(-1e-4))
    keep_idx = np.nonzero(tri_valid)[0]

    zbuf = np.full((height, width), np.float32(np.inf), dtype=np.float32)
    nbuf = np.zeros((height, width, 3), dtype=np.float32)
    hit = np.zeros((height, width), dtype=bool)

    use_flat = shading == "flat"
    if use_flat:
        e1 = cam_verts[f1] - cam_verts[f0]
        e2 = cam_verts[f2] - cam_verts[f0]
        fn_cam = np.cross(e1, e2)
        fn_cam[..., 2] = -fn_cam[..., 2]
        fn_len = np.maximum(np.float32(1e-6), np.linalg.norm(fn_cam, axis=1, keepdims=True))
        fn_cam = (fn_cam / fn_len).astype(np.float32)

    for ti in keep_idx.tolist():
        ax, ay, az = float(x0[ti]), float(y0[ti]), float(z0[ti])
        bx, by, bz = float(x1[ti]), float(y1[ti]), float(z1[ti])
        cx_s, cy_s, cz_s = float(x2[ti]), float(y2[ti]), float(z2[ti])

        min_x = max(0, int(math.floor(min(ax, bx, cx_s))))
        max_x = min(width - 1, int(math.ceil(max(ax, bx, cx_s))))
        min_y = max(0, int(math.floor(min(ay, by, cy_s))))
        max_y = min(height - 1, int(math.ceil(max(ay, by, cy_s))))
        if min_x > max_x or min_y > max_y:
            continue

        px = np.arange(min_x, max_x + 1, dtype=np.float32) + np.float32(0.5)
        py = np.arange(min_y, max_y + 1, dtype=np.float32) + np.float32(0.5)
        gx, gy = np.meshgrid(px, py)

        inv_a = np.float32(1.0 / float(area[ti]))
        w0 = ((bx - gx) * (cy_s - gy) - (by - gy) * (cx_s - gx)) * inv_a
        w1 = ((cx_s - gx) * (ay - gy) - (cy_s - gy) * (ax - gx)) * inv_a
        w2 = np.float32(1.0) - w0 - w1

        inside = (w0 >= np.float32(-1e-5)) & (w1 >= np.float32(-1e-5)) & (w2 >= np.float32(-1e-5))
        if not np.any(inside):
            continue

        z_interp = w0 * np.float32(az) + w1 * np.float32(bz) + w2 * np.float32(cz_s)
        sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        closer = inside & (z_interp < sub_z)
        if not np.any(closer):
            continue

        sub_z[closer] = z_interp[closer]
        hit[min_y : max_y + 1, min_x : max_x + 1][closer] = True
        sub_n = nbuf[min_y : max_y + 1, min_x : max_x + 1]
        if use_flat:
            sub_n[closer] = fn_cam[ti]
        else:
            n0 = vn_cam[f0[ti]]
            n1 = vn_cam[f1[ti]]
            n2 = vn_cam[f2[ti]]
            ni = (
                w0[..., None] * n0
                + w1[..., None] * n1
                + w2[..., None] * n2
            )
            sub_n[closer] = ni[closer]

    # Normalize interpolated normals
    n_len = np.maximum(np.float32(1e-6), np.linalg.norm(nbuf, axis=-1, keepdims=True))
    N = np.where(hit[..., None], nbuf / n_len, np.array([0.0, 0.0, 1.0], dtype=np.float32))

    # Build normalized depth map in [0, 1] (0 = closest surface, 1 = farthest/background)
    depth_norm = np.ones((height, width), dtype=np.float32)
    if np.any(hit):
        z_vals = zbuf[hit]
        z_min = float(z_vals.min())
        z_max = float(z_vals.max())
        z_span = max(1e-5, z_max - z_min)
        depth_norm[hit] = (z_vals - np.float32(z_min)) / np.float32(z_span)

    # Normal pass RGBA (OpenGL tangent/view-space encoding)
    normal_rgba = np.zeros((height, width, 4), dtype=np.uint8)
    normal_rgba[hit, 0] = np.rint((N[hit, 0] * 0.5 + 0.5) * 255.0).astype(np.uint8)
    normal_rgba[hit, 1] = np.rint((N[hit, 1] * 0.5 + 0.5) * 255.0).astype(np.uint8)
    normal_rgba[hit, 2] = np.rint((N[hit, 2] * 0.5 + 0.5) * 255.0).astype(np.uint8)
    normal_rgba[hit, 3] = 255

    # Lighting evaluation
    L = np.array(light_dir, dtype=np.float32)
    L = L / max(np.float32(1e-6), np.linalg.norm(L))
    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H_vec = L + V
    H_vec = H_vec / max(np.float32(1e-6), np.linalg.norm(H_vec))

    ndotl = np.clip(np.sum(N * L.reshape(1, 1, 3), axis=-1), np.float32(0.0), np.float32(1.0))
    ndotv = np.clip(N[..., 2], np.float32(0.0), np.float32(1.0))
    ndoth = np.clip(np.sum(N * H_vec.reshape(1, 1, 3), axis=-1), np.float32(0.0), np.float32(1.0))

    if shading == "normal":
        rgba = normal_rgba.copy()
    elif shading == "unlit":
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[hit, :3] = np.rint(np.clip(base_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgba[hit, 3] = 255
    else:
        amb = np.float32(np.clip(ambient, 0.0, 1.0))
        if shading == "toon":
            steps = max(2, int(toon_steps))
            diff = np.floor(ndotl * np.float32(steps)) / np.float32(steps - 1)
            diff = np.clip(diff, np.float32(0.0), np.float32(1.0))
            spec_term = np.where(
                np.power(ndoth, np.float32(max(1.0, shininess))) > np.float32(0.55),
                np.float32(specular),
                np.float32(0.0),
            )
            rim_term = np.where(
                np.power(np.float32(1.0) - ndotv, np.float32(2.5)) > np.float32(0.55),
                np.float32(rim_strength),
                np.float32(0.0),
            )
        else:  # lambert / flat
            diff = ndotl
            spec_term = np.power(ndoth, np.float32(max(1.0, shininess))) * np.float32(specular)
            rim_term = np.power(np.float32(1.0) - ndotv, np.float32(3.0)) * np.float32(rim_strength)

        lit = (
            base_rgb.reshape(1, 1, 3) * (amb + (np.float32(1.0) - amb) * diff[..., None])
            + spec_term[..., None]
            + rim_term[..., None]
        )
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[hit, :3] = np.rint(np.clip(lit[hit], 0.0, 1.0) * 255.0).astype(np.uint8)
        rgba[hit, 3] = 255

    return {"rgba": rgba, "normal": normal_rgba, "depth": depth_norm}


def render_mesh(
    mesh_or_path: Any,
    width: int,
    height: int,
    *,
    rotation: tuple[float, float, float] = (20.0, 35.0, 0.0),
    scale: float = 1.0,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    projection: ProjectionMode = "orthographic",
    camera_pos: tuple[float, float, float] = (0.0, 0.0, 3.0),
    look_at: tuple[float, float, float] = (0.0, 0.0, 0.0),
    up: tuple[float, float, float] = (0.0, 1.0, 0.0),
    fov_deg: float = 45.0,
    ortho_scale: float | None = None,
    shading: ShadingMode = "lambert",
    base_color: ColorLike = (180, 195, 215, 255),
    light_dir: tuple[float, float, float] = (0.45, 0.65, 0.60),
    ambient: float = 0.22,
    toon_steps: int = 4,
    rim_strength: float = 0.15,
    specular: float = 0.2,
    shininess: float = 24.0,
    outline_color: ColorLike | None = None,
    outline_thickness: int = 1,
    supersample: int = 1,
    passes: Literal["rgba", "all"] | Sequence[Literal["rgba", "normal", "depth"]] = "rgba",
    palette: PaletteLike | None = None,
) -> np.ndarray | dict[str, np.ndarray]:
    """Render a 3D mesh or primitive to 2D RGBA (and optionally synchronized `normal` & `depth` passes).

    `mesh_or_path` accepts a built-in primitive name (`box`, `sphere`, `icosphere`, `cylinder`,
    `cone`, `torus`, `capsule`, `octahedron`), a `.obj/.stl/.ply/.glb` file path, a `trimesh.Trimesh`,
    or a `(vertices, faces)` tuple.
    """
    w, h = int(width), int(height)
    ss = max(1, int(supersample))
    if w <= 0 or h <= 0:
        raise ValueError(f"Render dimensions must be > 0, got {(w, h)}")

    verts, faces = _load_mesh(mesh_or_path)
    if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Expected vertices (N, 3) and faces (M, 3), got {verts.shape}, {faces.shape}")

    # Center mesh around its bounding-box center so rotation orbits naturally
    bbox_center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    centered = (verts - bbox_center[None, :]) * np.float32(scale)
    rot_m = _euler_matrix(float(rotation[0]), float(rotation[1]), float(rotation[2]))
    transformed = (centered @ rot_m.T) + np.array(offset, dtype=np.float32)[None, :]

    base_rgba = parse_color(base_color, palette)
    base_rgb = np.array(base_rgba[:3], dtype=np.float32) / np.float32(255.0)

    rendered = _rasterize_mesh_core(
        transformed,
        faces,
        w * ss,
        h * ss,
        projection=projection,
        camera_pos=camera_pos,
        look_at=look_at,
        up=up,
        fov_deg=fov_deg,
        ortho_scale=ortho_scale,
        shading=shading,
        base_rgb=base_rgb,
        light_dir=light_dir,
        ambient=ambient,
        toon_steps=toon_steps,
        rim_strength=rim_strength,
        specular=specular,
        shininess=shininess,
    )

    rgba = rendered["rgba"]
    normal = rendered["normal"]
    depth = rendered["depth"]
    if ss > 1:
        rgba = premul_resize(rgba, w, h, resample="lanczos")
        normal = premul_resize(normal, w, h, resample="nearest")
        depth = depth.reshape(h, ss, w, ss).mean(axis=(1, 3)).astype(np.float32)

    if outline_color is not None and outline_thickness > 0:
        for _ in range(int(outline_thickness)):
            rgba = apply_outline(
                rgba,
                outline_color,
                palette=palette,
            )

    if passes == "rgba":
        return rgba
    if passes == "all":
        return {"rgba": rgba, "normal": normal, "depth": depth}
    out: dict[str, np.ndarray] = {}
    all_map = {"rgba": rgba, "normal": normal, "depth": depth}
    for p in passes:
        if p not in all_map:
            raise ValueError(f"Unknown render pass {p!r}. Valid: rgba, normal, depth.")
        out[p] = all_map[p]
    return out
