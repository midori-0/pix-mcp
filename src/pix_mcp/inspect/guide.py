"""Dynamic scripting guide builder for `get-scripting-guide` and `pix://docs/scripting-guide`."""

from __future__ import annotations

from pix_mcp.assets import FontRegistry, list_palette_names
from pix_mcp.model import ALL_BLEND_MODES, ALL_MATERIAL_ROLES


def build_scripting_guide(
    available_libs: dict[str, str],
    font_registry: FontRegistry | None = None,
) -> str:
    reg = font_registry or FontRegistry()
    fonts_info = reg.list_fonts()
    palettes = list_palette_names()
    libs_lines = "\n".join(
        f"- `{name}` (`{ver}`)" for name, ver in sorted(available_libs.items())
    )
    blend_list = ", ".join(f"`{m}`" for m in ALL_BLEND_MODES)
    role_list = ", ".join(f"`{r}`" for r in ALL_MATERIAL_ROLES if r != "none")

    return f"""# `pix-mcp` Python Scripting Guide

Scripts execute in a **process-isolated warm Python worker** with atomic rollback on exception or timeout.

## Pre-Injected Globals
- `pix`: session handle (`pix.ref`, `pix.create_image`, `pix.color`, `pix.ops`, `pix.palettes`, `pix.fonts`, `pix.available_libs`)
- `doc`: active mutable `DocumentHandle` (when `image_id` is passed; `doc.frame` defaults to passed `frame` or `0`)
- Convenience imports: `np` (NumPy), `Image`, `ImageDraw` (Pillow), `math`
- Optional return value: assign `result = <JSON-serializable value>` to include structured output in the tool response.

## `pix` Session API
- `pix.color(value, palette=None) -> (r, g, b, a)`: accepts `"#rgb"`, `"#rgba"`, `"#rrggbb"`, `"#rrggbbaa"`, `(r, g, b)`, `(r, g, b, a)`, `"transparent"`, CSS color names, palette swatch names, or integer palette indices.
- `pix.ref(id_or_name)`: read-only view of any other open document (`.composite(frame=0)`, `.layer(ref=None, frame=0)`, `.palette`, `.meta`, `.width`, `.height`, `.frames`, `.layers`).
- `pix.create_image(name, width, height, background="transparent", palette_preset=None, palette=None, palette_lock=False, tile_size=None)`: allowed when `run-script(image_id=None)` (at most one per call).

## `doc` & `layer` API
- Access layers: `lyr = doc.layer(ref=None)` (`None` = active/first raster, `str` = ID or exact name, `int` = bottom-to-top index).
- Layer kinds: `"raster"`, `"group"`, `"reference"`, `"vector"` (non-destructive SVG via `resvg_py`), `"adjustment"` (non-destructive live adjustment).
- Pixel buffers (`raster` / `reference`, canvas-sized `(H, W, 4)` uint8 straight-alpha RGBA, indexed `[y, x]`):
  - `lyr.array` (writable NumPy array; read-only view if `lyr.locked` is True)
  - `lyr.to_pil()` / `lyr.from_pil(img)` (auto-converts mode, validates `(W, H)`)
  - `lyr.mask` (optional canvas-aligned `(H, W)` uint8 grayscale mask: `255`=visible, `0`=hidden)
  - `lyr.offset` (`(dx, dy)` on active cel, `GroupLayer`, or `VectorLayer`), `lyr.cel_opacity`, `lyr.translate(dx, dy, wrap=False)`
  - `lyr.to_indices(palette=None)` (`-1` transparent, `0..N-1` palette index), `lyr.from_indices(indices)`, `lyr.remap_palette(mapping)`
  - `lyr.clear()`, `lyr.fill(color)`, properties: `name`, `visible`, `opacity`, `blend_mode`, `locked`, `alpha_lock`, `clip_to_below`, `passthrough` (groups), `material_role`
- Vector layers (`kind="vector"`):
  - `doc.add_vector_layer(name, svg, offset=(0, 0), font_files=None, ...)`
  - `lyr.svg`, `lyr.font_files`, `lyr.offset`, `lyr.rasterize()` (auto re-renders crisply on `doc.resize_canvas`)
- Non-destructive layer effects (`outline`, `drop_shadow`, `outer_glow`, `inner_shadow`, `color_overlay`):
  - `lyr.add_effect(kind, **kwargs)`, `lyr.remove_effect(index_or_kind)`, `lyr.clear_effects()`, `lyr.effects`
- Non-destructive adjustment layers (`hsl`, `levels`, `brightness_contrast`, `gradient_map`, `invert`, `posterize`, `dither`):
  - `doc.add_adjustment_layer(name, adjustment, clip_to_below=False, **params)`, `lyr.adjustment`, `lyr.params`
- PBR material maps ({role_list}):
  - `doc.set_material_map(role, arr, name=None, visible=None)` (accepts 2D float `[0..1]`, 2D uint8, RGB, or RGBA; exports via `export-image(..., format="pbr")`)
- Live compositing: `doc.composite(frame=None, include_reference=False) -> np.ndarray`
- Structural / batch operations (atomic & single-undo):
  - Layers: `doc.add_layer(...)`, `doc.delete_layer(ref)`, `doc.duplicate_layer(ref, name=None)`, `doc.merge_down(ref=None)`, `doc.flatten_group(ref)`, `doc.flatten_all(include_reference=False)`
  - Animation & cels: `doc.frame = i`, `doc.add_frame(...)`, `doc.update_frame(index, duration_ms)`, `doc.delete_frame(index)`, `doc.link_cel(...)`, `doc.unlink_cel(...)`, `doc.update_cel(...)`
  - High-level animation helpers: `doc.tween_offset(layer, start_f, end_f, start_off, end_off, easing="linear", link_source_cel=True)`, `doc.tween_opacity(...)`, `doc.tween_transform(..., pixel_art=True)`, `doc.cycle_palette(layer, start_idx, end_idx, frame_count=None)`
  - Tags & palettes: `doc.set_tag(name, start_frame, end_frame, direction="forward"|"reverse"|"ping_pong")`, `doc.delete_tag(name)`, `doc.set_palette(...)`, `doc.extract_palette(...)`
  - Canvas & metadata: `doc.resize_canvas(width, height, anchor="center", resample=None|"nearest"|"bilinear"|"lanczos"|"scale2x")`, `doc.crop(...)`, `doc.set_background(color)`, `doc.set_symmetry(...)`, `doc.set_tile_size(tile_w, tile_h)`, `doc.set_slice(...)`, `doc.delete_slice(name)`, `doc.delete_checkpoint(name)`, `doc.meta[key] = value`
  - Selection (`(H, W)` uint8 mask, hard or feathered): `doc.select_rect`, `doc.select_ellipse`, `doc.select_polygon`, `doc.select_wand`, `doc.select_by_color`, `doc.select_from_alpha`, `doc.invert_selection`, `doc.grow_selection`, `doc.shrink_selection`, `doc.feather_selection`, `doc.clear_selection`, `with doc.ignore_selection():`

## Deterministic Commit Guards (Applied Automatically)
1. **Lock**: `layer.locked=True` makes `layer.array` read-only immediately.
2. **Selection**: Pre-existing selection blends modified pixels via premultiplied-alpha lerp (`w = selection / 255.0`).
3. **Alpha-lock**: `layer.alpha_lock=True` preserves pre-script alpha and keeps transparent pixels `(0, 0, 0, 0)`.
4. **Palette-lock**: `doc.palette_lock=True` snaps modified `alpha > 0` pixels to nearest OKLab palette color (runs last).

## `pix.ops` Toolkit
- **In-place drawing** (mutates `arr` and returns `arr`):
  - `pixel_line`, `pixel_circle(..., fill=False)`, `pixel_ellipse(..., fill=False)`, `pixel_polygon(..., fill=False)`, `pixel_bezier`
  - `draw_pixel_text(arr, text, x, y, color, font="8x8", scale=1, spacing=1)`
  - `draw_text(arr, text, x, y, color, font_path=None, size=16, antialiased=True, letter_spacing=0.0)`
  - `measure_text(text, font_path=None, font=None, size=16, scale=1, letter_spacing=0.0) -> dict`
  - `aa_draw(arr, draw_fn, supersample=4)` (premultiplied Lanczos downscale — zero dark fringes)
  - `flood_fill(arr, x, y, color, tolerance=0, connectivity=4)`
  - `stamp(dst, brush, x, y, opacity=1.0, blend_mode="normal", scale=1.0, angle_deg=0.0, pixel_art=False)`
- **Functional transforms & filters** (return a new array):
  - `outline(arr, color, connectivity=4|8, inside=False)`, `cleanup_orphans(arr, max_island_size=1)`
  - `scale2x(arr)`, `rotsprite(arr, angle_deg, expand=False)`
  - `dither(arr, palette, method="bayer2"|"bayer4"|"bayer8"|"floyd"|"atkinson"|"sierra")`
  - `ramp(base_color, steps=5, shadow_hue_shift=-20, highlight_hue_shift=15, light_range=(0.18, 0.90))`
  - `replace_color`, `recolor_ramp`, `gradient(...)`, `gradient_map`
  - `adjust_hsl`, `brightness_contrast`, `levels`, `invert`, `drop_shadow`, `gaussian_blur`, `sharpen`
  - `normal_map_from_height`, `relight_2d`, `apply_symmetry`, `offset_wrap`
- **Seamless procedural noise & PBR materials**:
  - `periodic_perlin`, `periodic_fbm`, `periodic_ridged`, `periodic_voronoi(w, h, cells_x=6, mode="f2_minus_f1"|"f1"|"f2"|"cell_id"|"all")`
  - `wrap_sobel`, `height_to_normal(height, strength=2.0, wrap=True, flip_y=False)`, `cavity_ao`, `curvature_map`, `height_to_pbr(height, ...)`
- **Headless GLSL shaders, 2D SDFs & 3D-to-2D mesh rendering**:
  - `shader(w, h, fragment_glsl, uniforms=None, inputs=None)` (headless ModernGL; auto-provides `v_uv`, `u_resolution`, and Shadertoy `mainImage`)
  - `sdf_eval(w, h, sdf_fn, fill_color=..., stroke_color=None, stroke_width=0.0, aa_width=1.5)` (pure-NumPy antialiased 2D SDFs)
  - `render_mesh(mesh_or_path, w, h, rotation=(20, 35, 0), projection="orthographic"|"perspective", shading="lambert"|"toon"|"flat"|"normal"|"unlit", outline_color=None, passes="rgba"|"all")`
- **2D FK rigging, smears & tilesets**:
  - `Bone`, `render_fk_rig(w, h, bones, root=..., pixel_art=True)`, `smear_frame(prev_arr, next_arr, steps=5, color_tint=None)`, `resolve_easing(name)`
  - `slice_tileset`, `assemble_tileset`, `validate_tileset_seams`, `preview_autotile_map(tiles, grid, mode="indices"|"bitmask4")`

## Supported W3C Blend Modes (16)
{blend_list}

## Bundled Palettes ({len(palettes)})
{", ".join(f"`{p}`" for p in palettes)}

## Fonts
- Built-in bitmap fonts (zero dependencies): {", ".join(f"`{f}`" for f in fonts_info["builtin"])}
- Discovered `.bdf`: {", ".join(fonts_info["bdf"]) or "(none)"}
- Discovered `.ttf`/`.otf`: {", ".join(fonts_info["ttf_otf"]) or "(none)"}

## Installed Libraries
{libs_lines}
"""
