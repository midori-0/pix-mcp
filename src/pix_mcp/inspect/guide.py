"""Dynamic scripting guide builder for `get-scripting-guide` and `pix://docs/scripting-guide`."""

from __future__ import annotations

from pix_mcp.assets import FontRegistry, list_palette_names
from pix_mcp.model import ALL_BLEND_MODES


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
- Pixel buffers (canvas-sized `(H, W, 4)` uint8 straight-alpha RGBA, indexed `[y, x]`):
  - `lyr.array` (writable NumPy array; read-only view if `lyr.locked` is True)
  - `lyr.to_pil()` / `lyr.from_pil(img)` (auto-converts mode, validates `(W, H)`)
  - `lyr.mask` (optional canvas-aligned `(H, W)` uint8 grayscale mask: `255`=visible, `0`=hidden)
  - `lyr.offset` (`(dx, dy)` on active cel or `GroupLayer`), `lyr.cel_opacity`, `lyr.translate(dx, dy, wrap=False)`
  - `lyr.to_indices(palette=None)` (`-1` transparent, `0..N-1` palette index), `lyr.from_indices(indices)`, `lyr.remap_palette(mapping)`
  - `lyr.clear()`, `lyr.fill(color)`, properties: `name`, `visible`, `opacity`, `blend_mode`, `locked`, `alpha_lock`, `clip_to_below`, `passthrough` (groups)
- Live compositing: `doc.composite(frame=None, include_reference=False) -> np.ndarray`
- Structural / batch operations (atomic & single-undo):
  - Layers: `doc.add_layer(name, kind="raster"|"group"|"reference", parent=None, index=None, blend_mode="normal", opacity=1.0)`, `doc.delete_layer(ref)`, `doc.duplicate_layer(ref, name=None)`, `doc.merge_down(ref=None)`, `doc.flatten_group(ref)`, `doc.flatten_all(include_reference=False)`
  - Animation & cels: `doc.frame = i`, `doc.add_frame(index=None, duration_ms=100, duplicate_from=None, link_layers=None)`, `doc.update_frame(index, duration_ms)`, `doc.delete_frame(index)`, `doc.link_cel(layer_ref, src_frame, dst_frame)`, `doc.unlink_cel(layer_ref, frame=None)`, `doc.update_cel(layer_ref, frame=None, offset_x=None, offset_y=None, opacity=None)`
  - Tags & palettes: `doc.set_tag(name, start_frame, end_frame, direction="forward"|"reverse"|"ping_pong")`, `doc.delete_tag(name)`, `doc.set_palette(colors=None, preset=None, palette_lock=None)`, `doc.extract_palette(max_colors=16, frame=None, set_as_palette=False)`
  - Canvas & metadata: `doc.resize_canvas(width, height, anchor="center", resample=None|"nearest"|"bilinear"|"lanczos"|"scale2x")`, `doc.crop(x=None, y=None, width=None, height=None, trim_transparent=False)`, `doc.set_background(color)`, `doc.set_symmetry(mode, cx=None, cy=None, radial_segments=6)`, `doc.set_tile_size(tile_w, tile_h)`, `doc.set_slice(name, x, y, w, h, nine_slice=None, pivot=None)`, `doc.delete_slice(name)`, `doc.delete_checkpoint(name)`, `doc.meta[key] = value`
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
  - `draw_text(arr, text, x, y, color, font_path=None, size=16, antialiased=True)`
  - `aa_draw(arr, draw_fn, supersample=4)` (premultiplied Lanczos downscale — zero dark fringes; `draw_fn(img, draw)`)
  - `flood_fill(arr, x, y, color, tolerance=0, connectivity=4)`
  - `stamp(dst, brush, x, y, opacity=1.0, blend_mode="normal", scale=1.0, angle_deg=0.0, pixel_art=False)`
- **Functional transforms & filters** (return a new array):
  - `outline(arr, color, connectivity=4|8, inside=False)`, `cleanup_orphans(arr, max_island_size=1)`
  - `scale2x(arr)`, `rotsprite(arr, angle_deg, expand=False)`
  - `dither(arr, palette, method="bayer2"|"bayer4"|"bayer8"|"floyd"|"atkinson"|"sierra")`
  - `ramp(base_color, steps=5, shadow_hue_shift=-20, highlight_hue_shift=15, light_range=(0.18, 0.90))`
  - `replace_color`, `recolor_ramp`, `gradient(w, h, color_a, color_b, mode="linear"|"radial"|"conic", angle=0, dither_method=None)`, `gradient_map`
  - `adjust_hsl`, `brightness_contrast`, `levels`, `invert`, `drop_shadow`, `gaussian_blur`, `sharpen`
  - `normal_map_from_height(heightmap, strength=2.0)`, `relight_2d(albedo, normal_map, light_dir, light_color, ambient)`
  - `apply_symmetry(arr, symmetry)`, `offset_wrap(arr, dx, dy)`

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

## Quick Idioms
```python
# Pixel-art sprite with OKLCH shading ramp + 1px outline
cols = pix.ops.ramp("#3b82f6", steps=4)
lyr = doc.layer()
pix.ops.pixel_circle(lyr.array, 16, 16, 10, cols[1], fill=True)
pix.ops.pixel_circle(lyr.array, 13, 13, 5, cols[3], fill=True)
lyr.array[:] = pix.ops.outline(lyr.array, "#111827", connectivity=4)

# Antialiased 2D illustration (works without skia-python)
pix.ops.aa_draw(doc.layer().array, lambda img, d: d.ellipse((32, 32, 224, 224), fill=(240, 90, 60, 255)), supersample=4)
```
"""
