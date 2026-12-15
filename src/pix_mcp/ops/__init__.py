"""High-leverage pixel-art & general 2D art operations (`pix.ops`)."""

from __future__ import annotations

from functools import partial
from typing import Any

from pix_mcp.assets.fonts import FontRegistry

from .animation import (
    Bone,
    render_fk_rig,
    resolve_easing,
    smear_frame,
)
from .art2d import (
    aa_draw,
    adjust_hsl,
    apply_symmetry,
    brightness_contrast,
    draw_text,
    drop_shadow,
    flood_fill,
    gaussian_blur,
    gradient,
    gradient_map,
    invert,
    levels,
    measure_text,
    normal_map_from_height,
    offset_wrap,
    recolor_ramp,
    relight_2d,
    replace_color,
    sharpen,
    stamp,
)
from .color import (
    ColorLike,
    PaletteLike,
    nearest_palette_indices,
    parse_color,
    resolve_palette_rgba,
    rgb_to_oklab,
    snap_pixels_to_palette,
)
from .primitives import (
    DitherMethod,
    cleanup_orphans,
    dither,
    draw_pixel_text,
    outline,
    pixel_bezier,
    pixel_circle,
    pixel_ellipse,
    pixel_line,
    pixel_polygon,
    ramp,
    rotsprite,
    scale2x,
)
from .procedural import (
    VoronoiMetric,
    VoronoiMode,
    cavity_ao,
    curvature_map,
    height_to_normal,
    height_to_pbr,
    periodic_fbm,
    periodic_perlin,
    periodic_ridged,
    periodic_voronoi,
    wrap_sobel,
)
from .shaders3d import (
    ProjectionMode,
    ShadingMode,
    render_mesh,
    sdf_eval,
    shader,
)
from .tileset import (
    TileEdge,
    assemble_tileset,
    preview_autotile_map,
    slice_tileset,
    validate_tileset_seams,
)


class OpsNamespace:
    """Bound `pix.ops` namespace aware of configured `--fonts-dir`."""

    def __init__(self, font_registry: FontRegistry | None = None) -> None:
        self._font_registry = font_registry or FontRegistry()
        self.pixel_line = pixel_line
        self.pixel_circle = pixel_circle
        self.pixel_ellipse = pixel_ellipse
        self.pixel_polygon = pixel_polygon
        self.pixel_bezier = pixel_bezier
        self.outline = outline
        self.cleanup_orphans = cleanup_orphans
        self.rotsprite = rotsprite
        self.scale2x = scale2x
        self.dither = dither
        self.ramp = ramp
        self.draw_pixel_text: Any = partial(
            draw_pixel_text, font_registry=self._font_registry
        )
        self.aa_draw = aa_draw
        self.flood_fill = flood_fill
        self.replace_color = replace_color
        self.recolor_ramp = recolor_ramp
        self.gradient = gradient
        self.gradient_map = gradient_map
        self.adjust_hsl = adjust_hsl
        self.brightness_contrast = brightness_contrast
        self.levels = levels
        self.invert = invert
        self.drop_shadow = drop_shadow
        self.gaussian_blur = gaussian_blur
        self.sharpen = sharpen
        self.normal_map_from_height = normal_map_from_height
        self.relight_2d = relight_2d
        self.apply_symmetry = apply_symmetry
        self.offset_wrap = offset_wrap
        self.stamp = stamp
        self.draw_text: Any = partial(draw_text, font_registry=self._font_registry)
        self.measure_text: Any = partial(measure_text, font_registry=self._font_registry)
        # Seamless procedural noise & PBR material synthesis
        self.periodic_perlin = periodic_perlin
        self.periodic_fbm = periodic_fbm
        self.periodic_ridged = periodic_ridged
        self.periodic_voronoi = periodic_voronoi
        self.wrap_sobel = wrap_sobel
        self.height_to_normal = height_to_normal
        self.cavity_ao = cavity_ao
        self.curvature_map = curvature_map
        self.height_to_pbr = height_to_pbr
        # Headless GLSL shaders, 2D SDFs, and 3D-to-2D mesh rendering
        self.shader = shader
        self.sdf_eval = sdf_eval
        self.render_mesh = render_mesh
        # Animation rigging, smears, and easing
        self.Bone = Bone
        self.render_fk_rig = render_fk_rig
        self.smear_frame = smear_frame
        self.resolve_easing = resolve_easing
        # Tileset & autotile helpers
        self.slice_tileset = slice_tileset
        self.assemble_tileset = assemble_tileset
        self.validate_tileset_seams = validate_tileset_seams
        self.preview_autotile_map = preview_autotile_map


__all__ = [
    "Bone",
    "ColorLike",
    "DitherMethod",
    "OpsNamespace",
    "PaletteLike",
    "ProjectionMode",
    "ShadingMode",
    "TileEdge",
    "VoronoiMetric",
    "VoronoiMode",
    "aa_draw",
    "adjust_hsl",
    "apply_symmetry",
    "assemble_tileset",
    "brightness_contrast",
    "cavity_ao",
    "cleanup_orphans",
    "curvature_map",
    "dither",
    "draw_pixel_text",
    "draw_text",
    "drop_shadow",
    "flood_fill",
    "gaussian_blur",
    "gradient",
    "gradient_map",
    "height_to_normal",
    "height_to_pbr",
    "invert",
    "levels",
    "measure_text",
    "nearest_palette_indices",
    "normal_map_from_height",
    "offset_wrap",
    "outline",
    "parse_color",
    "periodic_fbm",
    "periodic_perlin",
    "periodic_ridged",
    "periodic_voronoi",
    "pixel_bezier",
    "pixel_circle",
    "pixel_ellipse",
    "pixel_line",
    "pixel_polygon",
    "preview_autotile_map",
    "ramp",
    "recolor_ramp",
    "relight_2d",
    "render_fk_rig",
    "render_mesh",
    "replace_color",
    "resolve_easing",
    "resolve_palette_rgba",
    "rgb_to_oklab",
    "rotsprite",
    "scale2x",
    "sdf_eval",
    "shader",
    "sharpen",
    "slice_tileset",
    "smear_frame",
    "snap_pixels_to_palette",
    "stamp",
    "validate_tileset_seams",
    "wrap_sobel",
]
