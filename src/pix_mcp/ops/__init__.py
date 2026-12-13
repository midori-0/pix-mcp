"""High-leverage pixel-art & general 2D art operations (`pix.ops`)."""

from __future__ import annotations

from functools import partial
from typing import Any

from pix_mcp.assets.fonts import FontRegistry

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


__all__ = [
    "ColorLike",
    "DitherMethod",
    "OpsNamespace",
    "PaletteLike",
    "aa_draw",
    "adjust_hsl",
    "apply_symmetry",
    "brightness_contrast",
    "cleanup_orphans",
    "dither",
    "draw_pixel_text",
    "draw_text",
    "drop_shadow",
    "flood_fill",
    "gaussian_blur",
    "gradient",
    "gradient_map",
    "invert",
    "levels",
    "nearest_palette_indices",
    "normal_map_from_height",
    "offset_wrap",
    "outline",
    "parse_color",
    "pixel_bezier",
    "pixel_circle",
    "pixel_ellipse",
    "pixel_line",
    "pixel_polygon",
    "ramp",
    "recolor_ramp",
    "relight_2d",
    "replace_color",
    "resolve_palette_rgba",
    "rgb_to_oklab",
    "rotsprite",
    "scale2x",
    "sharpen",
    "snap_pixels_to_palette",
    "stamp",
]
