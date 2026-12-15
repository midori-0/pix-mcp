"""Rendering and compositing engine for pix-mcp."""

from .blend import (
    BLEND_FUNCTIONS,
    apply_blend_mode,
    blend_atop,
    blend_over,
    float_to_rgba_u8,
    rgba_u8_to_float,
)
from .compositor import (
    BlobResolver,
    DictBlobResolver,
    composite_frame,
    composite_layer_isolated,
    composite_onion_skin,
    shift_rgba,
)
from .effects import (
    apply_adjustment_layer,
    apply_layer_effects,
    render_svg_to_rgba,
)
from .premul import (
    from_premul,
    premul_gaussian_blur,
    premul_lerp,
    premul_resize,
    premul_sharpen,
    to_premul,
)

__all__ = [
    "BLEND_FUNCTIONS",
    "BlobResolver",
    "DictBlobResolver",
    "apply_adjustment_layer",
    "apply_blend_mode",
    "apply_layer_effects",
    "blend_atop",
    "blend_over",
    "composite_frame",
    "composite_layer_isolated",
    "composite_onion_skin",
    "float_to_rgba_u8",
    "from_premul",
    "premul_gaussian_blur",
    "premul_lerp",
    "premul_resize",
    "premul_sharpen",
    "render_svg_to_rgba",
    "rgba_u8_to_float",
    "shift_rgba",
    "to_premul",
]
