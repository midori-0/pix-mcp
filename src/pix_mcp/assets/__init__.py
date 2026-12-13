"""Built-in assets: curated palettes and zero-dependency bitmap fonts."""

from .fonts import BUILTIN_FONTS, BitmapFont, FontRegistry
from .palettes import PALETTE_PRESETS, get_palette_preset, list_palette_names

__all__ = [
    "BUILTIN_FONTS",
    "PALETTE_PRESETS",
    "BitmapFont",
    "FontRegistry",
    "get_palette_preset",
    "list_palette_names",
]
