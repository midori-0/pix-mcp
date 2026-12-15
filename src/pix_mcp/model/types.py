"""Core type aliases, constants, and ID/slug helpers for pix-mcp."""

from __future__ import annotations

import re
import secrets
from collections.abc import Iterable
from typing import Literal

RGBA = tuple[int, int, int, int]

BlendMode = Literal[
    "normal",
    "multiply",
    "screen",
    "overlay",
    "darken",
    "lighten",
    "add",
    "subtract",
    "soft_light",
    "hard_light",
    "difference",
    "exclusion",
    "hue",
    "saturation",
    "color",
    "luminosity",
]

ALL_BLEND_MODES: tuple[BlendMode, ...] = (
    "normal",
    "multiply",
    "screen",
    "overlay",
    "darken",
    "lighten",
    "add",
    "subtract",
    "soft_light",
    "hard_light",
    "difference",
    "exclusion",
    "hue",
    "saturation",
    "color",
    "luminosity",
)

LayerKind = Literal["raster", "group", "reference", "vector", "adjustment"]

MaterialRole = Literal[
    "none",
    "albedo",
    "normal",
    "roughness",
    "metallic",
    "height",
    "ao",
    "emissive",
]

ALL_MATERIAL_ROLES: tuple[MaterialRole, ...] = (
    "none",
    "albedo",
    "normal",
    "roughness",
    "metallic",
    "height",
    "ao",
    "emissive",
)

AdjustmentKind = Literal[
    "hsl",
    "levels",
    "brightness_contrast",
    "gradient_map",
    "invert",
    "posterize",
    "dither",
]

EffectKind = Literal[
    "outline",
    "drop_shadow",
    "outer_glow",
    "inner_shadow",
    "color_overlay",
]

TagDirection = Literal["forward", "reverse", "ping_pong"]
SymmetryMode = Literal["none", "vertical", "horizontal", "quad", "radial"]
AnchorMode = Literal[
    "top_left",
    "top",
    "top_right",
    "left",
    "center",
    "right",
    "bottom_left",
    "bottom",
    "bottom_right",
]
ResampleMode = Literal["nearest", "bilinear", "lanczos", "scale2x"]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SLUG_STRIP_RE = re.compile(r"[^a-z0-9_-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def validate_safe_id(value: str, label: str = "id") -> str:
    """Validate an identifier (image_id, checkpoint name, internal id) against path traversal."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid {label}: must be a non-empty string.")
    if "\x00" in value or "/" in value or "\\" in value or ".." in value or ":" in value:
        raise ValueError(
            f"Invalid {label} {value!r}: must not contain path separators, '..', ':', or NUL bytes."
        )
    if not _SAFE_ID_RE.match(value):
        raise ValueError(
            f"Invalid {label} {value!r}: must start with alphanumeric and contain only "
            "A-Z, a-z, 0-9, '.', '_', '-' (max 64 chars)."
        )
    return value


def sanitize_slug(name: str, existing_ids: Iterable[str] = ()) -> str:
    """Generate a human-readable sanitized slug, appending a short hex suffix on collision."""
    existing = set(existing_ids)
    raw = name.strip().lower()
    raw = _SLUG_STRIP_RE.sub("_", raw)
    raw = _MULTI_UNDERSCORE_RE.sub("_", raw).strip("_-")
    if not raw or not raw[0].isalnum():
        raw = f"img_{raw}" if raw else "image"
    base = raw[:48].rstrip("_-") or "image"
    if base not in existing:
        return base
    for _ in range(100):
        candidate = f"{base}_{secrets.token_hex(2)}"
        if candidate not in existing:
            return candidate
    return f"{base}_{secrets.token_hex(4)}"


def new_layer_id() -> str:
    return f"lyr_{secrets.token_hex(4)}"


def new_frame_id() -> str:
    return f"frm_{secrets.token_hex(4)}"


def new_cel_id() -> str:
    return f"cel_{secrets.token_hex(6)}"


def cel_key(layer_id: str, frame_id: str) -> str:
    """Stable JSON-safe dict key for (layer_id, frame_id) -> CelPlacement."""
    if ":" in layer_id or ":" in frame_id:
        raise ValueError(f"IDs cannot contain ':': layer_id={layer_id!r}, frame_id={frame_id!r}")
    return f"{layer_id}:{frame_id}"


def split_cel_key(key: str) -> tuple[str, str]:
    layer_id, sep, frame_id = key.partition(":")
    if not sep or not layer_id or not frame_id:
        raise ValueError(f"Malformed cel key: {key!r}")
    return layer_id, frame_id
