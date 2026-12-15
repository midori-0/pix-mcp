"""Pydantic v2 domain models for pix-mcp documents, layers, frames, and cels."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .types import (
    RGBA,
    AdjustmentKind,
    BlendMode,
    MaterialRole,
    SymmetryMode,
    TagDirection,
    cel_key,
    new_cel_id,
    new_frame_id,
    new_layer_id,
    split_cel_key,
    validate_safe_id,
)

SCHEMA_VERSION = 1


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _validate_rgba(value: tuple[int, int, int, int]) -> RGBA:
    if len(value) != 4:
        raise ValueError(f"RGBA tuple must have 4 channels, got {len(value)}")
    r, g, b, a = (int(c) for c in value)
    for ch in (r, g, b, a):
        if not 0 <= ch <= 255:
            raise ValueError(f"RGBA channels must be in 0..255, got {value}")
    return (r, g, b, a)


class PaletteEntry(BaseModel):
    rgba: RGBA
    name: str | None = None

    @field_validator("rgba")
    @classmethod
    def _check_rgba(cls, v: RGBA) -> RGBA:
        return _validate_rgba(v)


class Symmetry(BaseModel):
    mode: SymmetryMode = "none"
    cx: float | None = None
    cy: float | None = None
    radial_segments: int = Field(default=6, ge=2, le=64)


class Slice(BaseModel):
    name: str
    x: int
    y: int
    w: int = Field(gt=0)
    h: int = Field(gt=0)
    nine_slice: tuple[int, int, int, int] | None = None
    pivot: tuple[int, int] | None = None

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Slice name must be non-empty.")
        return v


class Tag(BaseModel):
    name: str
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    direction: TagDirection = "forward"

    @model_validator(mode="after")
    def _check_range(self) -> Tag:
        if not self.name.strip():
            raise ValueError("Tag name must be non-empty.")
        if self.end_frame < self.start_frame:
            raise ValueError(
                f"Tag {self.name!r}: end_frame ({self.end_frame}) < start_frame ({self.start_frame})"
            )
        return self


class Frame(BaseModel):
    id: str = Field(default_factory=new_frame_id)
    duration_ms: int = Field(default=100, ge=1, le=600_000)

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return validate_safe_id(v, "frame_id")


class CelPlacement(BaseModel):
    """Per-(layer, frame) placement referencing a content-addressed cel_id."""

    cel_id: str
    offset_x: int = 0
    offset_y: int = 0
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("cel_id")
    @classmethod
    def _check_cel_id(cls, v: str) -> str:
        return validate_safe_id(v, "cel_id")


class OutlineEffect(BaseModel):
    kind: Literal["outline"] = "outline"
    enabled: bool = True
    color: RGBA = (0, 0, 0, 255)
    thickness: int = Field(default=1, ge=1, le=64)
    connectivity: Literal[4, 8] = 4
    position: Literal["outside", "inside", "center"] = "outside"

    @field_validator("color")
    @classmethod
    def _check_color(cls, v: RGBA) -> RGBA:
        return _validate_rgba(v)


class DropShadowEffect(BaseModel):
    kind: Literal["drop_shadow"] = "drop_shadow"
    enabled: bool = True
    color: RGBA = (0, 0, 0, 160)
    dx: int = 2
    dy: int = 2
    blur: float = Field(default=2.0, ge=0.0, le=128.0)

    @field_validator("color")
    @classmethod
    def _check_color(cls, v: RGBA) -> RGBA:
        return _validate_rgba(v)


class OuterGlowEffect(BaseModel):
    kind: Literal["outer_glow"] = "outer_glow"
    enabled: bool = True
    color: RGBA = (255, 255, 200, 200)
    radius: float = Field(default=4.0, ge=0.0, le=128.0)
    strength: float = Field(default=1.0, ge=0.0, le=5.0)

    @field_validator("color")
    @classmethod
    def _check_color(cls, v: RGBA) -> RGBA:
        return _validate_rgba(v)


class InnerShadowEffect(BaseModel):
    kind: Literal["inner_shadow"] = "inner_shadow"
    enabled: bool = True
    color: RGBA = (0, 0, 0, 160)
    dx: int = 2
    dy: int = 2
    blur: float = Field(default=2.0, ge=0.0, le=128.0)

    @field_validator("color")
    @classmethod
    def _check_color(cls, v: RGBA) -> RGBA:
        return _validate_rgba(v)


class ColorOverlayEffect(BaseModel):
    kind: Literal["color_overlay"] = "color_overlay"
    enabled: bool = True
    color: RGBA = (255, 255, 255, 255)
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    blend_mode: BlendMode = "normal"

    @field_validator("color")
    @classmethod
    def _check_color(cls, v: RGBA) -> RGBA:
        return _validate_rgba(v)


LayerEffect = Annotated[
    OutlineEffect
    | DropShadowEffect
    | OuterGlowEffect
    | InnerShadowEffect
    | ColorOverlayEffect,
    Field(discriminator="kind"),
]


class BaseLayer(BaseModel):
    id: str = Field(default_factory=new_layer_id)
    name: str
    visible: bool = True
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    blend_mode: BlendMode = "normal"
    locked: bool = False
    alpha_lock: bool = False
    clip_to_below: bool = False
    mask_hash: str | None = None
    parent_id: str | None = None
    effects: list[LayerEffect] = Field(default_factory=list)
    material_role: MaterialRole = "none"

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return validate_safe_id(v, "layer_id")

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        if not v:
            raise ValueError("Layer name must be non-empty.")
        return v


class RasterLayer(BaseLayer):
    kind: Literal["raster"] = "raster"


class GroupLayer(BaseLayer):
    kind: Literal["group"] = "group"
    passthrough: bool = True
    offset_x: int = 0
    offset_y: int = 0


class ReferenceLayer(BaseLayer):
    kind: Literal["reference"] = "reference"


class VectorLayer(BaseLayer):
    kind: Literal["vector"] = "vector"
    svg: str = ""
    offset_x: int = 0
    offset_y: int = 0
    font_files: list[str] = Field(default_factory=list)


class AdjustmentLayer(BaseLayer):
    kind: Literal["adjustment"] = "adjustment"
    adjustment: AdjustmentKind = "hsl"
    params: dict[str, Any] = Field(default_factory=dict)


Layer = Annotated[
    RasterLayer | GroupLayer | ReferenceLayer | VectorLayer | AdjustmentLayer,
    Field(discriminator="kind"),
]


class Document(BaseModel):
    """Root persistent document model (serialized to manifest.json)."""

    schema_version: int = SCHEMA_VERSION
    id: str
    name: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    background: Literal["transparent"] | RGBA = "transparent"
    palette: list[PaletteEntry] = Field(default_factory=list)
    palette_lock: bool = False
    tile_size: tuple[int, int] | None = None
    symmetry: Symmetry = Field(default_factory=Symmetry)
    slices: list[Slice] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    layers: list[Layer] = Field(default_factory=list)
    frames: list[Frame] = Field(default_factory=list)
    cel_contents: dict[str, str] = Field(default_factory=dict)
    cels: dict[str, CelPlacement] = Field(default_factory=dict)
    tags: list[Tag] = Field(default_factory=list)

    selection_hash: str | None = None
    active_layer_id: str | None = None

    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return validate_safe_id(v, "image_id")

    @field_validator("background")
    @classmethod
    def _check_background(
        cls, v: Literal["transparent"] | RGBA
    ) -> Literal["transparent"] | RGBA:
        if v == "transparent":
            return v
        return _validate_rgba(v)

    @field_validator("tile_size")
    @classmethod
    def _check_tile_size(cls, v: tuple[int, int] | None) -> tuple[int, int] | None:
        if v is None:
            return None
        tw, th = int(v[0]), int(v[1])
        if tw <= 0 or th <= 0:
            raise ValueError(f"tile_size dimensions must be > 0, got {(tw, th)}")
        return (tw, th)

    @model_validator(mode="after")
    def _validate_integrity(self) -> Document:
        layer_map: dict[str, Layer] = {}
        for layer in self.layers:
            if layer.id in layer_map:
                raise ValueError(f"Duplicate layer id: {layer.id!r}")
            layer_map[layer.id] = layer

        for layer in self.layers:
            if layer.parent_id is not None:
                parent = layer_map.get(layer.parent_id)
                if parent is None:
                    raise ValueError(
                        f"Layer {layer.id!r} references missing parent_id {layer.parent_id!r}"
                    )
                if parent.kind != "group":
                    raise ValueError(
                        f"Layer {layer.id!r} parent {layer.parent_id!r} must be a GroupLayer"
                    )
                # Detect cycles
                seen = {layer.id}
                cur: str | None = layer.parent_id
                while cur is not None:
                    if cur in seen:
                        raise ValueError(f"Cycle detected in layer hierarchy involving {layer.id!r}")
                    seen.add(cur)
                    cur = layer_map[cur].parent_id

        frame_ids = {f.id for f in self.frames}
        if len(frame_ids) != len(self.frames):
            raise ValueError("Duplicate frame ids detected.")

        for key, placement in self.cels.items():
            lid, fid = split_cel_key(key)
            if lid not in layer_map:
                raise ValueError(f"Cel placement references missing layer_id {lid!r}")
            if layer_map[lid].kind in ("group", "vector", "adjustment"):
                raise ValueError(
                    f"Layer {lid!r} (kind={layer_map[lid].kind!r}) cannot hold cel placements"
                )
            if fid not in frame_ids:
                raise ValueError(f"Cel placement references missing frame_id {fid!r}")
            if placement.cel_id not in self.cel_contents:
                raise ValueError(
                    f"Cel placement ({lid}, {fid}) references missing cel_id {placement.cel_id!r}"
                )

        if self.active_layer_id is not None and self.active_layer_id not in layer_map:
            self.active_layer_id = None

        return self

    @classmethod
    def create_default(
        cls,
        *,
        doc_id: str,
        name: str,
        width: int,
        height: int,
        empty_blob_hash: str,
        background: Literal["transparent"] | RGBA = "transparent",
        palette: list[PaletteEntry] | None = None,
        palette_lock: bool = False,
        tile_size: tuple[int, int] | None = None,
    ) -> Document:
        """Create a new document with Frame 0 (100ms) and editable 'Layer 1'."""
        layer = RasterLayer(name="Layer 1")
        frame = Frame(duration_ms=100)
        cid = new_cel_id()
        return cls(
            id=doc_id,
            name=name,
            width=width,
            height=height,
            background=background,
            palette=list(palette) if palette else [],
            palette_lock=palette_lock,
            tile_size=tile_size,
            layers=[layer],
            frames=[frame],
            cel_contents={cid: empty_blob_hash},
            cels={cel_key(layer.id, frame.id): CelPlacement(cel_id=cid)},
            active_layer_id=layer.id,
        )

    def background_rgba(self) -> RGBA:
        if self.background == "transparent":
            return (0, 0, 0, 0)
        return self.background

    def get_layer(self, layer_id: str) -> Layer:
        for layer in self.layers:
            if layer.id == layer_id:
                return layer
        available = [f"{l.name} ({l.id})" for l in self.layers]
        raise KeyError(f"Layer {layer_id!r} not found. Available layers: {available}")

    def find_layer(self, ref: str | int | None = None) -> Layer:
        """Resolve layer by None (active/first raster), ID, exact name, or bottom-to-top index."""
        if ref is None:
            if self.active_layer_id is not None:
                for layer in self.layers:
                    if layer.id == self.active_layer_id:
                        return layer
            for layer in self.layers:
                if layer.kind == "raster":
                    return layer
            if self.layers:
                return self.layers[0]
            raise KeyError("Document has no layers.")

        if isinstance(ref, int):
            if -len(self.layers) <= ref < len(self.layers):
                return self.layers[ref]
            raise IndexError(
                f"Layer index {ref} out of range (0..{len(self.layers) - 1})."
            )

        # Match ID first
        for layer in self.layers:
            if layer.id == ref:
                return layer
        # Match exact name
        matches = [l for l in self.layers if l.name == ref]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            ids = [m.id for m in matches]
            raise ValueError(
                f"Ambiguous layer name {ref!r} matches multiple layers: {ids}. Use layer_id."
            )
        available = [f"{l.name} ({l.id})" for l in self.layers]
        raise KeyError(f"Layer {ref!r} not found. Available layers: {available}")

    def children_of(self, parent_id: str | None) -> list[Layer]:
        """Return direct children of parent_id in bottom-to-top z-order."""
        return [layer for layer in self.layers if layer.parent_id == parent_id]

    def descendants_of(self, group_id: str) -> list[Layer]:
        """Return all descendants of group_id in depth-first order."""
        result: list[Layer] = []
        for child in self.children_of(group_id):
            result.append(child)
            if child.kind == "group":
                result.extend(self.descendants_of(child.id))
        return result

    def ancestors_of(self, layer_id: str) -> list[GroupLayer]:
        """Return ancestor GroupLayers from immediate parent up to root."""
        layer_map = {l.id: l for l in self.layers}
        ancestors: list[GroupLayer] = []
        cur = layer_map[layer_id].parent_id
        while cur is not None:
            parent = layer_map[cur]
            if parent.kind == "group":
                ancestors.append(parent)
            cur = parent.parent_id
        return ancestors

    def effective_group_offset(self, layer_id: str) -> tuple[int, int]:
        """Sum of (offset_x, offset_y) across all ancestor GroupLayers."""
        dx, dy = 0, 0
        for group in self.ancestors_of(layer_id):
            dx += group.offset_x
            dy += group.offset_y
        return (dx, dy)

    def get_frame(self, frame_index: int) -> Frame:
        if 0 <= frame_index < len(self.frames):
            return self.frames[frame_index]
        raise IndexError(
            f"Frame index {frame_index} out of range (valid: 0..{len(self.frames) - 1})."
        )

    def frame_index_by_id(self, frame_id: str) -> int:
        for i, frame in enumerate(self.frames):
            if frame.id == frame_id:
                return i
        raise KeyError(f"Frame id {frame_id!r} not found.")

    def get_cel(self, layer_id: str, frame_id: str) -> CelPlacement | None:
        return self.cels.get(cel_key(layer_id, frame_id))

    def set_cel(self, layer_id: str, frame_id: str, placement: CelPlacement) -> None:
        self.cels[cel_key(layer_id, frame_id)] = placement

    def remove_cel(self, layer_id: str, frame_id: str) -> CelPlacement | None:
        return self.cels.pop(cel_key(layer_id, frame_id), None)

    def iter_cels(self) -> Iterator[tuple[str, str, CelPlacement]]:
        for key, placement in self.cels.items():
            lid, fid = split_cel_key(key)
            yield lid, fid, placement

    def referenced_blob_hashes(self) -> set[str]:
        """Return every blob hash referenced by this document manifest."""
        hashes: set[str] = set()
        used_cels = {p.cel_id for p in self.cels.values()}
        for cid, bhash in self.cel_contents.items():
            if cid in used_cels:
                hashes.add(bhash)
        for layer in self.layers:
            if layer.mask_hash is not None:
                hashes.add(layer.mask_hash)
        if self.selection_hash is not None:
            hashes.add(self.selection_hash)
        return hashes

    def prune_unused_cel_contents(self) -> None:
        """Drop any cel_contents entries no longer referenced by any CelPlacement."""
        used = {p.cel_id for p in self.cels.values()}
        stale = [cid for cid in self.cel_contents if cid not in used]
        for cid in stale:
            del self.cel_contents[cid]

    def touch(self) -> None:
        self.updated_at = _utc_now_iso()

    def clone(self) -> Document:
        """Deep copy of the document manifest."""
        return self.model_copy(deep=True)
