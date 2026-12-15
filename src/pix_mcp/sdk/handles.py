"""Injected `pix` and `doc` scripting SDK handles for pix-mcp scripts."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from pix_mcp.assets import FontRegistry, get_palette_preset, list_palette_names
from pix_mcp.engine import (
    composite_frame,
    composite_layer_isolated,
    premul_resize,
    render_svg_to_rgba,
    shift_rgba,
)
from pix_mcp.model import (
    ALL_MATERIAL_ROLES,
    RGBA,
    AdjustmentKind,
    AdjustmentLayer,
    AnchorMode,
    BlendMode,
    CelPlacement,
    ColorOverlayEffect,
    Document,
    DropShadowEffect,
    Frame,
    GroupLayer,
    InnerShadowEffect,
    Layer,
    LayerEffect,
    LayerKind,
    MaterialRole,
    OuterGlowEffect,
    OutlineEffect,
    PaletteEntry,
    RasterLayer,
    ReferenceLayer,
    ResampleMode,
    Slice,
    Symmetry,
    SymmetryMode,
    Tag,
    TagDirection,
    VectorLayer,
    new_cel_id,
    sanitize_slug,
    validate_safe_id,
)
from pix_mcp.ops import (
    ColorLike,
    OpsNamespace,
    PaletteLike,
    nearest_palette_indices,
    offset_wrap,
    parse_color,
    resolve_easing,
    resolve_palette_rgba,
    scale2x,
    stamp,
)
from pix_mcp.storage.hashing import hash_rgba

from .libs import detect_available_libs
from .staging import CommitResult, ReadOnlyDiskBlobStore, StagedDocument

SelectionCombineMode = Literal["replace", "add", "subtract", "intersect"]


def _compute_anchor_offset(
    old_w: int, old_h: int, new_w: int, new_h: int, anchor: AnchorMode
) -> tuple[int, int]:
    horiz = {"left": 0, "center": (new_w - old_w) // 2, "right": new_w - old_w}
    vert = {"top": 0, "center": (new_h - old_h) // 2, "bottom": new_h - old_h}
    mapping: dict[str, tuple[int, int]] = {
        "top_left": (horiz["left"], vert["top"]),
        "top": (horiz["center"], vert["top"]),
        "top_right": (horiz["right"], vert["top"]),
        "left": (horiz["left"], vert["center"]),
        "center": (horiz["center"], vert["center"]),
        "right": (horiz["right"], vert["center"]),
        "bottom_left": (horiz["left"], vert["bottom"]),
        "bottom": (horiz["center"], vert["bottom"]),
        "bottom_right": (horiz["right"], vert["bottom"]),
    }
    if anchor not in mapping:
        raise ValueError(f"Unknown anchor {anchor!r}. Valid: {list(mapping.keys())}")
    return mapping[anchor]


def _pad_crop_array(arr: np.ndarray, new_w: int, new_h: int, dx: int, dy: int) -> np.ndarray:
    old_h, old_w = arr.shape[0], arr.shape[1]
    out_shape = (new_h, new_w, arr.shape[2]) if arr.ndim == 3 else (new_h, new_w)
    out = np.zeros(out_shape, dtype=arr.dtype)

    src_x0 = max(0, -dx)
    src_y0 = max(0, -dy)
    dst_x0 = max(0, dx)
    dst_y0 = max(0, dy)
    copy_w = min(old_w - src_x0, new_w - dst_x0)
    copy_h = min(old_h - src_y0, new_h - dst_y0)
    if copy_w > 0 and copy_h > 0:
        out[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = arr[
            src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
        ]
    return out


def _has_cels(layer: Layer) -> bool:
    return layer.kind in ("raster", "reference")


def _ensure_writable_u8(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=np.uint8, copy=True, order="C")
    out.flags.writeable = True
    return out


def _resize_mask_array(mask: np.ndarray, new_w: int, new_h: int, resample: ResampleMode) -> np.ndarray:
    pil = Image.fromarray(mask, mode="L")
    filt = {
        "nearest": Image.Resampling.NEAREST,
        "scale2x": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "lanczos": Image.Resampling.LANCZOS,
    }[resample]
    return np.array(pil.resize((new_w, new_h), filt), dtype=np.uint8, copy=True)


def _scale2x_to_size(arr: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    cur = arr
    while cur.shape[1] < new_w or cur.shape[0] < new_h:
        cur = scale2x(cur)
        if cur.shape[1] >= new_w and cur.shape[0] >= new_h:
            break
    if cur.shape[1] != new_w or cur.shape[0] != new_h:
        cur = premul_resize(cur, new_w, new_h, resample="nearest")
    return cur


class LayerHandle:
    """Mutable handle to a layer inside a `DocumentHandle` script."""

    def __init__(self, doc_handle: DocumentHandle, layer_id: str) -> None:
        self._doc_handle = doc_handle
        self._layer_id = layer_id

    def _layer(self) -> Layer:
        return self._doc_handle._staged.doc.get_layer(self._layer_id)

    def _require_pixel_layer(self) -> RasterLayer | ReferenceLayer:
        layer = self._layer()
        if not _has_cels(layer):
            hint = " Call layer.rasterize() first." if layer.kind == "vector" else ""
            raise TypeError(
                f"Layer {layer.name!r} ({layer.id}) has kind={layer.kind!r} and no raster pixel buffer.{hint}"
            )
        return layer  # type: ignore[return-value]

    def _require_unlocked(self) -> None:
        layer = self._layer()
        if layer.locked:
            raise PermissionError(
                f"Layer {layer.name!r} ({layer.id}) is locked. Set layer.locked = False first."
            )

    def _active_placement(self) -> CelPlacement:
        layer = self._require_pixel_layer()
        doc = self._doc_handle._staged.doc
        frame = doc.get_frame(self._doc_handle.frame)
        placement = doc.get_cel(layer.id, frame.id)
        if placement is None:
            cid = new_cel_id()
            empty = np.zeros((doc.height, doc.width, 4), dtype=np.uint8)
            h = hash_rgba(empty)
            doc.cel_contents[cid] = h
            self._doc_handle._staged.staged_cels[cid] = empty
            placement = CelPlacement(cel_id=cid)
            doc.set_cel(layer.id, frame.id, placement)
        return placement

    # ---- Metadata properties ----

    @property
    def id(self) -> str:
        return self._layer_id

    @property
    def kind(self) -> LayerKind:
        return self._layer().kind

    @property
    def name(self) -> str:
        return self._layer().name

    @name.setter
    def name(self, value: str) -> None:
        if not value:
            raise ValueError("Layer name must be non-empty.")
        self._layer().name = value

    @property
    def visible(self) -> bool:
        return self._layer().visible

    @visible.setter
    def visible(self, value: bool) -> None:
        self._layer().visible = bool(value)

    @property
    def opacity(self) -> float:
        return self._layer().opacity

    @opacity.setter
    def opacity(self, value: float) -> None:
        v = float(value)
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"opacity must be in 0.0..1.0, got {v}")
        self._layer().opacity = v

    @property
    def blend_mode(self) -> BlendMode:
        return self._layer().blend_mode

    @blend_mode.setter
    def blend_mode(self, value: BlendMode) -> None:
        self._layer().blend_mode = value

    @property
    def locked(self) -> bool:
        return self._layer().locked

    @locked.setter
    def locked(self, value: bool) -> None:
        self._layer().locked = bool(value)

    @property
    def alpha_lock(self) -> bool:
        return self._layer().alpha_lock

    @alpha_lock.setter
    def alpha_lock(self, value: bool) -> None:
        self._layer().alpha_lock = bool(value)

    @property
    def clip_to_below(self) -> bool:
        return self._layer().clip_to_below

    @clip_to_below.setter
    def clip_to_below(self, value: bool) -> None:
        self._layer().clip_to_below = bool(value)

    @property
    def parent_id(self) -> str | None:
        return self._layer().parent_id

    @property
    def passthrough(self) -> bool:
        layer = self._layer()
        if layer.kind != "group":
            raise TypeError(f"Layer {layer.name!r} is not a GroupLayer.")
        return layer.passthrough

    @passthrough.setter
    def passthrough(self, value: bool) -> None:
        layer = self._layer()
        if layer.kind != "group":
            raise TypeError(f"Layer {layer.name!r} is not a GroupLayer.")
        layer.passthrough = bool(value)

    @property
    def material_role(self) -> MaterialRole:
        return self._layer().material_role

    @material_role.setter
    def material_role(self, value: MaterialRole) -> None:
        if value not in ALL_MATERIAL_ROLES:
            raise ValueError(
                f"Invalid material_role {value!r}. Valid: {list(ALL_MATERIAL_ROLES)}"
            )
        self._layer().material_role = value

    # ---- VectorLayer properties & rasterization ----

    @property
    def svg(self) -> str:
        layer = self._layer()
        if not isinstance(layer, VectorLayer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) is not a VectorLayer.")
        return layer.svg

    @svg.setter
    def svg(self, value: str) -> None:
        self._require_unlocked()
        layer = self._layer()
        if not isinstance(layer, VectorLayer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) is not a VectorLayer.")
        layer.svg = str(value)

    @property
    def font_files(self) -> list[str]:
        layer = self._layer()
        if not isinstance(layer, VectorLayer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) is not a VectorLayer.")
        return list(layer.font_files)

    @font_files.setter
    def font_files(self, value: Sequence[str]) -> None:
        self._require_unlocked()
        layer = self._layer()
        if not isinstance(layer, VectorLayer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) is not a VectorLayer.")
        layer.font_files = [str(p) for p in value]

    def rasterize(self) -> LayerHandle:
        """Convert a VectorLayer in-place into a RasterLayer at current canvas resolution."""
        self._require_unlocked()
        doc = self._doc_handle._staged.doc
        layer = self._layer()
        if not isinstance(layer, VectorLayer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) is not a VectorLayer.")

        rendered = render_svg_to_rgba(
            layer.svg, doc.width, doc.height, tuple(layer.font_files)
        )
        shifted = _ensure_writable_u8(shift_rgba(rendered, layer.offset_x, layer.offset_y))

        raster = RasterLayer(
            id=layer.id,
            name=layer.name,
            visible=layer.visible,
            opacity=layer.opacity,
            blend_mode=layer.blend_mode,
            locked=layer.locked,
            alpha_lock=layer.alpha_lock,
            clip_to_below=layer.clip_to_below,
            mask_hash=layer.mask_hash,
            parent_id=layer.parent_id,
            effects=[e.model_copy() for e in layer.effects],
            material_role=layer.material_role,
        )
        idx = next(i for i, l in enumerate(doc.layers) if l.id == layer.id)
        doc.layers[idx] = raster

        bhash = hash_rgba(shifted)
        for frame in doc.frames:
            cid = new_cel_id()
            doc.cel_contents[cid] = bhash
            self._doc_handle._staged.staged_cels[cid] = shifted.copy()
            doc.set_cel(raster.id, frame.id, CelPlacement(cel_id=cid))

        return self

    # ---- AdjustmentLayer properties ----

    @property
    def adjustment(self) -> AdjustmentKind:
        layer = self._layer()
        if not isinstance(layer, AdjustmentLayer):
            raise TypeError(
                f"Layer {layer.name!r} (kind={layer.kind!r}) is not an AdjustmentLayer."
            )
        return layer.adjustment

    @adjustment.setter
    def adjustment(self, value: AdjustmentKind) -> None:
        self._require_unlocked()
        layer = self._layer()
        if not isinstance(layer, AdjustmentLayer):
            raise TypeError(
                f"Layer {layer.name!r} (kind={layer.kind!r}) is not an AdjustmentLayer."
            )
        layer.adjustment = value

    @property
    def params(self) -> dict[str, Any]:
        layer = self._layer()
        if not isinstance(layer, AdjustmentLayer):
            raise TypeError(
                f"Layer {layer.name!r} (kind={layer.kind!r}) is not an AdjustmentLayer."
            )
        return layer.params

    @params.setter
    def params(self, value: dict[str, Any]) -> None:
        self._require_unlocked()
        layer = self._layer()
        if not isinstance(layer, AdjustmentLayer):
            raise TypeError(
                f"Layer {layer.name!r} (kind={layer.kind!r}) is not an AdjustmentLayer."
            )
        layer.params = dict(value)

    # ---- Non-destructive Layer Effects ----

    @property
    def effects(self) -> list[LayerEffect]:
        return list(self._layer().effects)

    @effects.setter
    def effects(self, value: Sequence[LayerEffect | dict[str, Any]]) -> None:
        self._require_unlocked()
        parsed: list[LayerEffect] = []
        for item in value:
            if isinstance(item, dict):
                kind = item.get("kind")
                if not isinstance(kind, str):
                    raise ValueError("Effect dict must include a 'kind' field.")
                kw = {k: v for k, v in item.items() if k != "kind"}
                parsed.append(self._build_effect(kind, **kw))
            else:
                parsed.append(item.model_copy())
        self._layer().effects = parsed

    def _build_effect(self, kind: str, **kwargs: Any) -> LayerEffect:
        kw = dict(kwargs)
        if "color" in kw and not (
            isinstance(kw["color"], tuple) and len(kw["color"]) == 4
        ):
            kw["color"] = parse_color(kw["color"], self._doc_handle._staged.doc.palette)
        mapping: dict[str, type[Any]] = {
            "outline": OutlineEffect,
            "drop_shadow": DropShadowEffect,
            "outer_glow": OuterGlowEffect,
            "inner_shadow": InnerShadowEffect,
            "color_overlay": ColorOverlayEffect,
        }
        cls = mapping.get(kind)
        if cls is None:
            raise ValueError(
                f"Unknown effect kind {kind!r}. Valid: {list(mapping.keys())}"
            )
        return cls(**kw)

    def add_effect(self, kind: str, **kwargs: Any) -> LayerEffect:
        """Append a non-destructive effect (outline, drop_shadow, outer_glow, inner_shadow, color_overlay)."""
        self._require_unlocked()
        eff = self._build_effect(kind, **kwargs)
        self._layer().effects.append(eff)
        return eff

    def remove_effect(self, index_or_kind: int | str) -> None:
        """Remove a layer effect by index or remove all effects of a given `kind`."""
        self._require_unlocked()
        layer = self._layer()
        if isinstance(index_or_kind, int):
            del layer.effects[index_or_kind]
        else:
            before = len(layer.effects)
            layer.effects = [e for e in layer.effects if e.kind != index_or_kind]
            if len(layer.effects) == before:
                raise KeyError(f"No effect of kind {index_or_kind!r} on layer {layer.name!r}.")

    def clear_effects(self) -> None:
        self._require_unlocked()
        self._layer().effects = []

    # ---- Offset & Cel opacity ----

    @property
    def offset(self) -> tuple[int, int]:
        layer = self._layer()
        if isinstance(layer, (GroupLayer, VectorLayer)):
            return (layer.offset_x, layer.offset_y)
        pl = self._active_placement()
        return (pl.offset_x, pl.offset_y)

    @offset.setter
    def offset(self, value: tuple[int, int]) -> None:
        dx, dy = int(value[0]), int(value[1])
        layer = self._layer()
        if isinstance(layer, (GroupLayer, VectorLayer)):
            layer.offset_x = dx
            layer.offset_y = dy
        else:
            pl = self._active_placement()
            pl.offset_x = dx
            pl.offset_y = dy

    @property
    def cel_opacity(self) -> float:
        return self._active_placement().opacity

    @cel_opacity.setter
    def cel_opacity(self, value: float) -> None:
        v = float(value)
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"cel_opacity must be in 0.0..1.0, got {v}")
        self._active_placement().opacity = v

    @property
    def cel_id(self) -> str:
        return self._active_placement().cel_id

    # ---- Pixel array & mask ----

    @property
    def array(self) -> np.ndarray:
        layer = self._require_pixel_layer()
        pl = self._active_placement()
        arr = self._doc_handle._staged.get_cel_array(pl.cel_id)
        if self._doc_handle._ignore_selection_depth > 0:
            self._doc_handle._staged.cels_ignoring_selection.add(pl.cel_id)
        if layer.locked:
            ro = arr.view()
            ro.flags.writeable = False
            return ro
        return arr

    @array.setter
    def array(self, value: np.ndarray) -> None:
        self._require_pixel_layer()
        self._require_unlocked()
        pl = self._active_placement()
        if self._doc_handle._ignore_selection_depth > 0:
            self._doc_handle._staged.cels_ignoring_selection.add(pl.cel_id)
        arr = np.asarray(value, dtype=np.uint8)
        doc = self._doc_handle._staged.doc
        if arr.shape != (doc.height, doc.width, 4):
            raise ValueError(
                f"Expected RGBA array of shape {(doc.height, doc.width, 4)}, got {arr.shape}"
            )
        target = self._doc_handle._staged.get_cel_array(pl.cel_id)
        target[:] = arr

    @property
    def mask(self) -> np.ndarray | None:
        layer = self._layer()
        m = self._doc_handle._staged.get_mask_array(layer)
        if m is None:
            return None
        if layer.locked:
            ro = m.view()
            ro.flags.writeable = False
            return ro
        return m

    @mask.setter
    def mask(self, value: np.ndarray | None) -> None:
        self._require_unlocked()
        self._doc_handle._staged.set_mask_array(self._layer_id, value)

    def clear(self) -> None:
        self._require_pixel_layer()
        self._require_unlocked()
        self.array[:] = 0

    def fill(self, color: ColorLike) -> None:
        self._require_pixel_layer()
        self._require_unlocked()
        rgba = parse_color(color, self._doc_handle._staged.doc.palette)
        self.array[:] = rgba

    def to_pil(self) -> Image.Image:
        """Return a new PIL RGBA Image copy of the active frame's cel buffer."""
        return Image.fromarray(self.array.copy(), mode="RGBA")

    def from_pil(self, img: Image.Image) -> None:
        """Replace active cel pixels from a PIL Image (auto-converts mode, validates size)."""
        self._require_pixel_layer()
        self._require_unlocked()
        doc = self._doc_handle._staged.doc
        if img.size != (doc.width, doc.height):
            raise ValueError(
                f"PIL image size {img.size} does not match canvas size {(doc.width, doc.height)}."
            )
        rgba_img = img if img.mode == "RGBA" else img.convert("RGBA")
        arr = np.asarray(rgba_img, dtype=np.uint8)
        pl = self._active_placement()
        if self._doc_handle._ignore_selection_depth > 0:
            self._doc_handle._staged.cels_ignoring_selection.add(pl.cel_id)
        target = self._doc_handle._staged.get_cel_array(pl.cel_id)
        target[:] = arr

    def translate(self, dx: int, dy: int, *, wrap: bool = False) -> None:
        """Destructively shift pixels in the active cel by (dx, dy)."""
        self._require_pixel_layer()
        self._require_unlocked()
        arr = self.array
        shifted = offset_wrap(arr, int(dx), int(dy)) if wrap else shift_rgba(arr, int(dx), int(dy))
        arr[:] = shifted

    def to_indices(self, palette: PaletteLike | None = None) -> np.ndarray:
        """Return (H, W) int32 palette index map (-1 for transparent, 0..N-1 for palette)."""
        pal_src = palette if palette is not None else self._doc_handle._staged.doc.palette
        pal_rgba = resolve_palette_rgba(pal_src)
        arr = self.array
        h, w = arr.shape[0], arr.shape[1]
        out = np.full((h, w), -1, dtype=np.int32)
        opaque = arr[..., 3] > 0
        if not np.any(opaque):
            return out

        # Fast exact RGBA lookup first, falling back to perceptual OKLab nearest
        exact_map: dict[tuple[int, int, int, int], int] = {}
        for idx, rgba in enumerate(pal_rgba):
            exact_map.setdefault(rgba, idx)

        ys, xs = np.nonzero(opaque)
        pixels = arr[ys, xs]
        unmatched_pos: list[int] = []
        matched = np.empty(len(ys), dtype=np.int32)
        for i in range(len(ys)):
            px = (int(pixels[i, 0]), int(pixels[i, 1]), int(pixels[i, 2]), int(pixels[i, 3]))
            idx = exact_map.get(px)
            if idx is not None:
                matched[i] = idx
            else:
                matched[i] = -1
                unmatched_pos.append(i)
        if unmatched_pos:
            sub = pixels[unmatched_pos]
            nearest = nearest_palette_indices(sub, pal_rgba)
            for pos, n_idx in zip(unmatched_pos, nearest.tolist()):
                matched[pos] = n_idx
        out[ys, xs] = matched
        return out

    def from_indices(
        self, indices: np.ndarray, palette: PaletteLike | None = None
    ) -> None:
        """Populate active cel from an (H, W) integer index map (-1 -> transparent)."""
        self._require_pixel_layer()
        self._require_unlocked()
        pal_src = palette if palette is not None else self._doc_handle._staged.doc.palette
        pal_rgba = resolve_palette_rgba(pal_src)
        doc = self._doc_handle._staged.doc
        idx_arr = np.asarray(indices, dtype=np.int32)
        if idx_arr.shape != (doc.height, doc.width):
            raise ValueError(
                f"Indices shape {idx_arr.shape} does not match canvas {(doc.height, doc.width)}."
            )
        if np.any((idx_arr < -1) | (idx_arr >= len(pal_rgba))):
            raise IndexError(
                f"Palette index values must be in -1..{len(pal_rgba) - 1}."
            )
        pal_lut = np.asarray(pal_rgba, dtype=np.uint8)
        out = np.zeros((doc.height, doc.width, 4), dtype=np.uint8)
        valid = idx_arr >= 0
        out[valid] = pal_lut[idx_arr[valid]]
        self.array[:] = out

    def remap_palette(
        self,
        mapping: dict[Any, Any],
        palette: PaletteLike | None = None,
    ) -> None:
        """Remap palette indices or colors in-place on the active cel."""
        self._require_pixel_layer()
        self._require_unlocked()
        if not mapping:
            return
        pal_src = palette if palette is not None else self._doc_handle._staged.doc.palette
        first_key = next(iter(mapping.keys()))
        if isinstance(first_key, (int, np.integer)):
            indices = self.to_indices(pal_src)
            new_indices = indices.copy()
            for src_i, dst_i in mapping.items():
                new_indices[indices == int(src_i)] = int(dst_i)
            self.from_indices(new_indices, pal_src)
        else:
            src_arr = self.array.copy()
            dst_arr = src_arr.copy()
            for src_c, dst_c in mapping.items():
                s_rgba = np.array(parse_color(src_c, pal_src), dtype=np.uint8)
                d_rgba = np.array(parse_color(dst_c, pal_src), dtype=np.uint8)
                mask = np.all(src_arr == s_rgba, axis=-1)
                dst_arr[mask] = d_rgba
            self.array[:] = dst_arr


class DocumentHandle:
    """Mutable `doc` handle injected into `run-script`."""

    def __init__(
        self,
        staged: StagedDocument,
        *,
        active_frame: int = 0,
        max_canvas_dim: int = 4096,
        max_layers: int = 256,
        max_frames: int = 512,
    ) -> None:
        self._staged = staged
        self._max_canvas_dim = max_canvas_dim
        self._max_layers = max_layers
        self._max_frames = max_frames
        self._ignore_selection_depth = 0
        self._frame_index = 0
        self.frame = active_frame

    # ---- Basic Properties ----

    @property
    def id(self) -> str:
        return self._staged.doc.id

    @property
    def name(self) -> str:
        return self._staged.doc.name

    @name.setter
    def name(self, value: str) -> None:
        self._staged.doc.name = str(value)

    @property
    def width(self) -> int:
        return self._staged.doc.width

    @property
    def height(self) -> int:
        return self._staged.doc.height

    @property
    def frame(self) -> int:
        return self._frame_index

    @frame.setter
    def frame(self, value: int) -> None:
        idx = int(value)
        n = len(self._staged.doc.frames)
        if not 0 <= idx < n:
            raise IndexError(f"Frame index {idx} out of range (valid: 0..{n - 1}).")
        self._frame_index = idx

    @property
    def frames(self) -> list[Frame]:
        return list(self._staged.doc.frames)

    @property
    def layers(self) -> list[LayerHandle]:
        return [LayerHandle(self, l.id) for l in self._staged.doc.layers]

    @property
    def tags(self) -> list[Tag]:
        return list(self._staged.doc.tags)

    @property
    def palette(self) -> list[PaletteEntry]:
        return self._staged.doc.palette

    @property
    def palette_lock(self) -> bool:
        return self._staged.doc.palette_lock

    @palette_lock.setter
    def palette_lock(self, value: bool) -> None:
        self._staged.doc.palette_lock = bool(value)

    @property
    def background(self) -> Literal["transparent"] | RGBA:
        return self._staged.doc.background

    @property
    def symmetry(self) -> Symmetry:
        return self._staged.doc.symmetry

    @property
    def tile_size(self) -> tuple[int, int] | None:
        return self._staged.doc.tile_size

    @property
    def slices(self) -> list[Slice]:
        return list(self._staged.doc.slices)

    @property
    def meta(self) -> dict[str, Any]:
        return self._staged.doc.meta

    @property
    def selection(self) -> np.ndarray | None:
        return self._staged.staged_selection

    @selection.setter
    def selection(self, value: np.ndarray | None) -> None:
        self._staged.selection_modified = True
        if value is None:
            self._staged.staged_selection = None
            return
        arr = np.asarray(value, dtype=np.uint8)
        if arr.shape != (self.height, self.width):
            raise ValueError(
                f"Selection mask shape {arr.shape} must match canvas {(self.height, self.width)}."
            )
        self._staged.staged_selection = np.ascontiguousarray(arr).copy()

    @contextmanager
    def ignore_selection(self) -> Iterator[None]:
        self._ignore_selection_depth += 1
        try:
            yield
        finally:
            self._ignore_selection_depth -= 1

    # ---- Layer Access & Structural Ops ----

    def layer(self, ref: str | int | None = None) -> LayerHandle:
        target = self._staged.doc.find_layer(ref)
        return LayerHandle(self, target.id)

    def composite(
        self, frame: int | None = None, *, include_reference: bool = False
    ) -> np.ndarray:
        fidx = self._frame_index if frame is None else int(frame)
        live_doc, resolver = self._staged.make_live_view()
        return composite_frame(live_doc, fidx, resolver, include_reference=include_reference)

    def _insert_layer_at_parent_index(
        self, new_layer: Layer, parent_id: str | None, index: int | None
    ) -> None:
        layers = self._staged.doc.layers
        if index is None:
            layers.append(new_layer)
            return
        siblings_pos = [i for i, l in enumerate(layers) if l.parent_id == parent_id]
        if not siblings_pos or index >= len(siblings_pos):
            layers.append(new_layer)
        elif index <= 0:
            layers.insert(siblings_pos[0], new_layer)
        else:
            layers.insert(siblings_pos[index], new_layer)

    def add_layer(
        self,
        name: str,
        *,
        kind: LayerKind = "raster",
        parent: str | LayerHandle | None = None,
        index: int | None = None,
        blend_mode: BlendMode = "normal",
        opacity: float = 1.0,
        passthrough: bool = True,
        svg: str = "",
        font_files: Sequence[str] | None = None,
        adjustment: AdjustmentKind = "hsl",
        params: dict[str, Any] | None = None,
        material_role: MaterialRole = "none",
        clip_to_below: bool = False,
        visible: bool = True,
    ) -> LayerHandle:
        doc = self._staged.doc
        if len(doc.layers) >= self._max_layers:
            raise ValueError(f"Cannot exceed max_layers ({self._max_layers}).")

        parent_id: str | None = None
        if parent is not None:
            p_layer = (
                doc.get_layer(parent.id)
                if isinstance(parent, LayerHandle)
                else doc.find_layer(parent)
            )
            if p_layer.kind != "group":
                raise TypeError(f"Parent layer {p_layer.name!r} must be a GroupLayer.")
            parent_id = p_layer.id

        new_layer: Layer
        if kind == "raster":
            new_layer = RasterLayer(
                name=name,
                parent_id=parent_id,
                blend_mode=blend_mode,
                opacity=opacity,
                material_role=material_role,
                clip_to_below=clip_to_below,
                visible=visible,
            )
        elif kind == "group":
            new_layer = GroupLayer(
                name=name,
                parent_id=parent_id,
                blend_mode=blend_mode,
                opacity=opacity,
                passthrough=passthrough,
                material_role=material_role,
                clip_to_below=clip_to_below,
                visible=visible,
            )
        elif kind == "reference":
            new_layer = ReferenceLayer(
                name=name,
                parent_id=parent_id,
                blend_mode=blend_mode,
                opacity=opacity,
                material_role=material_role,
                clip_to_below=clip_to_below,
                visible=visible,
            )
        elif kind == "vector":
            new_layer = VectorLayer(
                name=name,
                parent_id=parent_id,
                blend_mode=blend_mode,
                opacity=opacity,
                svg=str(svg),
                font_files=[str(p) for p in font_files] if font_files else [],
                material_role=material_role,
                clip_to_below=clip_to_below,
                visible=visible,
            )
        elif kind == "adjustment":
            new_layer = AdjustmentLayer(
                name=name,
                parent_id=parent_id,
                blend_mode=blend_mode,
                opacity=opacity,
                adjustment=adjustment,
                params=dict(params) if params else {},
                material_role=material_role,
                clip_to_below=clip_to_below,
                visible=visible,
            )
        else:
            raise ValueError(f"Invalid layer kind {kind!r}.")

        self._insert_layer_at_parent_index(new_layer, parent_id, index)

        if _has_cels(new_layer):
            empty = np.zeros((doc.height, doc.width, 4), dtype=np.uint8)
            empty_hash = hash_rgba(empty)
            for frame in doc.frames:
                cid = new_cel_id()
                doc.cel_contents[cid] = empty_hash
                self._staged.staged_cels[cid] = empty.copy()
                doc.set_cel(new_layer.id, frame.id, CelPlacement(cel_id=cid))
            if doc.active_layer_id is None and kind == "raster":
                doc.active_layer_id = new_layer.id

        return LayerHandle(self, new_layer.id)

    def add_vector_layer(
        self,
        name: str,
        svg: str = "",
        *,
        parent: str | LayerHandle | None = None,
        index: int | None = None,
        blend_mode: BlendMode = "normal",
        opacity: float = 1.0,
        offset: tuple[int, int] = (0, 0),
        font_files: Sequence[str] | None = None,
        material_role: MaterialRole = "none",
        clip_to_below: bool = False,
    ) -> LayerHandle:
        """Create a first-class non-destructive VectorLayer backed by SVG source."""
        lh = self.add_layer(
            name,
            kind="vector",
            parent=parent,
            index=index,
            blend_mode=blend_mode,
            opacity=opacity,
            svg=svg,
            font_files=font_files,
            material_role=material_role,
            clip_to_below=clip_to_below,
        )
        if offset != (0, 0):
            lh.offset = offset
        return lh

    def add_adjustment_layer(
        self,
        name: str,
        adjustment: AdjustmentKind = "hsl",
        *,
        params: dict[str, Any] | None = None,
        parent: str | LayerHandle | None = None,
        index: int | None = None,
        blend_mode: BlendMode = "normal",
        opacity: float = 1.0,
        clip_to_below: bool = False,
        **kwparams: Any,
    ) -> LayerHandle:
        """Create a non-destructive AdjustmentLayer (accepts `params={...}` or keyword params)."""
        merged_params: dict[str, Any] = {}
        if params:
            merged_params.update(params)
        if kwparams:
            merged_params.update(kwparams)
        return self.add_layer(
            name,
            kind="adjustment",
            parent=parent,
            index=index,
            blend_mode=blend_mode,
            opacity=opacity,
            adjustment=adjustment,
            params=merged_params,
            clip_to_below=clip_to_below,
        )

    def set_material_map(
        self,
        role: MaterialRole,
        arr: np.ndarray,
        *,
        name: str | None = None,
        visible: bool | None = None,
    ) -> LayerHandle:
        """Store a PBR material channel map (`albedo`, `normal`, `roughness`, `metallic`, `height`, `ao`, `emissive`).

        Accepts either `(H, W, 4)` RGBA uint8, `(H, W, 3)` RGB uint8/float, or `(H, W)`
        scalar grayscale uint8 or float32 in `[0, 1]`. Reuses an existing layer with the
        same `material_role` if present, otherwise creates one (defaulting non-albedo data
        maps to `visible=False` so they do not obscure albedo during regular compositing).
        """
        if role == "none" or role not in ALL_MATERIAL_ROLES:
            raise ValueError(
                f"role must be a PBR material role in {[r for r in ALL_MATERIAL_ROLES if r != 'none']}, got {role!r}"
            )
        doc = self._staged.doc
        data = np.asarray(arr)
        if data.ndim == 2:
            if np.issubdtype(data.dtype, np.floating):
                g = np.rint(np.clip(data, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                g = np.clip(data, 0, 255).astype(np.uint8)
            rgba = np.empty((g.shape[0], g.shape[1], 4), dtype=np.uint8)
            rgba[..., 0] = g
            rgba[..., 1] = g
            rgba[..., 2] = g
            rgba[..., 3] = 255
        elif data.ndim == 3 and data.shape[2] == 3:
            if np.issubdtype(data.dtype, np.floating):
                rgb = np.rint(np.clip(data, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                rgb = np.clip(data, 0, 255).astype(np.uint8)
            rgba = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
            rgba[..., :3] = rgb
            rgba[..., 3] = 255
        elif data.ndim == 3 and data.shape[2] == 4:
            if np.issubdtype(data.dtype, np.floating):
                rgba = np.rint(np.clip(data, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                rgba = np.ascontiguousarray(data, dtype=np.uint8)
        else:
            raise ValueError(
                f"Material map array must have shape (H, W), (H, W, 3), or (H, W, 4), got {data.shape}"
            )

        if rgba.shape != (doc.height, doc.width, 4):
            raise ValueError(
                f"Material map shape {rgba.shape[:2]} does not match canvas {(doc.height, doc.width)}"
            )

        existing = next(
            (l for l in doc.layers if l.material_role == role and _has_cels(l)), None
        )
        if existing is not None:
            lh = LayerHandle(self, existing.id)
            if name is not None:
                lh.name = name
            if visible is not None:
                lh.visible = visible
        else:
            default_names = {
                "albedo": "Albedo",
                "normal": "Normal",
                "roughness": "Roughness",
                "metallic": "Metallic",
                "height": "Height",
                "ao": "AO",
                "emissive": "Emissive",
            }
            lh = self.add_layer(
                name or default_names[role],
                kind="raster",
                material_role=role,
                visible=(role == "albedo") if visible is None else bool(visible),
            )

        with self.ignore_selection():
            lh.array = rgba
        return lh

    def delete_layer(self, ref: str | int | LayerHandle) -> None:
        doc = self._staged.doc
        layer = (
            doc.get_layer(ref.id) if isinstance(ref, LayerHandle) else doc.find_layer(ref)
        )
        to_remove = {layer.id}
        if layer.kind == "group":
            for desc in doc.descendants_of(layer.id):
                to_remove.add(desc.id)

        doc.layers = [l for l in doc.layers if l.id not in to_remove]
        for lid, fid, _ in list(doc.iter_cels()):
            if lid in to_remove:
                doc.remove_cel(lid, fid)
        for lid in to_remove:
            self._staged.staged_masks.pop(lid, None)
        doc.prune_unused_cel_contents()

        if doc.active_layer_id in to_remove:
            raster = next((l.id for l in doc.layers if l.kind == "raster"), None)
            doc.active_layer_id = raster or (doc.layers[0].id if doc.layers else None)

    def duplicate_layer(
        self, ref: str | int | LayerHandle, name: str | None = None
    ) -> LayerHandle:
        doc = self._staged.doc
        src = doc.get_layer(ref.id) if isinstance(ref, LayerHandle) else doc.find_layer(ref)
        if src.kind == "group":
            raise TypeError("duplicate_layer currently supports non-group layers.")
        if len(doc.layers) >= self._max_layers:
            raise ValueError(f"Cannot exceed max_layers ({self._max_layers}).")

        dup_name = name or f"{src.name} Copy"
        new_layer = src.model_copy(
            deep=True,
            update={"id": RasterLayer(name=dup_name).id, "name": dup_name},
        )
        src_idx = next(i for i, l in enumerate(doc.layers) if l.id == src.id)
        doc.layers.insert(src_idx + 1, new_layer)

        # Copy mask if any
        src_mask = self._staged.get_mask_array(src)
        if src_mask is not None:
            self._staged.set_mask_array(new_layer.id, src_mask.copy())

        if not _has_cels(src):
            return LayerHandle(self, new_layer.id)

        # Copy per-frame cels preserving internal linking within the duplicated layer
        cel_remap: dict[str, str] = {}
        for frame in doc.frames:
            pl = doc.get_cel(src.id, frame.id)
            if pl is None:
                continue
            if pl.cel_id not in cel_remap:
                arr = self._staged.get_cel_array(pl.cel_id).copy()
                ncid = new_cel_id()
                doc.cel_contents[ncid] = hash_rgba(arr)
                self._staged.staged_cels[ncid] = arr
                cel_remap[pl.cel_id] = ncid
            doc.set_cel(
                new_layer.id,
                frame.id,
                CelPlacement(
                    cel_id=cel_remap[pl.cel_id],
                    offset_x=pl.offset_x,
                    offset_y=pl.offset_y,
                    opacity=pl.opacity,
                ),
            )
        return LayerHandle(self, new_layer.id)

    def merge_down(self, ref: str | int | LayerHandle | None = None) -> LayerHandle:
        """Merge layer onto the sibling raster layer immediately below it across all frames."""
        doc = self._staged.doc
        top = (
            doc.get_layer(ref.id)
            if isinstance(ref, LayerHandle)
            else doc.find_layer(ref)
        )
        siblings = doc.children_of(top.parent_id)
        pos = next(i for i, l in enumerate(siblings) if l.id == top.id)
        if pos == 0:
            raise ValueError(f"Layer {top.name!r} has no sibling layer below it to merge down.")
        bottom = siblings[pos - 1]
        if not _has_cels(bottom):
            raise TypeError(
                f"Layer below {top.name!r} has kind={bottom.kind!r} and cannot be merged onto directly."
            )

        live_doc, resolver = self._staged.make_live_view()
        # Composite only [bottom, top] in an isolated temporary doc for each frame
        sub_layers = [
            bottom.model_copy(update={"parent_id": None, "visible": True}),
            top.model_copy(update={"parent_id": None, "visible": True}),
        ]
        # Include descendants if top is a group
        if top.kind == "group":
            for desc in live_doc.descendants_of(top.id):
                sub_layers.append(desc.model_copy())

        sub_doc = Document(
            id="tmp_merge",
            name="tmp",
            width=doc.width,
            height=doc.height,
            background="transparent",
            layers=sub_layers,
            frames=list(live_doc.frames),
            cel_contents=dict(live_doc.cel_contents),
            cels={
                k: v
                for k, v in live_doc.cels.items()
                if k.partition(":")[0] in {l.id for l in sub_layers}
            },
        )
        for fidx, frame in enumerate(doc.frames):
            merged = composite_frame(
                sub_doc, fidx, resolver, include_reference=True, include_background=False
            )
            ncid = new_cel_id()
            doc.cel_contents[ncid] = hash_rgba(merged)
            self._staged.staged_cels[ncid] = merged
            doc.set_cel(bottom.id, frame.id, CelPlacement(cel_id=ncid))

        # Reset bottom's opacity/mask since already baked into merged pixels
        bottom.opacity = 1.0
        bottom.mask_hash = None
        self._staged.staged_masks[bottom.id] = None
        self.delete_layer(top.id)
        return LayerHandle(self, bottom.id)

    def flatten_group(self, ref: str | int | LayerHandle) -> LayerHandle:
        """Composite a GroupLayer subtree into a single RasterLayer across all frames."""
        doc = self._staged.doc
        grp = doc.get_layer(ref.id) if isinstance(ref, LayerHandle) else doc.find_layer(ref)
        if grp.kind != "group":
            raise TypeError(f"Layer {grp.name!r} is not a GroupLayer.")

        live_doc, resolver = self._staged.make_live_view()
        grp_pos = next(i for i, l in enumerate(doc.layers) if l.id == grp.id)

        sub_layers = [grp.model_copy(update={"parent_id": None, "visible": True})]
        for desc in live_doc.descendants_of(grp.id):
            sub_layers.append(desc.model_copy())

        sub_doc = Document(
            id="tmp_flat_grp",
            name="tmp",
            width=doc.width,
            height=doc.height,
            background="transparent",
            layers=sub_layers,
            frames=list(live_doc.frames),
            cel_contents=dict(live_doc.cel_contents),
            cels={
                k: v
                for k, v in live_doc.cels.items()
                if k.partition(":")[0] in {l.id for l in sub_layers}
            },
        )
        flat_layer = RasterLayer(
            name=grp.name,
            parent_id=grp.parent_id,
            visible=grp.visible,
            blend_mode=grp.blend_mode,
        )
        rendered_frames = [
            composite_frame(
                sub_doc, fidx, resolver, include_reference=True, include_background=False
            )
            for fidx in range(len(doc.frames))
        ]
        self.delete_layer(grp.id)
        doc.layers.insert(min(grp_pos, len(doc.layers)), flat_layer)
        for frame, arr in zip(doc.frames, rendered_frames):
            ncid = new_cel_id()
            doc.cel_contents[ncid] = hash_rgba(arr)
            self._staged.staged_cels[ncid] = arr
            doc.set_cel(flat_layer.id, frame.id, CelPlacement(cel_id=ncid))
        return LayerHandle(self, flat_layer.id)

    def flatten_all(self, *, include_reference: bool = False) -> LayerHandle:
        """Flatten entire document into a single RasterLayer across all frames."""
        doc = self._staged.doc
        live_doc, resolver = self._staged.make_live_view()
        rendered = [
            composite_frame(
                live_doc,
                fidx,
                resolver,
                include_reference=include_reference,
                include_background=True,
            )
            for fidx in range(len(doc.frames))
        ]
        flat = RasterLayer(name="Flattened")
        doc.layers = [flat]
        doc.cels.clear()
        doc.cel_contents.clear()
        self._staged.staged_cels.clear()
        self._staged.staged_masks.clear()
        for frame, arr in zip(doc.frames, rendered):
            ncid = new_cel_id()
            doc.cel_contents[ncid] = hash_rgba(arr)
            self._staged.staged_cels[ncid] = arr
            doc.set_cel(flat.id, frame.id, CelPlacement(cel_id=ncid))
        doc.active_layer_id = flat.id
        doc.background = "transparent"
        self._staged.reset_baselines()
        return LayerHandle(self, flat.id)

    # ---- Animation & Cels ----

    def add_frame(
        self,
        *,
        index: int | None = None,
        duration_ms: int = 100,
        duplicate_from: int | None = None,
        link_layers: Sequence[str | LayerHandle] | None = None,
    ) -> int:
        doc = self._staged.doc
        if len(doc.frames) >= self._max_frames:
            raise ValueError(f"Cannot exceed max_frames ({self._max_frames}).")

        src_frame: Frame | None = None
        if duplicate_from is not None:
            src_frame = doc.get_frame(int(duplicate_from))

        link_ids: set[str] = set()
        if link_layers is not None:
            for item in link_layers:
                if isinstance(item, LayerHandle):
                    link_ids.add(item.id)
                else:
                    link_ids.add(doc.find_layer(item).id)

        new_frame = Frame(duration_ms=int(duration_ms))
        ins_idx = len(doc.frames) if index is None else max(0, min(len(doc.frames), int(index)))
        doc.frames.insert(ins_idx, new_frame)

        # Shift tag boundaries if inserted before/within existing tags
        for tag in doc.tags:
            if ins_idx <= tag.start_frame:
                tag.start_frame += 1
                tag.end_frame += 1
            elif ins_idx <= tag.end_frame:
                tag.end_frame += 1

        empty = np.zeros((doc.height, doc.width, 4), dtype=np.uint8)
        empty_hash = hash_rgba(empty)

        for layer in doc.layers:
            if not _has_cels(layer):
                continue
            if src_frame is not None:
                src_pl = doc.get_cel(layer.id, src_frame.id)
                if src_pl is not None and layer.id in link_ids:
                    doc.set_cel(
                        layer.id,
                        new_frame.id,
                        CelPlacement(
                            cel_id=src_pl.cel_id,
                            offset_x=src_pl.offset_x,
                            offset_y=src_pl.offset_y,
                            opacity=src_pl.opacity,
                        ),
                    )
                    continue
                if src_pl is not None:
                    copied = self._staged.get_cel_array(src_pl.cel_id).copy()
                    ncid = new_cel_id()
                    doc.cel_contents[ncid] = hash_rgba(copied)
                    self._staged.staged_cels[ncid] = copied
                    doc.set_cel(
                        layer.id,
                        new_frame.id,
                        CelPlacement(
                            cel_id=ncid,
                            offset_x=src_pl.offset_x,
                            offset_y=src_pl.offset_y,
                            opacity=src_pl.opacity,
                        ),
                    )
                    continue

            ncid = new_cel_id()
            doc.cel_contents[ncid] = empty_hash
            self._staged.staged_cels[ncid] = empty.copy()
            doc.set_cel(layer.id, new_frame.id, CelPlacement(cel_id=ncid))

        return ins_idx

    def update_frame(self, index: int, duration_ms: int) -> None:
        frame = self._staged.doc.get_frame(int(index))
        d = int(duration_ms)
        if d < 1:
            raise ValueError(f"duration_ms must be >= 1, got {d}")
        frame.duration_ms = d

    def delete_frame(self, index: int) -> None:
        doc = self._staged.doc
        if len(doc.frames) <= 1:
            raise ValueError("Cannot delete the last remaining frame.")
        idx = int(index)
        frame = doc.get_frame(idx)
        del doc.frames[idx]
        for lid, fid, _ in list(doc.iter_cels()):
            if fid == frame.id:
                doc.remove_cel(lid, fid)
        doc.prune_unused_cel_contents()

        # Adjust tags
        new_tags: list[Tag] = []
        for tag in doc.tags:
            if idx < tag.start_frame:
                tag.start_frame -= 1
                tag.end_frame -= 1
                new_tags.append(tag)
            elif tag.start_frame <= idx <= tag.end_frame:
                if tag.start_frame == tag.end_frame:
                    continue  # tag collapsed completely
                tag.end_frame -= 1
                new_tags.append(tag)
            else:
                new_tags.append(tag)
        doc.tags = new_tags
        if self._frame_index >= len(doc.frames):
            self._frame_index = len(doc.frames) - 1

    def link_cel(
        self, layer_ref: str | int | LayerHandle, src_frame: int, dst_frame: int
    ) -> None:
        doc = self._staged.doc
        layer = (
            doc.get_layer(layer_ref.id)
            if isinstance(layer_ref, LayerHandle)
            else doc.find_layer(layer_ref)
        )
        if not _has_cels(layer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) has no cels.")
        f_src = doc.get_frame(int(src_frame))
        f_dst = doc.get_frame(int(dst_frame))
        src_pl = doc.get_cel(layer.id, f_src.id)
        if src_pl is None:
            raise KeyError(f"No cel found for layer {layer.name!r} at frame {src_frame}.")
        dst_pl = doc.get_cel(layer.id, f_dst.id)
        if dst_pl is None:
            doc.set_cel(layer.id, f_dst.id, CelPlacement(cel_id=src_pl.cel_id))
        else:
            dst_pl.cel_id = src_pl.cel_id
        doc.prune_unused_cel_contents()

    def unlink_cel(
        self, layer_ref: str | int | LayerHandle, frame: int | None = None
    ) -> str:
        """Clone the cel at (layer, frame) into an independent cel_id."""
        doc = self._staged.doc
        layer = (
            doc.get_layer(layer_ref.id)
            if isinstance(layer_ref, LayerHandle)
            else doc.find_layer(layer_ref)
        )
        if not _has_cels(layer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) has no cels.")
        fidx = self._frame_index if frame is None else int(frame)
        frm = doc.get_frame(fidx)
        pl = doc.get_cel(layer.id, frm.id)
        if pl is None:
            raise KeyError(f"No cel at layer {layer.name!r}, frame {fidx}.")
        arr = self._staged.get_cel_array(pl.cel_id).copy()
        ncid = new_cel_id()
        doc.cel_contents[ncid] = hash_rgba(arr)
        self._staged.staged_cels[ncid] = arr
        pl.cel_id = ncid
        return ncid

    def update_cel(
        self,
        layer_ref: str | int | LayerHandle,
        *,
        frame: int | None = None,
        offset_x: int | None = None,
        offset_y: int | None = None,
        opacity: float | None = None,
    ) -> None:
        doc = self._staged.doc
        layer = (
            doc.get_layer(layer_ref.id)
            if isinstance(layer_ref, LayerHandle)
            else doc.find_layer(layer_ref)
        )
        if not _has_cels(layer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) has no cels.")
        fidx = self._frame_index if frame is None else int(frame)
        frm = doc.get_frame(fidx)
        pl = doc.get_cel(layer.id, frm.id)
        if pl is None:
            raise KeyError(f"No cel at layer {layer.name!r}, frame {fidx}.")
        if offset_x is not None:
            pl.offset_x = int(offset_x)
        if offset_y is not None:
            pl.offset_y = int(offset_y)
        if opacity is not None:
            op = float(opacity)
            if not 0.0 <= op <= 1.0:
                raise ValueError(f"opacity must be in 0.0..1.0, got {op}")
            pl.opacity = op

    def _ensure_frame_range(self, start_frame: int, end_frame: int) -> tuple[int, int]:
        sf, ef = int(start_frame), int(end_frame)
        if sf < 0 or ef < sf:
            raise ValueError(f"Invalid frame range {sf}..{ef} (require 0 <= start <= end).")
        n = len(self._staged.doc.frames)
        if ef >= n:
            raise IndexError(f"end_frame {ef} out of range (valid: 0..{n - 1}).")
        return sf, ef

    def tween_offset(
        self,
        layer_ref: str | int | LayerHandle,
        start_frame: int,
        end_frame: int,
        start_offset: tuple[int, int],
        end_offset: tuple[int, int],
        *,
        easing: str | Any = "linear",
        link_source_cel: bool = True,
    ) -> None:
        """Interpolate per-frame cel offsets across `start_frame..end_frame` using `easing`.

        When `link_source_cel=True`, links cels in the range to `start_frame`'s cel_id so
        all tweened frames share a single pixel buffer cleanly.
        """
        doc = self._staged.doc
        layer = (
            doc.get_layer(layer_ref.id)
            if isinstance(layer_ref, LayerHandle)
            else doc.find_layer(layer_ref)
        )
        if not _has_cels(layer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) has no cels to tween.")
        sf, ef = self._ensure_frame_range(start_frame, end_frame)
        ease_fn = resolve_easing(easing)
        span = max(1, ef - sf)
        sx0, sy0 = float(start_offset[0]), float(start_offset[1])
        sx1, sy1 = float(end_offset[0]), float(end_offset[1])

        src_frm = doc.get_frame(sf)
        src_pl = doc.get_cel(layer.id, src_frm.id)
        if src_pl is None:
            raise KeyError(f"No cel at layer {layer.name!r}, frame {sf}.")

        for fi in range(sf, ef + 1):
            t = 0.0 if ef == sf else (fi - sf) / float(span)
            et = float(ease_fn(t))
            ox = int(round(sx0 + (sx1 - sx0) * et))
            oy = int(round(sy0 + (sy1 - sy0) * et))
            frm = doc.get_frame(fi)
            pl = doc.get_cel(layer.id, frm.id)
            if pl is None:
                doc.set_cel(
                    layer.id,
                    frm.id,
                    CelPlacement(cel_id=src_pl.cel_id, offset_x=ox, offset_y=oy, opacity=src_pl.opacity),
                )
            else:
                if link_source_cel and fi > sf:
                    pl.cel_id = src_pl.cel_id
                pl.offset_x = ox
                pl.offset_y = oy
        doc.prune_unused_cel_contents()

    def tween_opacity(
        self,
        layer_ref: str | int | LayerHandle,
        start_frame: int,
        end_frame: int,
        start_opacity: float,
        end_opacity: float,
        *,
        easing: str | Any = "linear",
    ) -> None:
        """Interpolate per-frame cel opacity across `start_frame..end_frame` using `easing`."""
        doc = self._staged.doc
        layer = (
            doc.get_layer(layer_ref.id)
            if isinstance(layer_ref, LayerHandle)
            else doc.find_layer(layer_ref)
        )
        if not _has_cels(layer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) has no cels to tween.")
        sf, ef = self._ensure_frame_range(start_frame, end_frame)
        ease_fn = resolve_easing(easing)
        span = max(1, ef - sf)
        o0, o1 = float(start_opacity), float(end_opacity)

        for fi in range(sf, ef + 1):
            t = 0.0 if ef == sf else (fi - sf) / float(span)
            et = float(ease_fn(t))
            op = max(0.0, min(1.0, o0 + (o1 - o0) * et))
            frm = doc.get_frame(fi)
            pl = doc.get_cel(layer.id, frm.id)
            if pl is None:
                raise KeyError(f"No cel at layer {layer.name!r}, frame {fi}.")
            pl.opacity = op

    def tween_transform(
        self,
        layer_ref: str | int | LayerHandle,
        start_frame: int,
        end_frame: int,
        *,
        start_pos: tuple[float, float] = (0.0, 0.0),
        end_pos: tuple[float, float] = (0.0, 0.0),
        start_angle: float = 0.0,
        end_angle: float = 0.0,
        start_scale: float = 1.0,
        end_scale: float = 1.0,
        pivot: tuple[float, float] | None = None,
        easing: str | Any = "linear",
        pixel_art: bool = True,
    ) -> None:
        """Generate transformed frames across `start_frame..end_frame` from `start_frame`'s sprite.

        Each frame is rendered cleanly from the original `start_frame` pixels (zero cumulative
        resampling degradation), using RotSprite + nearest when `pixel_art=True` or
        premultiplied-alpha smooth transforms when `pixel_art=False`.
        """
        doc = self._staged.doc
        layer = (
            doc.get_layer(layer_ref.id)
            if isinstance(layer_ref, LayerHandle)
            else doc.find_layer(layer_ref)
        )
        if not _has_cels(layer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) has no cels to tween.")
        if layer.locked:
            raise PermissionError(f"Layer {layer.name!r} is locked.")
        sf, ef = self._ensure_frame_range(start_frame, end_frame)
        ease_fn = resolve_easing(easing)
        span = max(1, ef - sf)

        src_frm = doc.get_frame(sf)
        src_pl = doc.get_cel(layer.id, src_frm.id)
        if src_pl is None:
            raise KeyError(f"No cel at layer {layer.name!r}, frame {sf}.")
        src_full = self._staged.get_cel_array(src_pl.cel_id).copy()

        ys, xs = np.nonzero(src_full[..., 3] > 0)
        if len(xs) == 0:
            return
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        patch = src_full[y0:y1, x0:x1].copy()
        ph, pw = patch.shape[0], patch.shape[1]

        # Pivot in full-canvas coordinates defaults to tight sprite center
        if pivot is None:
            piv_canvas_x = x0 + pw / 2.0
            piv_canvas_y = y0 + ph / 2.0
        else:
            piv_canvas_x, piv_canvas_y = float(pivot[0]), float(pivot[1])
        piv_local_x = piv_canvas_x - x0
        piv_local_y = piv_canvas_y - y0

        for fi in range(sf, ef + 1):
            t = 0.0 if ef == sf else (fi - sf) / float(span)
            et = float(ease_fn(t))
            dx = float(start_pos[0]) + (float(end_pos[0]) - float(start_pos[0])) * et
            dy = float(start_pos[1]) + (float(end_pos[1]) - float(start_pos[1])) * et
            ang = float(start_angle) + (float(end_angle) - float(start_angle)) * et
            sc = max(0.01, float(start_scale) + (float(end_scale) - float(start_scale)) * et)

            # Rotate vector from pivot to patch center clockwise by `ang`
            vx = (pw / 2.0 - piv_local_x) * sc
            vy = (ph / 2.0 - piv_local_y) * sc
            rad = np.deg2rad(ang)
            rx = vx * float(np.cos(rad)) - vy * float(np.sin(rad))
            ry = vx * float(np.sin(rad)) + vy * float(np.cos(rad))

            out = np.zeros((doc.height, doc.width, 4), dtype=np.uint8)
            stamp(
                out,
                patch,
                int(round(piv_canvas_x + dx + rx)),
                int(round(piv_canvas_y + dy + ry)),
                scale=sc,
                angle_deg=-ang,
                pixel_art=pixel_art,
                anchor="center",
            )
            frm = doc.get_frame(fi)
            ncid = new_cel_id()
            doc.cel_contents[ncid] = hash_rgba(out)
            self._staged.staged_cels[ncid] = out
            existing_pl = doc.get_cel(layer.id, frm.id)
            if existing_pl is None:
                doc.set_cel(layer.id, frm.id, CelPlacement(cel_id=ncid))
            else:
                existing_pl.cel_id = ncid
                existing_pl.offset_x = 0
                existing_pl.offset_y = 0
        doc.prune_unused_cel_contents()

    def cycle_palette(
        self,
        layer_ref: str | int | LayerHandle,
        start_idx: int,
        end_idx: int,
        *,
        frame_count: int | None = None,
        start_frame: int = 0,
        direction: int = 1,
        palette: PaletteLike | None = None,
    ) -> list[int]:
        """Generate classic pixel-art palette-cycling animation across a contiguous palette ramp.

        Cycles palette indices `[start_idx..end_idx]` inclusive on `layer_ref` over `frame_count`
        frames (defaulting to `end_idx - start_idx + 1`), creating new frames automatically if needed.
        """
        doc = self._staged.doc
        layer = (
            doc.get_layer(layer_ref.id)
            if isinstance(layer_ref, LayerHandle)
            else doc.find_layer(layer_ref)
        )
        if not _has_cels(layer):
            raise TypeError(f"Layer {layer.name!r} (kind={layer.kind!r}) has no cels.")
        if layer.locked:
            raise PermissionError(f"Layer {layer.name!r} is locked.")

        pal_src = palette if palette is not None else doc.palette
        pal_rgba = resolve_palette_rgba(pal_src)
        si, ei = int(start_idx), int(end_idx)
        if not (0 <= si <= ei < len(pal_rgba)):
            raise ValueError(
                f"Palette cycle range {si}..{ei} out of bounds for palette of size {len(pal_rgba)}."
            )
        ramp_len = ei - si + 1
        n_frames = ramp_len if frame_count is None else max(1, int(frame_count))
        sf = int(start_frame)
        if sf < 0 or sf >= len(doc.frames):
            raise IndexError(f"start_frame {sf} out of range (0..{len(doc.frames) - 1}).")

        # Ensure sufficient frames exist (linking all OTHER layers from start_frame)
        other_layers = [l.id for l in doc.layers if l.id != layer.id and _has_cels(l)]
        while len(doc.frames) < sf + n_frames:
            self.add_frame(
                duration_ms=doc.frames[sf].duration_ms,
                duplicate_from=sf,
                link_layers=other_layers,
            )

        saved_frame = self._frame_index
        try:
            self._frame_index = sf
            lh = LayerHandle(self, layer.id)
            base_indices = lh.to_indices(pal_src)
            populated: list[int] = []
            for k in range(n_frames):
                fi = sf + k
                populated.append(fi)
                if k == 0:
                    continue
                shift = (k * int(direction)) % ramp_len
                cycled = base_indices.copy()
                in_ramp = (base_indices >= si) & (base_indices <= ei)
                cycled[in_ramp] = si + ((base_indices[in_ramp] - si + shift) % ramp_len)
                # Ensure independent cel on frame fi
                frm = doc.get_frame(fi)
                pl = doc.get_cel(layer.id, frm.id)
                if pl is not None and pl.cel_id == doc.get_cel(layer.id, doc.get_frame(sf).id).cel_id:  # type: ignore[union-attr]
                    self.unlink_cel(layer.id, frame=fi)
                self._frame_index = fi
                lh.from_indices(cycled, pal_src)
            return populated
        finally:
            self._frame_index = saved_frame

    # ---- Tags, Palettes, Metadata ----

    def set_tag(
        self,
        name: str,
        start_frame: int,
        end_frame: int,
        direction: TagDirection = "forward",
    ) -> None:
        doc = self._staged.doc
        n = len(doc.frames)
        sf, ef = int(start_frame), int(end_frame)
        if not (0 <= sf <= ef < n):
            raise ValueError(f"Invalid tag frame range {sf}..{ef} (valid: 0..{n - 1}).")
        tag = Tag(name=name, start_frame=sf, end_frame=ef, direction=direction)
        doc.tags = [t for t in doc.tags if t.name != name] + [tag]

    def delete_tag(self, name: str) -> None:
        doc = self._staged.doc
        before = len(doc.tags)
        doc.tags = [t for t in doc.tags if t.name != name]
        if len(doc.tags) == before:
            raise KeyError(f"Tag {name!r} not found.")

    def set_palette(
        self,
        *,
        colors: Sequence[ColorLike | PaletteEntry] | None = None,
        preset: str | None = None,
        palette_lock: bool | None = None,
    ) -> None:
        doc = self._staged.doc
        if preset is not None:
            doc.palette = get_palette_preset(preset)
        elif colors is not None:
            entries: list[PaletteEntry] = []
            for item in colors:
                if isinstance(item, PaletteEntry):
                    entries.append(item.model_copy())
                else:
                    entries.append(PaletteEntry(rgba=parse_color(item)))
            doc.palette = entries
        if palette_lock is not None:
            doc.palette_lock = bool(palette_lock)

    def extract_palette(
        self,
        max_colors: int = 16,
        *,
        frame: int | None = None,
        include_reference: bool = False,
        set_as_palette: bool = False,
    ) -> list[RGBA]:
        """Extract dominant colors from the composited frame via PIL median-cut quantization."""
        arr = self.composite(frame=frame, include_reference=include_reference)
        opaque = arr[arr[..., 3] > 0]
        if len(opaque) == 0:
            result: list[RGBA] = []
        else:
            uniq = np.unique(opaque[:, :3], axis=0)
            if len(uniq) <= max_colors:
                result = [(int(r), int(g), int(b), 255) for r, g, b in uniq]
            else:
                rgb_strip = Image.fromarray(opaque[:, :3].reshape(1, -1, 3), mode="RGB")
                quant = rgb_strip.quantize(
                    colors=int(max_colors), method=Image.Quantize.MEDIANCUT
                )
                pal_raw = quant.getpalette() or []
                used = sorted(set(np.asarray(quant).ravel().tolist()))
                result = [
                    (pal_raw[i * 3], pal_raw[i * 3 + 1], pal_raw[i * 3 + 2], 255)
                    for i in used
                    if i * 3 + 2 < len(pal_raw)
                ]
        if set_as_palette:
            self._staged.doc.palette = [PaletteEntry(rgba=c) for c in result]
        return result

    def set_background(self, color: Literal["transparent"] | ColorLike) -> None:
        if color == "transparent":
            self._staged.doc.background = "transparent"
        else:
            rgba = parse_color(color, self._staged.doc.palette)
            self._staged.doc.background = "transparent" if rgba[3] == 0 else rgba

    def set_symmetry(
        self,
        mode: SymmetryMode = "none",
        *,
        cx: float | None = None,
        cy: float | None = None,
        radial_segments: int = 6,
    ) -> None:
        self._staged.doc.symmetry = Symmetry(
            mode=mode, cx=cx, cy=cy, radial_segments=int(radial_segments)
        )

    def set_tile_size(self, tile_w: int | None, tile_h: int | None = None) -> None:
        if tile_w is None:
            self._staged.doc.tile_size = None
            return
        tw = int(tile_w)
        th = int(tile_h if tile_h is not None else tw)
        if tw <= 0 or th <= 0:
            raise ValueError(f"tile_size must be > 0, got {(tw, th)}")
        self._staged.doc.tile_size = (tw, th)

    def set_slice(
        self,
        name: str,
        x: int,
        y: int,
        w: int,
        h: int,
        *,
        nine_slice: tuple[int, int, int, int] | None = None,
        pivot: tuple[int, int] | None = None,
    ) -> None:
        sl = Slice(
            name=name,
            x=int(x),
            y=int(y),
            w=int(w),
            h=int(h),
            nine_slice=nine_slice,
            pivot=pivot,
        )
        doc = self._staged.doc
        doc.slices = [s for s in doc.slices if s.name != name] + [sl]

    def delete_slice(self, name: str) -> None:
        doc = self._staged.doc
        before = len(doc.slices)
        doc.slices = [s for s in doc.slices if s.name != name]
        if len(doc.slices) == before:
            raise KeyError(f"Slice {name!r} not found.")

    def delete_checkpoint(self, name: str) -> None:
        validate_safe_id(name, "checkpoint")
        if name not in self._staged.deleted_checkpoints:
            self._staged.deleted_checkpoints.append(name)

    # ---- Canvas Operations (reset pre-script baselines cleanly) ----

    def resize_canvas(
        self,
        width: int,
        height: int,
        *,
        anchor: AnchorMode = "center",
        resample: ResampleMode | None = None,
    ) -> None:
        new_w, new_h = int(width), int(height)
        if new_w <= 0 or new_h <= 0:
            raise ValueError(f"Canvas dimensions must be > 0, got {new_w}x{new_h}")
        if new_w > self._max_canvas_dim or new_h > self._max_canvas_dim:
            raise ValueError(
                f"Canvas dimensions {new_w}x{new_h} exceed max_canvas_dim ({self._max_canvas_dim})"
            )

        doc = self._staged.doc
        old_w, old_h = doc.width, doc.height
        if new_w == old_w and new_h == old_h:
            return

        self._staged.ensure_all_cels_staged()
        self._staged.reset_baselines()

        if resample is None:
            dx, dy = _compute_anchor_offset(old_w, old_h, new_w, new_h, anchor)
            for cid, arr in list(self._staged.staged_cels.items()):
                self._staged.staged_cels[cid] = _ensure_writable_u8(
                    _pad_crop_array(arr, new_w, new_h, dx, dy)
                )
            for lid, m in list(self._staged.staged_masks.items()):
                if m is not None:
                    self._staged.staged_masks[lid] = _ensure_writable_u8(
                        _pad_crop_array(m, new_w, new_h, dx, dy)
                    )
            if self._staged.staged_selection is not None:
                self._staged.staged_selection = _ensure_writable_u8(
                    _pad_crop_array(self._staged.staged_selection, new_w, new_h, dx, dy)
                )
                self._staged.selection_modified = True
            for layer in doc.layers:
                if isinstance(layer, VectorLayer) and (layer.offset_x or layer.offset_y):
                    layer.offset_x += dx
                    layer.offset_y += dy
        else:
            sx = new_w / float(old_w)
            sy = new_h / float(old_h)
            for cid, arr in list(self._staged.staged_cels.items()):
                if resample == "scale2x":
                    resized = _scale2x_to_size(arr, new_w, new_h)
                else:
                    resized = premul_resize(arr, new_w, new_h, resample=resample)
                self._staged.staged_cels[cid] = _ensure_writable_u8(resized)
            for lid, m in list(self._staged.staged_masks.items()):
                if m is not None:
                    self._staged.staged_masks[lid] = _ensure_writable_u8(
                        _resize_mask_array(m, new_w, new_h, resample)
                    )
            if self._staged.staged_selection is not None:
                self._staged.staged_selection = _ensure_writable_u8(
                    _resize_mask_array(self._staged.staged_selection, new_w, new_h, resample)
                )
                self._staged.selection_modified = True
            for layer in doc.layers:
                if isinstance(layer, VectorLayer) and (layer.offset_x or layer.offset_y):
                    layer.offset_x = int(round(layer.offset_x * sx))
                    layer.offset_y = int(round(layer.offset_y * sy))

        doc.width = new_w
        doc.height = new_h

    def crop(
        self,
        x: int | None = None,
        y: int | None = None,
        width: int | None = None,
        height: int | None = None,
        *,
        trim_transparent: bool = False,
    ) -> tuple[int, int, int, int]:
        doc = self._staged.doc
        if trim_transparent:
            min_x, min_y = doc.width, doc.height
            max_x, max_y = -1, -1
            live_doc, resolver = self._staged.make_live_view()
            for fidx in range(len(doc.frames)):
                comp = composite_frame(
                    live_doc, fidx, resolver, include_reference=False, include_background=False
                )
                ys, xs = np.nonzero(comp[..., 3] > 0)
                if len(xs) > 0:
                    min_x = min(min_x, int(xs.min()))
                    max_x = max(max_x, int(xs.max()))
                    min_y = min(min_y, int(ys.min()))
                    max_y = max(max_y, int(ys.max()))
            if max_x < min_x:
                return (0, 0, doc.width, doc.height)
            cx, cy = min_x, min_y
            cw, ch = max_x - min_x + 1, max_y - min_y + 1
        else:
            cx = 0 if x is None else int(x)
            cy = 0 if y is None else int(y)
            cw = (doc.width - cx) if width is None else int(width)
            ch = (doc.height - cy) if height is None else int(height)

        if cw <= 0 or ch <= 0:
            raise ValueError(f"Crop dimensions must be > 0, got {cw}x{ch}")
        if cw > self._max_canvas_dim or ch > self._max_canvas_dim:
            raise ValueError(f"Crop dimensions {cw}x{ch} exceed max_canvas_dim.")

        self._staged.ensure_all_cels_staged()
        self._staged.reset_baselines()
        for cid, arr in list(self._staged.staged_cels.items()):
            self._staged.staged_cels[cid] = _ensure_writable_u8(
                _pad_crop_array(arr, cw, ch, -cx, -cy)
            )
        for lid, m in list(self._staged.staged_masks.items()):
            if m is not None:
                self._staged.staged_masks[lid] = _ensure_writable_u8(
                    _pad_crop_array(m, cw, ch, -cx, -cy)
                )
        if self._staged.staged_selection is not None:
            self._staged.staged_selection = _ensure_writable_u8(
                _pad_crop_array(self._staged.staged_selection, cw, ch, -cx, -cy)
            )
            self._staged.selection_modified = True
        for layer in doc.layers:
            if isinstance(layer, VectorLayer) and (cx != 0 or cy != 0):
                layer.offset_x -= cx
                layer.offset_y -= cy

        doc.width = cw
        doc.height = ch
        return (cx, cy, cw, ch)

    # ---- Selection Helpers ----

    def _combine_selection(
        self, mask: np.ndarray, mode: SelectionCombineMode = "replace"
    ) -> np.ndarray:
        cur = self._staged.staged_selection
        if cur is None or mode == "replace":
            out = mask.copy()
        elif mode == "add":
            out = np.maximum(cur, mask)
        elif mode == "subtract":
            out = np.clip(cur.astype(np.int16) - mask.astype(np.int16), 0, 255).astype(np.uint8)
        elif mode == "intersect":
            out = np.minimum(cur, mask)
        else:
            raise ValueError(
                f"Invalid selection mode {mode!r}. Use replace, add, subtract, or intersect."
            )
        self._staged.staged_selection = out
        self._staged.selection_modified = True
        return out

    def select_rect(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        *,
        mode: SelectionCombineMode = "replace",
    ) -> np.ndarray:
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(self.width, int(x) + int(w))
        y1 = min(self.height, int(y) + int(h))
        if x0 < x1 and y0 < y1:
            mask[y0:y1, x0:x1] = 255
        return self._combine_selection(mask, mode)

    def select_ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        *,
        mode: SelectionCombineMode = "replace",
    ) -> np.ndarray:
        yy, xx = np.mgrid[0 : self.height, 0 : self.width].astype(np.float32)
        if rx <= 0 or ry <= 0:
            mask = np.zeros((self.height, self.width), dtype=np.uint8)
        else:
            inside = (((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2) <= 1.0
            mask = np.where(inside, np.uint8(255), np.uint8(0))
        return self._combine_selection(mask, mode)

    def select_polygon(
        self,
        points: Sequence[tuple[float, float]],
        *,
        mode: SelectionCombineMode = "replace",
    ) -> np.ndarray:
        img = Image.new("L", (self.width, self.height), 0)
        if len(points) >= 3:
            ImageDraw.Draw(img).polygon([(float(p[0]), float(p[1])) for p in points], fill=255)
        mask = np.asarray(img, dtype=np.uint8)
        return self._combine_selection(mask, mode)

    def _source_pixels_for_selection(self, layer: str | int | LayerHandle | None) -> np.ndarray:
        if layer is None:
            return self.composite(frame=self._frame_index)
        lh = layer if isinstance(layer, LayerHandle) else self.layer(layer)
        return lh.array

    def select_wand(
        self,
        x: int,
        y: int,
        *,
        tolerance: int = 0,
        connectivity: Literal[4, 8] = 4,
        layer: str | int | LayerHandle | None = None,
        mode: SelectionCombineMode = "replace",
    ) -> np.ndarray:
        src = self._source_pixels_for_selection(layer)
        h, w = src.shape[0], src.shape[1]
        mask = np.zeros((h, w), dtype=np.uint8)
        sx, sy = int(x), int(y)
        if not (0 <= sx < w and 0 <= sy < h):
            return self._combine_selection(mask, mode)

        target = src[sy, sx].astype(np.int16)
        match = np.max(np.abs(src.astype(np.int16) - target), axis=-1) <= int(tolerance)
        visited = np.zeros((h, w), dtype=bool)
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        visited[sy, sx] = True
        steps = (
            [(-1, 0), (1, 0), (0, -1), (0, 1)]
            if connectivity == 4
            else [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        )
        while q:
            cy, cx = q.popleft()
            mask[cy, cx] = 255
            for dy, dx in steps:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and match[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        return self._combine_selection(mask, mode)

    def select_by_color(
        self,
        color: ColorLike,
        *,
        tolerance: int = 0,
        layer: str | int | LayerHandle | None = None,
        mode: SelectionCombineMode = "replace",
    ) -> np.ndarray:
        src = self._source_pixels_for_selection(layer)
        target = np.array(parse_color(color, self._staged.doc.palette), dtype=np.int16)
        match = np.max(np.abs(src.astype(np.int16) - target), axis=-1) <= int(tolerance)
        mask = np.where(match, np.uint8(255), np.uint8(0))
        return self._combine_selection(mask, mode)

    def select_from_alpha(
        self,
        layer: str | int | LayerHandle | None = None,
        *,
        threshold: int = 1,
        mode: SelectionCombineMode = "replace",
    ) -> np.ndarray:
        src = self._source_pixels_for_selection(layer)
        if threshold <= 0:
            mask = src[..., 3].copy()
        else:
            mask = np.where(src[..., 3] >= int(threshold), np.uint8(255), np.uint8(0))
        return self._combine_selection(mask, mode)

    def invert_selection(self) -> np.ndarray:
        cur = self._staged.staged_selection
        if cur is None:
            out = np.full((self.height, self.width), 255, dtype=np.uint8)
        else:
            out = (255 - cur).astype(np.uint8)
        self._staged.staged_selection = out
        self._staged.selection_modified = True
        return out

    def grow_selection(self, radius: int = 1) -> np.ndarray | None:
        cur = self._staged.staged_selection
        if cur is None or radius < 1:
            return cur
        r = int(radius)
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        footprint = (xx * xx + yy * yy) <= r * r
        out = ndimage.grey_dilation(cur, footprint=footprint).astype(np.uint8)
        self._staged.staged_selection = out
        self._staged.selection_modified = True
        return out

    def shrink_selection(self, radius: int = 1) -> np.ndarray | None:
        cur = self._staged.staged_selection
        if cur is None or radius < 1:
            return cur
        r = int(radius)
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        footprint = (xx * xx + yy * yy) <= r * r
        out = ndimage.grey_erosion(cur, footprint=footprint).astype(np.uint8)
        self._staged.staged_selection = out
        self._staged.selection_modified = True
        return out

    def feather_selection(self, radius: float = 2.0) -> np.ndarray | None:
        cur = self._staged.staged_selection
        if cur is None or radius <= 0:
            return cur
        blurred = ndimage.gaussian_filter(
            cur.astype(np.float32), sigma=float(radius), mode="constant", cval=0.0
        )
        out = np.rint(np.clip(blurred, 0.0, 255.0)).astype(np.uint8)
        self._staged.staged_selection = out
        self._staged.selection_modified = True
        return out

    def clear_selection(self) -> None:
        self._staged.staged_selection = None
        self._staged.selection_modified = True


class RefDocumentHandle:
    """Read-only cross-document handle returned by `pix.ref(id_or_name)`."""

    def __init__(self, doc: Document, blobs_dir: Path) -> None:
        self._doc = doc
        self._store = ReadOnlyDiskBlobStore(blobs_dir)

    @property
    def id(self) -> str:
        return self._doc.id

    @property
    def name(self) -> str:
        return self._doc.name

    @property
    def width(self) -> int:
        return self._doc.width

    @property
    def height(self) -> int:
        return self._doc.height

    @property
    def frames(self) -> list[Frame]:
        return list(self._doc.frames)

    @property
    def layers(self) -> list[dict[str, Any]]:
        return [
            {
                "id": l.id,
                "name": l.name,
                "kind": l.kind,
                "visible": l.visible,
                "opacity": l.opacity,
                "blend_mode": l.blend_mode,
                "parent_id": l.parent_id,
            }
            for l in self._doc.layers
        ]

    @property
    def palette(self) -> list[PaletteEntry]:
        return [p.model_copy() for p in self._doc.palette]

    @property
    def tags(self) -> list[Tag]:
        return [t.model_copy() for t in self._doc.tags]

    @property
    def slices(self) -> list[Slice]:
        return [s.model_copy() for s in self._doc.slices]

    @property
    def symmetry(self) -> Symmetry:
        return self._doc.symmetry.model_copy()

    @property
    def tile_size(self) -> tuple[int, int] | None:
        return self._doc.tile_size

    @property
    def meta(self) -> dict[str, Any]:
        # Return a shallow copy so mutations don't pretend to persist
        return dict(self._doc.meta)

    def composite(
        self, frame: int = 0, *, include_reference: bool = False
    ) -> np.ndarray:
        arr = composite_frame(
            self._doc, int(frame), self._store, include_reference=include_reference
        )
        arr.flags.writeable = False
        return arr

    def layer(self, ref: str | int | None = None, *, frame: int = 0) -> np.ndarray:
        """Return a read-only (H, W, 4) uint8 array for the referenced layer at `frame`."""
        lyr = self._doc.find_layer(ref)
        if lyr.kind in ("group", "adjustment"):
            raise TypeError(f"Layer {lyr.name!r} (kind={lyr.kind!r}); use composite().")
        if lyr.kind == "vector":
            arr = composite_layer_isolated(
                self._doc, lyr.id, int(frame), self._store, include_reference=True
            )
            arr.flags.writeable = False
            return arr
        frm = self._doc.get_frame(int(frame))
        pl = self._doc.get_cel(lyr.id, frm.id)
        if pl is None:
            empty = np.zeros((self._doc.height, self._doc.width, 4), dtype=np.uint8)
            empty.flags.writeable = False
            return empty
        bhash = self._doc.cel_contents[pl.cel_id]
        return self._store.get_rgba(bhash)


class PixSession:
    """Injected `pix` session handle available in every `run-script` execution."""

    def __init__(
        self,
        *,
        ref_docs: dict[str, tuple[Document, Path]],
        existing_ids: set[str],
        active_doc: DocumentHandle | None = None,
        allow_create: bool = False,
        font_registry: FontRegistry | None = None,
        available_libs: dict[str, str] | None = None,
        max_canvas_dim: int = 4096,
        max_layers: int = 256,
        max_frames: int = 512,
    ) -> None:
        self._ref_docs = ref_docs
        self._existing_ids = set(existing_ids)
        self._active_doc = active_doc
        self._allow_create = allow_create
        self._created_staged: StagedDocument | None = None
        self._created_handle: DocumentHandle | None = None
        self._max_canvas_dim = max_canvas_dim
        self._max_layers = max_layers
        self._max_frames = max_frames

        self._font_registry = font_registry or FontRegistry()
        self.ops = OpsNamespace(self._font_registry)
        self.palettes: dict[str, list[RGBA]] = {
            name: [e.rgba for e in get_palette_preset(name)] for name in list_palette_names()
        }
        self.fonts: dict[str, list[str]] = self._font_registry.list_fonts()
        self.available_libs: dict[str, str] = (
            dict(available_libs) if available_libs is not None else detect_available_libs()
        )

    def color(self, value: ColorLike, palette: PaletteLike | None = None) -> RGBA:
        """Universal color parser accepting hex, RGB/RGBA, CSS names, swatches, or indices."""
        if palette is None:
            cur_doc = self._active_doc or self._created_handle
            if cur_doc is not None and cur_doc.palette:
                palette = cur_doc.palette
        return parse_color(value, palette)

    def ref(self, id_or_name: str) -> RefDocumentHandle:
        """Return a read-only view of any open document by image_id or exact name."""
        if id_or_name in self._ref_docs:
            doc, bdir = self._ref_docs[id_or_name]
            return RefDocumentHandle(doc, bdir)
        matches = [
            (doc, bdir) for doc, bdir in self._ref_docs.values() if doc.name == id_or_name
        ]
        if len(matches) == 1:
            return RefDocumentHandle(*matches[0])
        if len(matches) > 1:
            ids = [m[0].id for m in matches]
            raise ValueError(
                f"Ambiguous image name {id_or_name!r} matches {ids}. Pass exact image_id."
            )
        available = sorted(self._ref_docs.keys())
        raise KeyError(f"Reference image {id_or_name!r} not found. Open images: {available}")

    def create_image(
        self,
        name: str,
        width: int,
        height: int,
        *,
        background: Literal["transparent"] | ColorLike = "transparent",
        palette_preset: str | None = None,
        palette: Sequence[ColorLike | PaletteEntry] | None = None,
        palette_lock: bool = False,
        tile_size: tuple[int, int] | None = None,
    ) -> DocumentHandle:
        """Create a new document inside `run-script(image_id=None)` (at most one per call)."""
        if not self._allow_create:
            raise RuntimeError(
                "pix.create_image() is only allowed when run-script is called with image_id=None."
            )
        if self._created_staged is not None:
            raise RuntimeError(
                "A single run-script(image_id=None) call may create at most one new document."
            )
        w, h = int(width), int(height)
        if w <= 0 or h <= 0 or w > self._max_canvas_dim or h > self._max_canvas_dim:
            raise ValueError(
                f"Canvas dimensions {w}x{h} must be within 1..{self._max_canvas_dim}."
            )

        pal_entries: list[PaletteEntry] = []
        if palette_preset is not None:
            pal_entries = get_palette_preset(palette_preset)
        elif palette is not None:
            pal_entries = [
                p.model_copy() if isinstance(p, PaletteEntry) else PaletteEntry(rgba=parse_color(p))
                for p in palette
            ]

        bg: Literal["transparent"] | RGBA
        if background == "transparent":
            bg = "transparent"
        else:
            parsed_bg = parse_color(background, pal_entries or None)
            bg = "transparent" if parsed_bg[3] == 0 else parsed_bg

        doc_id = sanitize_slug(name, self._existing_ids)
        self._existing_ids.add(doc_id)

        empty = np.zeros((h, w, 4), dtype=np.uint8)
        empty_hash = hash_rgba(empty)
        mem_store = ReadOnlyDiskBlobStore(None)
        mem_store.put_memory_rgba(empty_hash, empty)

        doc = Document.create_default(
            doc_id=doc_id,
            name=name,
            width=w,
            height=h,
            empty_blob_hash=empty_hash,
            background=bg,
            palette=pal_entries,
            palette_lock=bool(palette_lock),
            tile_size=tile_size,
        )
        staged = StagedDocument(doc, mem_store, is_new_document=True)
        handle = DocumentHandle(
            staged,
            active_frame=0,
            max_canvas_dim=self._max_canvas_dim,
            max_layers=self._max_layers,
            max_frames=self._max_frames,
        )
        self._created_staged = staged
        self._created_handle = handle
        return handle

    def finalize_created(self) -> CommitResult | None:
        if self._created_staged is None:
            return None
        return self._created_staged.commit()
