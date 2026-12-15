"""pix-mcp MCP Server exposing 20 flat-schema tools and 3 read-only resources."""

from __future__ import annotations

import base64
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
import orjson
from mcp import types
from mcp.server.mcpserver import MCPServer

from pix_mcp import __version__
from pix_mcp.assets import FontRegistry, get_palette_preset, list_palette_names
from pix_mcp.inspect import analyze_document_frame, build_scripting_guide, render_inspect_image
from pix_mcp.io import export_document, import_image_file
from pix_mcp.model import (
    ALL_BLEND_MODES,
    ALL_MATERIAL_ROLES,
    AdjustmentLayer,
    CelPlacement,
    Document,
    Frame,
    GroupLayer,
    Layer,
    PaletteEntry,
    RasterLayer,
    ReferenceLayer,
    VectorLayer,
    new_cel_id,
)
from pix_mcp.ops import parse_color
from pix_mcp.runner import WorkerManager
from pix_mcp.storage import (
    CheckpointRecord,
    DocumentRecord,
    DocumentStore,
    ServerConfig,
    safe_checkpoint_path,
)

logger = logging.getLogger(__name__)


def _json_text(data: Any) -> str:
    return orjson.dumps(data, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY).decode(
        "utf-8"
    )


def _ok_json(data: Any) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=_json_text(data))],
        is_error=False,
    )


def _err_result(message: str, details: dict[str, Any] | None = None) -> types.CallToolResult:
    payload: dict[str, Any] = {"error": message}
    if details:
        payload.update(details)
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=_json_text(payload))],
        is_error=True,
    )


def _png_content(png_bytes: bytes) -> types.ImageContent:
    return types.ImageContent(
        type="image",
        data=base64.b64encode(png_bytes).decode("ascii"),
        mime_type="image/png",
    )


def _validate_blend_mode(mode: str) -> Any:
    if mode not in ALL_BLEND_MODES:
        raise ValueError(
            f"Invalid blend_mode {mode!r}. Valid modes: {list(ALL_BLEND_MODES)}"
        )
    return mode


def _build_layer_tree(doc: Document, parent_id: str | None = None) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    for lyr in doc.children_of(parent_id):
        node: dict[str, Any] = {
            "id": lyr.id,
            "name": lyr.name,
            "kind": lyr.kind,
            "visible": lyr.visible,
            "opacity": lyr.opacity,
            "blend_mode": lyr.blend_mode,
            "locked": lyr.locked,
            "alpha_lock": lyr.alpha_lock,
            "clip_to_below": lyr.clip_to_below,
            "has_mask": lyr.mask_hash is not None,
            "parent_id": lyr.parent_id,
            "material_role": lyr.material_role,
            "effects": [e.model_dump(mode="json") for e in lyr.effects],
        }
        if lyr.kind == "group":
            node["passthrough"] = lyr.passthrough
            node["offset_x"] = lyr.offset_x
            node["offset_y"] = lyr.offset_y
            node["children"] = _build_layer_tree(doc, lyr.id)
        elif isinstance(lyr, VectorLayer):
            node["offset_x"] = lyr.offset_x
            node["offset_y"] = lyr.offset_y
            node["svg_length"] = len(lyr.svg)
            node["font_files"] = list(lyr.font_files)
        elif isinstance(lyr, AdjustmentLayer):
            node["adjustment"] = lyr.adjustment
            node["params"] = dict(lyr.params)
        nodes.append(node)
    return nodes


def _build_image_info(store: DocumentStore, rec: DocumentRecord) -> dict[str, Any]:
    doc = rec.doc
    frame_idx_by_id = {f.id: i for i, f in enumerate(doc.frames)}

    # Build cel links and per-frame placement details
    cel_links: dict[str, list[dict[str, Any]]] = {}
    cels_info: list[dict[str, Any]] = []
    for lid, fid, pl in doc.iter_cels():
        fidx = frame_idx_by_id.get(fid)
        if fidx is None:
            continue
        entry = {
            "layer_id": lid,
            "frame_index": fidx,
            "frame_id": fid,
            "cel_id": pl.cel_id,
            "offset_x": pl.offset_x,
            "offset_y": pl.offset_y,
            "opacity": pl.opacity,
        }
        cels_info.append(entry)
        cel_links.setdefault(pl.cel_id, []).append(
            {"layer_id": lid, "frame_index": fidx}
        )

    linked_groups = {
        cid: refs for cid, refs in cel_links.items() if len(refs) > 1
    }

    sel_bounds: dict[str, int] | None = None
    if doc.selection_hash is not None:
        sel = rec.blobs.get_mask(doc.selection_hash)
        ys, xs = np.nonzero(sel > 0)
        if len(xs) > 0:
            sel_bounds = {
                "x": int(xs.min()),
                "y": int(ys.min()),
                "w": int(xs.max() - xs.min() + 1),
                "h": int(ys.max() - ys.min() + 1),
            }

    return {
        "image_id": doc.id,
        "name": doc.name,
        "width": doc.width,
        "height": doc.height,
        "background": doc.background if doc.background == "transparent" else list(doc.background),
        "active_layer_id": doc.active_layer_id,
        "layers": _build_layer_tree(doc, None),
        "frames": [
            {"index": i, "id": f.id, "duration_ms": f.duration_ms}
            for i, f in enumerate(doc.frames)
        ],
        "cels": cels_info,
        "linked_cels": linked_groups,
        "tags": [t.model_dump(mode="json") for t in doc.tags],
        "palette": [
            {
                "index": i,
                "rgba": list(p.rgba),
                "hex": f"#{p.rgba[0]:02x}{p.rgba[1]:02x}{p.rgba[2]:02x}",
                "name": p.name,
            }
            for i, p in enumerate(doc.palette)
        ],
        "palette_lock": doc.palette_lock,
        "selection_bounds": sel_bounds,
        "symmetry": doc.symmetry.model_dump(mode="json"),
        "tile_size": list(doc.tile_size) if doc.tile_size else None,
        "slices": [s.model_dump(mode="json") for s in doc.slices],
        "checkpoints": store.list_checkpoints(doc.id),
        "undo_count": len(rec.undo_stack),
        "redo_count": len(rec.redo_stack),
        "meta": doc.meta,
        "created_at": doc.created_at,
        "updated_at": doc.updated_at,
    }


def _build_images_summary(store: DocumentStore) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for image_id in store.list_ids():
        rec = store.get_record(image_id)
        doc = rec.doc
        items.append(
            {
                "image_id": doc.id,
                "name": doc.name,
                "width": doc.width,
                "height": doc.height,
                "layer_count": len(doc.layers),
                "frame_count": len(doc.frames),
                "palette_size": len(doc.palette),
                "palette_lock": doc.palette_lock,
                "updated_at": doc.updated_at,
            }
        )
    return items


class PixMCPApp:
    """Container holding the DocumentStore, WorkerManager, and configured MCPServer."""

    def __init__(self, config: ServerConfig | None = None) -> None:
        self.config = config or ServerConfig()
        self.store = DocumentStore(self.config)
        self.store.load_existing()
        self.worker = WorkerManager(self.config)
        self.font_registry = FontRegistry(self.config.fonts_dir)

        @asynccontextmanager
        async def _lifespan(_srv: MCPServer[Any]) -> AsyncIterator[None]:
            try:
                yield
            finally:
                await self.shutdown()

        self.mcp = MCPServer(
            name="pix-mcp",
            title="pix-mcp Art & Pixel-Art Server",
            version=__version__,
            instructions=(
                "Headless 2D art and pixel-art server with an isolated Python graphics "
                "scripting runtime. Call get-scripting-guide to inspect SDK methods and "
                "installed libraries; use create-image + run-script + inspect-image in "
                "tight iterative loops."
            ),
            log_level="WARNING",
            lifespan=_lifespan,
        )
        self._register_tools()
        self._register_resources()

    async def shutdown(self) -> None:
        try:
            await self.worker.shutdown()
        finally:
            self.store.flush_all()

    def _register_resources(self) -> None:
        @self.mcp.resource(
            "pix://docs/scripting-guide",
            name="scripting-guide",
            description="Reference for the pix & doc Python scripting SDK, ops, fonts, palettes, and installed libraries.",
            mime_type="text/markdown",
        )
        async def resource_scripting_guide() -> str:
            return build_scripting_guide(self.worker.available_libs(), self.font_registry)

        @self.mcp.resource(
            "pix://palettes",
            name="palettes",
            description="All bundled curated palette presets with RGBA & hex values.",
            mime_type="application/json",
        )
        async def resource_palettes() -> str:
            data = {}
            for name in list_palette_names():
                entries = get_palette_preset(name)
                data[name] = [
                    {
                        "index": i,
                        "name": e.name,
                        "rgba": list(e.rgba),
                        "hex": f"#{e.rgba[0]:02x}{e.rgba[1]:02x}{e.rgba[2]:02x}",
                    }
                    for i, e in enumerate(entries)
                ]
            return _json_text({"palettes": data})

        @self.mcp.resource(
            "pix://images",
            name="images",
            description="List of all open persisted documents.",
            mime_type="application/json",
        )
        async def resource_images() -> str:
            return _json_text({"images": _build_images_summary(self.store)})

    def _register_tools(self) -> None:
        # ---- Documents (4) ----

        @self.mcp.tool(
            name="create-image",
            description=(
                "Create a new persistent image document initialized with Frame 0 (100ms) and "
                "an editable raster layer 'Layer 1'. Returns a sanitized human-readable image_id."
            ),
            structured_output=False,
        )
        async def create_image(
            name: str,
            width: int,
            height: int,
            background: str = "transparent",
            palette_preset: str | None = None,
            palette_lock: bool = False,
            tile_w: int | None = None,
            tile_h: int | None = None,
        ) -> types.CallToolResult:
            try:
                pal = get_palette_preset(palette_preset) if palette_preset is not None else []
                bg: Literal["transparent"] | tuple[int, int, int, int]
                if background.strip().lower() == "transparent":
                    bg = "transparent"
                else:
                    parsed = parse_color(background, pal or None)
                    bg = "transparent" if parsed[3] == 0 else parsed

                tile_size: tuple[int, int] | None = None
                if tile_w is not None or tile_h is not None:
                    tw = tile_w if tile_w is not None else tile_h
                    th = tile_h if tile_h is not None else tile_w
                    assert tw is not None and th is not None
                    tile_size = (int(tw), int(th))

                async with self.store.worker_lock:
                    rec = self.store.create_document(
                        name=name,
                        width=width,
                        height=height,
                        background=bg,
                        palette=pal,
                        palette_lock=palette_lock,
                        tile_size=tile_size,
                    )
                return _ok_json(
                    {
                        "image_id": rec.doc.id,
                        "name": rec.doc.name,
                        "width": rec.doc.width,
                        "height": rec.doc.height,
                        "active_layer_id": rec.doc.active_layer_id,
                        "frame_count": len(rec.doc.frames),
                        "palette_size": len(rec.doc.palette),
                        "palette_lock": rec.doc.palette_lock,
                    }
                )
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="list-images",
            description="List all open persisted image documents with dimensions, layers, and frame counts.",
            structured_output=False,
        )
        async def list_images() -> types.CallToolResult:
            try:
                return _ok_json({"images": _build_images_summary(self.store)})
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="get-image-info",
            description=(
                "Return complete document metadata: layer tree, frames, cel links & offsets, "
                "tags, palette, selection bounds, symmetry, tile size, slices, checkpoints, "
                "undo/redo counts, and persisted meta."
            ),
            structured_output=False,
        )
        async def get_image_info(image_id: str) -> types.CallToolResult:
            try:
                rec = self.store.get_record(image_id)
                async with rec.lock:
                    info = _build_image_info(self.store, rec)
                return _ok_json(info)
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="delete-image",
            description="Permanently delete a document and all of its stored blobs and checkpoints.",
            structured_output=False,
        )
        async def delete_image(image_id: str) -> types.CallToolResult:
            try:
                res = await self.store.delete_document(image_id)
                return _ok_json(res)
            except Exception as exc:
                return _err_result(str(exc))

        # ---- Scripting (1) ----

        @self.mcp.tool(
            name="run-script",
            description=(
                "Execute a Python graphics script in a process-isolated warm worker with atomic "
                "commit/rollback. Injects `pix`, `doc` (if image_id is set), `np`, `Image`, "
                "`ImageDraw`, `math`. Assign `result` for JSON return values."
            ),
            structured_output=False,
        )
        async def run_script(
            code: str,
            image_id: str | None = None,
            frame: int | None = None,
            label: str | None = None,
            timeout_s: int = 30,
            return_preview: bool = True,
            preview_mode: Literal["auto", "frame", "filmstrip"] = "auto",
            preview_scale: int | None = None,
        ) -> types.CallToolResult:
            try:
                exec_res = await self.worker.execute_script(
                    self.store,
                    code=code,
                    image_id=image_id,
                    frame=frame,
                    label=label,
                    timeout_s=timeout_s,
                )
            except Exception as exc:
                return _err_result(str(exc))

            summary = exec_res.to_summary_dict()
            if exec_res.status != "ok":
                # Never waste tokens returning an unchanged preview on error/timeout/crash
                return types.CallToolResult(
                    content=[types.TextContent(type="text", text=_json_text(summary))],
                    is_error=True,
                )

            blocks: list[types.ContentBlock] = [
                types.TextContent(type="text", text=_json_text(summary))
            ]

            target_id = exec_res.image_id or image_id
            if return_preview and target_id is not None:
                try:
                    rec = self.store.get_record(target_id)
                    async with rec.lock:
                        if preview_mode == "filmstrip" or (
                            preview_mode == "auto" and len(exec_res.modified_frames) > 1
                        ):
                            png_bytes, _, _ = render_inspect_image(
                                rec.doc,
                                rec.blobs,
                                mode="filmstrip",
                                scale=preview_scale,
                                checkerboard=True,
                                include_reference=True,
                            )
                        else:
                            if frame is not None and 0 <= frame < len(rec.doc.frames):
                                fidx = frame
                            elif len(exec_res.modified_frames) == 1 and 0 <= exec_res.modified_frames[0] < len(rec.doc.frames):
                                fidx = exec_res.modified_frames[0]
                            else:
                                fidx = 0
                            png_bytes, _, _ = render_inspect_image(
                                rec.doc,
                                rec.blobs,
                                mode="composite",
                                frame=fidx,
                                scale=preview_scale,
                                checkerboard=True,
                                include_reference=True,
                            )
                    blocks.append(_png_content(png_bytes))
                except Exception as exc:
                    logger.warning("Failed to render run-script preview for %s: %s", target_id, exc)

            return types.CallToolResult(content=blocks, is_error=False)

        # ---- Layers (3) ----

        @self.mcp.tool(
            name="add-layer",
            description="Add a new raster, group, reference, vector, or adjustment layer to an image document.",
            structured_output=False,
        )
        async def add_layer(
            image_id: str,
            name: str,
            kind: Literal["raster", "group", "reference", "vector", "adjustment"] = "raster",
            parent_id: str | None = None,
            index: int | None = None,
            blend_mode: str = "normal",
            opacity: float = 1.0,
            svg: str | None = None,
            adjustment: Literal[
                "hsl",
                "levels",
                "brightness_contrast",
                "gradient_map",
                "invert",
                "posterize",
                "dither",
            ]
            | None = None,
            material_role: Literal[
                "none",
                "albedo",
                "normal",
                "roughness",
                "metallic",
                "height",
                "ao",
                "emissive",
            ] = "none",
        ) -> types.CallToolResult:
            try:
                bm = _validate_blend_mode(blend_mode)
                if not 0.0 <= opacity <= 1.0:
                    raise ValueError(f"opacity must be in 0.0..1.0, got {opacity}")
                if material_role not in ALL_MATERIAL_ROLES:
                    raise ValueError(f"Invalid material_role: {material_role!r}")
                rec = self.store.get_record(image_id)
                async with rec.lock:
                    updated = rec.doc.clone()
                    if len(updated.layers) >= self.config.max_layers:
                        raise ValueError(f"Cannot exceed max_layers ({self.config.max_layers}).")
                    if parent_id is not None:
                        parent = updated.get_layer(parent_id)
                        if parent.kind != "group":
                            raise TypeError(f"Parent {parent_id!r} must be a GroupLayer.")

                    new_layer: Layer
                    if kind == "raster":
                        new_layer = RasterLayer(
                            name=name,
                            parent_id=parent_id,
                            blend_mode=bm,
                            opacity=opacity,
                            material_role=material_role,
                        )
                    elif kind == "group":
                        new_layer = GroupLayer(
                            name=name,
                            parent_id=parent_id,
                            blend_mode=bm,
                            opacity=opacity,
                            material_role=material_role,
                        )
                    elif kind == "vector":
                        new_layer = VectorLayer(
                            name=name,
                            parent_id=parent_id,
                            blend_mode=bm,
                            opacity=opacity,
                            svg=svg or "",
                            material_role=material_role,
                        )
                    elif kind == "adjustment":
                        new_layer = AdjustmentLayer(
                            name=name,
                            parent_id=parent_id,
                            blend_mode=bm,
                            opacity=opacity,
                            adjustment=adjustment or "hsl",
                            material_role=material_role,
                        )
                    else:
                        new_layer = ReferenceLayer(
                            name=name,
                            parent_id=parent_id,
                            blend_mode=bm,
                            opacity=opacity,
                            material_role=material_role,
                        )

                    if index is None:
                        updated.layers.append(new_layer)
                    else:
                        sib_pos = [
                            i for i, l in enumerate(updated.layers) if l.parent_id == parent_id
                        ]
                        if not sib_pos or index >= len(sib_pos):
                            updated.layers.append(new_layer)
                        elif index <= 0:
                            updated.layers.insert(sib_pos[0], new_layer)
                        else:
                            updated.layers.insert(sib_pos[index], new_layer)

                    if kind in ("raster", "reference"):
                        empty = np.zeros((updated.height, updated.width, 4), dtype=np.uint8)
                        empty_hash = rec.blobs.put_rgba(empty)
                        for frm in updated.frames:
                            cid = new_cel_id()
                            updated.cel_contents[cid] = empty_hash
                            updated.set_cel(new_layer.id, frm.id, CelPlacement(cel_id=cid))
                        if updated.active_layer_id is None and kind == "raster":
                            updated.active_layer_id = new_layer.id

                    self.store.commit_mutation(rec, updated, label=f"add-layer:{name}")
                    return _ok_json(
                        {
                            "image_id": image_id,
                            "layer_id": new_layer.id,
                            "name": new_layer.name,
                            "kind": new_layer.kind,
                            "parent_id": new_layer.parent_id,
                            "material_role": new_layer.material_role,
                        }
                    )
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="update-layer",
            description=(
                "Update properties, hierarchy (parent_id/index; pass parent_id='' to move to root), "
                "material_role, vector SVG, adjustment kind, or group settings on an existing layer."
            ),
            structured_output=False,
        )
        async def update_layer(
            image_id: str,
            layer_id: str,
            name: str | None = None,
            visible: bool | None = None,
            opacity: float | None = None,
            blend_mode: str | None = None,
            locked: bool | None = None,
            alpha_lock: bool | None = None,
            clip_to_below: bool | None = None,
            parent_id: str | None = None,
            index: int | None = None,
            passthrough: bool | None = None,
            group_offset_x: int | None = None,
            group_offset_y: int | None = None,
            material_role: Literal[
                "none",
                "albedo",
                "normal",
                "roughness",
                "metallic",
                "height",
                "ao",
                "emissive",
            ]
            | None = None,
            svg: str | None = None,
            adjustment: Literal[
                "hsl",
                "levels",
                "brightness_contrast",
                "gradient_map",
                "invert",
                "posterize",
                "dither",
            ]
            | None = None,
        ) -> types.CallToolResult:
            try:
                rec = self.store.get_record(image_id)
                async with rec.lock:
                    updated = rec.doc.clone()
                    lyr = updated.find_layer(layer_id)

                    if name is not None:
                        if not name:
                            raise ValueError("Layer name must be non-empty.")
                        lyr.name = name
                    if visible is not None:
                        lyr.visible = visible
                    if opacity is not None:
                        if not 0.0 <= opacity <= 1.0:
                            raise ValueError(f"opacity must be in 0.0..1.0, got {opacity}")
                        lyr.opacity = opacity
                    if blend_mode is not None:
                        lyr.blend_mode = _validate_blend_mode(blend_mode)
                    if locked is not None:
                        lyr.locked = locked
                    if alpha_lock is not None:
                        lyr.alpha_lock = alpha_lock
                    if clip_to_below is not None:
                        lyr.clip_to_below = clip_to_below
                    if material_role is not None:
                        lyr.material_role = material_role

                    if svg is not None:
                        if not isinstance(lyr, VectorLayer):
                            raise TypeError(
                                f"Layer {lyr.name!r} (kind={lyr.kind!r}) is not a VectorLayer."
                            )
                        lyr.svg = svg
                    if adjustment is not None:
                        if not isinstance(lyr, AdjustmentLayer):
                            raise TypeError(
                                f"Layer {lyr.name!r} (kind={lyr.kind!r}) is not an AdjustmentLayer."
                            )
                        lyr.adjustment = adjustment

                    if passthrough is not None:
                        if lyr.kind != "group":
                            raise TypeError(
                                f"Layer {lyr.name!r} ({lyr.id}) is not a GroupLayer; "
                                "passthrough only applies to groups."
                            )
                        lyr.passthrough = passthrough
                    if group_offset_x is not None or group_offset_y is not None:
                        if not isinstance(lyr, (GroupLayer, VectorLayer)):
                            raise TypeError(
                                f"Layer {lyr.name!r} ({lyr.id}) is not a GroupLayer or VectorLayer; "
                                "group offsets only apply to groups and vector layers."
                            )
                        if group_offset_x is not None:
                            lyr.offset_x = int(group_offset_x)
                        if group_offset_y is not None:
                            lyr.offset_y = int(group_offset_y)

                    if parent_id is not None:
                        new_pid: str | None = None if parent_id == "" else parent_id
                        if new_pid is not None:
                            if new_pid == lyr.id:
                                raise ValueError("A layer cannot be its own parent.")
                            p_lyr = updated.get_layer(new_pid)
                            if p_lyr.kind != "group":
                                raise TypeError(f"Target parent {new_pid!r} must be a GroupLayer.")
                            if lyr.kind == "group":
                                desc_ids = {d.id for d in updated.descendants_of(lyr.id)}
                                if new_pid in desc_ids:
                                    raise ValueError("Cannot move a group inside its own descendant.")
                        lyr.parent_id = new_pid

                    if index is not None:
                        updated.layers = [l for l in updated.layers if l.id != lyr.id]
                        sib_pos = [
                            i for i, l in enumerate(updated.layers) if l.parent_id == lyr.parent_id
                        ]
                        if not sib_pos or index >= len(sib_pos):
                            updated.layers.append(lyr)
                        elif index <= 0:
                            updated.layers.insert(sib_pos[0], lyr)
                        else:
                            updated.layers.insert(sib_pos[index], lyr)

                    # Re-validate full document integrity before committing
                    validated = Document.model_validate(updated.model_dump(mode="python"))
                    self.store.commit_mutation(rec, validated, label=f"update-layer:{lyr.name}")
                    return _ok_json(
                        {
                            "image_id": image_id,
                            "layer_id": lyr.id,
                            "name": lyr.name,
                            "visible": lyr.visible,
                            "opacity": lyr.opacity,
                            "blend_mode": lyr.blend_mode,
                            "locked": lyr.locked,
                            "alpha_lock": lyr.alpha_lock,
                            "clip_to_below": lyr.clip_to_below,
                            "parent_id": lyr.parent_id,
                        }
                    )
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="delete-layer",
            description="Delete a layer (and its descendants if it is a group) from a document.",
            structured_output=False,
        )
        async def delete_layer(image_id: str, layer_id: str) -> types.CallToolResult:
            try:
                rec = self.store.get_record(image_id)
                async with rec.lock:
                    updated = rec.doc.clone()
                    lyr = updated.find_layer(layer_id)
                    to_remove = {lyr.id}
                    if lyr.kind == "group":
                        to_remove |= {d.id for d in updated.descendants_of(lyr.id)}
                    updated.layers = [l for l in updated.layers if l.id not in to_remove]
                    for lid, fid, _ in list(updated.iter_cels()):
                        if lid in to_remove:
                            updated.remove_cel(lid, fid)
                    if updated.active_layer_id in to_remove:
                        nxt = next((l.id for l in updated.layers if l.kind == "raster"), None)
                        updated.active_layer_id = nxt or (
                            updated.layers[0].id if updated.layers else None
                        )
                    self.store.commit_mutation(rec, updated, label=f"delete-layer:{lyr.name}")
                    return _ok_json(
                        {
                            "image_id": image_id,
                            "deleted_layer_ids": sorted(to_remove),
                            "remaining_layers": len(updated.layers),
                        }
                    )
            except Exception as exc:
                return _err_result(str(exc))

        # ---- Animation & Palettes (3) ----

        @self.mcp.tool(
            name="add-frame",
            description=(
                "Insert a new animation frame. Optionally duplicate pixels from an existing frame "
                "and/or link specific layers (link_layer_ids) to share their cel_id."
            ),
            structured_output=False,
        )
        async def add_frame(
            image_id: str,
            index: int | None = None,
            duration_ms: int = 100,
            duplicate_from: int | None = None,
            link_layer_ids: list[str] | None = None,
        ) -> types.CallToolResult:
            try:
                rec = self.store.get_record(image_id)
                async with rec.lock:
                    updated = rec.doc.clone()
                    if len(updated.frames) >= self.config.max_frames:
                        raise ValueError(f"Cannot exceed max_frames ({self.config.max_frames}).")
                    src_frame = (
                        updated.get_frame(duplicate_from) if duplicate_from is not None else None
                    )
                    link_ids: set[str] = set()
                    if link_layer_ids:
                        for lid in link_layer_ids:
                            link_ids.add(updated.find_layer(lid).id)

                    new_frame = Frame(duration_ms=duration_ms)
                    ins_idx = (
                        len(updated.frames)
                        if index is None
                        else max(0, min(len(updated.frames), int(index)))
                    )
                    updated.frames.insert(ins_idx, new_frame)
                    for tag in updated.tags:
                        if ins_idx <= tag.start_frame:
                            tag.start_frame += 1
                            tag.end_frame += 1
                        elif ins_idx <= tag.end_frame:
                            tag.end_frame += 1

                    empty = np.zeros((updated.height, updated.width, 4), dtype=np.uint8)
                    empty_hash = rec.blobs.put_rgba(empty)

                    for lyr in updated.layers:
                        if lyr.kind not in ("raster", "reference"):
                            continue
                        if src_frame is not None:
                            src_pl = updated.get_cel(lyr.id, src_frame.id)
                            if src_pl is not None and lyr.id in link_ids:
                                updated.set_cel(
                                    lyr.id,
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
                                bhash = updated.cel_contents[src_pl.cel_id]
                                ncid = new_cel_id()
                                updated.cel_contents[ncid] = bhash
                                updated.set_cel(
                                    lyr.id,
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
                        updated.cel_contents[ncid] = empty_hash
                        updated.set_cel(lyr.id, new_frame.id, CelPlacement(cel_id=ncid))

                    self.store.commit_mutation(rec, updated, label=f"add-frame:{ins_idx}")
                    return _ok_json(
                        {
                            "image_id": image_id,
                            "frame_index": ins_idx,
                            "frame_id": new_frame.id,
                            "duration_ms": new_frame.duration_ms,
                            "frame_count": len(updated.frames),
                        }
                    )
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="delete-frame",
            description="Delete an animation frame by 0-based frame_index (at least one frame must remain).",
            structured_output=False,
        )
        async def delete_frame(image_id: str, frame_index: int) -> types.CallToolResult:
            try:
                rec = self.store.get_record(image_id)
                async with rec.lock:
                    updated = rec.doc.clone()
                    if len(updated.frames) <= 1:
                        raise ValueError("Cannot delete the last remaining frame.")
                    frm = updated.get_frame(frame_index)
                    del updated.frames[frame_index]
                    for lid, fid, _ in list(updated.iter_cels()):
                        if fid == frm.id:
                            updated.remove_cel(lid, fid)
                    new_tags = []
                    for tag in updated.tags:
                        if frame_index < tag.start_frame:
                            tag.start_frame -= 1
                            tag.end_frame -= 1
                            new_tags.append(tag)
                        elif tag.start_frame <= frame_index <= tag.end_frame:
                            if tag.start_frame == tag.end_frame:
                                continue
                            tag.end_frame -= 1
                            new_tags.append(tag)
                        else:
                            new_tags.append(tag)
                    updated.tags = new_tags
                    self.store.commit_mutation(rec, updated, label=f"delete-frame:{frame_index}")
                    return _ok_json(
                        {
                            "image_id": image_id,
                            "deleted_frame_index": frame_index,
                            "frame_count": len(updated.frames),
                        }
                    )
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="set-palette",
            description=(
                "Set a document's palette from a curated preset name or list of hex/CSS color "
                "strings, and optionally toggle palette_lock."
            ),
            structured_output=False,
        )
        async def set_palette(
            image_id: str,
            preset: str | None = None,
            colors: list[str] | None = None,
            palette_lock: bool | None = None,
        ) -> types.CallToolResult:
            try:
                rec = self.store.get_record(image_id)
                async with rec.lock:
                    updated = rec.doc.clone()
                    if preset is not None:
                        updated.palette = get_palette_preset(preset)
                    elif colors is not None:
                        updated.palette = [PaletteEntry(rgba=parse_color(c)) for c in colors]
                    if palette_lock is not None:
                        updated.palette_lock = palette_lock
                    self.store.commit_mutation(rec, updated, label="set-palette")
                    return _ok_json(
                        {
                            "image_id": image_id,
                            "palette_size": len(updated.palette),
                            "palette_lock": updated.palette_lock,
                        }
                    )
            except Exception as exc:
                return _err_result(str(exc))

        # ---- History & Checkpoints (4) ----

        @self.mcp.tool(
            name="undo",
            description="Undo the last N mutations on an image document.",
            structured_output=False,
        )
        async def undo(image_id: str, steps: int = 1) -> types.CallToolResult:
            try:
                return _ok_json(await self.store.undo(image_id, steps=steps))
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="redo",
            description="Redo up to N previously undone mutations on an image document.",
            structured_output=False,
        )
        async def redo(image_id: str, steps: int = 1) -> types.CallToolResult:
            try:
                return _ok_json(await self.store.redo(image_id, steps=steps))
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="save-checkpoint",
            description="Save a permanent named checkpoint on disk (structurally sharing blobs).",
            structured_output=False,
        )
        async def save_checkpoint(
            image_id: str, name: str, note: str | None = None
        ) -> types.CallToolResult:
            try:
                return _ok_json(await self.store.save_checkpoint(image_id, name, note=note))
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="restore-checkpoint",
            description="Restore a saved checkpoint, pushing current state onto Undo so it is always reversible.",
            structured_output=False,
        )
        async def restore_checkpoint(image_id: str, name: str) -> types.CallToolResult:
            try:
                return _ok_json(await self.store.restore_checkpoint(image_id, name))
            except Exception as exc:
                return _err_result(str(exc))

        # ---- Visual Inspection & Discovery (3) ----

        @self.mcp.tool(
            name="inspect-image",
            description=(
                "Render a visual PNG preview of a document (composite, isolated layer, 2D "
                "layers_sheet, 2D filmstrip, onion_skin, palette, tiled_2x2 seamless preview, "
                "or 3-panel diff against previous Undo state or compare_checkpoint) with "
                "bidirectional smart auto-scaling, optional region crop, checkerboard, grid, and ruler."
            ),
            structured_output=False,
        )
        async def inspect_image(
            image_id: str,
            mode: Literal[
                "composite",
                "layer",
                "layers_sheet",
                "filmstrip",
                "onion_skin",
                "palette",
                "tiled_2x2",
                "diff",
            ] = "composite",
            frame: int | None = None,
            layer_id: str | None = None,
            tag: str | None = None,
            scale: int | None = None,
            max_dim: int = 1024,
            grid: bool = False,
            ruler: bool = False,
            checkerboard: bool = True,
            include_reference: bool = True,
            region_x: int | None = None,
            region_y: int | None = None,
            region_w: int | None = None,
            region_h: int | None = None,
            compare_checkpoint: str | None = None,
        ) -> types.CallToolResult:
            try:
                rec = self.store.get_record(image_id)
                async with rec.lock:
                    compare_doc: Document | None = None
                    compare_label = "Before"
                    if mode == "diff":
                        if compare_checkpoint is not None:
                            cp_path = safe_checkpoint_path(rec.doc_dir, compare_checkpoint)
                            if not cp_path.is_file():
                                avail = [c["name"] for c in self.store.list_checkpoints(image_id)]
                                raise KeyError(
                                    f"Checkpoint {compare_checkpoint!r} not found. Available: {avail}"
                                )
                            cp = CheckpointRecord.model_validate(orjson.loads(cp_path.read_bytes()))
                            compare_doc = cp.document
                            compare_label = f"CP:{compare_checkpoint}"
                        elif rec.undo_stack:
                            prev = rec.undo_stack[-1]
                            compare_doc = prev.document
                            compare_label = f"Prev:{prev.label}"

                    png_bytes, out_w, out_h = render_inspect_image(
                        rec.doc,
                        rec.blobs,
                        mode=mode,
                        frame=frame,
                        layer_id=layer_id,
                        tag=tag,
                        scale=scale,
                        max_dim=max_dim,
                        grid=grid,
                        ruler=ruler,
                        checkerboard=checkerboard,
                        include_reference=include_reference,
                        region_x=region_x,
                        region_y=region_y,
                        region_w=region_w,
                        region_h=region_h,
                        compare_doc=compare_doc,
                        compare_label=compare_label,
                    )
                meta = {
                    "image_id": image_id,
                    "mode": mode,
                    "rendered_width": out_w,
                    "rendered_height": out_h,
                }
                return types.CallToolResult(
                    content=[
                        _png_content(png_bytes),
                        types.TextContent(type="text", text=_json_text(meta)),
                    ],
                    is_error=False,
                )
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="analyze-image",
            description=(
                "Return quantitative JSON QA metrics: bounding box, per-layer bounds, coverage %, "
                "unique & top colors, out-of-palette count, orphan pixels, symmetry & tileability scores, "
                "visual balance (center of mass & margins), WCAG 2.1 contrast ratio, and pixel-art QA (jaggies & banding)."
            ),
            structured_output=False,
        )
        async def analyze_image(
            image_id: str,
            frame: int | None = None,
            layer_id: str | None = None,
        ) -> types.CallToolResult:
            try:
                rec = self.store.get_record(image_id)
                async with rec.lock:
                    metrics = analyze_document_frame(
                        rec.doc, rec.blobs, frame=frame, layer_id=layer_id
                    )
                return _ok_json(metrics)
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="get-scripting-guide",
            description=(
                "Return the concise reference for the pix & doc Python SDK, ops library, "
                "dynamically detected installed packages, built-in fonts, and bundled palettes."
            ),
            structured_output=False,
        )
        async def get_scripting_guide() -> types.CallToolResult:
            try:
                guide = build_scripting_guide(self.worker.available_libs(), self.font_registry)
                return types.CallToolResult(
                    content=[types.TextContent(type="text", text=guide)],
                    is_error=False,
                )
            except Exception as exc:
                return _err_result(str(exc))

        # ---- Import & Export (2) ----

        @self.mcp.tool(
            name="import-image",
            description=(
                "Import a PNG, GIF, WebP, APNG, SVG (as VectorLayer), Aseprite (.ase/.aseprite), "
                "or Adobe Photoshop (.psd) file as a new document or into an existing layer/frame."
            ),
            structured_output=False,
        )
        async def import_image(
            path: str,
            image_id: str | None = None,
            layer_name: str | None = None,
            frame: int = 0,
            name: str | None = None,
        ) -> types.CallToolResult:
            try:
                res = await import_image_file(
                    self.store,
                    path,
                    image_id=image_id,
                    layer_name=layer_name,
                    frame=frame,
                    name=name,
                )
                return _ok_json(res)
            except Exception as exc:
                return _err_result(str(exc))

        @self.mcp.tool(
            name="export-image",
            description=(
                "Export an image or animation to PNG (RGBA or indexed), GIF (disposal=2), WebP, "
                "APNG, spritesheet (+Aseprite JSON), individual layer PNGs, standalone SVG, "
                "multi-resolution ICO, PBR map pack (+ORM & JSON), MP4/WebM video (ffmpeg), "
                "native Aseprite (.aseprite), or multi-layer Photoshop (.psd)."
            ),
            structured_output=False,
        )
        async def export_image(
            image_id: str,
            path: str,
            format: Literal[
                "png",
                "gif",
                "webp",
                "apng",
                "spritesheet",
                "layers",
                "svg",
                "ico",
                "pbr",
                "mp4",
                "webm",
                "aseprite",
                "psd",
            ] = "png",
            scale: int = 1,
            frame: int | None = None,
            tag: str | None = None,
            layout: Literal["horizontal", "vertical", "grid", "packed"] = "packed",
            padding: int = 0,
            indexed: bool = False,
            include_reference: bool = False,
            metadata_json: bool = True,
        ) -> types.CallToolResult:
            try:
                rec = self.store.get_record(image_id)
                async with rec.lock:
                    res = export_document(
                        rec.doc,
                        rec.blobs,
                        path,
                        allowed_io_dirs=self.config.allowed_io_dirs,
                        format=format,
                        scale=scale,
                        frame=frame,
                        tag=tag,
                        layout=layout,
                        padding=padding,
                        indexed=indexed,
                        include_reference=include_reference,
                        metadata_json=metadata_json,
                    )
                return _ok_json(res)
            except Exception as exc:
                return _err_result(str(exc))


def create_app(config: ServerConfig | None = None) -> PixMCPApp:
    """Factory creating a configured PixMCPApp instance."""
    return PixMCPApp(config=config)
