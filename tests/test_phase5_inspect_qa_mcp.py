"""Phase 5 tests: Inspection, QA metrics, JSON schema flatness, stdio cleanliness, and E2E MCP flow."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import pytest
from PIL import Image

from pix_mcp.assets import get_palette_preset
from pix_mcp.inspect import analyze_document_frame, render_inspect_image
from pix_mcp.server import create_app
from pix_mcp.storage import ServerConfig

EXPECTED_TOOLS = {
    "create-image",
    "list-images",
    "get-image-info",
    "delete-image",
    "run-script",
    "add-layer",
    "update-layer",
    "delete-layer",
    "add-frame",
    "delete-frame",
    "set-palette",
    "undo",
    "redo",
    "save-checkpoint",
    "restore-checkpoint",
    "inspect-image",
    "analyze-image",
    "get-scripting-guide",
    "import-image",
    "export-image",
}

PRIMITIVE_JSON_TYPES = {"string", "integer", "number", "boolean"}


@pytest.fixture
async def app(tmp_path: Path):
    io_dir = tmp_path / "io"
    io_dir.mkdir()
    cfg = ServerConfig(
        storage_dir=tmp_path / "store",
        allowed_io_dirs=[io_dir],
    )
    instance = create_app(cfg)
    try:
        yield instance, io_dir
    finally:
        await instance.shutdown()


def _parse_json_result(call_result: Any) -> dict[str, Any]:
    text_blocks = [b for b in call_result.content if b.type == "text"]
    assert text_blocks, f"Expected text block in {call_result}"
    return orjson.loads(text_blocks[0].text)


# ---- Bidirectional Auto-Scaling, 2D Grids, Grid/Ruler Overlay ----


async def test_bidirectional_auto_scaling_16x16_and_2048x2048_and_region_crop(app) -> None:
    instance, _ = app

    # 1. Small 16x16 pixel art -> nearest-neighbor upscales by integer factor to 512x512
    rec_small = instance.store.create_document(name="Tiny", width=16, height=16)
    await instance.worker.execute_script(
        instance.store,
        code="doc.layer().array[4:12, 4:12] = (255, 0, 80, 255)",
        image_id=rec_small.doc.id,
    )
    png_small, sw, sh = render_inspect_image(
        rec_small.doc, rec_small.blobs, mode="composite", scale=None, max_dim=1024, checkerboard=False
    )
    assert (sw, sh) == (512, 512)
    arr_small = np.asarray(Image.open(io.BytesIO(png_small)).convert("RGBA"))
    # Crisp nearest upscale: interior pixel is exact red, outside pixel is exact transparent
    np.testing.assert_array_equal(arr_small[256, 256], [255, 0, 80, 255])
    np.testing.assert_array_equal(arr_small[10, 10], [0, 0, 0, 0])

    # 2. Large 2048x2048 illustration -> premultiplied-Lanczos downscales to 1024x1024 w/ zero dark halo
    rec_big = instance.store.create_document(name="Big", width=2048, height=2048)
    await instance.worker.execute_script(
        instance.store,
        code="doc.layer().array[500:1500, 500:1500] = (255, 255, 255, 255)",
        image_id=rec_big.doc.id,
    )
    png_big, bw, bh = render_inspect_image(
        rec_big.doc, rec_big.blobs, mode="composite", scale=None, max_dim=1024, checkerboard=False
    )
    assert (bw, bh) == (1024, 1024)
    arr_big = np.asarray(Image.open(io.BytesIO(png_big)).convert("RGBA"))
    semi = (arr_big[..., 3] > 5) & (arr_big[..., 3] < 250)
    if np.any(semi):
        assert np.all(arr_big[semi, :3] >= 253)

    # 3. Surgical 16x16 region crop from 2048x2048 upscales to 512x512 cleanly
    _, rw, rh = render_inspect_image(
        rec_big.doc,
        rec_big.blobs,
        mode="composite",
        region_x=496,
        region_y=496,
        region_w=16,
        region_h=16,
        scale=None,
        max_dim=1024,
    )
    assert (rw, rh) == (512, 512)


async def test_2d_grid_filmstrip_layers_sheet_and_grid_ruler_overlay(app) -> None:
    instance, _ = app
    rec = instance.store.create_document(
        name="SheetDoc", width=16, height=16, palette=get_palette_preset("pico8")
    )

    # Add 8 more frames (total 9 frames -> 3x3 2D grid) and 8 more layers (total 9 layers -> 3x3 grid)
    await instance.worker.execute_script(
        instance.store,
        code="""\
for i in range(8):
    doc.add_frame(duration_ms=100)
    doc.add_layer(f"L{i+2}")
for f in range(9):
    doc.frame = f
    doc.layer(0).array[f, f] = (255, 100, 50, 255)
""",
        image_id=rec.doc.id,
    )

    # 2D filmstrip must be compact (both axes <= 512, near-square, NOT a 1-row wide ribbon!)
    _, fw, fh = render_inspect_image(rec.doc, rec.blobs, mode="filmstrip", max_dim=512)
    assert fw <= 512 and fh <= 512
    assert 0.5 <= (fw / fh) <= 2.0

    # 2D layers_sheet must also be compact 2D grid <= 512
    _, lw, lh = render_inspect_image(rec.doc, rec.blobs, mode="layers_sheet", max_dim=512)
    assert lw <= 512 and lh <= 512
    assert 0.5 <= (lw / lh) <= 2.0

    # Grid + ruler overlay increases dimensions for ruler margins and renders cleanly
    png_plain, pw, ph = render_inspect_image(
        rec.doc, rec.blobs, mode="composite", scale=8, grid=False, ruler=False
    )
    png_gr, gw, gh = render_inspect_image(
        rec.doc, rec.blobs, mode="composite", scale=8, grid=True, ruler=True
    )
    assert gw > pw and gh > ph
    assert png_gr != png_plain

    # Palette & onion_skin modes render valid PNGs
    png_pal, _, _ = render_inspect_image(rec.doc, rec.blobs, mode="palette")
    assert Image.open(io.BytesIO(png_pal)).format == "PNG"
    png_on, _, _ = render_inspect_image(rec.doc, rec.blobs, mode="onion_skin", frame=1)
    assert Image.open(io.BytesIO(png_on)).format == "PNG"


# ---- analyze-image Quantitative QA Metrics ----


async def test_analyze_image_metrics(app) -> None:
    instance, _ = app
    rec = instance.store.create_document(name="QADoc", width=8, height=8)
    await instance.worker.execute_script(
        instance.store,
        code="""\
doc.set_palette(colors=["#ff0000", "#00ff00"])
lyr = doc.layer()
# Horizontally symmetric 4x2 red bar at top-center (x=2..5, y=1..2) -> 8 pixels
lyr.array[1:3, 2:6] = (255, 0, 0, 255)
# 1 orphan out-of-palette blue pixel at (x=0, y=7) -> breaks horizontal symmetry slightly & adds 1 orphan + 1 OOP
lyr.array[7, 0] = (0, 0, 255, 255)
""",
        image_id=rec.doc.id,
    )
    qa = analyze_document_frame(rec.doc, rec.blobs, frame=0)
    assert qa["bounding_box"] == {"x": 0, "y": 1, "w": 6, "h": 7}
    assert qa["non_transparent_pixels"] == 9
    assert qa["unique_color_count"] == 2
    assert qa["top_colors"][0]["hex"] == "#ff0000"
    assert qa["top_colors"][0]["count"] == 8
    assert qa["out_of_palette_count"] == 1
    assert qa["orphan_pixel_count"] == 1
    assert len(qa["per_layer_bounds"]) == 1
    assert 0.0 <= qa["symmetry_score"]["horizontal"] < 1.0
    assert 0.0 <= qa["tileability_score"]["overall"] <= 1.0

    # Solid seamless tile scores 1.0 on both symmetry & tileability with 0 orphans
    rec_tile = instance.store.create_document(name="Tile", width=8, height=8)
    await instance.worker.execute_script(
        instance.store,
        code="doc.layer().array[:, :] = (40, 120, 200, 255)",
        image_id=rec_tile.doc.id,
    )
    qa_tile = analyze_document_frame(rec_tile.doc, rec_tile.blobs)
    assert qa_tile["coverage_pct"] == 100.0
    assert qa_tile["orphan_pixel_count"] == 0
    assert qa_tile["symmetry_score"] == {"horizontal": 1.0, "vertical": 1.0}
    assert qa_tile["tileability_score"] == {"left_right": 1.0, "top_bottom": 1.0, "overall": 1.0}


# ---- JSON Schema Flatness Check on All 20 MCP Tools + 3 Resources ----


async def test_all_20_mcp_tools_have_strictly_flat_schemas_and_3_resources(app) -> None:
    instance, _ = app
    tools = await instance.mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == EXPECTED_TOOLS
    assert len(tools) == 20

    def _is_flat_non_null_schema(s: dict[str, Any]) -> bool:
        if "enum" in s:
            return s.get("type") in PRIMITIVE_JSON_TYPES
        t = s.get("type")
        if t in PRIMITIVE_JSON_TYPES:
            return True
        if t == "array":
            items = s.get("items", {})
            return items.get("type") in PRIMITIVE_JSON_TYPES
        return False

    for tool in tools:
        schema = tool.input_schema
        assert schema.get("type") == "object"
        assert "$defs" not in schema, f"Tool {tool.name} has nested $defs: {schema}"
        props = schema.get("properties", {})
        assert "action" not in props, f"Tool {tool.name} must not be an action='...' god-tool"

        for pname, pschema in props.items():
            assert "$ref" not in pschema, f"Tool {tool.name}.{pname} uses $ref"
            if "anyOf" in pschema:
                variants = pschema["anyOf"]
                non_null = [v for v in variants if v.get("type") != "null"]
                assert len(non_null) == 1, (
                    f"Tool {tool.name}.{pname} has heterogeneous union anyOf: {variants}"
                )
                assert _is_flat_non_null_schema(non_null[0]), (
                    f"Tool {tool.name}.{pname} non-null variant is not flat: {non_null[0]}"
                )
            else:
                assert _is_flat_non_null_schema(pschema), (
                    f"Tool {tool.name}.{pname} is not flat: {pschema}"
                )

    # Verify all 3 MCP resources exist and return valid data
    resources = await instance.mcp.list_resources()
    uris = {str(r.uri) for r in resources}
    assert uris == {"pix://docs/scripting-guide", "pix://palettes", "pix://images"}
    for uri in uris:
        contents = await instance.mcp.read_resource(uri)
        assert contents and len(contents[0].content) > 10


# ---- End-to-End MCP Tool Flow (All 20 Tools) ----


async def test_end_to_end_all_20_mcp_tools(app) -> None:
    instance, io_dir = app

    # 1. get-scripting-guide
    guide_res = await instance.mcp.call_tool("get-scripting-guide", {})
    assert not guide_res.is_error
    assert "pix.ops" in guide_res.content[0].text

    # 2. create-image
    created = _parse_json_result(
        await instance.mcp.call_tool(
            "create-image",
            {"name": "Hero Sprite", "width": 16, "height": 16, "palette_preset": "pico8"},
        )
    )
    img_id = created["image_id"]
    assert img_id == "hero_sprite"

    # 3. list-images
    listed = _parse_json_result(await instance.mcp.call_tool("list-images", {}))
    assert len(listed["images"]) == 1 and listed["images"][0]["image_id"] == img_id

    # 4. add-layer & 5. update-layer
    grp = _parse_json_result(
        await instance.mcp.call_tool(
            "add-layer", {"image_id": img_id, "name": "FX", "kind": "group"}
        )
    )
    glow = _parse_json_result(
        await instance.mcp.call_tool(
            "add-layer",
            {
                "image_id": img_id,
                "name": "Glow",
                "kind": "raster",
                "parent_id": grp["layer_id"],
                "blend_mode": "add",
            },
        )
    )
    upd = _parse_json_result(
        await instance.mcp.call_tool(
            "update-layer",
            {"image_id": img_id, "layer_id": glow["layer_id"], "opacity": 0.75},
        )
    )
    assert upd["opacity"] == 0.75

    # 6. add-frame
    f_added = _parse_json_result(
        await instance.mcp.call_tool(
            "add-frame", {"image_id": img_id, "duration_ms": 150, "duplicate_from": 0}
        )
    )
    assert f_added["frame_count"] == 2

    # 7. set-palette
    pal_res = _parse_json_result(
        await instance.mcp.call_tool(
            "set-palette", {"image_id": img_id, "preset": "sweetie16", "palette_lock": True}
        )
    )
    assert pal_res["palette_size"] == 16 and pal_res["palette_lock"] is True

    # 8. run-script (success returns JSON + ImageContent preview)
    script_ok = await instance.mcp.call_tool(
        "run-script",
        {
            "image_id": img_id,
            "code": "print('drawn')\npix.ops.pixel_circle(doc.layer(0).array, 8, 8, 5, '#ff004d', fill=True)\nresult = 'ok'",
            "return_preview": True,
        },
    )
    assert not script_ok.is_error
    assert len(script_ok.content) == 2
    assert script_ok.content[1].type == "image"
    assert _parse_json_result(script_ok)["result"] == "ok"

    # 8b. run-script error returns is_error=True and NO unchanged image preview!
    script_err = await instance.mcp.call_tool(
        "run-script",
        {"image_id": img_id, "code": "raise ValueError('bad brush')"},
    )
    assert script_err.is_error is True
    assert len(script_err.content) == 1
    assert _parse_json_result(script_err)["line_number"] == 1

    # 9-12. save-checkpoint, undo, redo, restore-checkpoint
    await instance.mcp.call_tool("save-checkpoint", {"image_id": img_id, "name": "cp_circle"})
    await instance.mcp.call_tool("undo", {"image_id": img_id, "steps": 1})
    await instance.mcp.call_tool("redo", {"image_id": img_id, "steps": 1})
    await instance.mcp.call_tool("restore-checkpoint", {"image_id": img_id, "name": "cp_circle"})

    # 13. get-image-info
    info = _parse_json_result(await instance.mcp.call_tool("get-image-info", {"image_id": img_id}))
    assert info["image_id"] == img_id
    assert len(info["checkpoints"]) == 1

    # 14. inspect-image
    insp = await instance.mcp.call_tool(
        "inspect-image", {"image_id": img_id, "mode": "composite", "grid": True, "ruler": True}
    )
    assert not insp.is_error
    assert insp.content[0].type == "image"
    raw_png = base64.b64decode(insp.content[0].data)
    assert Image.open(io.BytesIO(raw_png)).format == "PNG"

    # 15. analyze-image
    qa = _parse_json_result(await instance.mcp.call_tool("analyze-image", {"image_id": img_id}))
    assert qa["non_transparent_pixels"] > 0

    # 16. export-image & 17. import-image
    out_png = io_dir / "hero.png"
    exp = _parse_json_result(
        await instance.mcp.call_tool(
            "export-image", {"image_id": img_id, "path": str(out_png), "format": "png"}
        )
    )
    assert Path(exp["path"]).is_file()
    imp = _parse_json_result(
        await instance.mcp.call_tool("import-image", {"path": str(out_png), "name": "Reimported"})
    )
    assert imp["created"] is True

    # 18. delete-frame, 19. delete-layer, 20. delete-image
    df = _parse_json_result(
        await instance.mcp.call_tool("delete-frame", {"image_id": img_id, "frame_index": 1})
    )
    assert df["frame_count"] == 1
    dl = _parse_json_result(
        await instance.mcp.call_tool("delete-layer", {"image_id": img_id, "layer_id": grp["layer_id"]})
    )
    assert grp["layer_id"] in dl["deleted_layer_ids"]
    di = _parse_json_result(await instance.mcp.call_tool("delete-image", {"image_id": img_id}))
    assert di["deleted"] == img_id


# ---- Real MCP stdio Subprocess Cleanliness Test ----


async def test_mcp_stdio_zero_stdout_leakage_from_script_prints(tmp_path: Path) -> None:
    """Spawn real `pix-mcp --transport stdio` and verify script print() NEVER leaks to server stdout."""
    store_dir = tmp_path / "stdio_store"
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "pix_mcp.cli",
        "--transport",
        "stdio",
        "--storage-dir",
        str(store_dir),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None

    async def send(msg: dict[str, Any]) -> None:
        proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        await proc.stdin.drain()

    async def recv_json_line() -> dict[str, Any]:
        raw = await asyncio.wait_for(proc.stdout.readline(), timeout=20.0)
        assert raw, "Server stdout closed unexpectedly"
        text = raw.decode("utf-8")
        # Every single byte on server stdout MUST be strictly valid JSON-RPC 2.0!
        parsed = json.loads(text)
        assert parsed.get("jsonrpc") == "2.0", f"Non-JSON-RPC line leaked to stdout: {text!r}"
        return parsed

    try:
        # 1. MCP Initialize handshake
        await send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-client", "version": "1.0"},
                },
            }
        )
        init_resp = await recv_json_line()
        assert init_resp["id"] == 1 and "result" in init_resp

        await send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        # 2. Call create-image over stdio
        await send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "create-image",
                    "arguments": {"name": "StdioCheck", "width": 8, "height": 8},
                },
            }
        )
        r2 = await recv_json_line()
        assert r2["id"] == 2
        created = json.loads(r2["result"]["content"][0]["text"])
        assert created["image_id"] == "stdiocheck"

        # 3. Call run-script that noisily writes to Python stdout, stderr, AND C fd 1!
        noisy_code = """\
import os, sys
print("NOISY_SCRIPT_STDOUT_MARKER_12345")
print("NOISY_SCRIPT_STDERR_MARKER_67890", file=sys.stderr)
os.write(1, b"RAW_C_FD1_NOISE_99999\\n")
doc.layer().array[0, 0] = (10, 20, 30, 255)
result = "clean"
"""
        await send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "run-script",
                    "arguments": {
                        "image_id": "stdiocheck",
                        "code": noisy_code,
                        "return_preview": False,
                    },
                },
            }
        )
        r3 = await recv_json_line()
        assert r3["id"] == 3
        payload = json.loads(r3["result"]["content"][0]["text"])
        assert payload["status"] == "ok"
        assert payload["result"] == "clean"
        assert "NOISY_SCRIPT_STDOUT_MARKER_12345" in payload["stdout"]
        assert "NOISY_SCRIPT_STDERR_MARKER_67890" in payload["stderr"]
    finally:
        proc.stdin.close()
        try:
            remaining = await asyncio.wait_for(proc.stdout.read(), timeout=5.0)
            assert remaining == b"", f"Unexpected trailing bytes on server stdout: {remaining!r}"
        except TimeoutError:
            proc.kill()
        await proc.wait()
