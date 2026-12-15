"""Stage 7 integration tests: End-to-end MCP tool wiring across all 7 upgraded feature areas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pix_mcp.server import create_app
from pix_mcp.storage import ServerConfig


def _parse_json_tool(res: object) -> dict:
    assert getattr(res, "is_error") is False, f"Unexpected tool error: {res}"
    content = getattr(res, "content")
    text_block = next(b for b in content if b.type == "text")
    return json.loads(text_block.text)


@pytest.mark.asyncio
async def test_mcp_tools_end_to_end_new_layers_inspect_diff_and_exports(tmp_path: Path) -> None:
    cfg = ServerConfig(
        storage_dir=tmp_path / "storage",
        allowed_io_dirs=[tmp_path],
    )
    app = create_app(cfg)
    try:
        # 1. Create document
        created = _parse_json_tool(
            await app.mcp.call_tool("create-image", {"name": "FeatureCheck", "width": 64, "height": 64})
        )
        img_id = created["image_id"]

        # 2. Add VectorLayer & AdjustmentLayer directly via flat-schema MCP add-layer tool
        vec_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            '<circle cx="32" cy="32" r="22" fill="#e64c3c"/></svg>'
        )
        vec_res = _parse_json_tool(
            await app.mcp.call_tool(
                "add-layer",
                {"image_id": img_id, "name": "VectorBadge", "kind": "vector", "svg": vec_svg},
            )
        )
        assert vec_res["kind"] == "vector"

        adj_res = _parse_json_tool(
            await app.mcp.call_tool(
                "add-layer",
                {"image_id": img_id, "name": "Grade", "kind": "adjustment", "adjustment": "hsl"},
            )
        )
        assert adj_res["kind"] == "adjustment"

        # 3. add-frame must work cleanly with VectorLayer & AdjustmentLayer present!
        f_res = _parse_json_tool(
            await app.mcp.call_tool("add-frame", {"image_id": img_id, "duration_ms": 120})
        )
        assert f_res["frame_count"] == 2

        # 4. Save checkpoint before editing, then run a real worker script using new ops
        _parse_json_tool(
            await app.mcp.call_tool("save-checkpoint", {"image_id": img_id, "name": "before_pbr"})
        )

        script = """
h = pix.ops.periodic_fbm(doc.width, doc.height, octaves=4, freq_x=4, seed=7)
maps = pix.ops.height_to_pbr(h, normal_strength=2.5, metallic=0.2)
for role in ("albedo", "normal", "roughness", "metallic", "ao"):
    doc.set_material_map(role, maps[role])
doc.layer("VectorBadge").add_effect("outline", color="#ffffff", thickness=2)
doc.layer("Grade").params = {"hue_shift": 25.0, "sat_scale": 1.1}
tm = pix.ops.measure_text("PIX", size=16)
sh = pix.ops.shader(16, 16, "void main() { fragColor = vec4(v_uv, 0.5, 1.0); }")
mesh_img = pix.ops.render_mesh("octahedron", 32, 32, shading="toon")
result = {"text_w": tm["width"], "shader_shape": list(sh.shape), "mesh_opaque": int((mesh_img[..., 3] > 0).sum())}
"""
        run_res = _parse_json_tool(
            await app.mcp.call_tool(
                "run-script",
                {"image_id": img_id, "code": script, "return_preview": True},
            )
        )
        assert run_res["status"] == "ok"
        assert run_res["result"]["text_w"] > 0
        assert run_res["result"]["shader_shape"] == [16, 16, 4]
        assert run_res["result"]["mesh_opaque"] > 50

        # 5. inspect-image: tiled_2x2 + diff against undo + diff against named checkpoint
        tiled_res = await app.mcp.call_tool(
            "inspect-image", {"image_id": img_id, "mode": "tiled_2x2", "scale": 1}
        )
        assert not tiled_res.is_error
        tiled_meta = _parse_json_tool(tiled_res)
        assert tiled_meta["rendered_width"] == 128 and tiled_meta["rendered_height"] == 128

        diff_undo_res = await app.mcp.call_tool(
            "inspect-image", {"image_id": img_id, "mode": "diff"}
        )
        assert not diff_undo_res.is_error

        diff_cp_res = await app.mcp.call_tool(
            "inspect-image",
            {"image_id": img_id, "mode": "diff", "compare_checkpoint": "before_pbr"},
        )
        assert not diff_cp_res.is_error

        # 6. analyze-image returns new visual_balance, contrast, pixel_art_qa fields
        qa = _parse_json_tool(await app.mcp.call_tool("analyze-image", {"image_id": img_id}))
        assert "visual_balance" in qa
        assert "contrast" in qa and qa["contrast"]["wcag_contrast_ratio"] >= 1.0
        assert "pixel_art_qa" in qa

        # 7. Export all newly added formats through MCP export-image tool
        for fmt, fname in [
            ("svg", "out.svg"),
            ("ico", "out.ico"),
            ("pbr", "pbr_pack"),
            ("aseprite", "out.aseprite"),
            ("psd", "out.psd"),
        ]:
            out_p = tmp_path / fname
            exp = _parse_json_tool(
                await app.mcp.call_tool(
                    "export-image",
                    {"image_id": img_id, "path": str(out_p), "format": fmt},
                )
            )
            assert exp["format"] == fmt

        # 8. Re-import exported .svg, .aseprite, and .psd via MCP import-image tool
        for fname, expected_fmt in [
            ("out.svg", "svg"),
            ("out.aseprite", "aseprite"),
            ("out.psd", "psd"),
        ]:
            imp = _parse_json_tool(
                await app.mcp.call_tool("import-image", {"path": str(tmp_path / fname)})
            )
            assert imp["created"] is True
            assert imp["format"] == expected_fmt
    finally:
        await app.shutdown()
