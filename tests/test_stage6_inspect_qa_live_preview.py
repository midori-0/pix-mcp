"""Stage 6 tests: tiled_2x2 & diff inspect modes, visual_balance/contrast/pixel_art_qa, and live preview server."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from pix_mcp.engine import DictBlobResolver
from pix_mcp.inspect import analyze_document_frame, render_inspect_image
from pix_mcp.model import Document
from pix_mcp.preview_server import create_preview_app
from pix_mcp.sdk import DocumentHandle, ReadOnlyDiskBlobStore, StagedDocument
from pix_mcp.storage import DocumentStore, ServerConfig, hash_rgba


def _make_doc(width: int = 32, height: int = 32) -> tuple[DocumentHandle, StagedDocument]:
    empty = np.zeros((height, width, 4), dtype=np.uint8)
    eh = hash_rgba(empty)
    store = ReadOnlyDiskBlobStore(None)
    store.put_memory_rgba(eh, empty)
    doc = Document.create_default(
        doc_id="stage6_test", name="Stage 6", width=width, height=height, empty_blob_hash=eh
    )
    staged = StagedDocument(doc, store, is_new_document=True)
    return DocumentHandle(staged), staged


def test_inspect_tiled_2x2_and_diff_modes() -> None:
    doc, staged = _make_doc(32, 32)
    doc.layer(0).array[0:8, 0:8] = (255, 0, 0, 255)
    c1 = staged.commit()
    blobs = dict(c1.new_rgba_blobs)

    # Modify a square for "after" state
    doc.layer(0).array[12:24, 12:24] = (0, 220, 120, 255)
    c2 = staged.commit()
    blobs.update(c2.new_rgba_blobs)
    resolver = DictBlobResolver(blobs)

    # 1. tiled_2x2 at explicit scale=1 yields exact 64x64 tiled image
    png_bytes, out_w, out_h = render_inspect_image(
        c2.doc, resolver, mode="tiled_2x2", scale=1, checkerboard=False
    )
    assert (out_w, out_h) == (64, 64)
    with Image.open(io.BytesIO(png_bytes)) as img:
        arr = np.asarray(img.convert("RGBA"))
        # Red corner repeats at (0,0), (32,0), (0,32), (32,32)
        assert tuple(arr[2, 2]) == (255, 0, 0, 255)
        assert tuple(arr[2, 34]) == (255, 0, 0, 255)
        assert tuple(arr[34, 2]) == (255, 0, 0, 255)
        assert tuple(arr[34, 34]) == (255, 0, 0, 255)

    # 2. diff mode yields a 3-panel horizontal comparison <= max_dim
    diff_bytes, dw, dh = render_inspect_image(
        c2.doc,
        resolver,
        mode="diff",
        compare_doc=c1.doc,
        compare_label="Before: cp1",
        max_dim=512,
    )
    assert dw > dh and dw <= 512 and dh <= 512
    with Image.open(io.BytesIO(diff_bytes)) as dimg:
        assert dimg.size == (dw, dh)

    # Missing compare_doc raises clear ValueError
    with pytest.raises(ValueError, match="compare_checkpoint"):
        render_inspect_image(c2.doc, resolver, mode="diff")


def test_analyze_visual_balance_contrast_and_pixel_art_qa() -> None:
    # 1. Centered high-contrast composition (black + white -> WCAG 21.0)
    doc, staged = _make_doc(32, 32)
    doc.layer(0).array[8:24, 8:16] = (0, 0, 0, 255)
    doc.layer(0).array[8:24, 16:24] = (255, 255, 255, 255)
    c = staged.commit()
    res = analyze_document_frame(c.doc, DictBlobResolver(c.new_rgba_blobs))

    vb = res["visual_balance"]
    assert vb["margins"] == {"left": 8, "right": 8, "top": 8, "bottom": 8}
    assert abs(vb["center_offset"]["dx"]) < 0.01 and abs(vb["center_offset"]["dy"]) < 0.01

    ct = res["contrast"]
    assert ct["wcag_contrast_ratio"] == pytest.approx(21.0, abs=0.05)
    assert ct["passes_aa_large"] is True
    assert ct["passes_aa_normal"] is True
    assert ct["passes_aaa"] is True

    # Clean vertical split has zero jaggies and zero parallel 1px-apart banding
    qa = res["pixel_art_qa"]
    assert qa["jaggies_count"] == 0
    assert qa["banding_score"] == 0.0

    # 2. Construct deliberate diagonal L-elbow double pixels (jaggies) & 1px-apart banding stripes
    doc2, staged2 = _make_doc(32, 32)
    arr = doc2.layer(0).array
    # Staircase diagonal with doubled L-corners:
    for i in range(4, 14):
        arr[i, i] = (255, 255, 255, 255)
        arr[i, i + 1] = (255, 255, 255, 255)  # fat double pixel L-elbow!
    # 1px-apart parallel vertical color bands (pillow-shading banding)
    arr[20:30, 4] = (40, 40, 40, 255)
    arr[20:30, 5] = (80, 80, 80, 255)
    arr[20:30, 6] = (120, 120, 120, 255)
    arr[20:30, 7] = (160, 160, 160, 255)
    c2 = staged2.commit()
    res2 = analyze_document_frame(c2.doc, DictBlobResolver(c2.new_rgba_blobs))
    assert res2["pixel_art_qa"]["jaggies_count"] > 0
    assert res2["pixel_art_qa"]["banding_score"] > 0.0


async def _asgi_get(app: Any, path: str, query: str = "") -> tuple[int, dict[str, str], bytes]:
    """Minimal zero-dependency ASGI GET helper for testing Starlette routes."""
    status = 500
    headers: dict[str, str] = {}
    body = bytearray()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query.encode("ascii"),
        "headers": [],
        "server": ("127.0.0.1", 8765),
        "client": ("127.0.0.1", 12345),
    }

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])
            for k, v in message.get("headers", []):
                headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            body.extend(message.get("body", b""))

    await app(scope, receive, send)
    return status, headers, bytes(body)


@pytest.mark.asyncio
async def test_live_preview_asgi_app_and_store_notifications(tmp_path: Path) -> None:
    cfg = ServerConfig(storage_dir=tmp_path / "store", allowed_io_dirs=[tmp_path])
    store = DocumentStore(cfg)
    app, broadcaster = create_preview_app(store)

    rev0 = broadcaster.revision
    rec = store.create_document(name="LiveSprite", width=16, height=16)
    assert broadcaster.revision == rev0 + 1

    # Paint a pixel and commit -> increments revision again
    updated = rec.doc.clone()
    pl = updated.get_cel(updated.layers[0].id, updated.frames[0].id)
    assert pl is not None
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    arr[4:12, 4:12] = (30, 210, 255, 255)
    bhash = rec.blobs.put_rgba(arr)
    updated.cel_contents[pl.cel_id] = bhash
    store.commit_mutation(rec, updated, label="paint")
    assert broadcaster.revision == rev0 + 2

    st, _hdrs, body = await _asgi_get(app, "/")
    assert st == 200
    assert "pix-mcp Live Preview" in body.decode("utf-8")

    st, _hdrs, body = await _asgi_get(app, "/api/docs")
    assert st == 200
    payload = json.loads(body.decode("utf-8"))
    assert payload["revision"] == broadcaster.revision
    assert len(payload["documents"]) == 1
    assert payload["documents"][0]["id"] == rec.doc.id

    st, hdrs, body = await _asgi_get(app, f"/api/doc/{rec.doc.id}/frame/0.png")
    assert st == 200
    assert hdrs.get("cache-control") == "no-store"
    with Image.open(io.BytesIO(body)) as img:
        assert img.size == (16, 16)
        assert img.getpixel((8, 8)) == (30, 210, 255, 255)

    st, _hdrs, body = await _asgi_get(app, f"/api/doc/{rec.doc.id}/frame/0.png", "tiled=1")
    assert st == 200
    with Image.open(io.BytesIO(body)) as timg:
        assert timg.size == (32, 32)
