"""Optional live web preview server (Starlette + Uvicorn + SSE) for pix-mcp.

Runs silently in a daemon thread when `--preview-port <PORT>` is passed, emitting
zero bytes to stdout so MCP stdio framing stays 100% clean.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
from collections.abc import AsyncGenerator
from typing import Any

import numpy as np
from PIL import Image
from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from pix_mcp.engine import composite_frame, composite_layer_isolated
from pix_mcp.storage import DocumentStore

_VIEWER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>pix-mcp Live Preview</title>
<style>
  :root { --bg: #0f1117; --panel: #181b24; --border: #2a2f3d; --fg: #e6ebf5; --muted: #8b95aa; --accent: #5aa9ff; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 14px; background: var(--panel); border-bottom: 1px solid var(--border); font-size: 13px; }
  header strong { font-size: 14px; letter-spacing: 0.3px; margin-right: 4px; }
  select, button, input[type="range"] { background: #222634; color: var(--fg); border: 1px solid var(--border); border-radius: 6px; padding: 5px 9px; font-size: 12px; }
  button { cursor: pointer; }
  button.active { background: var(--accent); color: #0b0e14; border-color: var(--accent); font-weight: 600; }
  .pill { font-size: 11px; color: var(--muted); padding: 3px 8px; border-radius: 999px; background: #222634; border: 1px solid var(--border); }
  main { flex: 1; display: flex; align-items: center; justify-content: center; overflow: auto; padding: 20px; position: relative; }
  .stage { display: inline-flex; align-items: center; justify-content: center; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; box-shadow: 0 10px 32px rgba(0,0,0,0.45); }
  .stage.bg-checker { background-image: linear-gradient(45deg, #2b2f3a 25%, transparent 25%), linear-gradient(-45deg, #2b2f3a 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #2b2f3a 75%), linear-gradient(-45deg, transparent 75%, #2b2f3a 75%); background-size: 16px 16px; background-position: 0 0, 0 8px, 8px -8px, -8px 0; background-color: #1f222b; }
  .stage.bg-dark { background: #101218; }
  .stage.bg-light { background: #f2f4f8; }
  #preview { display: block; max-width: 100%; max-height: calc(100vh - 110px); }
  #preview.pixelated { image-rendering: pixelated; image-rendering: crisp-edges; }
  footer { display: flex; align-items: center; gap: 10px; padding: 8px 14px; background: var(--panel); border-top: 1px solid var(--border); font-size: 12px; color: var(--muted); }
</style>
</head>
<body>
<header>
  <strong>pix-mcp</strong>
  <select id="docSelect"></select>
  <select id="layerSelect"></select>
  <select id="bgSelect">
    <option value="bg-checker">Checkerboard</option>
    <option value="bg-dark">Dark</option>
    <option value="bg-light">Light</option>
  </select>
  <select id="zoomSelect">
    <option value="fit">Zoom: Fit</option>
    <option value="1">1x</option>
    <option value="2">2x</option>
    <option value="4">4x</option>
    <option value="8">8x</option>
  </select>
  <button id="tileBtn">2x2 Tile</button>
  <button id="pixelBtn" class="active">Pixelated</button>
  <span class="pill" id="statusPill">Connecting...</span>
</header>
<main>
  <div id="stage" class="stage bg-checker">
    <img id="preview" class="pixelated" alt="Live canvas preview"/>
  </div>
</main>
<footer>
  <button id="playBtn">Play</button>
  <input id="frameSlider" type="range" min="0" max="0" value="0"/>
  <span id="frameLabel">Frame 0 / 0</span>
  <span id="dimLabel" style="margin-left:auto"></span>
</footer>
<script>
let docs = [], curId = null, curFrame = 0, tiled = false, pixelated = true, playing = false, timer = null, rev = 0;
const docSel = document.getElementById('docSelect');
const layerSel = document.getElementById('layerSelect');
const bgSel = document.getElementById('bgSelect');
const zoomSel = document.getElementById('zoomSelect');
const stage = document.getElementById('stage');
const img = document.getElementById('preview');
const slider = document.getElementById('frameSlider');
const frameLbl = document.getElementById('frameLabel');
const dimLbl = document.getElementById('dimLabel');
const statusPill = document.getElementById('statusPill');

function currentDoc() { return docs.find(d => d.id === curId) || null; }

function applyZoom() {
  const d = currentDoc();
  if (!d) return;
  const z = zoomSel.value;
  const mul = tiled ? 2 : 1;
  if (z === 'fit') {
    img.style.width = ''; img.style.height = '';
    img.style.maxWidth = '92vw'; img.style.maxHeight = 'calc(100vh - 120px)';
  } else {
    const f = Number(z);
    img.style.maxWidth = 'none'; img.style.maxHeight = 'none';
    img.style.width = (d.width * mul * f) + 'px';
    img.style.height = (d.height * mul * f) + 'px';
  }
}

function renderFrame() {
  const d = currentDoc();
  if (!d) { img.removeAttribute('src'); dimLbl.textContent = 'No open documents'; return; }
  curFrame = Math.max(0, Math.min(curFrame, d.frame_count - 1));
  slider.max = Math.max(0, d.frame_count - 1);
  slider.value = curFrame;
  const dur = d.frames[curFrame]?.duration_ms ?? 100;
  frameLbl.textContent = `Frame ${curFrame + 1} / ${d.frame_count} (${dur}ms)`;
  dimLbl.textContent = `${d.width}x${d.height} · ${d.layers.length} layers`;
  const lyr = layerSel.value;
  const qs = new URLSearchParams({ tiled: tiled ? '1' : '0', rev: String(rev) });
  if (lyr) qs.set('layer_id', lyr);
  img.src = `/api/doc/${encodeURIComponent(d.id)}/frame/${curFrame}.png?${qs}`;
  applyZoom();
}

function populateLayers(d) {
  const prev = layerSel.value;
  layerSel.innerHTML = '<option value="">Composite</option>';
  if (d) {
    for (const l of d.layers) {
      if (l.kind === 'group' || l.kind === 'adjustment') continue;
      const opt = document.createElement('option');
      opt.value = l.id;
      opt.textContent = `${l.visible ? '' : '[H] '}${l.name} (${l.kind})`;
      layerSel.appendChild(opt);
    }
  }
  layerSel.value = [...layerSel.options].some(o => o.value === prev) ? prev : '';
}

async function refreshDocs(preferredId) {
  const res = await fetch('/api/docs', { cache: 'no-store' });
  const data = await res.json();
  docs = data.documents || [];
  rev = data.revision || rev + 1;
  docSel.innerHTML = '';
  for (const d of docs) {
    const opt = document.createElement('option');
    opt.value = d.id; opt.textContent = `${d.name} (${d.id})`;
    docSel.appendChild(opt);
  }
  if (preferredId && docs.some(d => d.id === preferredId)) curId = preferredId;
  else if (!docs.some(d => d.id === curId)) curId = docs[0]?.id ?? null;
  if (curId) docSel.value = curId;
  populateLayers(currentDoc());
  renderFrame();
}

function tickPlay() {
  if (!playing) return;
  const d = currentDoc();
  if (!d || d.frame_count <= 1) { playing = false; document.getElementById('playBtn').textContent = 'Play'; return; }
  curFrame = (curFrame + 1) % d.frame_count;
  renderFrame();
  const dur = d.frames[curFrame]?.duration_ms ?? 100;
  timer = setTimeout(tickPlay, Math.max(16, dur));
}

docSel.onchange = () => { curId = docSel.value; curFrame = 0; populateLayers(currentDoc()); renderFrame(); };
layerSel.onchange = renderFrame;
bgSel.onchange = () => { stage.className = 'stage ' + bgSel.value; };
zoomSel.onchange = applyZoom;
slider.oninput = () => { curFrame = Number(slider.value); renderFrame(); };
document.getElementById('tileBtn').onclick = (e) => { tiled = !tiled; e.target.classList.toggle('active', tiled); renderFrame(); };
document.getElementById('pixelBtn').onclick = (e) => { pixelated = !pixelated; e.target.classList.toggle('active', pixelated); img.classList.toggle('pixelated', pixelated); };
document.getElementById('playBtn').onclick = (e) => {
  playing = !playing;
  e.target.textContent = playing ? 'Pause' : 'Play';
  if (timer) clearTimeout(timer);
  if (playing) tickPlay();
};

const es = new EventSource('/api/events');
es.onopen = () => { statusPill.textContent = 'Live'; };
es.onerror = () => { statusPill.textContent = 'Reconnecting...'; };
es.addEventListener('update', (ev) => {
  try {
    const info = JSON.parse(ev.data);
    rev = info.revision || rev + 1;
    statusPill.textContent = `Updated (${info.event})`;
    refreshDocs(info.event === 'delete' ? null : info.image_id);
  } catch { refreshDocs(); }
});
refreshDocs();
</script>
</body>
</html>
"""


class _PreviewBroadcaster:
    """Thread-safe pub/sub fan-out from DocumentStore mutations to async SSE clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._revision = 0
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def publish(self, image_id: str, event: str) -> None:
        with self._lock:
            self._revision += 1
            payload = {"image_id": image_id, "event": event, "revision": self._revision}
            subs = list(self._subscribers)
        for loop, q in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._enqueue_drop_oldest, q, payload)

    @staticmethod
    def _enqueue_drop_oldest(q: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def subscribe(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        with self._lock:
            self._subscribers.add((loop, q))
        return loop, q

    def unsubscribe(
        self, sub: tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]
    ) -> None:
        with self._lock:
            self._subscribers.discard(sub)


def create_preview_app(store: DocumentStore) -> tuple[Starlette, _PreviewBroadcaster]:
    """Build the Starlette ASGI app for live preview and attach its change listener."""
    broadcaster = _PreviewBroadcaster()
    store.add_change_listener(broadcaster.publish)

    async def index(_request: Request) -> HTMLResponse:
        return HTMLResponse(_VIEWER_HTML)

    async def api_docs(_request: Request) -> JSONResponse:
        docs_out: list[dict[str, Any]] = []
        for rec in store.all_records().values():
            d = rec.doc
            docs_out.append(
                {
                    "id": d.id,
                    "name": d.name,
                    "width": d.width,
                    "height": d.height,
                    "frame_count": len(d.frames),
                    "frames": [{"id": f.id, "duration_ms": f.duration_ms} for f in d.frames],
                    "layers": [
                        {
                            "id": l.id,
                            "name": l.name,
                            "kind": l.kind,
                            "visible": l.visible,
                            "opacity": l.opacity,
                            "blend_mode": l.blend_mode,
                        }
                        for l in d.layers
                    ],
                }
            )
        docs_out.sort(key=lambda item: item["id"])
        return JSONResponse({"revision": broadcaster.revision, "documents": docs_out})

    async def api_frame_png(request: Request) -> Response:
        image_id = request.path_params["image_id"]
        frame_index = int(request.path_params["frame_index"])
        layer_id = request.query_params.get("layer_id") or None
        tiled = request.query_params.get("tiled") == "1"
        try:
            rec = store.get_record(image_id)
            doc = rec.doc.clone()
            if layer_id:
                lyr = doc.find_layer(layer_id)
                arr = composite_layer_isolated(doc, lyr.id, frame_index, rec.blobs, include_reference=True)
            else:
                arr = composite_frame(doc, frame_index, rec.blobs, include_reference=True)
            if tiled:
                arr = np.tile(arr, (2, 2, 1))
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)

        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGBA").save(buf, format="PNG", compress_level=1)
        return Response(
            content=buf.getvalue(),
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    async def api_events(request: Request) -> EventSourceResponse:
        sub = broadcaster.subscribe()
        _loop, q = sub

        async def event_stream() -> AsyncGenerator[dict[str, str], None]:
            try:
                yield {
                    "event": "connected",
                    "data": json.dumps({"revision": broadcaster.revision}),
                }
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        payload = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield {"event": "update", "data": json.dumps(payload)}
                    except TimeoutError:
                        yield {"event": "ping", "data": "{}"}
            finally:
                broadcaster.unsubscribe(sub)

        return EventSourceResponse(event_stream())

    app = Starlette(
        routes=[
            Route("/", index),
            Route("/api/docs", api_docs),
            Route("/api/doc/{image_id}/frame/{frame_index:int}.png", api_frame_png),
            Route("/api/events", api_events),
        ]
    )
    return app, broadcaster


class LivePreviewServer:
    """Quiet background daemon thread running Uvicorn on localhost for live canvas preview."""

    def __init__(
        self,
        store: DocumentStore,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
    ) -> None:
        self.store = store
        self.host = host
        self.port = int(port)
        self.app, self.broadcaster = create_preview_app(store)
        self._server: Any | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        import uvicorn

        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_config=None,
            access_log=False,
            log_level="critical",
        )
        self._server = uvicorn.Server(config)
        # Prevent uvicorn from installing signal handlers outside main thread
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread = threading.Thread(
            target=self._server.run,
            name="pix-mcp-live-preview",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self.store.remove_change_listener(self.broadcaster.publish)
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
