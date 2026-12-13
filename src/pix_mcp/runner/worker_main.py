"""Persistent warm worker subprocess entrypoint (`python -m pix_mcp.runner.worker_main`).

Pre-imports heavy graphics libraries once at startup, communicates strictly over
dedicated OS pipes (--rx-fd / --tx-fd), isolates script globals & library state
per call, captures stdout/stderr, and reports live RSS after each script.
"""

from __future__ import annotations

import argparse
import gc
import io
import math
import os
import random
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Force headless backends and bounded BLAS thread pools before importing heavy libs
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import matplotlib
import numpy as np
import orjson
import scipy  # noqa: F401
import shapely  # noqa: F401
import skimage  # noqa: F401
from PIL import Image, ImageDraw

from pix_mcp.assets import FontRegistry
from pix_mcp.model import Document
from pix_mcp.runner.protocol import read_message_sync, write_message_sync
from pix_mcp.sdk import (
    DocumentHandle,
    PixSession,
    ReadOnlyDiskBlobStore,
    StagedDocument,
    detect_available_libs,
)

SCRIPT_FILENAME = "<pix-script>"


def _current_rss_mb() -> float:
    """Return current live resident set size in MiB (falls back to ru_maxrss)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    except OSError:
        pass
    # Fallback: ru_maxrss is KiB on Linux
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(kb / 1024.0, 2)


def _format_source_snippet(code: str, lineno: int | None, context: int = 2) -> str | None:
    if lineno is None or lineno < 1:
        return None
    lines = code.splitlines()
    if not lines:
        return None
    idx = min(lineno, len(lines)) - 1
    start = max(0, idx - context)
    end = min(len(lines), idx + context + 1)
    width = len(str(end))
    out: list[str] = []
    for i in range(start, end):
        num = i + 1
        marker = ">>>" if num == lineno else "   "
        out.append(f"{marker} {num:>{width}} | {lines[i]}")
    return "\n".join(out)


def _extract_script_lineno(exc: BaseException) -> int | None:
    if isinstance(exc, SyntaxError) and exc.filename == SCRIPT_FILENAME and exc.lineno:
        return int(exc.lineno)
    tb = exc.__traceback__
    found: int | None = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == SCRIPT_FILENAME:
            found = int(tb.tb_lineno)
        tb = tb.tb_next
    return found


def _validate_json_result(value: Any) -> Any:
    """Validate and normalize script `result` into JSON-safe Python primitives."""
    try:
        encoded = orjson.dumps(value, option=orjson.OPT_SERIALIZE_NUMPY)
        return orjson.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Script `result` must be JSON-serializable (got {type(value).__name__}): {exc}"
        ) from exc


def _execute_request(
    req: dict[str, Any],
    base_rcparams: dict[str, Any],
    available_libs: dict[str, str],
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    code: str = req["code"]
    target_manifest: dict[str, Any] | None = req.get("target_doc")
    target_blobs_dir: str | None = req.get("target_blobs_dir")
    frame: int | None = req.get("frame")
    ref_docs_raw: dict[str, dict[str, Any]] = req.get("ref_docs") or {}
    existing_ids: set[str] = set(req.get("existing_ids") or [])
    fonts_dir_raw: str | None = req.get("fonts_dir")
    limits: dict[str, Any] = req.get("limits") or {}

    max_canvas_dim = int(limits.get("max_canvas_dim", 4096))
    max_layers = int(limits.get("max_layers", 256))
    max_frames = int(limits.get("max_frames", 512))

    font_registry = FontRegistry(Path(fonts_dir_raw) if fonts_dir_raw else None)

    ref_docs: dict[str, tuple[Document, Path]] = {}
    for rid, info in ref_docs_raw.items():
        ref_docs[rid] = (
            Document.model_validate(info["manifest"]),
            Path(info["blobs_dir"]),
        )

    staged: StagedDocument | None = None
    doc_handle: DocumentHandle | None = None
    if target_manifest is not None:
        doc_model = Document.model_validate(target_manifest)
        bstore = ReadOnlyDiskBlobStore(Path(target_blobs_dir) if target_blobs_dir else None)
        staged = StagedDocument(doc_model, bstore, is_new_document=False)
        active_frame = 0 if frame is None else int(frame)
        doc_handle = DocumentHandle(
            staged,
            active_frame=active_frame,
            max_canvas_dim=max_canvas_dim,
            max_layers=max_layers,
            max_frames=max_frames,
        )

    pix = PixSession(
        ref_docs=ref_docs,
        existing_ids=existing_ids,
        active_doc=doc_handle,
        allow_create=(target_manifest is None),
        font_registry=font_registry,
        available_libs=available_libs,
        max_canvas_dim=max_canvas_dim,
        max_layers=max_layers,
        max_frames=max_frames,
    )

    exec_globals: dict[str, Any] = {
        "__builtins__": __builtins__,
        "__name__": "__pix_script__",
        "pix": pix,
        "np": np,
        "Image": Image,
        "ImageDraw": ImageDraw,
        "math": math,
    }
    if doc_handle is not None:
        exec_globals["doc"] = doc_handle

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    np_rng_state = np.random.get_state()
    py_rng_state = random.getstate()

    t0 = time.perf_counter()
    try:
        sys.stdout = stdout_buf
        sys.stderr = stderr_buf
        compiled = compile(code, SCRIPT_FILENAME, "exec")
        exec(compiled, exec_globals, exec_globals)

        has_result = "result" in exec_globals
        script_result = _validate_json_result(exec_globals["result"]) if has_result else None

        if staged is not None:
            commit = staged.commit()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            resp: dict[str, Any] = {
                "status": "ok",
                "image_id": commit.doc.id,
                "created": False,
                "changed": commit.changed,
                "manifest": commit.doc.model_dump(mode="json"),
                "modified_layers": commit.modified_layers,
                "modified_frames": commit.modified_frames,
                "deleted_checkpoints": commit.deleted_checkpoints,
                "has_result": has_result,
                "result": script_result,
                "stdout": stdout_buf.getvalue(),
                "stderr": stderr_buf.getvalue(),
                "elapsed_ms": elapsed_ms,
                "rss_mb": _current_rss_mb(),
            }
            return resp, commit.new_rgba_blobs, commit.new_mask_blobs

        # Compute / creation mode (image_id=None)
        created_commit = pix.finalize_created()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if created_commit is not None:
            resp = {
                "status": "ok",
                "image_id": created_commit.doc.id,
                "created": True,
                "changed": True,
                "manifest": created_commit.doc.model_dump(mode="json"),
                "modified_layers": created_commit.modified_layers,
                "modified_frames": created_commit.modified_frames,
                "deleted_checkpoints": [],
                "has_result": has_result,
                "result": script_result,
                "stdout": stdout_buf.getvalue(),
                "stderr": stderr_buf.getvalue(),
                "elapsed_ms": elapsed_ms,
                "rss_mb": _current_rss_mb(),
            }
            return resp, created_commit.new_rgba_blobs, created_commit.new_mask_blobs

        resp = {
            "status": "ok",
            "image_id": None,
            "created": False,
            "changed": False,
            "manifest": None,
            "modified_layers": [],
            "modified_frames": [],
            "deleted_checkpoints": [],
            "has_result": has_result,
            "result": script_result,
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "elapsed_ms": elapsed_ms,
            "rss_mb": _current_rss_mb(),
        }
        return resp, {}, {}

    except (Exception, SystemExit) as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        lineno = _extract_script_lineno(exc)
        snippet = _format_source_snippet(code, lineno)
        tb_str = traceback.format_exc()
        err_resp = {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "line_number": lineno,
            "source_snippet": snippet,
            "traceback": tb_str,
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "elapsed_ms": elapsed_ms,
            "rss_mb": _current_rss_mb(),
        }
        return err_resp, {}, {}

    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        # Isolate library state across calls
        if "matplotlib.pyplot" in sys.modules:
            try:
                sys.modules["matplotlib.pyplot"].close("all")
            except Exception:
                pass
        try:
            matplotlib.rcParams.update(base_rcparams)
        except Exception:
            pass
        np.random.set_state(np_rng_state)
        random.setstate(py_rng_state)
        exec_globals.clear()
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description="pix-mcp isolated warm worker")
    parser.add_argument("--rx-fd", type=int, required=True)
    parser.add_argument("--tx-fd", type=int, required=True)
    args = parser.parse_args()

    # Keep OS fd 1 completely inert so C-level printf never corrupts anything
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, 1)
    finally:
        os.close(devnull_fd)

    base_rcparams = dict(matplotlib.rcParams)
    available_libs = detect_available_libs()

    rx = os.fdopen(args.rx_fd, "rb", buffering=0)
    tx = os.fdopen(args.tx_fd, "wb", buffering=0)

    try:
        write_message_sync(
            tx,
            {
                "status": "ready",
                "pid": os.getpid(),
                "available_libs": available_libs,
                "rss_mb": _current_rss_mb(),
            },
        )
        while True:
            try:
                req, _, _ = read_message_sync(rx)
            except EOFError:
                break
            if req.get("cmd") == "shutdown":
                write_message_sync(tx, {"status": "bye"})
                break
            resp, rgba_blobs, mask_blobs = _execute_request(req, base_rcparams, available_libs)
            write_message_sync(tx, resp, rgba_blobs, mask_blobs)
    finally:
        try:
            rx.close()
        except OSError:
            pass
        try:
            tx.close()
        except OSError:
            pass


if __name__ == "__main__":
    main()
