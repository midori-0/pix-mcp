"""Warm subprocess worker lifecycle manager with timeout SIGKILL, crash recovery, and RSS recycling."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from pix_mcp.model import Document
from pix_mcp.sdk.libs import detect_available_libs
from pix_mcp.storage import DocumentRecord, DocumentStore, ServerConfig

from .protocol import encode_message, read_message_async

logger = logging.getLogger(__name__)

_PIPE_READ_LIMIT = 256 * 1024 * 1024  # 256 MiB for high-res 4096x4096 RGBA buffers


@dataclass
class ScriptExecutionResult:
    status: Literal["ok", "error", "timeout", "crashed"]
    image_id: str | None = None
    created: bool = False
    changed: bool = False
    elapsed_ms: float = 0.0
    stdout: str = ""
    stderr: str = ""
    modified_layers: list[str] = field(default_factory=list)
    modified_frames: list[int] = field(default_factory=list)
    has_result: bool = False
    result: Any = None
    error_type: str | None = None
    error: str | None = None
    line_number: int | None = None
    source_snippet: str | None = None
    traceback: str | None = None
    rss_mb: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        if self.status == "ok":
            out: dict[str, Any] = {
                "status": "ok",
                "image_id": self.image_id,
                "created": self.created,
                "changed": self.changed,
                "elapsed_ms": self.elapsed_ms,
                "stdout": self.stdout,
                "stderr": self.stderr,
                "modified_layers": self.modified_layers,
                "modified_frames": self.modified_frames,
            }
            if self.has_result:
                out["result"] = self.result
            return out
        return {
            "status": self.status,
            "error_type": self.error_type,
            "error": self.error,
            "line_number": self.line_number,
            "source_snippet": self.source_snippet,
            "traceback": self.traceback,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "elapsed_ms": self.elapsed_ms,
        }


class _WriteProtocol(asyncio.BaseProtocol):
    def __init__(self) -> None:
        self.transport: asyncio.BaseTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport


class _WorkerProcess:
    """Encapsulates one live warm worker subprocess and its dedicated IPC pipe pair."""

    def __init__(
        self,
        proc: asyncio.subprocess.Process,
        reader: asyncio.StreamReader,
        rx_transport: asyncio.ReadTransport,
        tx_transport: asyncio.WriteTransport,
        available_libs: dict[str, str],
    ) -> None:
        self.proc = proc
        self.reader = reader
        self._rx_transport = rx_transport
        self._tx_transport = tx_transport
        self.available_libs = available_libs
        self._closed = False

    @property
    def pid(self) -> int | None:
        return self.proc.pid

    @property
    def alive(self) -> bool:
        return not self._closed and self.proc.returncode is None

    async def send_request(self, payload: dict[str, Any]) -> None:
        raw = encode_message(payload)
        self._tx_transport.write(raw)

    async def recv_response(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        return await read_message_async(self.reader)

    async def terminate_gracefully(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.returncode is None:
                try:
                    self._tx_transport.write(encode_message({"cmd": "shutdown"}))
                    await asyncio.wait_for(self.proc.wait(), timeout=2.0)
                except Exception:
                    self.proc.kill()
                    await self.proc.wait()
        finally:
            self._close_transports()

    async def kill_now(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.returncode is None:
                self.proc.kill()
                await self.proc.wait()
        except ProcessLookupError:
            pass
        finally:
            self._close_transports()

    def _close_transports(self) -> None:
        for tr in (self._tx_transport, self._rx_transport):
            try:
                tr.close()
            except Exception:
                pass


class WorkerManager:
    """Manages the persistent warm worker subprocess and single-writer transactions."""

    def __init__(self, config: ServerConfig | None = None) -> None:
        self.config = config or ServerConfig()
        self._worker: _WorkerProcess | None = None
        self._available_libs: dict[str, str] | None = None

    @property
    def worker_pid(self) -> int | None:
        return self._worker.pid if self._worker and self._worker.alive else None

    def available_libs(self) -> dict[str, str]:
        if self._worker is not None:
            return dict(self._worker.available_libs)
        if self._available_libs is None:
            self._available_libs = detect_available_libs()
        return dict(self._available_libs)

    def _build_worker_env(self) -> dict[str, str]:
        env = dict(os.environ)
        mpl_dir = self.config.storage_dir.expanduser().resolve() / ".mplconfig"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        env.update(
            {
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "NUMEXPR_NUM_THREADS": "2",
                "MPLBACKEND": "Agg",
                "QT_QPA_PLATFORM": "offscreen",
                "SDL_VIDEODRIVER": "dummy",
                "MPLCONFIGDIR": str(mpl_dir),
                "PYTHONUNBUFFERED": "1",
            }
        )
        return env

    async def _spawn_worker(self) -> _WorkerProcess:
        loop = asyncio.get_running_loop()
        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()

        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "pix_mcp.runner.worker_main",
                "--rx-fd",
                str(p2c_r),
                "--tx-fd",
                str(c2p_w),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                pass_fds=(p2c_r, c2p_w),
                env=self._build_worker_env(),
            )
        except BaseException:
            for fd in (p2c_r, p2c_w, c2p_r, c2p_w):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise

        # Close child-owned pipe ends in parent immediately
        os.close(p2c_r)
        os.close(c2p_w)

        rx_file = os.fdopen(c2p_r, "rb", buffering=0)
        tx_file = os.fdopen(p2c_w, "wb", buffering=0)

        reader = asyncio.StreamReader(limit=_PIPE_READ_LIMIT)
        rx_protocol = asyncio.StreamReaderProtocol(reader)
        rx_transport, _ = await loop.connect_read_pipe(lambda: rx_protocol, rx_file)
        tx_transport, _ = await loop.connect_write_pipe(_WriteProtocol, tx_file)

        try:
            ready, _, _ = await asyncio.wait_for(read_message_async(reader), timeout=30.0)
        except BaseException:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            rx_transport.close()
            tx_transport.close()
            raise

        if ready.get("status") != "ready":
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            rx_transport.close()
            tx_transport.close()
            raise RuntimeError(f"Unexpected worker startup handshake: {ready!r}")

        libs = dict(ready.get("available_libs") or {})
        self._available_libs = libs
        logger.info("Spawned warm pix-mcp worker pid=%s (rss=%.1f MiB)", proc.pid, ready.get("rss_mb", 0.0))
        return _WorkerProcess(proc, reader, rx_transport, tx_transport, libs)

    async def ensure_started(self) -> _WorkerProcess:
        if self._worker is None or not self._worker.alive:
            if self._worker is not None:
                await self._worker.kill_now()
            self._worker = await self._spawn_worker()
        return self._worker

    async def _recycle_worker(self, reason: str) -> None:
        logger.info("Recycling warm worker (%s)", reason)
        if self._worker is not None:
            await self._worker.terminate_gracefully()
            self._worker = None
        self._worker = await self._spawn_worker()

    async def shutdown(self) -> None:
        if self._worker is not None:
            await self._worker.terminate_gracefully()
            self._worker = None

    async def execute_script(
        self,
        store: DocumentStore,
        *,
        code: str,
        image_id: str | None = None,
        frame: int | None = None,
        label: str | None = None,
        timeout_s: int | None = None,
    ) -> ScriptExecutionResult:
        """Execute a script atomically in the isolated warm worker with single-writer locking."""
        eff_timeout = (
            self.config.default_timeout_s if timeout_s is None else int(timeout_s)
        )
        if eff_timeout < 1:
            raise ValueError("timeout_s must be >= 1")
        if eff_timeout > self.config.max_timeout_s:
            eff_timeout = self.config.max_timeout_s

        async with store.worker_lock:
            target_rec: DocumentRecord | None = None
            if image_id is not None:
                target_rec = store.get_record(image_id)
                async with target_rec.lock:
                    return await self._run_locked(
                        store=store,
                        target_rec=target_rec,
                        code=code,
                        frame=frame,
                        label=label,
                        timeout_s=eff_timeout,
                    )
            return await self._run_locked(
                store=store,
                target_rec=None,
                code=code,
                frame=frame,
                label=label,
                timeout_s=eff_timeout,
            )

    async def _run_locked(
        self,
        *,
        store: DocumentStore,
        target_rec: DocumentRecord | None,
        code: str,
        frame: int | None,
        label: str | None,
        timeout_s: int,
    ) -> ScriptExecutionResult:
        # Build read-only snapshots of all open documents (zero copying of pixel blobs)
        all_recs = store.all_records()
        ref_docs: dict[str, dict[str, Any]] = {}
        for rid, rec in all_recs.items():
            ref_docs[rid] = {
                "manifest": rec.doc.model_dump(mode="json"),
                "blobs_dir": str(rec.blobs.blobs_dir),
            }

        req_payload: dict[str, Any] = {
            "cmd": "exec",
            "code": code,
            "target_doc": target_rec.doc.model_dump(mode="json") if target_rec else None,
            "target_blobs_dir": str(target_rec.blobs.blobs_dir) if target_rec else None,
            "frame": frame,
            "ref_docs": ref_docs,
            "existing_ids": list(all_recs.keys()),
            "fonts_dir": str(self.config.fonts_dir) if self.config.fonts_dir else None,
            "limits": {
                "max_canvas_dim": self.config.max_canvas_dim,
                "max_layers": self.config.max_layers,
                "max_frames": self.config.max_frames,
            },
        }

        worker = await self.ensure_started()
        t0 = time.perf_counter()

        try:
            await worker.send_request(req_payload)
            resp, rgba_blobs, mask_blobs = await asyncio.wait_for(
                worker.recv_response(), timeout=float(timeout_s)
            )
        except TimeoutError:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.warning("Worker timed out after %ss; sending SIGKILL and respawning.", timeout_s)
            await worker.kill_now()
            self._worker = None
            await self.ensure_started()
            return ScriptExecutionResult(
                status="timeout",
                image_id=target_rec.doc.id if target_rec else None,
                elapsed_ms=elapsed_ms,
                error_type="TimeoutError",
                error=(
                    f"Script exceeded timeout of {timeout_s}s and was terminated (SIGKILL). "
                    "Document state was rolled back and a fresh worker has been respawned."
                ),
            )
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            returncode = worker.proc.returncode
            logger.warning("Worker crashed unexpectedly (returncode=%s): %s", returncode, exc)
            await worker.kill_now()
            self._worker = None
            await self.ensure_started()
            return ScriptExecutionResult(
                status="crashed",
                image_id=target_rec.doc.id if target_rec else None,
                elapsed_ms=elapsed_ms,
                error_type="WorkerCrashError",
                error=(
                    f"Worker subprocess terminated unexpectedly (exit code {returncode}). "
                    "Document state was rolled back and a fresh worker has been respawned."
                ),
            )

        rss_mb = float(resp.get("rss_mb", 0.0))
        status = resp.get("status")

        if status == "error":
            result = ScriptExecutionResult(
                status="error",
                image_id=target_rec.doc.id if target_rec else None,
                elapsed_ms=float(resp.get("elapsed_ms", 0.0)),
                stdout=str(resp.get("stdout", "")),
                stderr=str(resp.get("stderr", "")),
                error_type=resp.get("error_type"),
                error=resp.get("error"),
                line_number=resp.get("line_number"),
                source_snippet=resp.get("source_snippet"),
                traceback=resp.get("traceback"),
                rss_mb=rss_mb,
            )
            if rss_mb > self.config.max_worker_rss_mb:
                await self._recycle_worker(f"RSS {rss_mb:.1f} MiB > {self.config.max_worker_rss_mb} MiB")
            return result

        # ---- Atomic Commit on Success ----
        created = bool(resp.get("created", False))
        changed = bool(resp.get("changed", False))
        out_image_id: str | None = resp.get("image_id")

        if target_rec is not None:
            if changed:
                updated_doc = Document.model_validate(resp["manifest"])
                store.validate_document_limits(updated_doc)
                # Write ALL immutable blobs BEFORE committing manifest
                for bhash, arr in rgba_blobs.items():
                    actual = target_rec.blobs.put_rgba(arr)
                    if actual != bhash:
                        raise RuntimeError(f"RGBA blob hash mismatch: {actual} != {bhash}")
                for bhash, arr in mask_blobs.items():
                    actual = target_rec.blobs.put_mask(arr)
                    if actual != bhash:
                        raise RuntimeError(f"Mask blob hash mismatch: {actual} != {bhash}")
                store.commit_mutation(
                    target_rec, updated_doc, label=label or "run-script"
                )
                for cp_name in resp.get("deleted_checkpoints") or []:
                    store.delete_checkpoint_sync(target_rec, cp_name)
        elif created and resp.get("manifest") is not None:
            new_doc = Document.model_validate(resp["manifest"])
            store.register_external_document(new_doc, rgba_blobs, mask_blobs)
            out_image_id = new_doc.id

        if rss_mb > self.config.max_worker_rss_mb:
            await self._recycle_worker(f"RSS {rss_mb:.1f} MiB > {self.config.max_worker_rss_mb} MiB")

        return ScriptExecutionResult(
            status="ok",
            image_id=out_image_id,
            created=created,
            changed=changed,
            elapsed_ms=float(resp.get("elapsed_ms", 0.0)),
            stdout=str(resp.get("stdout", "")),
            stderr=str(resp.get("stderr", "")),
            modified_layers=list(resp.get("modified_layers") or []),
            modified_frames=list(resp.get("modified_frames") or []),
            has_result=bool(resp.get("has_result", False)),
            result=resp.get("result"),
            rss_mb=rss_mb,
        )
