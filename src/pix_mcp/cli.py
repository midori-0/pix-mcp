"""CLI entrypoint (`pix-mcp`) with strict stderr logging, transport selection, and flush hooks."""

from __future__ import annotations

import argparse
import atexit
import logging
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

from pix_mcp import __version__
from pix_mcp.server import create_app
from pix_mcp.storage import ServerConfig, default_storage_dir


def _configure_stderr_logging(log_level: str) -> None:
    """Route ALL server logging strictly to stderr so stdout stays 100% pure JSON-RPC."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(getattr(logging, log_level.upper(), logging.WARNING))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pix-mcp",
        description="Persistent headless 2D art and pixel-art MCP server.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport mode (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for streamable-http transport (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for streamable-http transport (default: 8000).",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=default_storage_dir(),
        help="Directory for persistent manifests, blobs, and checkpoints.",
    )
    parser.add_argument(
        "--fonts-dir",
        type=Path,
        default=None,
        help="Optional directory of .bdf/.ttf/.otf fonts exposed to scripts.",
    )
    parser.add_argument(
        "--allowed-io-dirs",
        nargs="+",
        type=Path,
        default=None,
        help="Optional allowlist of directories permitted for import-image and export-image.",
    )
    parser.add_argument("--max-canvas-dim", type=int, default=4096)
    parser.add_argument("--max-layers", type=int, default=256)
    parser.add_argument("--max-frames", type=int, default=512)
    parser.add_argument("--default-timeout-s", type=int, default=30)
    parser.add_argument("--max-timeout-s", type=int, default=120)
    parser.add_argument("--max-worker-rss-mb", type=int, default=2048)
    parser.add_argument("--undo-depth", type=int, default=50)
    parser.add_argument(
        "--preview-port",
        type=int,
        default=None,
        help="Optional localhost port to start the live browser preview server with SSE reload.",
    )
    parser.add_argument(
        "--preview-host",
        default="127.0.0.1",
        help="Bind host for the optional live browser preview server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="WARNING",
        help="Server stderr log verbosity (default: WARNING).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_stderr_logging(args.log_level)

    config = ServerConfig(
        storage_dir=args.storage_dir,
        fonts_dir=args.fonts_dir,
        allowed_io_dirs=args.allowed_io_dirs,
        max_canvas_dim=args.max_canvas_dim,
        max_layers=args.max_layers,
        max_frames=args.max_frames,
        default_timeout_s=args.default_timeout_s,
        max_timeout_s=args.max_timeout_s,
        max_worker_rss_mb=args.max_worker_rss_mb,
        undo_depth=args.undo_depth,
    )
    app = create_app(config)

    preview_server = None
    if args.preview_port is not None:
        from pix_mcp.preview_server import LivePreviewServer

        preview_server = LivePreviewServer(
            app.store, host=args.preview_host, port=args.preview_port
        )
        preview_server.start()
        logging.getLogger(__name__).info(
            "Live preview server listening on http://%s:%d",
            args.preview_host,
            args.preview_port,
        )

    def _cleanup() -> None:
        if preview_server is not None:
            preview_server.stop()
        app.store.flush_all()

    # Flush all persisted manifests cleanly on exit or termination signals
    atexit.register(_cleanup)

    def _on_signal(signum: int, _frame: object) -> None:
        _cleanup()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    if args.transport == "stdio":
        app.mcp.run(transport="stdio")
    else:
        app.mcp.run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
