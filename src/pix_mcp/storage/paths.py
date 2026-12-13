"""Server configuration and filesystem path/symlink guardrails."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from pix_mcp.model.types import validate_safe_id


def default_storage_dir() -> Path:
    env_dir = os.environ.get("PIX_MCP_STORAGE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg).expanduser() / "pix-mcp"
    return Path.home() / ".local" / "share" / "pix-mcp"


class ServerConfig(BaseModel):
    storage_dir: Path = Field(default_factory=default_storage_dir)
    fonts_dir: Path | None = None
    allowed_io_dirs: list[Path] | None = None

    max_canvas_dim: int = Field(default=4096, ge=16, le=32768)
    max_layers: int = Field(default=256, ge=1, le=4096)
    max_frames: int = Field(default=512, ge=1, le=10000)
    default_timeout_s: int = Field(default=30, ge=1, le=600)
    max_timeout_s: int = Field(default=120, ge=1, le=600)
    max_worker_rss_mb: int = Field(default=2048, ge=128, le=65536)
    undo_depth: int = Field(default=50, ge=1, le=500)


def validate_io_path(
    path: str | Path,
    allowed_dirs: Sequence[Path] | None,
    *,
    must_exist: bool = False,
) -> Path:
    """Resolve an import/export path and enforce allowed_io_dirs against traversal/symlinks."""
    raw = str(path)
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid filesystem path: {path!r}")

    expanded = Path(raw).expanduser()
    if must_exist and not expanded.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    resolved = expanded.resolve(strict=must_exist)

    if allowed_dirs is not None:
        resolved_roots = [Path(d).expanduser().resolve() for d in allowed_dirs]
        if not any(resolved.is_relative_to(root) for root in resolved_roots):
            roots_str = ", ".join(str(r) for r in resolved_roots)
            raise PermissionError(
                f"Access denied: path {str(path)!r} resolves to {str(resolved)!r}, "
                f"which is outside allowed_io_dirs ({roots_str})."
            )

    return resolved


def safe_doc_dir(storage_dir: Path, image_id: str) -> Path:
    """Return validated document directory under storage_dir, rejecting escapes."""
    validate_safe_id(image_id, "image_id")
    root = storage_dir.expanduser().resolve()
    target = (root / image_id).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError(f"Invalid image_id {image_id!r}: escapes storage directory.")
    return target


def safe_checkpoint_path(doc_dir: Path, checkpoint_name: str) -> Path:
    """Return validated checkpoint JSON path under <doc_dir>/checkpoints/."""
    validate_safe_id(checkpoint_name, "checkpoint")
    cp_root = (doc_dir / "checkpoints").resolve()
    target = (cp_root / f"{checkpoint_name}.json").resolve()
    if not target.is_relative_to(cp_root) or target.parent != cp_root:
        raise ValueError(
            f"Invalid checkpoint name {checkpoint_name!r}: escapes checkpoints directory."
        )
    return target
