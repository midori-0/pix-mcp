<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img alt="pix-mcp" src="assets/logo-light.png" width="560">
  </picture>
</p>

# pix-mcp

A headless 2D graphics and pixel-art server implementing the Model Context Protocol (MCP). It stores multi-layer, multi-frame raster documents on disk and exposes a Python scripting runtime alongside structured inspection and export tools.

## Overview

- **Subprocess script execution**: Scripts run in a persistent warm Python worker process over dedicated OS pipes rather than inside the MCP server process. Unhandled exceptions, crashes, and timeouts (`SIGKILL`) discard staged edits and leave stored documents intact.
- **Compositing**: Straight-alpha `float32` W3C Compositing and Blending Level 1 across 16 blend modes (`normal`, `multiply`, `screen`, `overlay`, `darken`, `lighten`, `add`, `subtract`, `soft_light`, `hard_light`, `difference`, `exclusion`, `hue`, `saturation`, `color`, `luminosity`), chained clipping masks, passthrough and isolated layer groups, grayscale layer masks, and premultiplied-alpha resampling and filtering.
- **Storage**: Content-addressed PNG blobs keyed by domain-separated `blake2b` hashes (`rgba:{H}x{W}:` and `l8:{H}x{W}:`), atomic `manifest.json` updates via `fsync` and `os.replace`, persistent named checkpoints, in-memory undo/redo history, and lock-synchronized blob garbage collection.
- **Animation & palettes**: Normalized `cel_id` linking across frames with independent per-frame offsets and opacity, frame tags (`forward`, `reverse`, `ping_pong`), onion-skin previews, OKLab palette snapping, OKLCH shading ramps, 30 bundled palettes, and embedded `5x7` and `8x8` bitmap fonts.

## Requirements

- Python `>= 3.15.2` (`.python-version` is pinned to `3.15.2`)
- [`uv`](https://docs.astral.sh/uv/)

## Installation

```bash
# Core dependencies
uv sync

# Extended dependencies (OpenCV, Skia, resvg, scikit-learn, PyGLM, Pymunk, Numba)
uv sync --extra full

# Optional 3D / headless shader dependencies (ModernGL, Trimesh, PyGLM)
uv sync --extra full --extra 3d
```

## Usage

Run over `stdio` (default):

```bash
uv run pix-mcp --storage-dir ./data --allowed-io-dirs ./exports
```

Run over Streamable HTTP:

```bash
uv run pix-mcp --transport streamable-http --host 127.0.0.1 --port 8000
```

### MCP Client Configuration

Example `.mcp.json`:

```json
{
  "mcpServers": {
    "pix-mcp": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/pix-mcp",
        "run",
        "pix-mcp",
        "--storage-dir",
        "/path/to/pix-data",
        "--allowed-io-dirs",
        "/path/to/exports"
      ]
    }
  }
}
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--transport` | `stdio` | Transport mode (`stdio` or `streamable-http`). |
| `--host` | `127.0.0.1` | Bind address for `streamable-http`. |
| `--port` | `8000` | Port for `streamable-http`. |
| `--storage-dir` | `$PIX_MCP_STORAGE_DIR` or `~/.local/share/pix-mcp` | Directory for document manifests, blobs, and checkpoints. |
| `--fonts-dir` | None | Directory containing `.bdf`, `.ttf`, or `.otf` font files. |
| `--allowed-io-dirs DIR...` | None | Allowlist of directories for `import-image` and `export-image`. Paths are resolved with `Path.resolve()` to block traversal and symlink escapes. |
| `--max-canvas-dim` | `4096` | Maximum canvas width or height in pixels. |
| `--max-layers` | `256` | Maximum layers per document. |
| `--max-frames` | `512` | Maximum frames per document. |
| `--default-timeout-s` | `30` | Default `run-script` timeout in seconds. |
| `--max-timeout-s` | `120` | Upper bound for `run-script` timeout. |
| `--max-worker-rss-mb` | `2048` | RSS threshold (MiB) at which the worker process is recycled after a call. |
| `--undo-depth` | `50` | Maximum in-memory undo depth per document. |
| `--log-level` | `WARNING` | Logging verbosity (written exclusively to `stderr`). |

## MCP Tools and Resources

### Tools

- **Documents**: `create-image`, `list-images`, `get-image-info`, `delete-image`
- **Scripting**: `run-script`
- **Layers**: `add-layer`, `update-layer`, `delete-layer`
- **Animation & palettes**: `add-frame`, `delete-frame`, `set-palette`
- **History**: `undo`, `redo`, `save-checkpoint`, `restore-checkpoint`
- **Inspection & discovery**: `inspect-image`, `analyze-image`, `get-scripting-guide`
- **I/O**: `import-image`, `export-image`

### Resources

- `pix://docs/scripting-guide` (`text/markdown`)
- `pix://palettes` (`application/json`)
- `pix://images` (`application/json`)

## Scripting Example

Scripts passed to `run-script` receive `pix`, `doc` (when `image_id` is set), `np`, `Image`, `ImageDraw`, and `math`. Assign a JSON-serializable value to `result` to return data in the tool response.

```python
ramp = pix.ops.ramp("#3b82f6", steps=4)
layer = doc.layer()

pix.ops.pixel_circle(layer.array, 16, 16, 10, ramp[1], fill=True)
pix.ops.pixel_circle(layer.array, 13, 13, 5, ramp[3], fill=True)
layer.array[:] = pix.ops.outline(layer.array, "#111827", connectivity=4)

result = {"size": [doc.width, doc.height]}
```

Call `get-scripting-guide` (or read `pix://docs/scripting-guide`) for the full list of `doc`, `layer`, and `pix.ops` APIs along with the libraries detected in the active environment.

## Storage Layout

```text
<storage-dir>/
└── <image-id>/
    ├── manifest.json
    ├── blobs/
    │   └── <blake2b-hash>.png
    └── checkpoints/
        └── <checkpoint-name>.json
```

Documents and named checkpoints persist across restarts; undo/redo stacks are session-scoped.

## Export Formats

- `png`: 32-bit RGBA PNG or palette-indexed PNG (`indexed=True`).
- `gif`: Animated GIF with `disposal=2` and preserved transparency index.
- `webp`: Lossless animated WebP with 8-bit alpha.
- `apng`: Lossless animated PNG with 8-bit alpha.
- `spritesheet`: `horizontal`, `vertical`, `grid`, or `packed` (`rectpack`) sheets with Aseprite-compatible JSON metadata (`frames`, `meta.frameTags`, `meta.slices`, `meta.size`).
- `layers`: Individual PNG files per visible layer.

## Security Model

The worker subprocess isolates faults, enforces hard timeouts, and protects server state from partial writes. It is **not** a sandbox for untrusted code: scripts execute host Python with normal process permissions.

For untrusted or multi-tenant deployments, run the server inside a restricted container:

```bash
docker run --rm -i \
  --network=none \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --memory=4g \
  --cpus=2 \
  -v /host/pix-storage:/data/storage \
  -v /host/pix-io:/data/io \
  pix-mcp:latest \
  pix-mcp --storage-dir /data/storage --allowed-io-dirs /data/io
```

## Development

```bash
uv sync --extra dev --extra full
uv run pytest
uv run ruff check src tests
```
