<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img alt="pix-mcp" src="assets/logo-light.png" width="560">
  </picture>
</p>

# pix-mcp

A headless 2D graphics, vector, material, and pixel-art server implementing the Model Context Protocol (MCP). It stores multi-layer, multi-frame documents on disk and exposes a Python scripting runtime alongside structured inspection, QA analysis, and export tools.

## Overview

- **Subprocess script execution**: Scripts run in a persistent warm Python worker process over dedicated OS pipes rather than inside the MCP server process. Unhandled exceptions, crashes, and timeouts (`SIGKILL`) discard staged edits and leave stored documents intact.
- **Compositing & non-destructive layers**: Straight-alpha `float32` W3C Compositing and Blending Level 1 across 16 blend modes (`normal`, `multiply`, `screen`, `overlay`, `darken`, `lighten`, `add`, `subtract`, `soft_light`, `hard_light`, `difference`, `exclusion`, `hue`, `saturation`, `color`, `luminosity`), chained clipping masks, passthrough and isolated groups, grayscale layer masks, premultiplied-alpha resampling and filtering, non-destructive `VectorLayer`s (SVG via `resvg_py`), live `AdjustmentLayer`s (`hsl`, `levels`, `brightness_contrast`, `gradient_map`, `invert`, `posterize`, `dither`), and live `LayerEffect`s (`outline`, `drop_shadow`, `outer_glow`, `inner_shadow`, `color_overlay`).
- **Procedural materials, shaders & 3D-to-2D**: Toroidal seamless noise (`periodic_perlin`, `periodic_fbm`, `periodic_ridged`, `periodic_voronoi`), toroidal normal/AO/curvature synthesis (`height_to_pbr`), layer `material_role` tagging and ORM-packed PBR export, headless GLSL fragment shaders via ModernGL (`pix.ops.shader`), pure-NumPy 2D SDF evaluation (`pix.ops.sdf_eval`), and a 3D mesh rasterizer (`pix.ops.render_mesh`) with synchronized `rgba`, `normal`, and `depth` passes.
- **Animation, rigging & tilesets**: Normalized `cel_id` linking across frames with independent per-frame offsets and opacity, eased offset/opacity/transform tweening (`pytweening` + RotSprite), palette cycling, 2D forward-kinematics rigging (`Bone`, `render_fk_rig`), smear frames, frame tags (`forward`, `reverse`, `ping_pong`), onion-skin previews, and tileset/autotile helpers (`slice_tileset`, `assemble_tileset`, `validate_tileset_seams`, `preview_autotile_map`).
- **Storage & inspection**: Content-addressed PNG blobs keyed by domain-separated `blake2b` hashes (`rgba:{H}x{W}:` and `l8:{H}x{W}:`), atomic `manifest.json` updates via `fsync` and `os.replace`, persistent named checkpoints, in-memory undo/redo history, lock-synchronized blob garbage collection, `tiled_2x2` and 3-panel `diff` inspection modes, quantitative QA (visual balance, WCAG 2.1 contrast ratio, pixel-art jaggies/banding), and an optional localhost live web preview server with SSE reload (`--preview-port`).

## Requirements

- Python `>= 3.15.2` (`.python-version` is pinned to `3.15.2`)
- [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` on `PATH` (optional, required only for `mp4` and `webm` video export)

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

Run over `stdio` with the optional localhost live browser preview UI:

```bash
uv run pix-mcp --storage-dir ./data --preview-port 8765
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
| `--preview-port` | None | Optional localhost port for the live browser preview server with SSE reload. |
| `--preview-host` | `127.0.0.1` | Bind address for the optional live preview server. |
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

### Tools (20)

- **Documents**: `create-image`, `list-images`, `get-image-info`, `delete-image`
- **Scripting**: `run-script`
- **Layers**: `add-layer`, `update-layer`, `delete-layer`
- **Animation & palettes**: `add-frame`, `delete-frame`, `set-palette`
- **History**: `undo`, `redo`, `save-checkpoint`, `restore-checkpoint`
- **Inspection & discovery**: `inspect-image`, `analyze-image`, `get-scripting-guide`
- **I/O**: `import-image`, `export-image`

### Resources (3)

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
layer.add_effect("outline", color="#111827", thickness=1, connectivity=4)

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

## Import and Export Formats

### Import (`import-image`)
- `png`, `gif`, `webp`, `apng` (preserves animated frames and durations)
- `svg` (imported natively as a `VectorLayer`)
- `ase` / `aseprite` (layers, groups, blend modes, linked cels, frames, tags, palettes, slices)
- `psd` (multi-layer RGBA with groups, blend modes, opacity, visibility, clipping, Unicode names)

### Export (`export-image`)
- `png`: 32-bit RGBA PNG or palette-indexed PNG (`indexed=True`).
- `gif`: Animated GIF with `disposal=2` and preserved transparency index.
- `webp`: Lossless animated WebP with 8-bit alpha.
- `apng`: Lossless animated PNG with 8-bit alpha.
- `mp4` / `webm`: Video export via `ffmpeg` rawvideo stdin pipe (H.264 `yuv420p` for MP4, VP9 `yuva420p` with alpha for WebM).
- `spritesheet`: `horizontal`, `vertical`, `grid`, or `packed` (`rectpack`) sheets with Aseprite-compatible JSON metadata (`frames`, `meta.frameTags`, `meta.slices`, `meta.size`).
- `layers`: Individual PNG files per visible layer.
- `svg`: Standalone SVG preserving `VectorLayer`s natively and embedding non-empty raster layers.
- `ico`: Multi-resolution icon bundle (`16`, `32`, `48`, `64`, `128`, `256`).
- `pbr`: Individual PBR channel maps, channel-packed ORM texture (`R=AO`, `G=Roughness`, `B=Metallic`), and `_pbr.json` descriptor.
- `aseprite`: Native `.aseprite` RGBA32 file with layers, groups, linked cels, tags, palettes, and slices.
- `psd`: Multi-layer RGBA `.psd` file with PackBits RLE, groups, clipping masks, blend modes, and merged preview.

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
uv sync --extra dev --extra full --extra 3d
uv run pytest
uv run ruff check src tests
```
