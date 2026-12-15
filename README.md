<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img alt="pix-mcp" src="assets/logo-light.png" width="640">
  </picture>
</p>

# pix-mcp

A headless 2D graphics, vector, procedural material, shader, and pixel-art server implementing the Model Context Protocol (MCP). It persists multi-layer, multi-frame documents on disk and exposes a process-isolated Python graphics scripting runtime alongside structured visual inspection, QA analysis, live preview, and format interop tools.

## Capabilities

### Compositing & Layer Architecture
- **5 layer kinds**: `raster`, `group` (passthrough or isolated), `reference` (excluded from final exports by default), `vector` (SVG source rendered via `resvg_py` with LRU caching and automatic re-rendering on canvas resize), and `adjustment` (live non-destructive grading).
- **W3C Compositing & Blending Level 1**: Straight-alpha `float32` compositor across 16 blend modes (`normal`, `multiply`, `screen`, `overlay`, `darken`, `lighten`, `add`, `subtract`, `soft_light`, `hard_light`, `difference`, `exclusion`, `hue`, `saturation`, `color`, `luminosity`), chained clipping masks, grayscale layer masks, and premultiplied-alpha resampling, blur, sharpen, and feathered selection blending.
- **Non-destructive layer effects (`LayerEffect`)**: Live premultiplied-safe `outline` (`outside`, `inside`, `center`), `drop_shadow`, `outer_glow`, `inner_shadow`, and `color_overlay` attachable to raster, vector, and group layers.
- **Non-destructive adjustment layers (`AdjustmentLayer`)**: Live `hsl`, `levels`, `brightness_contrast`, `gradient_map`, `invert`, `posterize`, and `dither` layers respecting opacity, blend modes, layer masks, `clip_to_below`, and isolated group scoping.

### Scripting Runtime & `pix.ops`
- **Process-isolated warm worker**: Scripts execute in a persistent Python subprocess over dedicated OS pipes so server `stdout` remains pure JSON-RPC. Unhandled exceptions, crashes, and hard timeouts (`SIGKILL`) roll back staged edits and leave stored documents intact.
- **Commit guards**: Deterministic server-side enforcement of layer lock, feathered/hard selections, alpha lock, and OKLab palette lock on commit.
- **Pixel art & 2D illustration**: Integer pixel primitives (`pixel_line`, `pixel_circle`, `pixel_ellipse`, `pixel_polygon`, `pixel_bezier`), `outline`, `cleanup_orphans`, `scale2x`, `rotsprite`, ordered and error-diffusion dithering (`bayer2/4/8`, `floyd`, `atkinson`, `sierra`), OKLCH `ramp`, 30 bundled palettes, supersampled `aa_draw`, `flood_fill`, `stamp`, embedded `5x7`/`8x8` bitmap fonts, FreeType `measure_text`, and TrueType/OpenType `draw_text`.
- **Seamless procedural noise & PBR materials**: Toroidal `periodic_perlin`, `periodic_fbm`, `periodic_ridged`, `periodic_voronoi` (`f1`, `f2`, `f2_minus_f1`, `cell_id`, `all`), `wrap_sobel`, `height_to_normal` (OpenGL and DirectX conventions), `cavity_ao`, `curvature_map`, `height_to_pbr`, and `material_role` layer tagging (`albedo`, `normal`, `roughness`, `metallic`, `height`, `ao`, `emissive`).
- **Headless GLSL shaders, 2D SDFs & 3D-to-2D**: Headless ModernGL fragment shader execution (`pix.ops.shader` via EGL/OSMesa with texture inputs, uniforms, and Shadertoy `mainImage` support), pure-NumPy antialiased 2D SDF rendering (`pix.ops.sdf_eval`), and a deterministic Z-buffer 3D mesh rasterizer (`pix.ops.render_mesh`) accepting built-in primitives (`box`, `sphere`, `icosphere`, `cylinder`, `cone`, `torus`, `capsule`, `octahedron`), `trimesh.Trimesh`, or `.obj/.stl/.ply/.glb` files with synchronized `rgba`, `normal`, and `depth` passes.
- **Animation, rigging & tilesets**: Normalized `cel_id` linking across frames with independent per-frame offsets and opacity, frame tags (`forward`, `reverse`, `ping_pong`), eased tweening (`doc.tween_offset`, `doc.tween_opacity`, `doc.tween_transform` via `pytweening` and RotSprite), `doc.cycle_palette`, 2D forward-kinematics rigging (`Bone`, `render_fk_rig`), `smear_frame`, and tileset helpers (`slice_tileset`, `assemble_tileset`, `validate_tileset_seams`, `preview_autotile_map`).

### Inspection, QA, Storage & Live Preview
- **Visual inspection (`inspect-image`)**: Bidirectional auto-scaling across 8 modes: `composite`, `layer`, `layers_sheet`, `filmstrip`, `onion_skin`, `palette`, `tiled_2x2` (seamless tiling verification), and `diff` (3-panel `Before | After | Amplified Diff` comparison against the previous undo state or a named checkpoint), with optional region crop, checkerboard, pixel grid, and coordinate ruler.
- **Quantitative QA (`analyze-image`)**: Bounding boxes, per-layer coverage, top colors, out-of-palette counts, orphan pixels, symmetry and tileability scores, `visual_balance` (center of mass and margins), WCAG 2.1 `contrast` ratio (`AA`/`AAA` checks), and `pixel_art_qa` (jaggies and banding score).
- **Persistence**: Content-addressed PNG blobs keyed by domain-separated `blake2b` hashes (`rgba:{H}x{W}:` and `l8:{H}x{W}:`), atomic `manifest.json` writes via `fsync` + `os.replace`, persistent named checkpoints, in-memory undo/redo stacks, and lock-synchronized garbage collection.
- **Live web preview**: Optional localhost HTTP viewer (`--preview-port`) built on Starlette, Uvicorn, and Server-Sent Events (SSE) that refreshes automatically on every document mutation with zero `stdout` output.

## Requirements

- Python `>= 3.15.2` (`.python-version` is pinned to `3.15.2`)
- [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` on `PATH` (optional; required only for `mp4` and `webm` video export)

## Installation

```bash
# Core dependencies
uv sync

# Extended 2D/vector dependencies (OpenCV, Skia, resvg, scikit-learn, PyGLM, Pymunk, Numba)
uv sync --extra full

# Full install including headless GLSL shaders and 3D mesh loading (ModernGL, Trimesh, PyGLM)
uv sync --extra full --extra 3d
```

## Usage

Run over `stdio` (default):

```bash
uv run pix-mcp --storage-dir ./data --allowed-io-dirs ./exports
```

Run over `stdio` with the optional localhost live preview server:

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
| `--preview-port` | None | Optional localhost port for the live browser preview UI with SSE reload. |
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

## MCP Surface

The server exposes 20 flat-schema tools and 3 read-only resources.

### Tools (20)

| Group | Tools |
| --- | --- |
| Documents | `create-image`, `list-images`, `get-image-info`, `delete-image` |
| Scripting | `run-script` |
| Layers | `add-layer`, `update-layer`, `delete-layer` |
| Animation & palettes | `add-frame`, `delete-frame`, `set-palette` |
| History & checkpoints | `undo`, `redo`, `save-checkpoint`, `restore-checkpoint` |
| Inspection & discovery | `inspect-image`, `analyze-image`, `get-scripting-guide` |
| Import & export | `import-image`, `export-image` |

### Resources (3)

- `pix://docs/scripting-guide` (`text/markdown`)
- `pix://palettes` (`application/json`)
- `pix://images` (`application/json`)

## Scripting Examples

Scripts passed to `run-script` receive `pix`, `doc` (when `image_id` is set), `np`, `Image`, `ImageDraw`, and `math`. Assign any JSON-serializable value to `result` to include structured data in the tool response. Call `get-scripting-guide` (or read `pix://docs/scripting-guide`) for the full SDK reference and active environment libraries.

### Vector Layer, Effects & Adjustment Layer

```python
vec = doc.add_vector_layer(
    "Badge",
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
    '<circle cx="64" cy="64" r="44" fill="#38bdf8"/></svg>',
)
vec.add_effect("outline", color="#0f172a", thickness=3, position="outside")
vec.add_effect("drop_shadow", dx=0, dy=6, blur=8.0, color=(0, 0, 0, 120))
doc.add_adjustment_layer("Grade", "hsl", hue_shift=15.0, sat_scale=1.1, clip_to_below=True)
```

### Seamless Procedural PBR Material

```python
height = 0.65 * pix.ops.periodic_fbm(256, 256, octaves=5, freq_x=4, seed=7)
height += 0.35 * pix.ops.periodic_voronoi(256, 256, cells_x=6, mode="f2_minus_f1", seed=3)
maps = pix.ops.height_to_pbr(height, normal_strength=3.0, metallic=0.1)

for role in ("albedo", "normal", "roughness", "metallic", "height", "ao"):
    doc.set_material_map(role, maps[role])
# Export via export-image(format="pbr") for individual PNGs, ORM map, and _pbr.json
```

### Headless GLSL Shader & 3D-to-2D Hybrid Pass

```python
passes = pix.ops.render_mesh("torus", 128, 128, rotation=(25, 40, 0), shading="toon", passes="all")
doc.layer().array[:] = pix.ops.shader(
    128,
    128,
    """
    void main() {
        vec4 n = texture(u_norm, v_uv);
        if (n.a < 0.05) { fragColor = vec4(0.0); return; }
        vec3 N = normalize(n.rgb * 2.0 - 1.0);
        float rim = pow(1.0 - clamp(N.z, 0.0, 1.0), 2.5);
        fragColor = vec4(mix(vec3(0.15, 0.45, 0.95), vec3(0.98, 0.35, 0.55), rim), n.a);
    }
    """,
    inputs={"u_norm": passes["normal"]},
)
```

## Import and Export Formats

### Import (`import-image`)
- `png`, `gif`, `webp`, `apng`: Preserves animated frames and per-frame durations.
- `svg`: Imported natively as a non-destructive `VectorLayer`.
- `ase` / `aseprite`: Native binary reader preserving layers, nested groups, blend modes, opacity, visibility, lock/reference flags, frames, durations, compressed and linked cels, tags, palettes, and slices.
- `psd`: Native multi-layer RGBA reader preserving layers, nested groups, blend modes, opacity, visibility, clipping masks, alpha-lock, and Unicode layer names.

### Export (`export-image`)
- `png`: 32-bit RGBA PNG or palette-indexed PNG (`indexed=True`).
- `gif`: Animated GIF with `disposal=2` and preserved transparency index.
- `webp`: Lossless animated WebP with 8-bit alpha.
- `apng`: Lossless animated PNG with 8-bit alpha.
- `mp4` / `webm`: Video export via `ffmpeg` rawvideo stdin pipe (H.264 `yuv420p` with even-dimension padding for MP4; VP9 `yuva420p` with alpha for WebM).
- `spritesheet`: `horizontal`, `vertical`, `grid`, or `packed` (`rectpack`) sheets with Aseprite-compatible JSON metadata (`frames`, `meta.frameTags`, `meta.slices`, `meta.size`).
- `layers`: Individual PNG files per visible layer.
- `svg`: Standalone SVG preserving `VectorLayer`s natively (with per-layer ID namespacing) and embedding non-empty raster layers.
- `ico`: Multi-resolution icon bundle (`16`, `32`, `48`, `64`, `128`, `256`).
- `pbr`: Individual PBR channel PNGs, channel-packed ORM texture (`R=AO`, `G=Roughness`, `B=Metallic`), and `_pbr.json` descriptor.
- `aseprite`: Native RGBA32 `.aseprite` file with layers, groups, linked cels, tags, palettes, and slices.
- `psd`: Multi-layer RGBA `.psd` file with PackBits RLE, groups, clipping masks, blend modes, Unicode names, and merged composite preview.

## Project Layout

```text
src/pix_mcp/
├── model/           # Pydantic v2 domain models (Document, layers, effects, frames, tags, slices)
├── engine/          # W3C float32 compositor, premultiplied ops, live effects, adjustments, SVG cache
├── ops/             # Pixel primitives, 2D art & text, procedural PBR noise, GLSL/3D, FK animation, tilesets
├── sdk/             # Injected pix/doc/layer handles, per-cel staging, commit guards, library detection
├── runner/          # Persistent warm subprocess worker manager and pipe protocol
├── io/              # PNG/GIF/WebP/APNG/SVG/ICO/MP4/WebM/PBR/Aseprite/PSD import and export
├── inspect/         # Visual inspection renderer (8 modes), QA analyzer, dynamic scripting guide
├── storage/         # Content-addressed blob store, atomic manifests, checkpoints, undo/redo, GC
├── preview_server.py# Optional Starlette/Uvicorn live web preview server with SSE reload
├── server.py        # MCPServer tool and resource registration (20 tools, 3 resources)
└── cli.py           # CLI entrypoint with strict stderr logging and shutdown hooks
```

### Storage Layout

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
