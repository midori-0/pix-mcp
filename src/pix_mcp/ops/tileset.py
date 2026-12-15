"""Tileset slicing, assembly, seam validation, and 4-bit autotile map preview (`pix.ops`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from .color import ColorLike, PaletteLike, parse_color

TileEdge = Literal["top", "bottom", "left", "right"]


def slice_tileset(
    arr: np.ndarray,
    tile_w: int,
    tile_h: int | None = None,
    *,
    margin: int = 0,
    spacing: int = 0,
    skip_empty: bool = False,
) -> list[np.ndarray]:
    """Slice a tileset atlas `(H, W, 4)` into a row-major list of `(tile_h, tile_w, 4)` tiles."""
    tw = int(tile_w)
    th = int(tile_h if tile_h is not None else tile_w)
    if tw <= 0 or th <= 0:
        raise ValueError(f"Tile dimensions must be > 0, got {(tw, th)}")
    m = max(0, int(margin))
    sp = max(0, int(spacing))
    h, w = arr.shape[0], arr.shape[1]

    tiles: list[np.ndarray] = []
    y = m
    while y + th <= h - m:
        x = m
        while x + tw <= w - m:
            tile = np.ascontiguousarray(arr[y : y + th, x : x + tw], dtype=np.uint8).copy()
            if not skip_empty or np.any(tile[..., 3] > 0):
                tiles.append(tile)
            x += tw + sp
        y += th + sp
    return tiles


def assemble_tileset(
    tiles: Sequence[np.ndarray],
    cols: int | None = None,
    *,
    padding: int = 0,
    margin: int = 0,
    background: ColorLike = (0, 0, 0, 0),
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Assemble uniform `(tile_h, tile_w, 4)` tiles into a single tileset atlas `(H, W, 4)`."""
    if not tiles:
        raise ValueError("tiles must be a non-empty sequence.")
    th, tw = tiles[0].shape[0], tiles[0].shape[1]
    for i, t in enumerate(tiles):
        if t.shape != (th, tw, 4):
            raise ValueError(
                f"Tile {i} has shape {t.shape}, expected uniform {(th, tw, 4)}."
            )

    n = len(tiles)
    n_cols = max(1, int(cols)) if cols is not None else max(1, int(math.ceil(math.sqrt(n))))
    n_rows = int(math.ceil(n / n_cols))
    pad = max(0, int(padding))
    m = max(0, int(margin))

    out_w = 2 * m + n_cols * tw + max(0, n_cols - 1) * pad
    out_h = 2 * m + n_rows * th + max(0, n_rows - 1) * pad
    bg = parse_color(background, palette)
    out = np.empty((out_h, out_w, 4), dtype=np.uint8)
    out[:] = bg

    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, n_cols)
        x = m + c * (tw + pad)
        y = m + r * (th + pad)
        out[y : y + th, x : x + tw] = tile
    return out


def _extract_edge(tile: np.ndarray, edge: TileEdge) -> np.ndarray:
    if edge == "top":
        return tile[0, :, :]
    if edge == "bottom":
        return tile[-1, :, :]
    if edge == "left":
        return tile[:, 0, :]
    if edge == "right":
        return tile[:, -1, :]
    raise ValueError(f"Unknown edge {edge!r}. Use top, bottom, left, or right.")


def validate_tileset_seams(
    tiles: Sequence[np.ndarray] | np.ndarray,
    pairs: Sequence[tuple[int, TileEdge, int, TileEdge]] | None = None,
    *,
    tile_w: int | None = None,
    tile_h: int | None = None,
    threshold: float = 18.0,
) -> dict[str, Any]:
    """Quantitatively measure edge-seam alignment across tileset tile pairs.

    If `tiles` is an atlas array `(H, W, 4)`, slices it first using `tile_w`/`tile_h`.
    If `pairs` is omitted, validates self-tiling (`left <-> right` and `top <-> bottom`)
    for every non-empty tile.
    """
    if isinstance(tiles, np.ndarray):
        if tile_w is None:
            raise ValueError("tile_w is required when passing a tileset atlas array.")
        tile_list = slice_tileset(tiles, tile_w, tile_h)
    else:
        tile_list = list(tiles)

    if not tile_list:
        return {"pair_count": 0, "max_delta": 0.0, "mean_delta": 0.0, "flagged_seams": [], "pairs": []}

    check_pairs: list[tuple[int, TileEdge, int, TileEdge]] = []
    if pairs is not None:
        check_pairs = list(pairs)
    else:
        for idx, t in enumerate(tile_list):
            if not np.any(t[..., 3] > 0):
                continue
            check_pairs.append((idx, "right", idx, "left"))
            check_pairs.append((idx, "bottom", idx, "top"))

    results: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []
    for idx_a, edge_a, idx_b, edge_b in check_pairs:
        ea = _extract_edge(tile_list[idx_a], edge_a).astype(np.float32)
        eb = _extract_edge(tile_list[idx_b], edge_b).astype(np.float32)
        if ea.shape != eb.shape:
            raise ValueError(
                f"Edge shapes mismatch for ({idx_a}:{edge_a}, {idx_b}:{edge_b}): {ea.shape} vs {eb.shape}"
            )
        diff = np.abs(ea - eb)
        mean_l1 = float(diff.mean())
        max_l1 = float(diff.max())
        alpha_mismatch = int(np.count_nonzero((ea[..., 3] > 0) != (eb[..., 3] > 0)))
        entry = {
            "tile_a": idx_a,
            "edge_a": edge_a,
            "tile_b": idx_b,
            "edge_b": edge_b,
            "mean_delta": round(mean_l1, 3),
            "max_delta": round(max_l1, 3),
            "alpha_mismatches": alpha_mismatch,
            "seamless": mean_l1 <= float(threshold) and alpha_mismatch == 0,
        }
        results.append(entry)
        if not entry["seamless"]:
            flagged.append(entry)

    overall_mean = float(np.mean([r["mean_delta"] for r in results])) if results else 0.0
    overall_max = float(np.max([r["max_delta"] for r in results])) if results else 0.0
    return {
        "tile_count": len(tile_list),
        "pair_count": len(results),
        "mean_delta": round(overall_mean, 3),
        "max_delta": round(overall_max, 3),
        "all_seamless": len(flagged) == 0,
        "flagged_seams": flagged,
        "pairs": results,
    }


def preview_autotile_map(
    tiles: Sequence[np.ndarray],
    grid: Sequence[Sequence[int]] | np.ndarray,
    *,
    mode: Literal["indices", "bitmask4"] = "indices",
    tile_map: dict[int, int] | None = None,
    empty_value: int = -1,
    background: ColorLike = (0, 0, 0, 0),
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Render a 2D map preview from a tileset and a 2D tile-index or binary autotile grid.

    - `mode="indices"`: each cell >= 0 indexes directly into `tiles` (`empty_value` leaves bg).
    - `mode="bitmask4"`: treats nonzero cells as solid terrain and computes a 4-bit cardinal
      neighbor mask (`N=1, E=2, S=4, W=8` -> `0..15`), looking up `tile_map[mask]` (or `mask % len(tiles)`).
    """
    if not tiles:
        raise ValueError("tiles must be non-empty.")
    g = np.asarray(grid, dtype=np.int32)
    if g.ndim != 2 or g.shape[0] == 0 or g.shape[1] == 0:
        raise ValueError(f"grid must be a non-empty 2D integer array, got shape {g.shape}")

    th, tw = tiles[0].shape[0], tiles[0].shape[1]
    rows, cols = g.shape
    bg = parse_color(background, palette)
    out = np.empty((rows * th, cols * tw, 4), dtype=np.uint8)
    out[:] = bg

    for r in range(rows):
        for c in range(cols):
            val = int(g[r, c])
            if mode == "indices":
                if val == empty_value or val < 0:
                    continue
                t_idx = val
            elif mode == "bitmask4":
                if val == 0:
                    continue
                mask = 0
                if r > 0 and g[r - 1, c] != 0:
                    mask |= 1  # N
                if c + 1 < cols and g[r, c + 1] != 0:
                    mask |= 2  # E
                if r + 1 < rows and g[r + 1, c] != 0:
                    mask |= 4  # S
                if c > 0 and g[r, c - 1] != 0:
                    mask |= 8  # W
                t_idx = tile_map.get(mask, mask % len(tiles)) if tile_map is not None else (mask % len(tiles))
            else:
                raise ValueError(f"Unsupported autotile mode {mode!r}. Use indices or bitmask4.")

            if not (0 <= t_idx < len(tiles)):
                raise IndexError(f"Tile index {t_idx} out of range (0..{len(tiles) - 1}).")
            out[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tiles[t_idx]
    return out
