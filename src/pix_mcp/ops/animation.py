"""Higher-level 2D animation ops: easing curves, 2D FK skeletal rigging, and smear frames."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytweening

from pix_mcp.engine import (
    blend_over,
    float_to_rgba_u8,
    rgba_u8_to_float,
    shift_rgba,
)

from .art2d import stamp
from .color import ColorLike, PaletteLike, parse_color


def _snake_to_camel(name: str) -> str:
    parts = [p for p in name.split("_") if p]
    if not parts:
        return name
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def resolve_easing(easing: str | Callable[[float], float] = "linear") -> Callable[[float], float]:
    """Resolve a `pytweening` easing name (camelCase or snake_case) or callable."""
    if callable(easing):
        return easing
    name = str(easing).strip()
    if name in ("linear", "none", ""):
        return pytweening.linear

    candidates = [name, _snake_to_camel(name)]
    for cand in candidates:
        fn = getattr(pytweening, cand, None)
        if callable(fn):
            return fn

    # Case-insensitive fallback scan of pytweening callables
    lower_map = {
        k.lower(): getattr(pytweening, k)
        for k in dir(pytweening)
        if not k.startswith("_") and callable(getattr(pytweening, k))
    }
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]

    raise ValueError(
        f"Unknown easing {easing!r}. Examples: linear, easeInOutQuad, easeOutBounce, ease_in_out_cubic."
    )


@dataclass
class Bone:
    """2D Forward-Kinematics skeletal bone attaching a sprite limb in a hierarchy."""

    name: str
    sprite: np.ndarray | None = None
    parent: str | None = None
    length: float = 0.0
    angle: float = 0.0  # local clockwise rotation in degrees (screen Y-down)
    attach: tuple[float, float] = (0.0, 0.0)
    pivot: tuple[float, float] | None = None
    scale: float = 1.0
    z_order: int = 0
    opacity: float = 1.0
    at_tip: bool = True


def _coerce_bone(item: Bone | dict[str, Any]) -> Bone:
    if isinstance(item, Bone):
        return item
    if isinstance(item, dict):
        return Bone(**item)
    raise TypeError(f"Expected Bone or dict, got {type(item).__name__}")


def _solve_fk_transforms(
    bones: Sequence[Bone],
    root: tuple[float, float],
) -> dict[str, tuple[float, float, float, float, float, float]]:
    """Compute world `(joint_x, joint_y, tip_x, tip_y, world_angle_deg, world_scale)` per bone."""
    bone_map: dict[str, Bone] = {}
    for b in bones:
        if b.name in bone_map:
            raise ValueError(f"Duplicate bone name: {b.name!r}")
        bone_map[b.name] = b

    solved: dict[str, tuple[float, float, float, float, float, float]] = {}
    visiting: set[str] = set()

    def solve(name: str) -> tuple[float, float, float, float, float, float]:
        if name in solved:
            return solved[name]
        if name in visiting:
            raise ValueError(f"Cycle detected in FK bone hierarchy involving {name!r}.")
        if name not in bone_map:
            raise KeyError(f"Parent bone {name!r} not found. Available: {list(bone_map.keys())}")
        visiting.add(name)
        b = bone_map[name]
        if b.parent is None:
            px, py = float(root[0]), float(root[1])
            p_ang = 0.0
            p_scale = 1.0
        else:
            p_jx, p_jy, p_tx, p_ty, p_ang, p_scale = solve(b.parent)
            px, py = (p_tx, p_ty) if b.at_tip else (p_jx, p_jy)

        p_rad = math.radians(p_ang)
        ax, ay = float(b.attach[0]) * p_scale, float(b.attach[1]) * p_scale
        rot_ax = ax * math.cos(p_rad) - ay * math.sin(p_rad)
        rot_ay = ax * math.sin(p_rad) + ay * math.cos(p_rad)

        jx = px + rot_ax
        jy = py + rot_ay
        w_ang = p_ang + float(b.angle)
        w_scale = p_scale * float(b.scale)

        w_rad = math.radians(w_ang)
        tx = jx + float(b.length) * w_scale * math.cos(w_rad)
        ty = jy + float(b.length) * w_scale * math.sin(w_rad)

        visiting.remove(name)
        solved[name] = (jx, jy, tx, ty, w_ang, w_scale)
        return solved[name]

    for b in bones:
        solve(b.name)
    return solved


def render_fk_rig(
    width: int,
    height: int,
    bones: Sequence[Bone | dict[str, Any]],
    *,
    root: tuple[float, float] | None = None,
    pixel_art: bool = True,
    return_joints: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, dict[str, Any]]]:
    """Render a 2D forward-kinematics bone hierarchy into an `(H, W, 4)` RGBA uint8 image.

    Each bone rotates its `sprite` accurately around `bone.pivot` (in sprite pixel coords,
    defaulting to sprite center) so shoulder/elbow/wrist joints remain seamlessly attached.
    Positive `bone.angle` rotates clockwise in screen coordinates (+X right, +Y down).
    """
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Canvas dimensions must be > 0, got {(w, h)}")

    coerced = [_coerce_bone(b) for b in bones]
    root_pt = (w / 2.0, h / 2.0) if root is None else (float(root[0]), float(root[1]))
    solved = _solve_fk_transforms(coerced, root_pt)

    canvas = np.zeros((h, w, 4), dtype=np.uint8)
    # Stable sort by z_order (preserving input order for ties)
    ordered = sorted(enumerate(coerced), key=lambda pair: (pair[1].z_order, pair[0]))

    for _, b in ordered:
        if b.sprite is None or b.opacity <= 0.0:
            continue
        jx, jy, _tx, _ty, w_ang, w_scale = solved[b.name]
        if w_scale <= 0.0:
            continue
        sh, sw = b.sprite.shape[0], b.sprite.shape[1]
        piv_x = sw / 2.0 if b.pivot is None else float(b.pivot[0])
        piv_y = sh / 2.0 if b.pivot is None else float(b.pivot[1])

        # Vector from pivot to sprite center, scaled and rotated clockwise by w_ang
        vx = (sw / 2.0 - piv_x) * w_scale
        vy = (sh / 2.0 - piv_y) * w_scale
        rad = math.radians(w_ang)
        rx = vx * math.cos(rad) - vy * math.sin(rad)
        ry = vx * math.sin(rad) + vy * math.cos(rad)

        cx = int(round(jx + rx))
        cy = int(round(jy + ry))
        # Pillow / rotsprite positive angle is CCW, so negate for clockwise screen angles
        stamp(
            canvas,
            b.sprite,
            cx,
            cy,
            opacity=float(b.opacity),
            scale=w_scale,
            angle_deg=-w_ang,
            pixel_art=pixel_art,
            anchor="center",
        )

    if not return_joints:
        return canvas

    joints_info = {
        name: {
            "joint": (vals[0], vals[1]),
            "tip": (vals[2], vals[3]),
            "world_angle": vals[4],
            "world_scale": vals[5],
        }
        for name, vals in solved.items()
    }
    return canvas, joints_info


def _alpha_centroid(arr: np.ndarray) -> tuple[float, float] | None:
    a = arr[..., 3].astype(np.float32)
    total = float(a.sum())
    if total <= 0.0:
        return None
    h, w = a.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return float((xs * a).sum() / total), float((ys * a).sum() / total)


def smear_frame(
    prev_arr: np.ndarray,
    next_arr: np.ndarray,
    *,
    steps: int = 5,
    fade: float = 0.65,
    color_tint: ColorLike | None = None,
    dx: float | None = None,
    dy: float | None = None,
    pixel_art: bool = False,
    palette: PaletteLike | None = None,
) -> np.ndarray:
    """Synthesize a 2D animation motion-smear bridge frame between `prev_arr` and `next_arr`.

    Estimates motion vector from alpha centroids (or uses explicit `dx, dy`), draws `steps`
    ghosted trail silhouettes along the path with optional `color_tint`, and composites
    `next_arr` crisply on top.
    """
    if prev_arr.shape != next_arr.shape:
        raise ValueError(
            f"prev_arr {prev_arr.shape} and next_arr {next_arr.shape} must have identical shape."
        )
    n_steps = max(2, int(steps))
    h, w = next_arr.shape[0], next_arr.shape[1]

    if dx is None or dy is None:
        c0 = _alpha_centroid(prev_arr)
        c1 = _alpha_centroid(next_arr)
        if c0 is not None and c1 is not None:
            vx = (c1[0] - c0[0]) if dx is None else float(dx)
            vy = (c1[1] - c0[1]) if dy is None else float(dy)
        else:
            vx = 0.0 if dx is None else float(dx)
            vy = 0.0 if dy is None else float(dy)
    else:
        vx, vy = float(dx), float(dy)

    tint_rgb: np.ndarray | None = None
    if color_tint is not None:
        tr, tg, tb, _ = parse_color(color_tint, palette)
        tint_rgb = np.array([tr / 255.0, tg / 255.0, tb / 255.0], dtype=np.float32).reshape(1, 1, 3)

    cb = np.zeros((h, w, 3), dtype=np.float32)
    ab = np.zeros((h, w, 1), dtype=np.float32)

    # Trail runs from prev position (t=0) toward next position (t < 1)
    for k in range(n_steps):
        t = k / float(n_steps)  # 0 .. (n-1)/n
        sx = int(round(vx * t))
        sy = int(round(vy * t))
        # Blend source silhouette from prev_arr shifted forward along velocity
        shifted = shift_rgba(prev_arr, sx, sy)
        s_rgb, s_a = rgba_u8_to_float(shifted)
        if tint_rgb is not None:
            # Stronger tint on earlier ghost smears, fading back to true sprite color
            mix = np.float32(0.75 * (1.0 - t) + 0.25)
            s_rgb = s_rgb * (np.float32(1.0) - mix) + tint_rgb * mix
        alpha_weight = np.float32(max(0.05, float(fade)) * ((k + 1) / float(n_steps + 1)))
        s_a = s_a * alpha_weight
        cb, ab = blend_over(cb, ab, s_rgb, s_a, "normal")

    if pixel_art:
        # Quantize trail alpha for crisp retro pixel-art smear bands
        ab = np.where(ab >= np.float32(0.25), np.float32(1.0), np.float32(0.0))

    # Composite destination pose crisply on top
    n_rgb, n_a = rgba_u8_to_float(next_arr)
    cb, ab = blend_over(cb, ab, n_rgb, n_a, "normal")
    return float_to_rgba_u8(cb, ab)
