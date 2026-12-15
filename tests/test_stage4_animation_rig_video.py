"""Stage 4 tests: Animation tweening, palette cycling, 2D FK rigging, smear frames, and MP4/WebM export."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pix_mcp.engine import DictBlobResolver
from pix_mcp.io import export_document
from pix_mcp.model import Document
from pix_mcp.ops import Bone, OpsNamespace
from pix_mcp.sdk import DocumentHandle, ReadOnlyDiskBlobStore, StagedDocument
from pix_mcp.storage import hash_rgba


def _make_doc(width: int = 64, height: int = 64) -> tuple[DocumentHandle, StagedDocument]:
    empty = np.zeros((height, width, 4), dtype=np.uint8)
    eh = hash_rgba(empty)
    store = ReadOnlyDiskBlobStore(None)
    store.put_memory_rgba(eh, empty)
    doc = Document.create_default(
        doc_id="anim_test", name="Anim", width=width, height=height, empty_blob_hash=eh
    )
    staged = StagedDocument(doc, store, is_new_document=True)
    return DocumentHandle(staged), staged


def test_tween_offset_opacity_and_transform() -> None:
    doc, _ = _make_doc(64, 64)
    lyr = doc.layer(0)
    lyr.array[24:40, 24:40] = (255, 80, 40, 255)
    for _ in range(4):
        doc.add_frame(duration_ms=80, duplicate_from=0)

    # 1. Tween offset with easeInOutQuad (links source cel across 0..4)
    doc.tween_offset(lyr, 0, 4, (0, 0), (20, -10), easing="ease_in_out_quad")
    offsets = []
    cel_ids = set()
    for fi in range(5):
        doc.frame = fi
        offsets.append(lyr.offset)
        cel_ids.add(lyr.cel_id)
    assert offsets[0] == (0, 0)
    assert offsets[2] == (10, -5)
    assert offsets[4] == (20, -10)
    assert len(cel_ids) == 1  # All 5 frames share the single source cel!

    # 2. Tween opacity
    doc.tween_opacity(lyr, 0, 4, 1.0, 0.2, easing="linear")
    doc.frame = 0
    assert lyr.cel_opacity == pytest.approx(1.0)
    doc.frame = 2
    assert lyr.cel_opacity == pytest.approx(0.6)
    doc.frame = 4
    assert lyr.cel_opacity == pytest.approx(0.2)

    # 3. Tween transform (RotSprite pixel_art=True + scale)
    doc.tween_transform(
        lyr,
        0,
        4,
        start_pos=(0, 0),
        end_pos=(8, 0),
        start_angle=0.0,
        end_angle=90.0,
        start_scale=1.0,
        end_scale=1.5,
        easing="easeOutQuad",
        pixel_art=True,
    )
    f0 = doc.composite(frame=0)
    f4 = doc.composite(frame=4)
    assert np.count_nonzero(f4[..., 3] > 0) > np.count_nonzero(f0[..., 3] > 0) * 1.6


def test_cycle_palette_animation() -> None:
    doc, _ = _make_doc(16, 16)
    doc.set_palette(
        colors=[
            "#000000",  # 0: static border
            "#113388",  # 1: water ramp start
            "#2266bb",  # 2: water mid
            "#55aaee",  # 3: water foam
        ]
    )
    bg = doc.layer(0)
    bg.array[0:2, :] = (0, 0, 0, 255)
    water = doc.add_layer("Water")
    water.array[4:6, 4:8] = (0x11, 0x33, 0x88, 255)
    water.array[6:8, 4:8] = (0x22, 0x66, 0xBB, 255)
    water.array[8:10, 4:8] = (0x55, 0xAA, 0xEE, 255)

    frames = doc.cycle_palette(water, 1, 3)
    assert frames == [0, 1, 2]
    assert len(doc.frames) == 3

    # Frame 0 -> index 1 (#113388), Frame 1 -> index 2 (#2266bb), Frame 2 -> index 3 (#55aaee)
    assert tuple(doc.composite(frame=0)[4, 5]) == (0x11, 0x33, 0x88, 255)
    assert tuple(doc.composite(frame=1)[4, 5]) == (0x22, 0x66, 0xBB, 255)
    assert tuple(doc.composite(frame=2)[4, 5]) == (0x55, 0xAA, 0xEE, 255)
    # Static background layer stays linked across frames
    bg_cels = {doc._staged.doc.get_cel(bg.id, f.id).cel_id for f in doc.frames}  # type: ignore[union-attr]
    assert len(bg_cels) == 1


def test_fk_rig_joint_continuity_and_smear_frame() -> None:
    ops = OpsNamespace()

    # Horizontal 16x6 limb sprites with pivot at left joint (2, 3)
    upper_sprite = np.zeros((6, 16, 4), dtype=np.uint8)
    upper_sprite[1:5, 1:15] = (220, 70, 70, 255)
    lower_sprite = np.zeros((6, 14, 4), dtype=np.uint8)
    lower_sprite[1:5, 1:13] = (70, 150, 230, 255)

    bones = [
        Bone(name="upper", sprite=upper_sprite, length=12.0, angle=0.0, pivot=(2.0, 3.0), z_order=0),
        Bone(
            name="lower",
            sprite=lower_sprite,
            parent="upper",
            length=10.0,
            angle=90.0,
            pivot=(2.0, 3.0),
            z_order=1,
        ),
    ]
    img, joints = ops.render_fk_rig(64, 64, bones, root=(20.0, 20.0), pixel_art=True, return_joints=True)
    assert img.shape == (64, 64, 4)
    # Upper arm runs horizontally (20,20) -> tip (32,20)
    assert joints["upper"]["tip"] == pytest.approx((32.0, 20.0))
    # Lower arm attaches at (32,20) and bends +90° clockwise (downward in screen Y-down) -> tip (32,30)
    assert joints["lower"]["joint"] == pytest.approx((32.0, 20.0))
    assert joints["lower"]["tip"] == pytest.approx((32.0, 30.0))
    # Pixels exist cleanly along upper arm and downward along lower arm
    assert img[20, 26, 0] > 200
    assert img[26, 32, 2] > 200

    # Cycle detection
    with pytest.raises(ValueError, match="Cycle"):
        ops.render_fk_rig(
            32,
            32,
            [Bone(name="a", parent="b"), Bone(name="b", parent="a")],
        )

    # Smear frame bridges motion from left to right
    prev_pose = np.zeros((32, 64, 4), dtype=np.uint8)
    prev_pose[12:20, 8:16] = (255, 220, 60, 255)
    next_pose = np.zeros((32, 64, 4), dtype=np.uint8)
    next_pose[12:20, 44:52] = (255, 220, 60, 255)

    smear = ops.smear_frame(prev_pose, next_pose, steps=6, color_tint="#66eeff")
    assert smear.shape == (32, 64, 4)
    # Trail fills intermediate gap around x=28
    assert smear[16, 28, 3] > 0
    # Destination pose remains crisp yellow at x=48
    assert tuple(smear[16, 48]) == (255, 220, 60, 255)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_mp4_and_webm_video_export_including_odd_dimensions(tmp_path: Path) -> None:
    # Odd canvas 33x31 tests automatic even-dimension padding for H.264 yuv420p
    doc, staged = _make_doc(33, 31)
    lyr = doc.layer(0)
    lyr.array[10:20, 4:12] = (255, 60, 120, 255)
    for _ in range(3):
        doc.add_frame(duration_ms=100, duplicate_from=0)
    doc.tween_offset(lyr, 0, 3, (0, 0), (15, 0))

    committed = staged.commit()
    resolver = DictBlobResolver(committed.new_rgba_blobs, committed.new_mask_blobs)

    mp4_path = tmp_path / "anim.mp4"
    res_mp4 = export_document(
        committed.doc, resolver, mp4_path, allowed_io_dirs=[tmp_path], format="mp4"
    )
    assert mp4_path.is_file() and mp4_path.stat().st_size > 200
    assert res_mp4["width"] == 34 and res_mp4["height"] == 32  # padded to even for H.264
    assert res_mp4["frame_count"] == 4

    webm_path = tmp_path / "anim.webm"
    res_webm = export_document(
        committed.doc, resolver, webm_path, allowed_io_dirs=[tmp_path], format="webm"
    )
    assert webm_path.is_file() and webm_path.stat().st_size > 200
    assert res_webm["width"] == 33 and res_webm["height"] == 31
    assert res_webm["frame_count"] == 4

    # Optional ffprobe verification if installed
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        out = subprocess.check_output(
            [ffprobe, "-v", "error", "-show_entries", "stream=codec_name,width,height", "-of", "csv=p=0", str(mp4_path)],
            text=True,
        ).strip()
        assert "h264,34,32" in out
