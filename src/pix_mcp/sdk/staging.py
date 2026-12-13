"""Per-cel_id staging, live composite resolution, and deterministic commit guards."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from pix_mcp.engine import BlobResolver, premul_lerp
from pix_mcp.model import Document, Layer
from pix_mcp.ops.color import snap_pixels_to_palette
from pix_mcp.storage.hashing import hash_mask, hash_rgba, validate_blob_hash


class ReadOnlyDiskBlobStore:
    """Lazy read-only BlobResolver backed by immutable <blobs_dir>/<hash>.png files."""

    def __init__(self, blobs_dir: Path | None) -> None:
        self.blobs_dir = blobs_dir
        self._rgba_cache: dict[str, np.ndarray] = {}
        self._mask_cache: dict[str, np.ndarray] = {}

    def put_memory_rgba(self, blob_hash: str, arr: np.ndarray) -> None:
        ro = np.ascontiguousarray(arr).copy()
        ro.flags.writeable = False
        self._rgba_cache[blob_hash] = ro

    def put_memory_mask(self, blob_hash: str, arr: np.ndarray) -> None:
        ro = np.ascontiguousarray(arr).copy()
        ro.flags.writeable = False
        self._mask_cache[blob_hash] = ro

    def get_rgba(self, blob_hash: str) -> np.ndarray:
        if blob_hash in self._rgba_cache:
            return self._rgba_cache[blob_hash]
        validate_blob_hash(blob_hash)
        if self.blobs_dir is None:
            raise FileNotFoundError(f"No blobs_dir configured to load RGBA blob {blob_hash}")
        path = self.blobs_dir / f"{blob_hash}.png"
        if not path.is_file():
            raise FileNotFoundError(f"Missing RGBA blob {blob_hash} at {path}")
        with Image.open(path) as img:
            arr = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
        arr.flags.writeable = False
        self._rgba_cache[blob_hash] = arr
        return arr

    def get_mask(self, blob_hash: str) -> np.ndarray:
        if blob_hash in self._mask_cache:
            return self._mask_cache[blob_hash]
        validate_blob_hash(blob_hash)
        if self.blobs_dir is None:
            raise FileNotFoundError(f"No blobs_dir configured to load mask blob {blob_hash}")
        path = self.blobs_dir / f"{blob_hash}.png"
        if not path.is_file():
            raise FileNotFoundError(f"Missing mask blob {blob_hash} at {path}")
        with Image.open(path) as img:
            arr = np.asarray(img.convert("L"), dtype=np.uint8).copy()
        arr.flags.writeable = False
        self._mask_cache[blob_hash] = arr
        return arr


class _LiveStagedResolver:
    """Transient BlobResolver allowing live compositing of staged in-flight edits."""

    def __init__(
        self,
        base: BlobResolver,
        staged_cels: dict[str, np.ndarray],
        staged_masks: dict[str, np.ndarray | None],
    ) -> None:
        self._base = base
        self._cels = staged_cels
        self._masks = staged_masks

    def get_rgba(self, blob_hash: str) -> np.ndarray:
        if blob_hash.startswith("__cel__:"):
            return self._cels[blob_hash[8:]]
        return self._base.get_rgba(blob_hash)

    def get_mask(self, blob_hash: str) -> np.ndarray:
        if blob_hash.startswith("__mask__:"):
            m = self._masks[blob_hash[9:]]
            assert m is not None
            return m
        return self._base.get_mask(blob_hash)


@dataclass
class CommitResult:
    doc: Document
    new_rgba_blobs: dict[str, np.ndarray] = field(default_factory=dict)
    new_mask_blobs: dict[str, np.ndarray] = field(default_factory=dict)
    modified_layers: list[str] = field(default_factory=list)
    modified_frames: list[int] = field(default_factory=list)
    deleted_checkpoints: list[str] = field(default_factory=list)
    changed: bool = False


class StagedDocument:
    """Transactional in-worker staging state for a single mutable Document.

    Stages exactly ONE mutable NumPy array per `cel_id` so linked-cel edits across
    frames are immediately visible mid-script.
    """

    def __init__(
        self,
        doc: Document,
        base_store: ReadOnlyDiskBlobStore,
        *,
        is_new_document: bool = False,
    ) -> None:
        self.original_doc = doc.clone()
        self.doc = doc.clone()
        self.base_store = base_store
        self.is_new_document = is_new_document

        # Staged mutable pixel arrays keyed by cel_id
        self.staged_cels: dict[str, np.ndarray] = {}
        # Pre-script baseline per cel_id -> (orig_hash, read_only_arr)
        self.baseline_cels: dict[str, tuple[str, np.ndarray]] = {}
        # Staged masks keyed by layer_id (None means explicitly cleared)
        self.staged_masks: dict[str, np.ndarray | None] = {}
        # Pre-script selection mask (H, W) uint8 or None
        self.pre_selection: np.ndarray | None = (
            base_store.get_mask(doc.selection_hash)
            if doc.selection_hash is not None
            else None
        )
        self.staged_selection: np.ndarray | None = (
            self.pre_selection.copy() if self.pre_selection is not None else None
        )
        self.selection_modified: bool = False
        self.cels_ignoring_selection: set[str] = set()
        self.deleted_checkpoints: list[str] = []
        self._baselines_invalidated: bool = is_new_document

        # Snapshot pre-script locked layer ids and original shape
        self._pre_shape: tuple[int, int] = (doc.height, doc.width)
        self._pre_cel_hashes: dict[str, str] = dict(doc.cel_contents)

    def reset_baselines(self) -> None:
        """Reset pre-script baselines cleanly after canvas resize or crop."""
        self.baseline_cels.clear()
        self.pre_selection = None
        self._baselines_invalidated = True

    def get_cel_array(self, cel_id: str) -> np.ndarray:
        """Return the mutable (H, W, 4) uint8 array for `cel_id`, staging lazily."""
        if cel_id in self.staged_cels:
            return self.staged_cels[cel_id]

        bhash = self.doc.cel_contents.get(cel_id)
        if bhash is None:
            arr = np.zeros((self.doc.height, self.doc.width, 4), dtype=np.uint8)
        else:
            ro = self.base_store.get_rgba(bhash)
            if not self._baselines_invalidated and cel_id in self._pre_cel_hashes:
                self.baseline_cels[cel_id] = (bhash, ro)
            arr = ro.copy()
        arr.flags.writeable = True
        self.staged_cels[cel_id] = arr
        return arr

    def set_cel_array(self, cel_id: str, arr: np.ndarray) -> None:
        """Register a brand-new or replaced mutable array for `cel_id`."""
        c = np.ascontiguousarray(arr, dtype=np.uint8)
        if c.shape != (self.doc.height, self.doc.width, 4):
            raise ValueError(
                f"Cel array shape {c.shape} does not match canvas {(self.doc.height, self.doc.width, 4)}"
            )
        if cel_id not in self.staged_cels and not self._baselines_invalidated:
            bhash = self.doc.cel_contents.get(cel_id)
            if bhash is not None and cel_id in self._pre_cel_hashes:
                self.baseline_cels[cel_id] = (bhash, self.base_store.get_rgba(bhash))
        c.flags.writeable = True
        self.staged_cels[cel_id] = c

    def get_mask_array(self, layer: Layer) -> np.ndarray | None:
        if layer.id in self.staged_masks:
            return self.staged_masks[layer.id]
        if layer.mask_hash is None:
            return None
        arr = self.base_store.get_mask(layer.mask_hash).copy()
        arr.flags.writeable = True
        self.staged_masks[layer.id] = arr
        return arr

    def set_mask_array(self, layer_id: str, mask: np.ndarray | None) -> None:
        if mask is None:
            self.staged_masks[layer_id] = None
            return
        m = np.ascontiguousarray(mask, dtype=np.uint8)
        if m.shape != (self.doc.height, self.doc.width):
            raise ValueError(
                f"Mask shape {m.shape} does not match canvas {(self.doc.height, self.doc.width)}"
            )
        m.flags.writeable = True
        self.staged_masks[layer_id] = m

    def make_live_view(self) -> tuple[Document, BlobResolver]:
        """Build a transient (Document, BlobResolver) reflecting all staged edits."""
        live_doc = self.doc.clone()
        for cid in self.staged_cels:
            if cid in live_doc.cel_contents:
                live_doc.cel_contents[cid] = f"__cel__:{cid}"
        for layer in live_doc.layers:
            if layer.id in self.staged_masks:
                layer.mask_hash = (
                    f"__mask__:{layer.id}" if self.staged_masks[layer.id] is not None else None
                )
        resolver = _LiveStagedResolver(self.base_store, self.staged_cels, self.staged_masks)
        return live_doc, resolver

    def ensure_all_cels_staged(self) -> None:
        """Load every cel and mask into staging (used prior to canvas resize/crop)."""
        for cid in list(self.doc.cel_contents.keys()):
            self.get_cel_array(cid)
        for layer in self.doc.layers:
            if layer.mask_hash is not None and layer.id not in self.staged_masks:
                self.get_mask_array(layer)

    def _layers_referencing_cel(self, cel_id: str) -> list[tuple[Layer, int]]:
        layer_map = {l.id: l for l in self.doc.layers}
        frame_idx_map = {f.id: i for i, f in enumerate(self.doc.frames)}
        refs: list[tuple[Layer, int]] = []
        for lid, fid, placement in self.doc.iter_cels():
            if placement.cel_id == cel_id and lid in layer_map and fid in frame_idx_map:
                refs.append((layer_map[lid], frame_idx_map[fid]))
        return refs

    def commit(self) -> CommitResult:
        """Detect modified cels/masks via domain-separated hashing and apply commit guards."""
        self.doc.prune_unused_cel_contents()
        new_rgba: dict[str, np.ndarray] = {}
        new_mask: dict[str, np.ndarray] = {}
        mod_layers_set: set[str] = set()
        mod_frames_set: set[int] = set()

        expected_shape = (self.doc.height, self.doc.width, 4)
        same_canvas_shape = (
            not self._baselines_invalidated
            and (self.doc.height, self.doc.width) == self._pre_shape
        )

        # 1. Process all staged cels
        for cid, raw_arr in list(self.staged_cels.items()):
            if cid not in self.doc.cel_contents:
                continue
            arr = np.ascontiguousarray(raw_arr, dtype=np.uint8)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"Staged cel {cid} has shape {arr.shape}, expected {expected_shape}"
                )

            post_hash = hash_rgba(arr)
            baseline = self.baseline_cels.get(cid)
            is_preexisting_same_shape = (
                same_canvas_shape
                and baseline is not None
                and baseline[1].shape == expected_shape
            )

            refs = self._layers_referencing_cel(cid)
            primary_layer = refs[0][0] if refs else None

            if is_preexisting_same_shape:
                assert baseline is not None
                pre_hash, pre_arr = baseline
                if post_hash == pre_hash:
                    # Unmodified — keep original hash
                    self.doc.cel_contents[cid] = pre_hash
                    continue

                # Lock guard
                if primary_layer is not None and primary_layer.locked:
                    raise PermissionError(
                        f"Cannot modify locked layer {primary_layer.name!r} ({primary_layer.id})."
                    )

                post = arr.copy()

                # Guard 1: Selection guard (premultiplied-alpha lerp on changed pixels)
                if (
                    self.pre_selection is not None
                    and not self.selection_modified
                    and cid not in self.cels_ignoring_selection
                    and self.pre_selection.shape == (self.doc.height, self.doc.width)
                ):
                    changed_px = np.any(post != pre_arr, axis=-1)
                    if np.any(changed_px):
                        w = self.pre_selection.astype(np.float32) * np.float32(1.0 / 255.0)
                        blended = premul_lerp(pre_arr, post, w)
                        post = np.where(changed_px[..., None], blended, pre_arr)

                # Guard 2: Alpha-lock guard
                if primary_layer is not None and primary_layer.alpha_lock:
                    post = post.copy()
                    post[..., 3] = pre_arr[..., 3]
                    zero_a = pre_arr[..., 3] == 0
                    post[zero_a, :3] = pre_arr[zero_a, :3]

                # Guard 3: Palette-lock guard (runs LAST so feathered blends never leak off-palette)
                if self.doc.palette_lock and self.doc.palette:
                    mod_opaque = np.any(post != pre_arr, axis=-1) & (post[..., 3] > 0)
                    if np.any(mod_opaque):
                        post = snap_pixels_to_palette(post, self.doc.palette, mask=mod_opaque)

                final_hash = hash_rgba(post)
                self.doc.cel_contents[cid] = final_hash
                if final_hash != pre_hash:
                    new_rgba[final_hash] = post
                    for lyr, fidx in refs:
                        mod_layers_set.add(lyr.id)
                        mod_frames_set.add(fidx)
            else:
                # Newly created cel (or post-canvas-resize cel)
                post = arr
                if self.doc.palette_lock and self.doc.palette and np.any(post[..., 3] > 0):
                    post = snap_pixels_to_palette(post, self.doc.palette)
                final_hash = hash_rgba(post)
                old_hash = self.doc.cel_contents.get(cid)
                self.doc.cel_contents[cid] = final_hash
                if self.is_new_document or final_hash != old_hash or self._baselines_invalidated:
                    new_rgba[final_hash] = post
                    for lyr, fidx in refs:
                        mod_layers_set.add(lyr.id)
                        mod_frames_set.add(fidx)

        # Ensure any un-staged cel in a brand-new document also emits its blob
        if self.is_new_document:
            for cid, bhash in self.doc.cel_contents.items():
                if bhash not in new_rgba:
                    arr = self.base_store.get_rgba(bhash).copy()
                    new_rgba[bhash] = arr

        # 2. Process staged masks
        for layer in self.doc.layers:
            if layer.id in self.staged_masks:
                mask_arr = self.staged_masks[layer.id]
                if mask_arr is None:
                    if layer.mask_hash is not None:
                        layer.mask_hash = None
                        mod_layers_set.add(layer.id)
                else:
                    m_contig = np.ascontiguousarray(mask_arr, dtype=np.uint8)
                    m_hash = hash_mask(m_contig)
                    if m_hash != layer.mask_hash or self.is_new_document:
                        layer.mask_hash = m_hash
                        new_mask[m_hash] = m_contig
                        mod_layers_set.add(layer.id)
                        for idx in range(len(self.doc.frames)):
                            mod_frames_set.add(idx)

        # 3. Process selection mask
        if self.selection_modified or self._baselines_invalidated or self.is_new_document:
            if self.staged_selection is None:
                self.doc.selection_hash = None
            else:
                sel_contig = np.ascontiguousarray(self.staged_selection, dtype=np.uint8)
                if not np.any(sel_contig):
                    self.doc.selection_hash = None
                else:
                    s_hash = hash_mask(sel_contig)
                    if s_hash != self.doc.selection_hash or self.is_new_document:
                        self.doc.selection_hash = s_hash
                        new_mask[s_hash] = sel_contig

        # 4. Also detect structural / metadata changes (added/deleted frames, layers, props, offsets)
        orig_layer_map = {l.id: l for l in self.original_doc.layers}
        for layer in self.doc.layers:
            orig_l = orig_layer_map.get(layer.id)
            if orig_l is None or orig_l != layer:
                mod_layers_set.add(layer.id)
        for lid in orig_layer_map:
            if lid not in {l.id for l in self.doc.layers}:
                mod_layers_set.add(lid)

        # Detect frame-level changes (new frames, duration/cel placement changes, resize)
        orig_frames_by_id = {f.id: f for f in self.original_doc.frames}
        for idx, frame in enumerate(self.doc.frames):
            if frame.id not in orig_frames_by_id or orig_frames_by_id[frame.id] != frame:
                mod_frames_set.add(idx)
        for lid, fid, pl in self.doc.iter_cels():
            orig_pl = self.original_doc.get_cel(lid, fid)
            if orig_pl is None or orig_pl != pl:
                fidx = self.doc.frame_index_by_id(fid)
                mod_frames_set.add(fidx)
                mod_layers_set.add(lid)

        if (
            self.doc.width != self.original_doc.width
            or self.doc.height != self.original_doc.height
            or self.doc.background != self.original_doc.background
        ):
            mod_frames_set.update(range(len(self.doc.frames)))

        changed = (
            self.is_new_document
            or bool(new_rgba)
            or bool(new_mask)
            or bool(self.deleted_checkpoints)
            or (self.doc.model_dump(mode="json") != self.original_doc.model_dump(mode="json"))
        )

        # Preserve stable bottom-to-top layer order for modified_layers
        layer_order = {l.id: i for i, l in enumerate(self.doc.layers)}
        ordered_layers = sorted(mod_layers_set, key=lambda lid: layer_order.get(lid, 10**9))
        ordered_frames = sorted(mod_frames_set)

        return CommitResult(
            doc=self.doc,
            new_rgba_blobs=new_rgba,
            new_mask_blobs=new_mask,
            modified_layers=ordered_layers,
            modified_frames=ordered_frames,
            deleted_checkpoints=list(self.deleted_checkpoints),
            changed=changed,
        )
