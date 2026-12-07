"""Replay exact nnInteractive responses from GT-free sparse edit archives."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ...common import object_digest
from .interactive_case import SpatialROI, _native_prompt
from .sam_branch import exclusive


SCHEMA = "brats_nninteractive_sparse_response_v1"
RECORD_FIELDS = (
    "round", "action", "roi", "elapsed_seconds", "changed_voxels", "nninteractive_changed_voxels",
    "confirmed_region_voxels", "prompt_satisfaction_before_constraints", "prompt_satisfaction_after_constraints",
    "hard_click_constraints", "backend", "learned_corrector_checkpoint",
)


def _array_identity(array):
    return {"shape": array.shape, "dtype": array.dtype.str,
            "sha256": hashlib.sha256(np.ascontiguousarray(array)).hexdigest()}


def _support_identity(support, shape):
    if support is None:
        return None
    if isinstance(support, SpatialROI):
        support.validate(shape)
        return {"start": support.start, "stop": support.stop}
    mask = np.asarray(support)
    if mask.shape != shape or mask.dtype.kind != "b":
        raise ValueError("Edit support must be boolean and on the native MRI grid")
    return _array_identity(mask)


def _validate_edits(indices, labels, current, support, detail):
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or labels.shape != indices.shape
            or labels.dtype != np.uint8 or np.any(labels > 3)
            or detail["changed_voxels"] != len(indices)
            or detail["nninteractive_changed_voxels"] < len(indices)):
        raise ValueError("Invalid sparse nnInteractive response")
    if not len(indices):
        return
    if (indices[0] < 0 or indices[-1] >= current.size or np.any(indices[1:] <= indices[:-1])
            or np.any(current.ravel()[indices] == labels)):
        raise ValueError("Sparse edits do not match the current mask")
    if isinstance(support, SpatialROI):
        coords = np.unravel_index(indices.astype(np.intp, copy=False), current.shape)
        if any(np.any((coord < lo) | (coord >= hi)) for coord, lo, hi in zip(coords, support.start, support.stop)):
            raise ValueError("Sparse edits extend outside the committed support bounds")
    elif support is not None and not np.asarray(support).ravel()[indices].all():
        raise ValueError("Sparse edits extend outside the committed support mask")


def _read_response(path, key, current, prompt, native, support):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        indices, labels = archive["indices"], archive["labels"]
    if metadata["key"] != key:
        raise ValueError("Sparse response belongs to a different interaction")
    dtype = np.dtype(metadata["dtype"])
    if dtype.kind not in "iu":
        raise ValueError("Invalid sparse response label dtype")
    detail = metadata["detail"]
    _validate_edits(indices, labels, current, support, detail)
    output = np.array(current, dtype=dtype, copy=True, order="C")
    output.ravel()[indices] = labels
    if "roi" in detail:
        detail["roi"] = {name: tuple(coords) for name, coords in detail["roi"].items()}
    if "action" in detail:
        for name in ("positive_point_ids", "negative_point_ids"):
            if name in detail["action"]:
                detail["action"][name] = tuple(detail["action"][name])
    if "elapsed_seconds" in detail:
        detail["cached_nninteractive_seconds"] = detail["elapsed_seconds"]
        detail["elapsed_seconds"] = 0.0
    detail.update(prompt=native, prompt_source=prompt.get("source", "automatic"),
                  nninteractive_calls=0, response_cache_hit=True)
    return output, detail


class ResponseCache:
    """Key native edits by the complete GT-free execution inputs.

    The caller's contract identifies the frozen model, protocol and executor.
    A cache hit reports zero nnInteractive calls and keeps the original edit
    counters. Case and prompt metadata are used only to compute the key.
    """

    def __init__(self, root, contract):
        self.root = Path(root)
        self.contract = object_digest(contract)

    def apply(self, patient, modalities, interactive_case, current, prompt, history=(), *, support=None):
        current = np.asarray(current)
        if (current.ndim != 3 or not current.size or current.shape != interactive_case.shape
                or current.dtype.kind not in "iu" or current.min() < 0 or current.max() > 3):
            raise ValueError("Expected native-grid integer labels in 0..3")
        native = _native_prompt(prompt, current.shape)
        history = tuple(history)
        preceding = [_native_prompt(previous, current.shape) for previous in history]
        key = object_digest({"schema": SCHEMA, "contract": self.contract, "patient": patient,
                             "modalities": modalities, "current": _array_identity(current),
                             "prompt": native, "history": preceding, "support": _support_identity(support, current.shape)})
        path = self.root / key[:2] / f"{key}.npz"
        temporary = path.with_suffix(".npz.tmp")
        with exclusive(path.with_suffix(".lock")):
            temporary.unlink(missing_ok=True)
            if path.is_file():
                try:
                    return _read_response(path, key, current, prompt, native, support)
                except (BadZipFile, EOFError, KeyError, TypeError, ValueError):
                    # The executor can recreate an incomplete or invalid cache entry.
                    pass

            output, detail = interactive_case.apply(current, prompt, history, support=support)
            if (output.shape != current.shape or output.dtype.kind not in "iu"
                    or output.min() < 0 or output.max() > 3):
                raise ValueError("nnInteractive returned invalid native-grid labels")
            indices = np.flatnonzero(output.ravel() != current.ravel())
            index_dtype = np.uint32 if current.size - 1 <= np.iinfo(np.uint32).max else np.uint64
            indices = indices.astype(index_dtype, copy=False)
            labels = output.ravel()[indices].astype(np.uint8, copy=False)
            record = {name: detail[name] for name in RECORD_FIELDS if name in detail}
            _validate_edits(indices, labels, current, support, record)
            metadata = json.dumps({"key": key, "dtype": output.dtype.str, "detail": record}, allow_nan=False)
            try:
                with temporary.open("wb") as handle:
                    np.savez_compressed(handle, indices=indices, labels=labels, metadata=np.asarray(metadata))
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return output, {**detail, "response_cache_hit": False}
