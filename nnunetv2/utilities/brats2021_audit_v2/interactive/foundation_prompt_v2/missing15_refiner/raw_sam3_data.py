"""Fixed full-modality panels for raw SAM3 training and evaluation.

Training boxes and simulated coarse predictions come from training GT. Validation
prompt data read the deployment manifest, exported probabilities, and frozen R3D
scores.
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import blake2b
from operator import index
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, shift

from ..common import (check_file, file_identity, read_json, read_labels,
                      relocate_identity, same_grid)
from ..sam_domain_data import slice_rgb
from .dataset import HEADS, MODALITIES, PROJECT, catalog, channel, split_manifest
from .prompts import slice_prompt
from .residual3d import data3d as D

FULL_MODALITY_CODE = 15
DEFAULT_R3D_OUTPUT = PROJECT / "sam_protocol/refiner/residual3d_v2_3gpu_20261128"
SCHEMA = "brats_raw_sam3_slice_panel_v1"
NOISY_PROMPT_SCHEMA = "gt_coarse_corruption_v1"
PROMPT_SUPPORT_PAD = 4


def _asset_key(identity):
    resolved = relocate_identity(identity)
    path = Path(resolved["path"]).resolve()
    stat = path.stat()
    return str(path), resolved["sha256"], stat.st_ino, stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=16)
def _checked_image(key):
    path, sha, *_ = key
    check_file({"path": path, "sha256": sha})
    return nib.load(path)


def _image(identity):
    return _checked_image(_asset_key(identity))


@lru_cache(maxsize=3)
def _labels(key):
    return read_labels(_checked_image(key))


@lru_cache(maxsize=2)
def _mri(key):
    volume = _checked_image(key).get_fdata(dtype=np.float32, caching="unchanged")
    if volume.ndim != 3 or not np.isfinite(volume).all():
        raise ValueError(f"Expected finite native MRI: {key[0]}")
    nonzero = volume[volume != 0]
    lo, hi = np.percentile(nonzero, (1, 99)) if nonzero.size else (0.0, 1.0)
    return volume, (float(lo), max(float(hi - lo), 1e-6))


@lru_cache(maxsize=2)
def _region_scores(key, shape):
    path, sha, *_ = key
    check_file({"path": path, "sha256": sha})
    with np.load(path, allow_pickle=False) as archive:
        region = archive["region"]
    if (region.shape != (len(HEADS), *shape) or not np.isfinite(region).all()
            or region.min() < 0 or region.max() > 1):
        raise ValueError(f"Invalid archived R3D scores: {path}")
    return region


@lru_cache(maxsize=2)
def _baseline_probabilities(key, shape):
    path, sha, *_ = key
    check_file({"path": path, "sha256": sha})
    with np.load(path, allow_pickle=False) as archive:
        probability = archive["probabilities"].transpose(0, 3, 2, 1)
    if (probability.shape != (len(HEADS), *shape) or not np.isfinite(probability).all()
            or probability.min() < 0 or probability.max() > 1):
        raise ValueError(f"Invalid baseline probabilities: {path}")
    return probability


def tight_box(mask):
    """Return an inclusive native-pixel xyxy box, or None for an empty plane."""
    y, x = np.nonzero(np.asarray(mask, dtype=bool))
    return [int(x.min()), int(y.min()), int(x.max()), int(y.max())] if x.size else None


def prompt_support(mask, pad=PROMPT_SUPPORT_PAD):
    """Return the native edit ROI from the coarse mask's padded tight box."""
    mask = np.asarray(mask, dtype=bool)
    pad = index(pad)
    if mask.ndim != 2 or pad < 0:
        raise ValueError("Prompt support expects a 2D mask and nonnegative padding")
    roi = np.zeros_like(mask)
    box = tight_box(mask)
    if box is not None:
        x0, y0, x1, y1 = box
        h, w = mask.shape
        roi[max(0, y0 - pad):min(h, y1 + pad + 1), max(0, x0 - pad):min(w, x1 + pad + 1)] = True
    return roi


def jitter_box(box, shape, rng, *, fraction=0.10):
    """Perturb a native xyxy box with bounded margins and keep it in the image."""
    if len(shape) != 2 or min(shape) < 2 or not 0 <= fraction <= 0.25:
        raise ValueError("Invalid image shape or jitter fraction")
    h, w = shape
    bounds = np.array([w - 1, h - 1], dtype=np.float64)
    lo, hi = np.asarray(box, dtype=np.float64).reshape((2, 2))
    center = (lo + hi) / 2
    if fraction:
        delta = np.maximum((hi - lo + 1) * fraction, 1.0)
        lo = np.minimum(lo + rng.uniform(-delta, delta), center)
        hi = np.maximum(hi + rng.uniform(-delta, delta), center)
    lo = np.clip(lo, 0, bounds - 1)
    hi = np.minimum(np.maximum(hi, lo + 1), bounds)
    return np.concatenate([lo, hi]).tolist()


def _prompt_rng(row, seed):
    seed = index(seed)
    if seed < 0:
        raise ValueError("Noisy prompt seed must be nonnegative")
    fields = (NOISY_PROMPT_SCHEMA, seed, row["case_id"], row["head"], row["z"],
              row["anchor_head"], row["anchor_z"])
    digest = blake2b("\0".join(map(str, fields)).encode(), digest_size=16).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def _corrupt_anchor(anchor, rng):
    """Simulate boundary error, displacement or a nearby false-positive patch."""
    inside = distance_transform_edt(np.pad(anchor, 1))[1:-1, 1:-1]
    outside = distance_transform_edt(~anchor)
    radius = int(rng.integers(1, 4))
    offset = radius * np.asarray([(0, 1), (1, 1), (1, 0), (1, -1),
                                  (0, -1), (-1, -1), (-1, 0), (-1, 1)][rng.integers(8)])
    underfill = inside > radius
    overfill = outside <= radius
    shifted = shift(anchor, offset, order=0, mode="constant", cval=False)
    nearby = np.argwhere((outside >= 2) & (outside <= 5))
    extra = anchor.copy()
    if len(nearby):
        y, x = nearby[rng.integers(len(nearby))]
        yy, xx = np.ogrid[:anchor.shape[0], :anchor.shape[1]]
        extra |= (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2
    choices = {"underfill": underfill, "overfill": overfill, "shifted": shifted,
               "false_positive_patch": extra}
    usable = [name for name, mask in choices.items() if mask.any() and not np.array_equal(mask, anchor)]
    if not usable:
        raise ValueError("Cannot construct a nonempty, corrupted coarse prompt")
    name = str(rng.choice(usable))
    return choices[name], name


def _noisy_prompt(row, labels, target, seed):
    kind = row["kind"]
    anchor_z, anchor_head = row["anchor_z"], row["anchor_head"]
    if (kind not in ("positive", "hard_negative") or bool(target.any()) != (kind == "positive")
            or not 0 <= anchor_z < labels.shape[2] or not 0 <= anchor_head < len(HEADS)):
        raise ValueError(f"{row['case_id']}: invalid training target or coarse prompt anchor")
    anchor = labels[:, :, anchor_z] > anchor_head
    if not anchor.any():
        raise ValueError(f"{row['case_id']}: coarse prompt anchor is empty")
    rng = _prompt_rng(row, seed)
    coarse, corruption = _corrupt_anchor(anchor, rng)
    if np.array_equal(coarse, target):
        raise ValueError(f"{row['case_id']}: coarse prompt matches its training target")
    signed = distance_transform_edt(np.pad(coarse, 1))[1:-1, 1:-1] - distance_transform_edt(~coarse)
    probability = (0.5 + 0.45 * np.tanh(signed / rng.uniform(1.5, 4.0))).astype(np.float32)
    model_prompt = slice_prompt(coarse, probability)
    return {"box": model_prompt["box"][None], "points": model_prompt["points"][None],
            "point_labels": model_prompt["point_labels"][None], "dense": model_prompt["dense"],
            "mask": coarse, "probability": probability, "support_roi": prompt_support(coarse),
            "corruption": corruption}


def _planes(indices, count, rng):
    """Draw one slice from each axial stratum without replacement."""
    indices = np.sort(np.asarray(indices, dtype=np.int64))
    if not len(indices):
        return []
    return [int(rng.choice(part)) for part in np.array_split(indices, min(count, len(indices)))]


def _training_planes(labels, head, count, rng):
    region = labels > head
    positive = np.flatnonzero(region.any(axis=(0, 1)))
    for z in _planes(positive, count, rng):
        yield z, "positive", z, head, tight_box(region[:, :, z])

    if positive.size:
        empty = np.flatnonzero(~region.any(axis=(0, 1)))
        distance = np.abs(empty[:, None] - positive[None])
        near = empty[distance.min(axis=1) <= 6]
        for z in _planes(near, count, rng):
            anchor = int(positive[np.argmin(np.abs(positive - z))])
            yield z, "hard_negative", anchor, head, tight_box(region[:, :, anchor])
    elif head:
        # A present parent region gives a meaningful hard negative when the
        # child region is absent throughout the patient's scan.
        support = labels >= head
        for z in _planes(np.flatnonzero(support.any(axis=(0, 1))), count, rng):
            yield z, "hard_negative", z, head - 1, tight_box(support[:, :, z])


def _row(case, split, head, z, shape):
    modality = channel(head, FULL_MODALITY_CODE)
    return {"split": split, "case_id": case["case_id"], "code": FULL_MODALITY_CODE,
            "head": head, "z": z, "modality": modality, "native_shape": list(shape[:2]),
            "volume_shape": list(shape), "mri": relocate_identity(case["modalities"][MODALITIES[modality]])}


def _train_rows(case, count, rng):
    gt = relocate_identity(case["gt"])
    labels = _labels(_asset_key(gt))
    rows = []
    for head in range(len(HEADS)):
        for z, kind, anchor, anchor_head, box in _training_planes(labels, head, count, rng):
            rows.append({**_row(case, "train", head, z, labels.shape), "kind": kind,
                         "box_xyxy": jitter_box(box, labels.shape[:2], rng), "gt": gt,
                         "anchor_z": anchor, "anchor_head": anchor_head})
    for path, sha in {(r["mri"]["path"], r["mri"]["sha256"]) for r in rows}:
        same_grid(_image({"path": path, "sha256": sha}), _image(gt))
    return rows


def _automatic_record(output, case_id, pair, checkpoint):
    receipt = output / "r3d_scores/validation" / f"{case_id}.json"
    data = read_json(receipt)
    binding = data["binding"]
    if (binding.get("gt_used") is not False
            or relocate_identity(binding["checkpoint"]) != checkpoint):
        raise ValueError(f"{receipt}: expected GT-free scores from the recorded R3D checkpoint")
    window = D.packet_path(output, "validation", case_id)
    if file_identity(window) != relocate_identity(binding["window_packet"]):
        raise ValueError(f"{receipt}: R3D window packet changed")
    packet = read_json(window)
    if packet["binding"]["split"] != "validation" or packet["binding"]["gt_used"] is not False:
        raise ValueError(f"{window}: expected a validation window without GT")
    entries = [e for e in data["pairs"] if e["code"] == FULL_MODALITY_CODE]
    windows = [e for e in packet["pairs"] if e["code"] == FULL_MODALITY_CODE]
    if len(entries) != 1 or len(windows) != 1:
        raise ValueError(f"{receipt}: expected one full-modality R3D record")
    entry, cached = entries[0], windows[0]
    if (relocate_identity(entry["baseline"]) != pair.mask
            or relocate_identity(entry["probability"]) != pair.probability
            or any(entry[k] != cached[k] for k in ("box", "shape", "baseline", "probability"))):
        raise ValueError(f"{receipt}: archived R3D score and export differ")
    box = entry["box"]
    native_shape = cached["native_shape"]
    if (len(box) != 3 or len(native_shape) != 3
            or any(not 0 <= a < b <= s for (a, b), s in zip(box, native_shape))
            or entry["shape"] != [b - a for a, b in box]):
        raise ValueError(f"{receipt}: unexpected R3D geometry")
    return {"scores": relocate_identity(entry["scores"]), "baseline": pair.mask,
            "probability": pair.probability, "box": box, "shape": entry["shape"],
            "native_shape": native_shape, "receipt": file_identity(receipt), "checkpoint": checkpoint}


def _automatic_probability(record, head, z):
    shape = tuple(record["native_shape"])
    region = _region_scores(_asset_key(record["scores"]), tuple(record["shape"]))
    prob = _baseline_probabilities(_asset_key(record["probability"]), shape)
    # Outside its window, R3D's native canvas is the projected baseline prior,
    # following residual3d.sam_branch.native_region.
    plane = D.nested_projection_region(prob[:, :, :, z])[head]
    (x0, x1), (y0, y1), (z0, z1) = record["box"]
    if z0 <= z < z1:
        plane[x0:x1, y0:y1] = region[head, :, :, z - z0]
    return plane


def _val_rows(case, automatic, count, rng):
    shape = automatic["native_shape"]
    reference = _image(automatic["baseline"])
    if list(reference.shape) != shape:
        raise ValueError(f"{case['case_id']}: R3D volume and exported label shapes differ")
    region = _region_scores(_asset_key(automatic["scores"]), tuple(automatic["shape"]))
    offset = automatic["box"][2][0]
    rows = []
    for head in range(len(HEADS)):
        active = np.flatnonzero((region[head] >= 0.5).any(axis=(0, 1))) + offset
        for z in _planes(active, count, rng):
            box = tight_box(_automatic_probability(automatic, head, z) >= 0.5)
            rows.append({**_row(case, "validation", head, z, shape), "kind": "automatic",
                         "box_xyxy": box, "automatic": automatic})
    for path, sha in {(r["mri"]["path"], r["mri"]["sha256"]) for r in rows}:
        same_grid(_image({"path": path, "sha256": sha}), reference)
    return rows


def build_schedule(project=PROJECT, r3d_output=DEFAULT_R3D_OUTPUT, split="train", *,
                   case_limit=0, slices_per_kind=2, seed=20261125):
    """Build a deterministic, axially stratified manifest for train or validation."""
    if split not in ("train", "validation") or case_limit < 0 or slices_per_kind < 1 or seed < 0:
        raise ValueError("Invalid split, case limit, slice count or seed")
    project, output = Path(project), Path(r3d_output)
    truth = split == "train"
    cases = sorted(split_manifest(project, split, truth=truth), key=lambda case: case["case_id"])
    if case_limit > len(cases):
        raise ValueError(f"{split}: requested {case_limit} patients from {len(cases)}")
    rng = np.random.default_rng(seed)
    patient_order = rng.permutation(len(cases))
    per_case_seeds = rng.integers(0, 2**63, size=len(cases), dtype=np.int64)
    rows = []
    if not truth:
        pairs = catalog(project, split, codes=(FULL_MODALITY_CODE,))
        completed = read_json(output / "training3d/completed.json")
        checkpoint = relocate_identity(completed["checkpoint"])
    for index in patient_order[:case_limit or None]:
        case = cases[index]
        case_rng = np.random.default_rng(per_case_seeds[index])
        if truth:
            rows.extend(_train_rows(case, slices_per_kind, case_rng))
        else:
            case_pairs = pairs[case["case_id"]]
            if len(case_pairs) != 1 or case_pairs[0].baseline_model != completed["baseline_model"]:
                raise ValueError(f"{case['case_id']}: unexpected full-modality baseline")
            automatic = _automatic_record(output, case["case_id"], case_pairs[0], checkpoint)
            rows.extend(_val_rows(case, automatic, slices_per_kind, case_rng))
    if not rows:
        raise ValueError(f"{split}: no eligible axial slices")
    return rows


def load_rgb(row):
    volume, bounds = _mri(_asset_key(row["mri"]))
    if list(volume.shape) != row["volume_shape"]:
        raise ValueError(f"{row['case_id']}: MRI differs from the scheduled grid")
    return slice_rgb(volume[None], 0, row["z"], [bounds])


def load_sample(row, *, include_rgb=True, noisy_prompt_seed=None):
    """Load inputs, with an optional deterministic coarse prompt for training."""
    if noisy_prompt_seed is not None and row["split"] != "train":
        raise ValueError("Noisy GT-derived prompts require a training row")
    box = np.asarray(row["box_xyxy"], dtype=np.float32)[None]
    sample = {"box": box, "original_size": tuple(row["native_shape"])}
    if include_rgb:
        sample["rgb"] = load_rgb(row)
    if row["split"] == "train":
        labels = _labels(_asset_key(row["gt"]))
        sample["target"] = labels[:, :, row["z"]] > row["head"]
        if noisy_prompt_seed is not None:
            sample["noisy_prompt"] = _noisy_prompt(row, labels, sample["target"], noisy_prompt_seed)
    elif row["split"] == "validation" and "gt" not in row:
        probability = _automatic_probability(row["automatic"], row["head"], row["z"])
        sample["automatic_probability"] = probability
        sample["automatic"] = probability >= 0.5
    else:
        raise ValueError("Expected a training row or a GT-free validation row")
    return sample


def load_target(project, row, truth_rows=None):
    """Read a validation target for offline scoring from a separate truth manifest."""
    if row["split"] != "validation" or "gt" in row:
        raise ValueError("Scoring expects a deployment validation row")
    if truth_rows is None:
        truth_rows = {case["case_id"]: case["gt"] for case in split_manifest(project, "validation", truth=True)}
    identity = truth_rows[row["case_id"]]
    same_grid(_image(identity), _image(row["mri"]))
    return _labels(_asset_key(identity))[:, :, row["z"]] > row["head"]
