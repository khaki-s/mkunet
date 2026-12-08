"""Train a compact signed 3D error field on the Legacy checkpoint's train320 outputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from time import monotonic

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ...common import file_identity, read_json, same_grid, write_json
from ..dataset import HEADS, PROJECT, Pair, catalog, load_mask, split_manifest
from . import data3d as D
from .infer3d import gaussian_weight
from .interactive_evidence import ARCHIVED_R3D, case_inputs, residual_probability
from .model3d import atomic_save, regions_from_softmax_t

SCHEMA = "brats_signed_error_heatmap_v3"
CHECKPOINT_KEY = "fold_0/checkpoint_best.pth"
SIGNED_HEADS = tuple(f"{head}{sign}" for head in HEADS for sign in ("+", "-"))
INPUT_CHANNELS = 13
SEED = 20261204
PRIOR_DROPOUT = 0.50
ELLIPSOID_PROBABILITY = 0.60
TRAIN_PROBABILITIES = "sam_protocol/legacy_prob_v21/probabilities/train"


def _block(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv3d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(4, outputs), nn.SiLU(),
                         nn.Conv3d(outputs, outputs, 3, padding=1, bias=False),
                         nn.GroupNorm(4, outputs), nn.SiLU())


class ErrorNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = _block(INPUT_CHANNELS, 12)
        self.middle = _block(12, 24, stride=2)
        self.deep = _block(24, 36, stride=2)
        self.dec_middle = _block(24 + 36, 24)
        self.dec_fine = _block(12 + 24, 12)
        self.out = nn.Conv3d(12, 4, 1)

    def forward(self, x):
        a = self.fine(x)
        b = self.middle(a)
        c = self.deep(b)
        up = self.dec_middle(torch.cat([b, F.interpolate(c, size=b.shape[2:], mode="nearest")], 1))
        return self.out(self.dec_fine(torch.cat([a, F.interpolate(up, size=a.shape[2:], mode="nearest")], 1)))


def left_right_axis(affine):
    axes = nib.aff2axcodes(affine)
    return next(axis for axis, code in enumerate(axes) if code in ("L", "R"))


@dataclass
class Window:
    image: np.ndarray
    prior: np.ndarray
    coarse: np.ndarray
    origin: tuple
    native_shape: tuple
    lr: int

    def inputs(self, section):
        image = self.image[(slice(None), *section)]
        prior, coarse = self.prior[(slice(None), *section)], self.coarse[section]
        result = np.empty((INPUT_CHANNELS, *coarse.shape), dtype=np.float32)
        result[:4] = image
        result[4:7] = prior
        result[7:11] = D.one_hot(coarse)
        result[11:] = 0
        axis = self.lr
        start, stop = section[axis].start, section[axis].stop
        reflected_stop = self.native_shape[axis] - 2 * self.origin[axis] - start
        lo = max(0, self.native_shape[axis] - 2 * self.origin[axis] - stop)
        hi = min(self.coarse.shape[axis], reflected_stop)
        if lo < hi:
            mirrored = list(section)
            mirrored[axis] = slice(lo, hi)
            dest = [slice(None)] * 3
            dest[axis] = slice(reflected_stop - hi, reflected_stop - lo)
            for dst, src in ((11, 1), (12, 3)):
                reference = np.flip(self.image[(src, *mirrored)], axis=axis)
                visible = (image[(src, *dest)] != 0) & (reference != 0)
                result[(dst, *dest)] = np.where(visible, image[(src, *dest)] - reference, 0.)
        return result


def signed_fields(coarse, region):
    """Interleave add/delete probabilities for each nested region."""
    result = np.zeros((len(SIGNED_HEADS), *coarse.shape), dtype=np.float32)
    for head, score in enumerate(region):
        foreground = coarse > head
        result[2 * head] = np.where(foreground, 0., score)
        result[2 * head + 1] = np.where(foreground, 1. - score, 0.)
    return result


def _components(mask):
    labels, n = ndimage.label(mask)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    valid = np.flatnonzero(sizes[1:] >= 6) + 1
    if not len(valid):
        return [], []
    windows = ndimage.find_objects(labels)
    order = valid[np.argsort(-sizes[valid], kind="stable")[:16]]
    centers = []
    for component in order:
        section = windows[component - 1]
        points = np.argwhere(labels[section] == component)
        center = points[np.argmin(np.square(points - points.mean(axis=0)).sum(axis=1))]
        centers.append(center + [sl.start for sl in section])
    weights = np.sqrt(sizes[order])
    return centers, weights / weights.sum()


def augment_prior(x, truth, coarse, rng):
    """Hide the priors or replace a coherent foreground block with a plausible lower label."""
    if rng.random() < PRIOR_DROPOUT:
        x[4:11] = 0
        return coarse
    if rng.random() >= ELLIPSOID_PROBABILITY:
        return coarse
    foreground = np.argwhere(truth > 0)
    if not len(foreground):
        return coarse
    center = foreground[rng.integers(len(foreground))]
    radius = rng.integers(5, 14, size=3)
    lower = int(rng.integers(truth[tuple(center)]))
    grid = np.ogrid[tuple(slice(0, size) for size in truth.shape)]
    ellipsoid = sum(((axis - coord) / scale) ** 2 for axis, coord, scale in zip(grid, center, radius)) <= 1.
    erased = ellipsoid & (truth > lower)
    coarse = coarse.copy()
    coarse[erased] = lower
    x[4 + lower:7, erased] *= rng.uniform(0., .02)
    x[7:11, erased] = 0
    x[7 + lower, erased] = 1
    return coarse


class ErrorPatches(Dataset):
    def __init__(self, project, archive, case_limit, patch, steps, seed, prepare_workers):
        deployment = project / "manifests/train320.deployment.json"
        self.checkpoint = read_json(deployment)["initial_checkpoint"]
        train = {row["case_id"]: row for row in split_manifest(project, "train")}
        truth = {row["case_id"]: row["gt"] for row in split_manifest(project, "train", truth=True)}
        if case_limit > len(train):
            raise ValueError("Training limit exceeds the full-modality train320 archive")
        self.patients = np.random.default_rng(seed).permutation(sorted(train))[:case_limit or None].tolist()
        self.patch, self.steps, self.seed = patch, steps, seed
        self.cases = []

        def prepare(patient):
            return self.prepare_case(archive, train[patient], truth[patient])

        with ThreadPoolExecutor(max_workers=prepare_workers) as workers:
            for item in workers.map(prepare, self.patients):
                self.cases.append(item)
                if len(self.cases) % 8 == 0 or len(self.cases) == len(self.patients):
                    print(f"Prepared error-heatmap train windows {len(self.cases)}/{len(self.patients)}", flush=True)

    def prepare_case(self, archive, row, gt):
        patient = row["case_id"]
        path = archive / f"{patient}.json"
        record = read_json(path)
        binding = record["binding"]
        if (record["gt_used"] is not False or row["availability"] != [1, 1, 1, 1]
                or binding["row"] != {**row, "mask_code": 15} or binding["mirroring"] is not True
                or binding["probabilities_exported"] is not True):
            raise ValueError(f"{patient}: expected original train320 four-modality probability cache")
        probability = {**record["probabilities"], "path": str(path.with_suffix(".npz"))}
        pair = Pair(patient, 15, row["modalities"], row["prediction"], probability, binding["model"])
        mri, coarse, reference, prior = case_inputs(row, pair, self.checkpoint)
        target, target_grid = load_mask(gt)
        same_grid(target_grid, reference)
        mri = D.zscore_mri(mri, row["availability"])
        box = D.support_box(mri, prior[0], coarse)
        channels = (slice(None), *box)
        image = mri[channels].astype(np.float16)
        prior = prior[channels].astype(np.float16)
        native_shape = coarse.shape
        coarse, target = coarse[box].copy(), target[box].copy()
        origin = tuple(axis.start for axis in box)
        window = Window(image, prior, coarse, origin, native_shape, left_right_axis(reference.affine))
        error_centers = []
        for head in range(len(HEADS)):
            present, correct = coarse > head, target > head
            error_centers.extend((_components(~present & correct), _components(present & ~correct)))
        ordinary = np.argwhere((image[:, ::8, ::8, ::8] != 0).any(axis=0)) * 8
        return window, target, error_centers, ordinary

    def __len__(self):
        return self.steps

    def __getitem__(self, item):
        rng = np.random.default_rng((self.seed, item))
        window, target, errors, ordinary = self.cases[item % len(self.cases)]
        preferred = (item + item // len(self.cases)) % len(SIGNED_HEADS)
        valid = [h for h, (coords, _) in enumerate(errors) if len(coords)]
        if valid and rng.random() < 0.8:
            slot = preferred if preferred in valid else int(rng.choice(valid))
            coords, weights = errors[slot]
            center = coords[rng.choice(len(coords), p=weights)] + rng.integers(-6, 7, size=3)
        elif len(ordinary):
            center = ordinary[rng.integers(len(ordinary))]
        else:
            center = np.asarray(target.shape) // 2
        low = np.clip(center - self.patch // 2, 0, np.maximum(np.asarray(target.shape) - self.patch, 0))
        section = tuple(slice(int(a), min(int(a + self.patch), b)) for a, b in zip(low, target.shape))
        x = window.inputs(section)
        truth, coarse = target[section], window.coarse[section]
        valid_voxels = (x[:4] != 0).any(axis=0) | (coarse > 0) | (truth > 0)
        coarse = augment_prior(x, truth, coarse, rng)
        padding = [(0, self.patch - d) for d in truth.shape]
        return (np.pad(x, [(0, 0), *padding]), np.pad(truth, padding),
                np.pad(coarse, padding), np.pad(valid_voxels, padding))


def training_loss(logits, target, coarse, valid):
    logits = logits.float()
    error = target != coarse
    weight = valid.float() * (1.0 + 12.0 * error)
    ce = F.cross_entropy(logits, target.long(), reduction="none")
    atomic = ((1. - torch.exp(-ce)) * ce * weight).sum() / weight.sum().clamp_min(1.)
    probabilities = regions_from_softmax_t(logits.softmax(1))
    heads = torch.arange(3, device=logits.device)[None, :, None, None, None]
    foreground = coarse[:, None] > heads
    changed = foreground != (target[:, None] > heads)
    correct_confidence = torch.where(target[:, None] > heads, probabilities, 1. - probabilities)
    signed_weight = valid[:, None].float() * (1.0 + 16.0 * changed)
    signed = (-(1. - correct_confidence).square() * correct_confidence.clamp_min(1e-6).log() * signed_weight).sum()
    return atomic + 0.5 * signed / signed_weight.sum().clamp_min(1.)


class ErrorModel:
    def __init__(self, model, metadata, device):
        self.model, self.metadata, self.device = model, metadata, torch.device(device)

    @torch.inference_mode()
    def predict(self, current, baseline_probability, mri, affine):
        """Return six native signed fields. MRI support bounds the search, including remote lesions."""
        current, p, mri = map(np.asarray, (current, baseline_probability, mri))
        if (current.ndim != 3 or current.dtype.kind not in "ui" or not current.size
                or current.min() < 0 or current.max() > 3 or p.shape != (3, *current.shape)
                or mri.shape != (4, *current.shape) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1
                or not np.isfinite(mri).all()):
            raise ValueError("Expected finite native MRI[4], Legacy probability[3], and integer coarse labels")
        region_box = D.support_box(mri, p[0], current)
        axis = left_right_axis(affine)
        normalized = D.zscore_mri(mri, (True,) * 4)
        sel = (slice(None), *region_box)
        coarse = current[region_box]
        native = Window(normalized[sel], p[sel], coarse, tuple(sl.start for sl in region_box), current.shape, axis)
        dims = coarse.shape
        patch = self.metadata["patch"]
        features = native.inputs(tuple(slice(0, d) for d in dims))
        extra = [(0, max(0, patch - d)) for d in dims]
        source = torch.from_numpy(np.pad(features, [(0, 0), *extra])).to(self.device)
        shape = source.shape[1:]
        total = torch.zeros((4, *shape), device=self.device)
        weights = torch.zeros(shape, device=self.device)
        kernel = gaussian_weight(patch, device=self.device)
        starts = [sorted({*range(0, d - patch + 1, self.metadata["stride"]), d - patch}) for d in shape]
        for origin in product(*starts):
            box = tuple(slice(x, x + patch) for x in origin)
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda", dtype=torch.float16):
                logits = self.model(source[(slice(None), *box)][None])[0]
            total[(slice(None), *box)] += logits.float() * kernel
            weights[box] += kernel
        crop = tuple(slice(0, d) for d in dims)
        logits = total[(slice(None), *crop)] / weights[crop]
        region = regions_from_softmax_t(logits.softmax(0)[None])[0].cpu().numpy()
        support = (mri[sel] != 0).any(axis=0) | (coarse > 0) | (p[0][region_box] >= 0.05)
        result = np.zeros((6, *current.shape), dtype=np.float32)
        result[sel] = signed_fields(coarse, region) * support[None]
        return result


def load_error_model(path, checkpoint=None, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    metadata = state["metadata"]
    if metadata["schema"] != SCHEMA or metadata["signed_heads"] != list(SIGNED_HEADS) or not metadata["training_patients"]:
        raise ValueError("Invalid signed-error heatmap checkpoint")
    if checkpoint is not None and metadata["checkpoint_best"]["sha256"] != checkpoint["sha256"]:
        raise ValueError("Error model training used a different checkpoint_best")
    model = ErrorNet().to(device)
    model.load_state_dict(state["state_dict"], strict=True)
    return ErrorModel(model.eval().requires_grad_(False), metadata, device)


def fit(args):
    started = monotonic()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    archive = args.training_probabilities or args.project / TRAIN_PROBABILITIES
    dataset = ErrorPatches(args.project, archive, args.case_limit, args.patch, args.steps, args.seed,
                           args.prepare_workers)
    loader = DataLoader(dataset, batch_size=1, num_workers=0, pin_memory=device.type == "cuda")
    model = ErrorNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for step, batch in enumerate(loader, 1):
        image, target, coarse, valid = (x.to(device, non_blocking=True) for x in batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
            logits = model(image)
        objective = training_loss(logits, target, coarse, valid)
        if not torch.isfinite(objective):
            raise RuntimeError("Non-finite signed-error training loss")
        scaler.scale(objective).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        scaler.step(optimizer)
        scaler.update()
        if step % 16 == 0 or step == args.steps:
            print(f"Error heatmap {step}/{args.steps}, loss={float(objective.detach()):.5f}", flush=True)
    metadata = {"schema": SCHEMA, "patch": args.patch, "stride": args.patch * 3 // 4,
                "signed_heads": list(SIGNED_HEADS), "checkpoint_best": dataset.checkpoint,
                "training_patients": dataset.patients, "training_manifest": file_identity(args.project / "manifests/train320.json"),
                "training_probabilities": str(archive), "training_coarse": "canonical train320 mask15",
                "source": file_identity(__file__), "mask_code": 15, "steps": args.steps, "seed": args.seed,
                "augmentation": {"prior_coarse_dropout": PRIOR_DROPOUT,
                                 "ellipsoid_given_no_dropout": ELLIPSOID_PROBABILITY, "radii_voxels": [5, 13]},
                "validation_gt_used": False, "fit_seconds": monotonic() - started}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_save({"state_dict": model.state_dict(), "metadata": metadata}, args.output)
    return metadata


def diagnose(args):
    from sklearn.metrics import average_precision_score

    validation = {row["case_id"]: row for row in split_manifest(args.project, "validation")}
    truth = {row["case_id"]: row["gt"] for row in split_manifest(args.project, "validation", truth=True)}
    checkpoint = read_json(args.project / "manifests/val80.deployment.json")["initial_checkpoint"]
    model = load_error_model(args.model, checkpoint, args.device)
    cases = sorted(validation)
    Random(args.seed).shuffle(cases)
    if set(cases) & set(model.metadata["training_patients"]):
        raise ValueError("Training and held-out validation patients overlap")
    pairs = catalog(args.project, "validation", codes=(15,))
    records = []
    for index, patient in enumerate(cases, 1):
        pair, = pairs[patient]
        mri, coarse, reference, probabilities = case_inputs(validation[patient], pair, checkpoint)
        tick = monotonic()
        scores = model.predict(coarse, probabilities, mri, reference.affine)
        elapsed = monotonic() - tick
        residual = residual_probability(ARCHIVED_R3D, "validation", pair, probabilities)
        target, t_ref = load_mask(truth[patient]); same_grid(t_ref, reference)
        support = (mri != 0).any(0) | (coarse > 0) | (probabilities[0] >= 0.05)
        rng = np.random.default_rng((args.seed, index))
        for j, label in enumerate(SIGNED_HEADS):
            head, remove = j // 2, bool(j % 2)
            legal = support & ((coarse > head) == remove)
            indices = np.flatnonzero(legal)
            observed = (target.ravel()[indices] > head) != remove
            a = scores[j].ravel()[indices]
            b = probabilities[head].ravel()[indices]
            r = residual[head].ravel()[indices]
            b = 1. - b if remove else b
            r = 1. - r if remove else r
            cap = min(256, len(indices))
            if not cap:
                continue
            candidates = (a, b, r)
            top = [np.argpartition(field, -cap)[-cap:] for field in candidates]
            sample = rng.choice(len(indices), size=min(40000, len(indices)), replace=False)
            y = observed[sample]
            aps = [float(average_precision_score(y, field[sample])) if y.any() and not y.all() else None
                   for field in candidates]
            thresholds = {}
            for cutoff in (0.05, 0.10, 0.20, 0.30, 0.50):
                proposed = a >= cutoff
                thresholds[str(cutoff)] = [int(proposed.sum()), int((proposed & observed).sum())]
            true_quantiles = np.quantile(a[observed], [.25, .5, .75, .9]).tolist() if observed.any() else None
            false_scores = a[sample][~y]
            false_quantiles = np.quantile(false_scores, [.25, .5, .75, .9]).tolist() if len(false_scores) else None
            records.append({"case_id": patient, "direction": label, "truth_errors": int(observed.sum()),
                            "top_k": cap, "error_model_precision": float(observed[top[0]].mean()),
                            "legacy_precision": float(observed[top[1]].mean()), "r3d_precision": float(observed[top[2]].mean()),
                            "error_model_ap": aps[0], "legacy_ap": aps[1], "r3d_ap": aps[2],
                            "error_model_true_quantiles": true_quantiles, "error_model_false_quantiles_sampled": false_quantiles,
                            "thresholds": thresholds, "prediction_seconds": elapsed})
        print(f"Error heatmap validation {index}/{len(cases)} {patient}, {elapsed:.2f}s", flush=True)
    summary = {}
    for label in SIGNED_HEADS:
        group = [row for row in records if row["direction"] == label]
        if group:
            summary[label] = {key: float(np.mean(values)) if (values := [r[key] for r in group if r[key] is not None]) else None
                              for key in ("error_model_precision", "legacy_precision", "r3d_precision",
                                          "error_model_ap", "legacy_ap", "r3d_ap")}
    write_json(args.output, {"schema": SCHEMA, "scope": "Held-out mask15 validation with frozen checkpoint_best",
                            "diagnostics": {"threshold_entries": ["eligible voxels above threshold", "true errors included"],
                                            "quantile_levels": [.25, .5, .75, .9], "ap_sample_limit_per_case": 40000},
                            "model": file_identity(args.model), "patients": cases, "summary": summary, "records": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    validation = commands.add_parser("diagnose")
    for stage in (train, validation):
        stage.add_argument("--project", type=Path, default=PROJECT)
        stage.add_argument("--output", type=Path, required=True)
        stage.add_argument("--case-limit", type=int, default=0 if stage is train else 80)
        stage.add_argument("--device", default="cpu")
        stage.add_argument("--seed", type=int, default=SEED)
    train.add_argument("--training-probabilities", type=Path)
    train.add_argument("--prepare-workers", type=int, default=6)
    train.add_argument("--patch", type=int, default=48)
    train.add_argument("--steps", type=int, default=4096)
    validation.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if (args.case_limit < 0 or args.seed < 0
            or (args.command == "fit" and (args.patch < 8 or args.steps < 1 or args.prepare_workers < 1))
            or (args.command == "diagnose" and args.case_limit != 80)):
        parser.error("Invalid patient, patch, or iteration budget")
    {"fit": fit, "diagnose": diagnose}[args.command](args)


if __name__ == "__main__":
    main()
