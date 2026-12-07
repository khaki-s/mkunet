"""Learn MRI evidence for ambiguous additions from train320 patients."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import nibabel as nib
import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from ...common import file_identity, load_case, read_json, same_grid
from ..dataset import HEADS, MODALITIES, PROJECT, catalog, load_mask, load_probability, split_manifest

SCHEMA = "brats_ambiguous_addition_localizer_v1"
SEED = 20261204
CHECKPOINT_KEY = "fold_0/checkpoint_best.pth"
FEATURE_NAMES = (*[f"prior_{head}" for head in HEADS], "distance_to_current_head",
                 *[f"normalized_{name}" for name in MODALITIES],
                 *[f"difference_from_current_head_{name}" for name in MODALITIES],
                 "mirrored_difference_FLAIR", "mirrored_difference_T1ce")


class CaseFeatures:
    def __init__(self, current, probabilities, mri, affine):
        current, probabilities, mri = map(np.asarray, (current, probabilities, mri))
        if (current.ndim != 3 or current.dtype.kind not in "ui" or current.size == 0
                or current.max() > len(HEADS) or current.min() < 0
                or probabilities.shape != (len(HEADS), *current.shape)
                or mri.shape != (len(MODALITIES), *current.shape)
                or not np.isfinite(probabilities).all() or probabilities.min() < 0 or probabilities.max() > 1
                or not np.isfinite(mri).all()):
            raise ValueError("Expected aligned native integer labels, three probabilities, and four MRI channels")
        affine = np.asarray(affine)
        if affine.shape != (4, 4) or not np.isfinite(affine).all():
            raise ValueError("Expected a finite native voxel-to-world affine")
        axes = nib.aff2axcodes(affine)
        if None in axes or not any(direction in ("L", "R") for direction in axes):
            raise ValueError("Expected a native left-right axis for contralateral MRI features")
        self.lr = next(axis for axis, direction in enumerate(axes) if direction in ("L", "R"))
        self.current, self.probabilities, self.mri = current, probabilities, mri
        self.shape = current.shape
        self.brain = np.any(mri != 0, axis=0)
        coarse = mri[:, ::2, ::2, ::2]
        percentiles = np.asarray([np.percentile(channel[channel != 0], (10, 50, 90))
                                  if np.any(channel) else (0., 0., 1.) for channel in coarse])
        self.center = percentiles[:, 1]
        self.scale = np.maximum((percentiles[:, 2] - percentiles[:, 0]) * 0.5, 1e-5)

    def eligible(self, head):
        region = self.current > head
        if not region.any():
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float32)
        distance = ndimage.distance_transform_cdt(~region, metric="taxicab")
        probability = self.probabilities[head]
        band = ((self.current == head) & self.brain & (distance <= 6)
                & (probability >= 0.20) & (probability < 0.55))
        indices = np.flatnonzero(band)
        return indices, distance.ravel()[indices].astype(np.float32)

    def vectors(self, head, indices, distance):
        coords = np.unravel_index(indices, self.shape)
        mirrored = list(coords)
        mirrored[self.lr] = self.shape[self.lr] - 1 - mirrored[self.lr]
        image = self.mri[(slice(None), *coords)]
        reference = self.mri[(slice(None), *mirrored)]
        contrast = np.clip((image - self.center[:, None]) / self.scale[:, None], -8., 8.)
        region = self.current[::2, ::2, ::2] > head
        region_images = self.mri[:, ::2, ::2, ::2][:, region]
        median = np.median(region_images, axis=1) if region_images.size else self.center
        region_distance = np.clip((image - median[:, None]) / self.scale[:, None], -8., 8.)
        asymmetry = np.clip((image - reference) / self.scale[:, None], -8., 8.)
        asymmetry[reference == 0] = 0
        return np.column_stack((self.probabilities[(slice(None), *coords)].T,
                                distance, contrast.T, region_distance.T, asymmetry[[3, 1]].T)).astype(np.float32)


@dataclass(frozen=True)
class Localizer:
    models: tuple
    metadata: dict

    def predict(self, current, baseline_probability, mri, affine):
        """Return a native [WT,TC,ET] field using MRI evidence inside the addition band."""
        case = CaseFeatures(current, baseline_probability, mri, affine)
        output = np.array(baseline_probability, dtype=np.float32, order="C", copy=True)
        with threadpool_limits(limits=2):
            for head, model in enumerate(self.models):
                indices, distance = case.eligible(head)
                if len(indices):
                    features = case.vectors(head, indices, distance)
                    output[head].ravel()[indices] = model.predict_proba(features)[:, 1]
        return output


def load_localizer(path, checkpoint=None):
    """Load a locally trained ranker with optional Legacy checkpoint parity."""
    data = joblib.load(path)
    metadata, models = data["metadata"], data["models"]
    if (metadata.get("schema") != SCHEMA or tuple(metadata["features"]) != FEATURE_NAMES
            or len(models) != len(HEADS) or not metadata["training_patients"]
            or any(not isinstance(model, HistGradientBoostingClassifier)
                   or model.n_features_in_ != len(FEATURE_NAMES) for model in models)):
        raise ValueError("Invalid ambiguous-addition localizer artifact")
    if checkpoint is not None and metadata["checkpoint_best"]["sha256"] != checkpoint["sha256"]:
        raise ValueError("Localizer was fitted with another Legacy checkpoint_best")
    return Localizer(tuple(models), metadata)


def fit_localizer(project, output, *, case_limit=0, samples_per_head=512, seed=SEED):
    """Fit the ranker using only train320 labels and existing code15 exports."""
    project, output = Path(project), Path(output)
    if case_limit < 0 or samples_per_head < 1 or seed < 0:
        raise ValueError("Invalid training patient budget, voxel budget or seed")
    checkpoint = read_json(project / "manifests/val80.deployment.json")["initial_checkpoint"]
    pairs = catalog(project, "train", codes=(15,))
    deployment = {row["case_id"]: row for row in split_manifest(project, "train")}
    truth = {row["case_id"]: row["gt"] for row in split_manifest(project, "train", truth=True)}
    rng = np.random.default_rng(seed)
    if case_limit > len(pairs):
        raise ValueError(f"Requested {case_limit} of {len(pairs)} train320 code15 exports")
    patients = rng.permutation(sorted(pairs))[:case_limit or None].tolist()
    features, targets = [[] for _ in HEADS], [[] for _ in HEADS]
    for patient_index, patient in enumerate(patients, 1):
        pair, = pairs[patient]
        if patient not in truth or pair.baseline_model[CHECKPOINT_KEY]["sha256"] != checkpoint["sha256"]:
            raise ValueError(f"{patient}: training export differs from the canonical checkpoint_best")
        row = {**deployment[patient], "prediction": pair.mask}
        mri, current, reference = load_case(row)
        target, target_reference = load_mask(truth[patient])
        same_grid(reference, target_reference)
        case = CaseFeatures(current, load_probability(pair, current.shape), mri, reference.affine)
        for head in range(len(HEADS)):
            indices, distance = case.eligible(head)
            if len(indices) > samples_per_head:
                keep = rng.choice(len(indices), size=samples_per_head, replace=False)
                indices, distance = indices[keep], distance[keep]
            if len(indices):
                features[head].append(case.vectors(head, indices, distance))
                targets[head].append(target.ravel()[indices] > head)
        if patient_index % 8 == 0 or patient_index == len(patients):
            print(f"Localizer train inputs {patient_index}/{len(patients)}", flush=True)

    models, counts = [], {}
    with threadpool_limits(limits=2):
        for name, x, y in zip(HEADS, features, targets):
            values = np.concatenate(y) if y else np.empty(0, dtype=bool)
            if not values.any() or values.all():
                raise ValueError(f"Insufficient positive and negative voxels for {name}")
            estimator = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=12,
                                                        l2_regularization=1., early_stopping=False,
                                                        random_state=seed)
            models.append(estimator.fit(np.concatenate(x), values))
            counts[name] = {"voxels": len(values), "positive": int(values.sum()), "patients": len(y)}
    metadata = {"schema": SCHEMA, "features": FEATURE_NAMES, "checkpoint_best": checkpoint,
                "training_split": "train320", "training_manifest": file_identity(project / "manifests/train320.json"),
                "training_patients": patients, "code": file_identity(__file__), "mask_code": 15,
                "samples_per_head_patient": samples_per_head, "seed": seed, "counts": counts}
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        joblib.dump({"models": tuple(models), "metadata": metadata}, path)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-limit", type=int, default=0)
    parser.add_argument("--samples-per-head", type=int, default=512)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    result = fit_localizer(args.project, args.output, case_limit=args.case_limit,
                           samples_per_head=args.samples_per_head, seed=args.seed)
    print(f"Saved candidate localizer from {len(result['training_patients'])} patients to {args.output}", flush=True)


if __name__ == "__main__":
    main()
