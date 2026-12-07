"""Calibrate the utility of GT-free nnInteractive responses on development patients."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import groupby

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


HEADS = ("WT", "TC", "ET")
SCHEMA = "brats_interactive_response_utility_v1"
NOOP_THRESHOLDS_PP = (None, 1.0, 0.5, 0.25, 0.1, 0.05, 0.025, 0.0)
RIDGE_ALPHA = 10.0
CHANGE_EPS = 1e-8
REGION_FEATURES = (
    "base_log_voxels", "add_log_voxels", "delete_log_voxels", "add_log_ratio_to_base",
    "delete_log_ratio_to_base", "legacy_add_mean_support", "legacy_delete_mean_support",
    "legacy_add_majority_support", "legacy_delete_majority_support", "r3d_add_mean_support",
    "r3d_delete_mean_support", "r3d_add_majority_support", "r3d_delete_majority_support",
)
RESPONSE_FEATURES = (
    "edit_log_voxels", "edit_volume_fraction", "r3d_available",
    *(f"{head.lower()}_{feature}" for head in HEADS for feature in REGION_FEATURES),
)


def _labels(array, name, shape=None):
    array = np.asarray(array)
    if array.ndim != 3 or not array.size or (shape is not None and array.shape != shape):
        raise ValueError(f"{name} must be a nonempty 3D volume on the same grid as the current mask")
    if not np.issubdtype(array.dtype, np.integer) or array.min() < 0 or array.max() > 3:
        raise ValueError(f"{name} must use integer BraTS labels 0 through 3")
    return array.astype(np.uint8, copy=False)


def _response_support(scores, added, removed):
    add_scores = scores[added]
    delete_scores = 1.0 - scores[removed]
    return (
        float(add_scores.mean()) if add_scores.size else 0.5,
        float(delete_scores.mean()) if delete_scores.size else 0.5,
        float(np.mean(add_scores >= 0.5)) if add_scores.size else 0.5,
        float(np.mean(delete_scores >= 0.5)) if delete_scores.size else 0.5,
    )


def _edited_scores(probability, changed, name):
    probability = np.asarray(probability)
    if probability.shape != (len(HEADS), *changed.shape):
        raise ValueError(f"{name} must contain native-grid WT, TC and ET probabilities")
    edited = np.asarray(probability[:, changed], dtype=np.float32)
    if not np.isfinite(edited).all() or (edited.size and not 0.0 <= edited.min() <= edited.max() <= 1.0):
        raise ValueError(f"{name} has invalid probabilities at edited voxels")
    return edited


def response_features(current, candidate, legacy_probability, r3d_probability=None):
    """Measure actual response edits and their support from available scores, without GT."""
    current = _labels(current, "Current mask")
    candidate = _labels(candidate, "Candidate mask", current.shape)
    if legacy_probability is None:
        raise ValueError("Legacy probabilities are required for response features")
    changed = current != candidate
    base = current[changed]
    new = candidate[changed]
    legacy = _edited_scores(legacy_probability, changed, "Legacy")
    r3d = _edited_scores(r3d_probability, changed, "R3D") if r3d_probability is not None else None
    base_counts = np.bincount(current.ravel(), minlength=4)
    features = [np.log1p(base.size), base.size / current.size, float(r3d_probability is not None)]
    for h in range(len(HEADS)):
        old_region, new_region = base > h, new > h
        added, removed = new_region & ~old_region, old_region & ~new_region
        size = int(base_counts[h + 1:].sum())
        n_add, n_remove = np.count_nonzero(added), np.count_nonzero(removed)
        r3d_support = _response_support(r3d[h], added, removed) if r3d is not None else (0.5,) * 4
        features.extend((
            np.log1p(size), np.log1p(n_add), np.log1p(n_remove),
            np.log1p(n_add / max(size, 1)), np.log1p(n_remove / max(size, 1)),
            *_response_support(legacy[h], added, removed),
            *r3d_support,
        ))
    return np.asarray(features, dtype=np.float32)


def _confusion(truth, prediction):
    return np.bincount((4 * truth + prediction).ravel(), minlength=16).reshape(4, 4)


def _dice_from_confusion(confusion):
    values = []
    for h in range(1, len(HEADS) + 1):
        total = int(confusion[h:, :].sum() + confusion[:, h:].sum())
        values.append(200.0 * confusion[h:, h:].sum() / total if total else 100.0)
    return np.asarray(values, dtype=np.float64)


def paired_delta_dice(current, candidate, truth):
    """Return native-grid paired WT, TC, ET Dice gains in pp for labeled collection only."""
    current = _labels(current, "Current mask")
    candidate = _labels(candidate, "Candidate mask", current.shape)
    truth = _labels(truth, "GT", current.shape)
    changed = current != candidate
    if not changed.any():
        return np.zeros(len(HEADS), dtype=np.float64)
    before = _confusion(truth, current)
    edited_truth = truth[changed]
    after = before - _confusion(edited_truth, current[changed]) + _confusion(edited_truth, candidate[changed])
    return _dice_from_confusion(after) - _dice_from_confusion(before)


@dataclass(frozen=True)
class UtilityPolicy:
    coefficients: np.ndarray
    intercept: float
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    threshold_pp: float | None

    def predict(self, features):
        """Predict the expected macro Dice gain in pp for one response or a batch."""
        values = np.asarray(features, dtype=np.float64)
        if values.ndim not in (1, 2) or values.shape[-1] != self.coefficients.size or not np.isfinite(values).all():
            raise ValueError("Response features do not match the calibrated policy")
        prediction = ((values - self.feature_mean) / self.feature_scale) @ self.coefficients + self.intercept
        return float(prediction) if values.ndim == 1 else prediction

    def choose(self, features):
        """Choose the top response or the no-op, with stable first-candidate tie-breaking."""
        if not len(features):
            return None, 0.0
        gains = np.atleast_1d(self.predict(features))
        index = int(np.argmax(gains))
        gain = float(gains[index])
        return (index if self.threshold_pp is not None and gain > self.threshold_pp else None), gain

    def to_json(self):
        return {"schema": SCHEMA, "coefficients": self.coefficients.tolist(), "intercept": self.intercept,
                "feature_mean": self.feature_mean.tolist(), "feature_scale": self.feature_scale.tolist(),
                "threshold_pp": self.threshold_pp}

    @classmethod
    def from_json(cls, data):
        if data.get("schema") != SCHEMA:
            raise ValueError("Unknown nnInteractive utility policy schema")
        coefs, mean, scale = (np.asarray(data[key], dtype=np.float64)
                              for key in ("coefficients", "feature_mean", "feature_scale"))
        intercept, threshold = float(data["intercept"]), data["threshold_pp"]
        if (coefs.ndim != 1 or not coefs.size or mean.shape != coefs.shape or scale.shape != coefs.shape
                or not all(np.isfinite(value).all() for value in (coefs, mean, scale)) or np.any(scale <= 0)
                or not np.isfinite(intercept) or (threshold is not None and not 0.0 <= threshold < np.inf)):
            raise ValueError("Invalid nnInteractive utility policy parameters")
        return cls(coefs, intercept, mean, scale, threshold)


def _folds(patients, folds, seed):
    ids = np.unique(patients)
    for fit, held in KFold(min(folds, len(ids)), shuffle=True, random_state=seed).split(ids):
        yield np.flatnonzero(np.isin(patients, ids[fit])), np.flatnonzero(np.isin(patients, ids[held]))


def _state_groups(patients, states):
    order = sorted(range(len(patients)), key=lambda idx: (patients[idx], states[idx]))
    for (patient, _), group in groupby(order, key=lambda idx: (patients[idx], states[idx])):
        yield patient, np.fromiter(group, dtype=np.intp)


def _fit_model(features, target, patients, states, threshold_pp=0.05):
    groups = list(_state_groups(patients, states))
    counts = Counter(patient for patient, _ in groups)
    weights = np.empty(len(features), dtype=np.float64)
    for patient, indices in groups:
        weights[indices] = 1.0 / (counts[patient] * len(indices))
    weights /= weights.mean()
    center = np.average(features, axis=0, weights=weights)
    deviations = features - center
    scale = np.sqrt(np.average(deviations ** 2, axis=0, weights=weights))
    scale[scale < 1e-8] = 1.0
    ridge = Ridge(alpha=RIDGE_ALPHA).fit(deviations / scale, target, sample_weight=weights)
    return UtilityPolicy(ridge.coef_, float(ridge.intercept_), center, scale, threshold_pp)


def _decisions(predictions, deltas, patients, states, threshold):
    gains = {patient: [] for patient in np.unique(patients)}
    actions = 0
    for patient, indices in _state_groups(patients, states):
        best = indices[np.argmax(predictions[indices])]
        take = threshold is not None and predictions[best] > threshold
        gains[patient].append(deltas[best] if take else np.zeros(len(HEADS)))
        actions += int(take)
    return {str(patient): np.mean(rows, axis=0) for patient, rows in gains.items()}, actions


def _choose_threshold(predictions, deltas, patients, states):
    def mean_utility(threshold):
        gains, _ = _decisions(predictions, deltas, patients, states, threshold)
        return float(np.mean(list(gains.values())))

    return max(NOOP_THRESHOLDS_PP, key=mean_utility)


def _cross_predictions(features, target, patients, states, folds, seed):
    scores = np.empty(len(features), dtype=np.float64)
    for fit, held in _folds(patients, folds, seed):
        model = _fit_model(features[fit], target[fit], patients[fit], states[fit])
        scores[held] = model.predict(features[held])
    return scores


def fit_policy(records, *, folds=5, seed=20261204):
    """Fit development records and return policy plus patient-held offline diagnostics.

    Each record has case_id, features and its exact three-region delta_pp.
    Candidates competing from the same starting mask share state_id. The
    threshold applied to an outer fold comes from inner patient-held fits.
    """
    rows = list(records)
    if not rows or folds < 2:
        raise ValueError("Utility calibration requires records and at least two folds")
    features = np.asarray([row["features"] for row in rows], dtype=np.float64)
    deltas = np.asarray([row["delta_pp"] for row in rows], dtype=np.float64)
    patients = np.asarray([str(row["case_id"]) for row in rows])
    states = np.asarray([str(row.get("state_id", "0")) for row in rows])
    if (features.ndim != 2 or not features.shape[1] or not np.isfinite(features).all()
            or deltas.shape != (len(rows), len(HEADS)) or not np.isfinite(deltas).all()
            or len(np.unique(patients)) < 2 or any(not patient for patient in patients)):
        raise ValueError("Need finite response features and regional gains from at least two patients")
    target = deltas.mean(axis=1)
    outer_scores = np.empty(len(rows), dtype=np.float64)
    offline_gains, heldout_policies, fold_policies = {}, {}, []
    chosen_actions = 0
    for fold, (fit, held) in enumerate(_folds(patients, folds, seed)):
        threshold = 0.05
        when_fit = patients[fit]
        if len(np.unique(when_fit)) >= 2:
            scores = _cross_predictions(features[fit], target[fit], when_fit, states[fit], folds, seed + fold + 1)
            threshold = _choose_threshold(scores, deltas[fit], when_fit, states[fit])
        model = _fit_model(features[fit], target[fit], when_fit, states[fit], threshold)
        outer_scores[held] = model.predict(features[held])
        gains, actions = _decisions(outer_scores[held], deltas[held], patients[held], states[held], threshold)
        offline_gains.update(gains)
        heldout_policies.update((patient, fold) for patient in gains)
        fold_policies.append(model.to_json())
        chosen_actions += actions
    threshold = _choose_threshold(outer_scores, deltas, patients, states)
    final = _fit_model(features, target, patients, states, threshold)
    gains = np.stack(list(offline_gains.values()))
    macro = gains.mean(axis=1)
    report = {
        "schema": SCHEMA, "patients": len(offline_gains), "candidates": len(rows),
        "states": len(set(zip(patients, states))), "heldout_policies": heldout_policies,
        "fold_policies": fold_policies, "ridge_alpha": RIDGE_ALPHA, "seed": seed,
        "threshold_pp": threshold, "oof_candidate_mae_pp": float(np.mean(np.abs(outer_scores - target))),
        "oof_offline_selection": {"mean_macro_gain_pp": float(macro.mean()),
                                  "mean_region_gains_pp": dict(zip(HEADS, gains.mean(axis=0).tolist())),
                                  "improved": int(np.count_nonzero(macro > CHANGE_EPS)),
                                  "worsened": int(np.count_nonzero(macro < -CHANGE_EPS)),
                                  "unchanged": int(np.count_nonzero(np.abs(macro) <= CHANGE_EPS)),
                                  "selected_actions": chosen_actions,
                                  "per_patient_region_gains_pp": {case_id: np.asarray(value).tolist()
                                                                  for case_id, value in offline_gains.items()}},
    }
    return final, report
