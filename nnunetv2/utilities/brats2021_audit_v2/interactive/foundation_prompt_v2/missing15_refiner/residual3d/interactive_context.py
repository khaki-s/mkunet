"""Independent MRI evidence for signed and cross-class correction candidates."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from ...common import file_identity, load_case, read_json, same_grid, write_json
from ..dataset import HEADS, PROJECT, catalog, load_mask, load_probability, split_manifest
from .interactive_localizer import CHECKPOINT_KEY, FEATURE_NAMES, SEED, CaseFeatures


SCHEMA = 'brats_interactive_mri_context_v1'
RIMS = (14, 5, 5)
FEATURES = (*FEATURE_NAMES, 'baseline_atomic_class', 'signed_distance_to_WT',
            'T1ce_minus_T1', 'local_T1ce', 'local_FLAIR', 'T1ce_local_difference',
            'FLAIR_local_difference')
MRI_FEATURES = ('normalized_T1', 'normalized_T1ce', 'normalized_T2', 'normalized_FLAIR',
                'mirrored_difference_FLAIR', 'mirrored_difference_T1ce', 'signed_distance_to_WT',
                'T1ce_minus_T1', 'local_T1ce', 'local_FLAIR', 'T1ce_local_difference',
                'FLAIR_local_difference')
PROFILES = {'legacy_context': FEATURES, 'mri_context': MRI_FEATURES}


class ContextFeatures:
    """Collect context only in tumour and nearby brain, independently of GT."""

    def __init__(self, current, probabilities, mri, affine):
        self.base = CaseFeatures(current, probabilities, mri, affine)
        self.current = self.base.current
        self.shape = np.asarray(self.current.shape)
        anchor = self.current > 0
        if not anchor.any():
            anchor = self.base.probabilities[0] >= .10
        extent, = ndimage.find_objects(anchor.astype(np.uint8), max_label=1)
        self.box = (tuple(slice(0, 0) for _ in self.shape) if extent is None else
                    tuple(slice(max(0, a.start - RIMS[0]), min(n, a.stop + RIMS[0]))
                          for a, n in zip(extent, self.shape)))
        self.origin = np.array([a.start for a in self.box])
        self.local = self.current[self.box]
        self.roi_brain = self.base.brain[self.box]
        self.wt_dist = self._signed_distance(anchor[self.box])

    @staticmethod
    def _signed_distance(region):
        if not region.any():
            return np.full(region.shape, 32, dtype=np.int16)
        if region.all():
            return np.full(region.shape, -32, dtype=np.int16)
        outside = ndimage.distance_transform_cdt(~region, metric='taxicab')
        inside = ndimage.distance_transform_cdt(region, metric='taxicab')
        return np.clip(outside - inside, -32, 32).astype(np.int16)

    def eligible(self, head):
        where = np.nonzero((self.wt_dist <= RIMS[head]) & self.roi_brain)
        distance = self.wt_dist if head == 0 else self._signed_distance(self.local > head)
        return np.ravel_multi_index(tuple(x + a for x, a in zip(where, self.origin)), self.shape), \
            distance[where], self.wt_dist[where]

    def vectors(self, head, indices, distance, wt_distance):
        base = self.base.vectors(head, indices, distance)
        coords = np.asarray(np.unravel_index(indices, self.shape))
        modalities = (1, 3)  # T1ce and FLAIR neighbourhoods
        local = np.zeros((len(modalities), len(indices)), dtype=np.float32)
        samples = np.zeros_like(local)
        for axis in range(3):
            for offset in (-2, 2):
                near = coords.copy()
                near[axis] = np.clip(near[axis] + offset, 0, self.shape[axis] - 1)
                values = self.base.mri[(np.asarray(modalities)[:, None], *near)]
                local += values
                samples += values != 0
        center = self.base.center[list(modalities), None]
        scale = self.base.scale[list(modalities), None]
        means = np.divide(local, samples, out=np.broadcast_to(center, local.shape).copy(), where=samples > 0)
        normalized = np.clip((means - center) / scale, -8., 8.)
        return np.column_stack((base, self.current.ravel()[indices], wt_distance,
                                base[:, 5] - base[:, 4], normalized.T,
                                (base[:, [5, 7]] - normalized.T))).astype(np.float32)


def stratified_indices(current, probability, indices, budget, rng):
    """Allocate samples by predicted class and confidence, before seeing GT."""
    if len(indices) <= budget:
        return np.arange(len(indices))
    bands = np.digitize(probability.ravel()[indices], [.15, .35, .65, .85])
    strata = current.ravel()[indices] * 5 + bands
    groups = np.unique(strata)
    chosen = []
    quota = max(1, budget // len(groups))
    for group in groups:
        group_rows = np.flatnonzero(strata == group)
        chosen.append(rng.choice(group_rows, min(quota, len(group_rows)), replace=False))
    rows = np.concatenate(chosen)
    if len(rows) < budget:
        available = np.ones(len(indices), dtype=bool)
        available[rows] = False
        rows = np.concatenate((rows, rng.choice(np.flatnonzero(available), budget-len(rows), replace=False)))
    return rows[:budget]


@dataclass(frozen=True)
class ContextLocalizer:
    models: tuple
    metadata: dict

    def predict_vectors(self, head, features):
        names = PROFILES[self.metadata.get('feature_profile', 'legacy_context')]
        columns = [FEATURES.index(name) for name in names]
        return self.models[head].predict_proba(features[:, columns])[:, 1]

    def predict_with_scope(self, current, baseline_probability, mri, affine):
        case = ContextFeatures(current, baseline_probability, mri, affine)
        probability = np.array(baseline_probability, dtype=np.float32, order='C', copy=True)
        scope = np.zeros(probability.shape, dtype=bool)
        with threadpool_limits(limits=2):
            for h in range(len(self.models)):
                indices, distance, wt_distance = case.eligible(h)
                if len(indices):
                    x = case.vectors(h, indices, distance, wt_distance)
                    probability[h].ravel()[indices] = self.predict_vectors(h, x)
                    scope[h].ravel()[indices] = True
        return probability, scope

    def predict(self, current, baseline_probability, mri, affine):
        return self.predict_with_scope(current, baseline_probability, mri, affine)[0]


def load_context(path, checkpoint=None):
    data = joblib.load(path)
    metadata, models = data['metadata'], data['models']
    names = PROFILES.get(metadata.get('feature_profile', 'legacy_context'))
    if (metadata['schema'] != SCHEMA or tuple(metadata['features']) != FEATURES
            or tuple(metadata['rims']) != RIMS or len(models) != len(HEADS) or names is None
            or tuple(metadata.get('selected_features', names)) != names
            or any(model.n_features_in_ != len(names) for model in models)):
        raise ValueError('Invalid MRI context artifact')
    if checkpoint is not None and metadata['checkpoint_best']['sha256'] != checkpoint['sha256']:
        raise ValueError('MRI context model was trained with another Legacy checkpoint_best')
    return ContextLocalizer(tuple(models), metadata)


def fit_context(project, output, *, case_limit=32, samples=1024, seed=SEED,
                feature_profile='legacy_context'):
    names = PROFILES[feature_profile]
    columns = [FEATURES.index(name) for name in names]
    checkpoint = read_json(project / 'manifests/val80.deployment.json')['initial_checkpoint']
    pairs = catalog(project, 'train', codes=(15,))
    inputs = {row['case_id']: row for row in split_manifest(project, 'train')}
    truth = {row['case_id']: row['gt'] for row in split_manifest(project, 'train', truth=True)}
    if not 0 <= case_limit <= len(pairs) or samples < 1:
        raise ValueError(f'Expected at most {len(pairs)} export-bound training patients')
    rng = np.random.default_rng(seed)
    patients = rng.permutation(sorted(pairs))[:case_limit or None].tolist()
    features, targets = [[] for _ in HEADS], [[] for _ in HEADS]
    for i, patient in enumerate(patients, 1):
        pair, = pairs[patient]
        if pair.baseline_model[CHECKPOINT_KEY]['sha256'] != checkpoint['sha256']:
            raise ValueError(f'{patient}: mismatched checkpoint_best input')
        mri, current, reference = load_case({**inputs[patient], 'prediction': pair.mask})
        target, target_reference = load_mask(truth[patient])
        same_grid(reference, target_reference)
        probability = load_probability(pair, current.shape)
        case = ContextFeatures(current, probability, mri, reference.affine)
        for h in range(len(HEADS)):
            indices, distance, wt_distance = case.eligible(h)
            if len(indices):
                keep = stratified_indices(current, probability[h], indices, samples, rng)
                voxels = indices[keep]
                features[h].append(case.vectors(h, voxels, distance[keep], wt_distance[keep]))
                targets[h].append(target.ravel()[voxels] > h)
        if i % 4 == 0 or i == len(patients):
            print(f'MRI context fit cases {i}/{len(patients)}', flush=True)

    models, counts = [], {}
    with threadpool_limits(limits=2):
        for name, xx, yy in zip(HEADS, features, targets):
            y = np.concatenate(yy)
            model = HistGradientBoostingClassifier(max_iter=48, max_leaf_nodes=15,
                                                    l2_regularization=1., early_stopping=False,
                                                    random_state=seed)
            models.append(model.fit(np.concatenate(xx)[:, columns], y))
            counts[name] = {'samples': len(y), 'positive': int(y.sum())}
    metadata = {'schema': SCHEMA, 'features': FEATURES, 'rims': RIMS, 'checkpoint_best': checkpoint,
                'feature_profile': feature_profile, 'selected_features': names,
                'training_split': 'train320', 'training_manifest': file_identity(project / 'manifests/train320.json'),
                'training_patients': patients, 'mask_code': 15, 'seed': seed,
                'samples_per_head_patient': samples, 'counts': counts}
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        joblib.dump({'metadata': metadata, 'models': tuple(models)}, path)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)


def _selected_component(values, right, eligible):
    labels, n = ndimage.label(eligible & (values >= .65))
    counts = np.bincount(labels.ravel(), minlength=n+1)
    choices = np.flatnonzero(counts[1:] >= 5) + 1
    if not len(choices):
        return None
    confidence = np.bincount(labels.ravel(), values.ravel(), minlength=n+1)
    winner = choices[np.argmax(confidence[choices] / np.sqrt(counts[choices]))]
    component = labels == winner
    center = np.unravel_index(np.argmax(ndimage.distance_transform_cdt(np.pad(component, 1))[1:-1,1:-1,1:-1]),
                              component.shape)
    return {'voxels': int(counts[winner]), 'correct': int(np.count_nonzero(component & right)),
            'center_hit': bool(right[center])}


def diagnose(project, model_path, output, cases):
    """Audit candidate utility only on val80, with no training or test GT."""
    checkpoint = read_json(project / 'manifests/val80.deployment.json')['initial_checkpoint']
    model = load_context(model_path, checkpoint)
    pairs = catalog(project, 'validation', codes=(15,))
    rows = {row['case_id']: row for row in split_manifest(project, 'validation', truth=True)}
    data = []
    for patient in cases:
        row = rows[patient]
        mri, current, reference, truth = load_case(row, with_gt=True)
        pair, = pairs[patient]
        prior = load_probability(pair, current.shape)
        probability, support = model.predict_with_scope(current, prior, mri, reference.affine)
        extent, = ndimage.find_objects(support[0].astype(np.uint8), max_label=1)
        if extent is None:
            continue
        current, truth = current[extent], truth[extent]
        for h, name in enumerate(HEADS):
            for add in (True, False):
                candidates = current <= h if add else current > h
                right = truth > h if add else truth <= h
                p = prior[h][extent] if add else 1 - prior[h][extent]
                context = probability[h][extent] if add else 1 - probability[h][extent]
                orphan = (p <= .25) | (current != h + int(not add))
                eligible = support[h][extent] & candidates & orphan
                y = right[eligible]
                entry = {'case_id': patient, 'head': name, 'add': add, 'orphan_eligible': len(y),
                         'orphan_errors': int(y.sum()), 'component': _selected_component(context, right, eligible)}
                if y.any() and not y.all():
                    entry.update(prior_ap=float(average_precision_score(y, p[eligible])),
                                 context_ap=float(average_precision_score(y, context[eligible])),
                                 prior_auc=float(roc_auc_score(y, p[eligible])),
                                 context_auc=float(roc_auc_score(y, context[eligible])))
                data.append(entry)
        print(f'MRI context val evidence: {patient}', flush=True)

    groups = []
    for head in HEADS:
        for add in (True, False):
            selected = [r for r in data if r['head'] == head and r['add'] == add]
            components = [r['component'] for r in selected if r['component']]
            groups.append({'head': head, 'add': add, 'cases': len(selected),
                           'orphan_errors': sum(r['orphan_errors'] for r in selected),
                           'components': len(components), 'center_hits': sum(r['center_hit'] for r in components),
                           'correct_component_voxels': sum(r['correct'] for r in components),
                           'component_voxels': sum(r['voxels'] for r in components),
                           **{k: float(np.mean(v)) if (v := [r[k] for r in selected if k in r]) else None
                              for k in ('prior_ap', 'context_ap', 'prior_auc', 'context_auc')}})
    write_json(output, {'split': 'validation', 'model': file_identity(model_path), 'cases': cases,
                        'confidence': .65, 'groups': groups, 'per_case': data})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    train = modes.add_parser('fit')
    train.add_argument('--case-limit', type=int, default=32)
    train.add_argument('--samples', type=int, default=1024)
    train.add_argument('--feature-profile', choices=tuple(PROFILES), default='legacy_context')
    check = modes.add_parser('diagnose')
    check.add_argument('--model', type=Path, required=True)
    check.add_argument('--cases', nargs='+', required=True)
    for mode in (train, check):
        mode.add_argument('--project', type=Path, default=PROJECT)
        mode.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'fit':
        fit_context(args.project, args.output, case_limit=args.case_limit, samples=args.samples,
                    feature_profile=args.feature_profile)
    else:
        diagnose(args.project, args.model, args.output, args.cases)


if __name__ == '__main__':
    main()
