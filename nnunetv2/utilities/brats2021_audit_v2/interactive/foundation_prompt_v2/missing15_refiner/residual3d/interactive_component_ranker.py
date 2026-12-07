"""Audit and learn component-level selection on cached development responses."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ...common import file_identity, read_json, same_grid, write_json
from ..dataset import HEADS, PROJECT, load_mask, split_manifest
from .interactive_policy import _folds, _state_groups


EPS = 1.e-6
SEED = 20261204
N_PROPOSAL_FEATURES = 14
SCORE_MODES = ('proposal_gain', 'response_gain', 'geometry_quality', 'geometry_guarded_response')
GAIN_CUTOFFS = (None, .5, .25, .1, .05, .025, 0.)
GEOMETRY_CUTOFFS = (None, .8, .7, .6, .5, .4)


def support_proxy(current, prompt):
    """Recover the signed connected coarse support within the logged component bounds.

    Historical receipts retain the component box and center, but not its exact
    seed mask. This proxy is independent of GT and is only used to characterize
    the offered component, never to label or apply an edit.
    """
    start, stop = np.asarray(prompt['support_box']).T
    slices = tuple(slice(a, b) for a, b in zip(start, stop))
    center = tuple(np.asarray(prompt['point']) - start)
    head, positive = prompt['head'], prompt['positive']
    allowed = current[slices] == head + int(not positive)
    if not allowed[center]:
        allowed = current[slices] <= head if positive else current[slices] > head
    zones, _ = label(allowed)
    zone = zones[center]
    component = (zones == zone) if zone else np.zeros(allowed.shape, dtype=bool)
    return slices, component


def component_features(current, prompt, recorded_features, component_voxels=None):
    """Return pre-inference features compatible with the prototype ranker."""
    if component_voxels is None:
        _, support = support_proxy(current, prompt)
        component_voxels = np.count_nonzero(support)
    proposal = np.asarray(recorded_features[:N_PROPOSAL_FEATURES], dtype=np.float64)
    support = np.asarray(prompt['support_box'])
    lengths = support[:, 1] - support[:, 0]
    return np.r_[proposal, prompt['kind'] == 'box', prompt.get('source') == 'boundary_expansion',
                 prompt.get('source') == 'appearance_context', current[tuple(prompt['point'])],
                 np.log1p(lengths), np.log1p(component_voxels), component_voxels / np.prod(lengths)]


def _read_case(task):
    path, row = task
    receipt = read_json(path)
    truth, truth_image = load_mask(row['gt'])
    if receipt['snapshots']['0'] != row['prediction']:
        raise ValueError(f"{row['case_id']}: collection starts from another baseline")
    values = []
    for step in receipt['trace']:
        state = int(step['round'])
        current, reference = load_mask(receipt['snapshots'][str(state - 1)])
        same_grid(reference, truth_image)
        for order, item in enumerate(step['candidates']):
            if not item['changed_voxels']:
                continue
            prompt = item['prompt']
            h, positive = prompt['head'], prompt['positive']
            slices, component = support_proxy(current, prompt)
            target = truth[slices] > h
            correct = target if positive else ~target
            n = int(np.count_nonzero(component))
            correct_voxels = int(np.count_nonzero(component & correct))
            point = tuple(prompt['point'])
            anchor_correct = (current[point] > h) != positive and (truth[point] > h) == positive
            values.append({'case_id': row['case_id'], 'state': state, 'order': order,
                           'head': h, 'add': positive, 'mode': prompt['kind'],
                           'geometry': component_features(current, prompt, item['features'], n),
                           'response': item['features'], 'delta': item['delta_pp'],
                           'anchor_correct': bool(anchor_correct), 'purity': correct_voxels / n if n else 0.,
                           'proxy_voxels': n, 'correct_voxels': correct_voxels})
    return values


@dataclass(frozen=True)
class ComponentRanker:
    proposal_gain: object
    response_gain: object
    anchor: object
    purity: object

    def score(self, geometry, response):
        anchor = (self.anchor if isinstance(self.anchor, float)
                  else self.anchor.predict_proba(geometry)[:, 1])
        purity = np.clip(self.purity.predict(geometry), 0., 1.)
        return np.column_stack((self.proposal_gain.predict(geometry), self.response_gain.predict(response),
                                (anchor + purity) * .5))


def fit_component_ranker(geometry, response, delta, anchor, purity, patients, states):
    """Fit on development candidates. A case and its rounds share one weight."""
    groups = list(_state_groups(patients, states))
    case_states = defaultdict(int)
    for patient, _ in groups:
        case_states[patient] += 1
    weight = np.empty(len(patients))
    for patient, rows in groups:
        weight[rows] = 1. / (case_states[patient] * len(rows))
    weight /= weight.mean()
    kwargs = dict(max_iter=48, max_leaf_nodes=8, min_samples_leaf=24, l2_regularization=3.,
                  early_stopping=False, random_state=SEED)
    regressor = HistGradientBoostingRegressor
    with threadpool_limits(limits=2):
        a = (HistGradientBoostingClassifier(**kwargs).fit(geometry, anchor, sample_weight=weight)
             if anchor.any() and not anchor.all() else float(anchor.mean()))
        return ComponentRanker(regressor(**kwargs).fit(geometry, delta, sample_weight=weight),
                               regressor(**kwargs).fit(response, delta, sample_weight=weight), a,
                               regressor(**kwargs).fit(geometry, purity, sample_weight=weight))


def specifications(mode):
    cutoffs = GEOMETRY_CUTOFFS if mode == 'geometry_quality' else GAIN_CUTOFFS
    guards = (0.4, 0.55, 0.7) if mode == 'geometry_guarded_response' else (0.,)
    return [(cutoff, guard) for cutoff in cutoffs for guard in guards]


def select(scores, groups, mode, spec):
    cutoff, guard = spec
    column = {'proposal_gain': 0, 'response_gain': 1, 'geometry_quality': 2,
              'geometry_guarded_response': 1}[mode]
    result = []
    for rows in groups:
        eligible = rows[scores[rows, 2] >= guard]
        best = eligible[np.argmax(scores[eligible, column])] if len(eligible) and cutoff is not None else -1
        result.append(best if best >= 0 and scores[best, column] > cutoff else -1)
    return np.asarray(result, dtype=int)


def _objective(scores, groups, deltas, mode, spec):
    chosen = select(scores, groups, mode, spec)
    selected = chosen >= 0
    return float(deltas[chosen[selected]].sum() / len(groups))


def _reported_gains(state_results, order, seed=SEED):
    values = defaultdict(list)
    for (case, state), delta in state_results.items():
        if order is None or state == order:
            values[case].append(delta)
    matrix = np.asarray([np.mean(rows, axis=0) for rows in values.values()])
    macro = matrix.mean(axis=1)
    draws = np.random.default_rng(seed).integers(0, len(macro), (10000, len(macro)))
    return {'patients': len(macro), 'regions_pp': dict(zip(HEADS, matrix.mean(0).tolist())),
            'macro_pp': float(macro.mean()), 'ci95_pp': np.quantile(macro[draws].mean(1), [.025, .975]).tolist(),
            'improved': int((macro > EPS).sum()), 'worsened': int((macro < -EPS).sum()),
            'unchanged': int((np.abs(macro) <= EPS).sum())}


def evaluate(rows, folds=5):
    patients = np.asarray([r['case_id'] for r in rows])
    states = np.asarray([r['state'] for r in rows])
    geometry = np.stack([r['geometry'] for r in rows])
    response = np.stack([r['response'] for r in rows])
    regional = np.asarray([r['delta'] for r in rows], dtype=np.float64)
    delta = regional.mean(axis=1)
    anchor = np.asarray([r['anchor_correct'] for r in rows], dtype=bool)
    purity = np.asarray([r['purity'] for r in rows], dtype=np.float32)
    zeros = np.zeros(len(HEADS))

    def grouped(indices):
        return [indices[x] for _, x in _state_groups(patients[indices], states[indices])]

    def scores(fit, held):
        model = fit_component_ranker(geometry[fit], response[fit], delta[fit], anchor[fit], purity[fit],
                                     patients[fit], states[fit])
        with threadpool_limits(limits=2):
            return model.score(geometry[held], response[held])

    oof = np.empty((len(rows), 3), dtype=np.float64)
    predictions = {mode: {} for mode in SCORE_MODES}
    rules = {mode: [] for mode in SCORE_MODES}
    accepted = dict.fromkeys(SCORE_MODES, 0)
    for fold, (fit, held) in enumerate(_folds(patients, folds, SEED)):
        training_groups = grouped(fit)
        inner = np.empty_like(oof)
        for ii, jj in _folds(patients[fit], folds, SEED + fold + 1):
            inner[fit[jj]] = scores(fit[ii], fit[jj])
        oof[held] = scores(fit, held)
        groups = grouped(held)
        for mode in SCORE_MODES:
            best = max(specifications(mode), key=lambda s: _objective(inner, training_groups, delta, mode, s))
            rules[mode].append({'threshold': best[0], 'quality_guard': best[1]})
            for group, index in zip(groups, select(oof, groups, mode, best)):
                key = patients[group[0]], states[group[0]]
                predictions[mode][key] = regional[index] if index >= 0 else zeros
                accepted[mode] += int(index >= 0)

    oracle, top3_oracle, choices = {}, {}, []
    for group in grouped(np.arange(len(rows))):
        key = patients[group[0]], states[group[0]]
        best = group[np.argmax(delta[group])]
        candidates = group[np.argsort(-oof[group, 0], kind='stable')[:3]]
        shortlist_best = candidates[np.argmax(delta[candidates])]
        oracle[key] = regional[best] if delta[best] > 0 else zeros
        top3_oracle[key] = regional[shortlist_best] if delta[shortlist_best] > 0 else zeros
        choices.append({'case_id': str(key[0]), 'state': int(key[1]), 'head': HEADS[rows[best]['head']],
                        'add': rows[best]['add'], 'best_macro_pp': max(0., float(delta[best])),
                        'best_top3_macro_pp': max(0., float(delta[shortlist_best]))})
    signal = []
    for head, name in enumerate(HEADS):
        for add in (True, False):
            ids = [i for i, row in enumerate(rows) if row['head'] == head and row['add'] == add]
            if not ids:
                continue
            signal.append({'region': name, 'add': add, 'candidates': len(ids),
                           'anchor_hit_rate': float(anchor[ids].mean()), 'mean_proxy_purity': float(purity[ids].mean()),
                           'mean_actual_macro_pp': float(delta[ids].mean()),
                           'actual_helpful_candidates': int((delta[ids] > EPS).sum()),
                           'states_with_helpful': len({(patients[i], states[i]) for i in ids if delta[i] > EPS})})
    return {'patients': len(np.unique(patients)), 'states': len(oracle), 'candidates': len(rows),
            'signal': signal, 'state_candidates': choices,
            'oracle': {'all_cached_states': _reported_gains(oracle, None), 'first': _reported_gains(oracle, 1),
                       'proposal_top3_first': _reported_gains(top3_oracle, 1)},
            'rankers': {mode: {'fold_rules': rules[mode], 'actions': accepted[mode],
                               'all_cached_states': _reported_gains(predictions[mode], None),
                               'first': _reported_gains(predictions[mode], 1)} for mode in SCORE_MODES},
            'oof_mae_pp': {k: float(np.abs(oof[:, i] - delta).mean())
                           for i, k in enumerate(SCORE_MODES[:2])}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run = read_json(args.collection / 'run.json')
    if run['split'] != 'validation' or run['mask_code'] != 15 or not run['collection']:
        parser.error('Use the completed val80 four-modality response collection')
    all_rows = {row['case_id']: row for row in split_manifest(args.project, 'validation', truth=True)}
    paths = {f.parent.name: f for f in (args.collection / 'cases').glob('*/trajectory.json')}
    if set(paths) != set(all_rows) or len(paths) != 80:
        parser.error('Candidate audit requires exactly the 80 original validation patients')
    tasks = [(paths[case], all_rows[case]) for case in sorted(paths)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [item for sublist in pool.map(_read_case, tasks) for item in sublist]
    print(f'{len(rows)} scored responses on {len(paths)} validation subjects', flush=True)
    report = evaluate(rows)
    write_json(args.output, {**report, 'split': 'validation', 'nested_patient_folds': 5,
                            'scope': 'offline response selection on fixed states; not a rollout',
                            'geometry_target': 'anchor correctness and connected signed support proxy purity',
                            'collection': file_identity(args.collection / 'run.json')})
    print(args.output, {k: v['first']['macro_pp'] for k, v in report['rankers'].items()}, flush=True)


if __name__ == '__main__':
    main()
