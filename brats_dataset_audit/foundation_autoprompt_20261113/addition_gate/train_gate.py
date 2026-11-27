"""Step 3: train the addition gate on train320 (GT used only here, for labels).

Label of a piece: its GT precision t/n exceeds D/2 (D = baseline WT Dice of that case),
i.e. adding it alone raises Dice. Sample weight |2t - D n| = how much Dice it moves.
Four feature sets are trained so step 4 can measure what SAM3 / nnInteractive add:
cheap (probability+shape+MRI), sam (+SAM3), nni (+nnInteractive), all.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import ag_common as C


def make_model():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tau', type=float, default=0.2)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--sets', nargs='+', default=['cheap', 'sam', 'nni', 'all'])
    ap.add_argument('--output', required=True)
    ap.add_argument('--cheap-only', action='store_true', help='skip SAM3/nnInteractive features (early check)')
    a = ap.parse_args()
    if a.cheap_only:
        a.sets = ['cheap']
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    frame, cases = C.load_split('train', a.tau, gpu=not a.cheap_only, labels=True)
    precision = frame['t'] / frame['n']
    y = (precision > frame['D'] / 2).astype(int).values
    w = np.abs(2 * frame['t'] - frame['D'] * frame['n']).values
    w = w / w.mean()
    groups = frame['case_id'].values
    report = {'tau': a.tau, 'n_cases': len(cases), 'n_pieces': len(frame), 'positive_rate': float(y.mean()),
              'weighted_positive_rate': float((w * y).sum() / w.sum()), 'sets': {}}
    for name in a.sets:
        cols = C.feature_columns(frame, name)
        X = frame[cols].values
        oof = np.zeros(len(frame))
        for tr, te in GroupKFold(a.folds).split(X, y, groups):
            oof[te] = make_model().fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
        frame[f'oof_{name}'] = oof
        gains = {}
        for thr in np.arange(.3, .951, .05):
            per_case = []
            for key, sub in frame.groupby('case_id', sort=False):
                accepted = sub['piece'].values[sub[f'oof_{name}'].values >= thr]
                info = cases[key]
                hit, n = sub['t'].values[np.isin(sub['piece'].values, accepted)].sum(), sub['n'].values[
                    np.isin(sub['piece'].values, accepted)].sum()
                per_case.append(100 * (C.dice_counts(info['T'] + hit, info['P'] + n, info['G'])
                                       - C.dice_counts(info['T'], info['P'], info['G'])))
            gains[f'{thr:.2f}'] = C.bootstrap(per_case)
        model = make_model().fit(X, y, sample_weight=w)
        joblib.dump({'model': model, 'columns': cols, 'set': name, 'tau': a.tau}, out / f'gate_{name}.joblib')
        report['sets'][name] = {'n_features': len(cols), 'oof_weighted_auc': float(roc_auc_score(y, oof, sample_weight=w)),
                                'oof_auc': float(roc_auc_score(y, oof)), 'oof_armA_gain_by_threshold': gains}
        best = max(gains.items(), key=lambda kv: kv[1]['mean'])
        print(f'{name}: wAUC={report["sets"][name]["oof_weighted_auc"]:.3f} best OOF arm-A train gain '
              f'{best[1]["mean"]:+.3f} pp at thr {best[0]}', flush=True)
    C.write_json(out / 'train_report.json', report)
    frame.drop(columns=[c for c in frame.columns if c not in C.META and not c.startswith('oof_')]).to_csv(
        out / 'train_oof.csv', index=False)


if __name__ == '__main__':
    main()
