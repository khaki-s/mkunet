"""Step 4: choose gate threshold / feature set / execution arm on val80 with nested 5-fold CV.

Configs = feature set (cheap|sam|nni|all) x arm (A|B|AB|C) x threshold, plus "no change".
Outer 5 folds over patients: pick the config with the best mean WT gain on 4 folds,
score it on the held-out fold. The 80 held-out gains estimate the whole selection
procedure without optimistic bias; acceptance is decided on them (pre-registered):
  mean > 0, paired-bootstrap 95% CI low > 0, improved > worsened.
Only WT voxels outside the baseline are added and labelled ED, so TC/ET are unchanged.
"""
import argparse
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import ag_common as C

ARMS = ('A', 'B', 'AB', 'C')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gate', required=True, help='step 3 output folder')
    ap.add_argument('--tau', type=float, default=0.2)
    ap.add_argument('--sets', nargs='+', default=['cheap', 'sam', 'nni', 'all'])
    ap.add_argument('--arms', nargs='+', default=list(ARMS))
    ap.add_argument('--thresholds', type=float, nargs='+', default=list(np.round(np.arange(.30, .951, .05), 2)))
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--output', required=True)
    ap.add_argument('--cheap-only', action='store_true', help='cheap features and arm A only (early check)')
    a = ap.parse_args()
    if a.cheap_only:
        a.sets, a.arms = ['cheap'], ['A']
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    frame, cases = C.load_split('validation', a.tau, gpu=not a.cheap_only, labels=True)
    keys = list(cases)
    for name in a.sets:
        gate = joblib.load(Path(a.gate) / f'gate_{name}.joblib')
        frame[f's_{name}'] = gate['model'].predict_proba(frame[gate['columns']].values)[:, 1]
    arrays = {k: C.case_arrays('validation', a.tau, k, nni=not a.cheap_only) for k in keys}
    shapes = {k: nib.load(cases[k]['row']['prediction']['path']).shape for k in keys}
    groups = {k: sub for k, sub in frame.groupby('case_id', sort=False)}

    configs, table = [('none', '-', 1.0)], [np.zeros(len(keys))]
    for name in a.sets:
        for arm in a.arms:
            for thr in a.thresholds:
                gains = []
                for k in keys:
                    sub = groups.get(k)
                    accepted = sub['piece'].values[sub[f's_{name}'].values >= thr] if sub is not None else []
                    added = C.added_voxels(arm, arrays[k], accepted, shapes[k]) if len(accepted) else np.zeros(0, int)
                    gains.append(C.gain_pp(cases[k], added))
                configs.append((name, arm, float(thr)))
                table.append(np.asarray(gains))
        print(f'{name}: {len(a.arms) * len(a.thresholds)} configs scored', flush=True)
    table = np.stack(table)            # [config, case]

    oracle = []
    for k in keys:
        sub = groups.get(k)
        acc = sub['piece'].values[(sub['t'] / sub['n']).values > sub['D'].values / 2] if sub is not None else []
        oracle.append(C.gain_pp(cases[k], C.added_voxels('A', arrays[k], acc, shapes[k]) if len(acc) else np.zeros(0, int)))

    oof, chosen = np.zeros(len(keys)), []
    for fold, (tr, te) in enumerate(KFold(a.folds, shuffle=True, random_state=0).split(keys)):
        means = table[:, tr].mean(1)
        best = int(np.flatnonzero(means >= means.max() - 1e-12)[-1])  # ties -> later (stricter) config
        oof[te] = table[best, te]
        chosen.append({'fold': fold, 'config': configs[best], 'train_folds_gain_pp': float(means[best])})
    full_means = table.mean(1)
    best_full = int(np.argmax(full_means))
    result = C.bootstrap(oof)
    passed = result['mean'] > 0 and result['ci_low'] > 0 and result['n_improved'] > result['n_worsened']
    rows = [{'set': s, 'arm': arm, 'threshold': thr, **C.bootstrap(table[i])} for i, (s, arm, thr) in enumerate(configs)]
    pd.DataFrame(rows).sort_values('mean', ascending=False).to_csv(out / 'configs.csv', index=False)
    pd.DataFrame({'case_id': keys, 'oof_gain_pp': oof, 'oracle_gain_pp': oracle,
                  'full_best_gain_pp': table[best_full]}).to_csv(out / 'per_case.csv', index=False)
    per_set = {}
    for name in a.sets:
        idx = [i for i, c in enumerate(configs) if c[0] == name]
        i = idx[int(np.argmax(full_means[idx]))]
        per_set[name] = {'best_config_in_sample': configs[i], **C.bootstrap(table[i])}
    report = {'verdict': 'PASS' if passed else 'FAIL', 'criteria': 'OOF mean>0, CI low>0, improved>worsened',
              'nested_oof_wt_gain': result, 'fold_choices': chosen,
              'selected_config_all80': {'set': configs[best_full][0], 'arm': configs[best_full][1],
                                        'threshold': configs[best_full][2], 'tau': a.tau,
                                        'in_sample_gain': C.bootstrap(table[best_full])},
              'best_per_feature_set_in_sample': per_set, 'oracle_piece_gate_armA': C.bootstrap(oracle),
              'tc_et_change': 'none by construction (only WT-outside voxels added as ED)'}
    C.write_json(out / 'acceptance.json', report)
    print(f"{report['verdict']}: nested OOF WT {result['mean']:+.3f} pp [{result['ci_low']:+.3f}, {result['ci_high']:+.3f}] "
          f"{result['n_improved']}/{result['n_worsened']}; selected {configs[best_full]}; "
          f"oracle {report['oracle_piece_gate_armA']['mean']:+.3f} pp", flush=True)


if __name__ == '__main__':
    main()
