"""Upper bounds on fixed (old) val25 from the LegacyV2Loss300 WT probability map.

Q1 addition: candidates = p_WT >= tau and baseline WT == 0; perfect fill = add only GT voxels.
Q2 deletion: SDF remove-only output from v9 margin2; protect deleted voxels with p_WT >= tau.
Diagnostic only, GT is used for scoring.
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113')
HERE = ROOT / 'sam_protocol/legacy_prob_v21/oldval25'
V9 = ROOT / 'sam_protocol/expanded_expert_support_v9/train100_val25/margin2'
TAUS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
PROTECT = (0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995)
rng = np.random.default_rng(0)


def dice(a, g):
    s = a.sum() + g.sum()
    return 2. * (a & g).sum() / s if s else 1.


def boot(x, n=10000):
    x = np.asarray(x)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    val = {r['case_id']: r for r in json.load(open(ROOT / 'manifests/val80.json'))['cases']}
    cases = json.load(open(HERE / 'cohort.json'))['validation']
    score = json.load(open(V9 / 'directional_score.json'))['per_case']['sdf/native_remove_only']
    ref_remove = {r['case_id']: r['dice'] for r in score if r['region'] == 'WT'}
    rows, checks = [], []
    for key in cases:
        row = val[key]
        b = np.asanyarray(nib.load(row['prediction']['path']).dataobj) > 0
        g = np.asanyarray(nib.load(row['gt']['path']).dataobj) > 0
        exported = np.asanyarray(nib.load(HERE / f'probabilities/{key}.nii.gz').dataobj) > 0
        with np.load(HERE / f'probabilities/{key}.npz') as z:
            p = z['probabilities'][0].transpose(2, 1, 0)  # (z,y,x) -> nifti (x,y,z); channel 0 = WT region
        with np.load(V9 / f'responses/{key}/responses.npz') as z:
            shape = tuple(z['shape'])
            r = np.unpackbits(z['packed'], axis=-1, count=int(np.prod(shape))).reshape(
                (*z['packed'].shape[:-1], *shape)).astype(bool)
        after = r[0, 0, 2]  # variant sdf, head WT, slot 2 = removals
        checks.append({'case_id': key, 'exported_vs_baseline_diff': int((exported != b).sum()),
                       'p05_vs_exported_diff': int(((p > .5) != exported).sum()),
                       'remove_only_added': int((after & ~b).sum()),
                       'remove_only_dice_err': abs(dice(after, g) - ref_remove[key])})
        d0 = dice(b, g)
        item = {'case_id': key, 'base_dice': d0, 'gt_ml': g.sum() / 1e3,
                'fn_ml': (g & ~b).sum() / 1e3, 'fp_ml': (b & ~g).sum() / 1e3}
        for t in TAUS:
            c = (p >= t) & ~b
            item[f'add{t}_cand_ml'] = c.sum() / 1e3
            item[f'add{t}_tp_ml'] = (c & g).sum() / 1e3
            item[f'add{t}_oracle_pp'] = 100 * (dice(b | (c & g), g) - d0)
            item[f'add{t}_naive_pp'] = 100 * (dice(b | c, g) - d0)
        deleted = b & ~after
        item['del_tp_ml'] = (deleted & g).sum() / 1e3
        item['del_fp_ml'] = (deleted & ~g).sum() / 1e3
        item['del_pp'] = 100 * (dice(after, g) - d0)
        item['del_oracle_pp'] = 100 * (dice(b & ~(deleted & ~g), g) - d0)
        item['del_p_quantiles'] = np.quantile(p[deleted], [.1, .5, .9]).tolist() if deleted.any() else None
        for t in PROTECT:
            keep = deleted & (p >= t)
            item[f'prot{t}_saved_tp_ml'] = (keep & g).sum() / 1e3
            item[f'prot{t}_blocked_fp_ml'] = (keep & ~g).sum() / 1e3
            item[f'prot{t}_pp'] = 100 * (dice(after | keep, g) - d0)
        rows.append(item)
        print(key, f"{d0:.4f} fn={item['fn_ml']:.2f}mL del_tp={item['del_tp_ml']:.2f}", flush=True)
    summary = {'n': len(rows), 'checks_max': {k: max(c[k] for c in checks) for k in checks[0] if k != 'case_id'},
               'baseline_wt_dice': float(np.mean([r['base_dice'] for r in rows])),
               'fn_ml': sum(r['fn_ml'] for r in rows), 'fp_ml': sum(r['fp_ml'] for r in rows),
               'remove_only': {'pp_ci': boot([r['del_pp'] for r in rows]),
                               'deleted_tp_ml': sum(r['del_tp_ml'] for r in rows),
                               'deleted_fp_ml': sum(r['del_fp_ml'] for r in rows),
                               'oracle_keep_only_fp_deletions_pp_ci': boot([r['del_oracle_pp'] for r in rows])},
               'addition': {}, 'protection': {}}
    for t in TAUS:
        summary['addition'][str(t)] = {
            'candidate_ml': sum(r[f'add{t}_cand_ml'] for r in rows),
            'fn_covered_ml': sum(r[f'add{t}_tp_ml'] for r in rows),
            'oracle_pp_ci': boot([r[f'add{t}_oracle_pp'] for r in rows]),
            'naive_add_all_pp_ci': boot([r[f'add{t}_naive_pp'] for r in rows])}
    for t in PROTECT:
        summary['protection'][str(t)] = {
            'saved_tp_ml': sum(r[f'prot{t}_saved_tp_ml'] for r in rows),
            'blocked_correct_deletions_ml': sum(r[f'prot{t}_blocked_fp_ml'] for r in rows),
            'pp_ci': boot([r[f'prot{t}_pp'] for r in rows])}
    json.dump({'summary': summary, 'per_case': rows, 'checks': checks},
              open(HERE / 'oracle_bounds.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    sys.exit(main())
