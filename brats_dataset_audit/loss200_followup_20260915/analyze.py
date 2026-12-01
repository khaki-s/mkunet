"""Compare new Loss200 predictions with cached, previously verified baseline/Hard.

Read-only model/data access. Outputs are isolated in this script's directory.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path('/root/autodl-tmp/data/nnUNet_results/Dataset137_BraTS2021')
OUT = Path('/data02/chujingyi/data/SAM_unet/loss200_followup_20260915')
CACHE = OUT.parent / 'hard200_followup_20260914'
NAMES = {'baseline': 'BraTSAuditBaseline200', 'hard': 'BraTSHard200', 'loss': 'BraTSExclusiveLoss200'}
REGIONS = {'WT': [1, 2, 3], 'TC': [2, 3], 'ET': [3], 'ED': [1], 'NCR': [2]}


def measures(c):
    result = {}
    for region, labels in REGIONS.items():
        tp = int(c[np.ix_(labels, labels)].sum())
        nr, npred = int(c[labels, :].sum()), int(c[:, labels].sum())
        result[region] = {'dice': 2 * tp / (nr + npred) if nr + npred else 1.,
                          'nref': nr, 'npred': npred, 'fp': npred - tp, 'fn': nr - tp,
                          'recall': tp / nr if nr else None,
                          'precision': tp / npred if npred else None}
    return result


def load_case(task):
    case, item, pred_path, cached = task
    gi, pi = nib.load(item['reference_file']), nib.load(str(pred_path))
    g, p = np.asarray(gi.dataobj), np.asarray(pi.dataobj)
    assert g.shape == p.shape and np.allclose(gi.affine, pi.affine, atol=1e-4)
    assert np.isin(g, [0, 1, 2, 3]).all() and np.isin(p, [0, 1, 2, 3]).all()
    confusion = np.bincount((4 * g.astype(np.uint8) + p.astype(np.uint8)).ravel(), minlength=16).reshape(4, 4)
    row = {'case': case, 'voxel_mm3': float(abs(np.linalg.det(gi.affine[:3, :3])))}
    for name in NAMES:
        c = confusion if name == 'loss' else np.array(cached[name]['confusion'])
        assert np.array_equal(c.sum(1), confusion.sum(1)), 'GT differs from cached audit'
        row[name] = {'confusion': c.tolist(), 'metrics': measures(c)}
    return row


def main():
    all_summary = {}
    for cohort in ('validation', 'predictions'):
        records = {name: {Path(item['reference_file']).name.removesuffix('.nii.gz'): item
                          for item in json.loads((ROOT / f'nnUNetTrainer_{trainer}__nnUNetPlans__3d_fullres/fold_0' / cohort / 'summary.json').read_text())['metric_per_case']}
                   for name, trainer in NAMES.items()}
        cached = {row['case']: row for row in json.loads((CACHE / f'{cohort}_cases.json').read_text())}
        assert all(records['loss'].keys() == rec.keys() for rec in records.values())
        assert records['loss'].keys() == cached.keys()
        folder = ROOT / f'nnUNetTrainer_{NAMES["loss"]}__nnUNetPlans__3d_fullres/fold_0' / cohort
        tasks = [(key, records['loss'][key], folder / f'{key}.nii.gz', cached[key]) for key in sorted(cached)]
        rows = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            for row in pool.map(load_case, tasks):
                # Recheck all three models against their CURRENT per-case region summaries.
                for name in NAMES:
                    for region, token in [('WT', '(1, 2, 3)'), ('TC', '(2, 3)'), ('ET', '(3,)')]:
                        assert np.isclose(row[name]['metrics'][region]['dice'], records[name][row['case']]['metrics'][token]['Dice'])
                rows.append(row)
                if len(rows) % 20 == 0:
                    print(cohort, len(rows), flush=True)
        (OUT / f'{cohort}_cases.json').write_text(json.dumps(rows, indent=2))
        summary = {'n': len(rows), 'regions': {}, 'pooled_confusion': {}, 'ncr_ratio_groups': {}}
        rng = np.random.RandomState(20260915)
        for region in REGIONS:
            values = {name: np.array([row[name]['metrics'][region]['dice'] for row in rows]) for name in NAMES}
            nonempty = np.array([row['loss']['metrics'][region]['nref'] > 0 for row in rows])
            delta = values['loss'] - values['baseline']
            summary['regions'][region] = {
                'means': {name: float(v.mean()) for name, v in values.items()},
                'loss_minus_baseline_pp': float(100 * delta.mean()),
                'paired_ci95_pp': (100 * np.quantile(delta[rng.randint(len(rows), size=(5000, len(rows)))].mean(1), [.025, .975])).tolist(),
                'p10': {name: float(np.quantile(v, .1)) for name, v in values.items()},
                'nonempty_mean': {name: float(v[nonempty].mean()) for name, v in values.items()},
                'n_below_05': {name: int((v < .5).sum()) for name, v in values.items()},
                'improved': int((delta > 0).sum()), 'worse': int((delta < 0).sum()),
                'empty_gt_fp_mean_mm3': {name: float(np.mean([r[name]['metrics'][region]['fp'] * r['voxel_mm3'] for r in rows if r[name]['metrics'][region]['nref'] == 0])) if (~nonempty).any() else None for name in NAMES},
                'worst5': [{'case': rows[i]['case'], 'delta_pp': float(100 * delta[i]), 'baseline': float(values['baseline'][i]), 'loss': float(values['loss'][i])} for i in np.argsort(delta)[:5]],
                'best5': [{'case': rows[i]['case'], 'delta_pp': float(100 * delta[i]), 'baseline': float(values['baseline'][i]), 'loss': float(values['loss'][i])} for i in np.argsort(delta)[-5:][::-1]]}
        for name in NAMES:
            c = np.sum([r[name]['confusion'] for r in rows], axis=0)
            summary['pooled_confusion'][name] = {'matrix': c.tolist(), 'metrics': measures(c),
                'NCR_to_ET_fraction': float(c[2, 3] / c[2].sum()),
                'NCR_to_ED_fraction': float(c[2, 1] / c[2].sum()),
                'NCR_to_bg_fraction': float(c[2, 0] / c[2].sum())}
        for group, lo, hi in [('empty', -1, 0), ('ratio_0_to_005', 0, .05), ('ratio_005_to_035', .05, .35), ('ratio_above035', .35, 1.)]:
            subset = [r for r in rows if lo < r['loss']['metrics']['NCR']['nref'] / max(1, r['loss']['metrics']['TC']['nref']) <= hi]
            summary['ncr_ratio_groups'][group] = {'n': len(subset), 'mean_dice': {name: float(np.mean([r[name]['metrics']['NCR']['dice'] for r in subset])) if subset else None for name in NAMES}}
        all_summary[cohort] = summary
        print(cohort, {reg: {k: item[k] for k in ('means', 'loss_minus_baseline_pp')} for reg, item in summary['regions'].items()}, flush=True)
    (OUT / 'summary.json').write_text(json.dumps(all_summary, indent=2))


if __name__ == '__main__':
    main()
