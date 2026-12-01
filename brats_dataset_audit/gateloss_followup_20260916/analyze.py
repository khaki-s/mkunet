"""Read-only GateLoss comparison; reuse previously verified counts for prior runs."""
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

OUT = Path('/data02/chujingyi/data/SAM_unet/gateloss_followup_20260916')
PREVIOUS = OUT.parent / 'loss200_followup_20260915'
ROOT = Path('/root/autodl-tmp/data/nnUNet_results/Dataset137_BraTS2021')
MODELS = {'baseline': 'BraTSAuditBaseline200', 'hard': 'BraTSHard200',
          'loss': 'BraTSExclusiveLoss200', 'gate_loss': 'BraTSModGateLoss200'}
spec = importlib.util.spec_from_file_location('previous_audit', PREVIOUS / 'analyze.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)


def load_case(task):
    cached, record, pred_path = task
    gi, pi = nib.load(record['reference_file']), nib.load(str(pred_path))
    g, p = np.asarray(gi.dataobj), np.asarray(pi.dataobj)
    assert g.shape == p.shape and np.allclose(gi.affine, pi.affine, atol=1e-4)
    assert np.isin(g, [0, 1, 2, 3]).all() and np.isin(p, [0, 1, 2, 3]).all()
    matrix = np.bincount((4 * g.astype(np.uint8) + p.astype(np.uint8)).ravel(), minlength=16).reshape(4, 4)
    for model in ('baseline', 'hard', 'loss'):
        assert np.array_equal(matrix.sum(1), np.array(cached[model]['confusion']).sum(1))
    return {**cached, 'gate_loss': {'confusion': matrix.tolist(), 'metrics': previous.measures(matrix)}}


def main():
    summary = {}
    for cohort in ('validation', 'predictions'):
        records = {}
        for name, trainer in MODELS.items():
            path = ROOT / f'nnUNetTrainer_{trainer}__nnUNetPlans__3d_fullres/fold_0' / cohort / 'summary.json'
            records[name] = {Path(r['reference_file']).name.removesuffix('.nii.gz'): r for r in json.loads(path.read_text())['metric_per_case']}
        cached = {r['case']: r for r in json.loads((PREVIOUS / f'{cohort}_cases.json').read_text())}
        assert all(rec.keys() == cached.keys() for rec in records.values())
        folder = ROOT / 'nnUNetTrainer_BraTSModGateLoss200__nnUNetPlans__3d_fullres/fold_0' / cohort
        tasks = [(cached[k], records['gate_loss'][k], folder / f'{k}.nii.gz') for k in sorted(cached)]
        rows = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            for r in pool.map(load_case, tasks):
                for model in MODELS:
                    for region, token in [('WT', '(1, 2, 3)'), ('TC', '(2, 3)'), ('ET', '(3,)')]:
                        assert np.isclose(r[model]['metrics'][region]['dice'], records[model][r['case']]['metrics'][token]['Dice'])
                rows.append(r)
                if len(rows) % 20 == 0:
                    print(cohort, len(rows), flush=True)
        (OUT / f'{cohort}_cases.json').write_text(json.dumps(rows, indent=2))
        s = {'n': len(rows), 'regions': {}, 'pooled': {}}
        rng = np.random.RandomState(20260916)
        for region in previous.REGIONS:
            values = {m: np.array([r[m]['metrics'][region]['dice'] for r in rows]) for m in MODELS}
            ne = np.array([r['gate_loss']['metrics'][region]['nref'] > 0 for r in rows])
            item = {'means': {m: float(v.mean()) for m, v in values.items()},
                    'p10': {m: float(np.quantile(v, .1)) for m, v in values.items()},
                    'nonempty_mean': {m: float(v[ne].mean()) for m, v in values.items()},
                    'n_below05': {m: int((v < .5).sum()) for m, v in values.items()},
                    'empty_fp_mean': {m: float(np.mean([r[m]['metrics'][region]['fp'] for r in rows if r[m]['metrics'][region]['nref'] == 0])) if (~ne).any() else None for m in MODELS}}
            for ref in ('baseline', 'loss'):
                delta = values['gate_loss'] - values[ref]
                item[f'vs_{ref}'] = {'delta_pp': float(100 * delta.mean()),
                    'median_delta_pp': float(100 * np.median(delta)), 'improved': int((delta > 0).sum()),
                    'worse': int((delta < 0).sum()),
                    'ci95_pp': (100 * np.quantile(delta[rng.randint(len(rows), size=(5000, len(rows)))].mean(1), [.025, .975])).tolist(),
                    'worst5': [{'case': rows[i]['case'], 'delta_pp': float(100 * delta[i]), 'reference': float(values[ref][i]), 'gate_loss': float(values['gate_loss'][i])} for i in np.argsort(delta)[:5]]}
            s['regions'][region] = item
        for model in MODELS:
            c = np.sum([r[model]['confusion'] for r in rows], axis=0)
            s['pooled'][model] = {'matrix': c.tolist(), 'metrics': previous.measures(c),
                                 'NCR_destinations_fraction': (c[2] / c[2].sum()).tolist()}
        summary[cohort] = s
        print(cohort, {r: {'means': item['means'], 'vs_loss_pp': item['vs_loss']['delta_pp']} for r, item in s['regions'].items()}, flush=True)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
