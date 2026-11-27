"""Post-hoc error accounting of exactly four existing validation predictions."""
from pathlib import Path
import hashlib
import json
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT.parent / 'manifests/val80.json'


def load(identity):
    path = Path(identity['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != identity['sha256']:
        raise ValueError(f'Changed file: {path}')
    image = nib.load(path)
    labels = np.asarray(image.dataobj, dtype=np.uint8)
    if not np.isin(labels, (0, 1, 2, 3)).all():
        raise ValueError('Unexpected internal labels')
    return labels, image.affine


def region(mask, head):
    return mask > 0 if head == 'WT' else mask >= 2 if head == 'TC' else mask == {'ED': 1, 'NCR': 2, 'ET': 3}[head]


def counts(pred, gt):
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    denominator = 2*tp + fp + fn
    return {'TP': tp, 'FP': fp, 'FN': fn, 'dice_pct': 100*2*tp/denominator if denominator else None}


def main():
    source = json.loads(MANIFEST.read_text())
    if source['split'] != 'validation': raise ValueError('This audit is validation-only')
    gt_rows = {r['case_id']: r for r in source['cases']}
    prediction_path = ROOT / 'frozen_gate_val4/predictions.json'
    saved = json.loads(prediction_path.read_text())
    if set(saved['completed']) != {'BraTS2021_00020', 'BraTS2021_00022', 'BraTS2021_00035', 'BraTS2021_00036'}:
        raise ValueError('Audit must stay on the four pre-existing validation cases')
    results = []
    for key, record in saved['completed'].items():
        old, affine = load(record['baseline']); new, a2 = load(record['final']); gt, a3 = load(gt_rows[key]['gt'])
        initial, a4 = load(gt_rows[key]['prediction'])
        if not np.array_equal(old, initial) or not all(np.allclose(affine, a) for a in (a2, a3, a4)):
            raise ValueError('Baseline/grid changed')
        regions = {}
        for head in ('WT', 'TC', 'ET', 'ED', 'NCR'):
            b, a, truth = region(old, head), region(new, head), region(gt, head)
            before, after = counts(b, truth), counts(a, truth)
            added, removed = a & ~b, b & ~a
            regions[head] = {
                'before': before, 'after': after,
                'gain_pp': after['dice_pct'] - before['dice_pct'],
                'FP_change': after['FP'] - before['FP'], 'FN_change': after['FN'] - before['FN'],
                'correct_FP_removed': int((removed & ~truth).sum()),
                'wrong_TP_removed': int((removed & truth).sum()),
                'correct_FN_recovered': int((added & truth).sum()),
                'wrong_FP_added': int((added & ~truth).sum()),
                'removed_by_GT_class': {name: int((removed & (gt == i)).sum()) for i, name in enumerate(('BG', 'ED', 'NCR', 'ET'))},
                'added_by_GT_class': {name: int((added & (gt == i)).sum()) for i, name in enumerate(('BG', 'ED', 'NCR', 'ET'))},
            }
        changed = old != new
        results.append({'case_id': key, 'changed_voxels': int(changed.sum()), 'regions': regions,
                        'class_transition_counts': np.bincount((old[changed]*4 + new[changed]).astype(int), minlength=16).reshape(4, 4).tolist()})
    totals = {}
    for head in ('WT', 'TC', 'ET', 'ED', 'NCR'):
        totals[head] = {'mean_gain_pp': float(np.mean([r['regions'][head]['gain_pp'] for r in results]))}
        for field in ('FP_change', 'FN_change', 'correct_FP_removed', 'wrong_TP_removed', 'correct_FN_recovered', 'wrong_FP_added'):
            totals[head][field] = sum(r['regions'][head][field] for r in results)
        for field in ('removed_by_GT_class', 'added_by_GT_class'):
            totals[head][field] = {name: sum(r['regions'][head][field][name] for r in results) for name in ('BG', 'ED', 'NCR', 'ET')}
    result = {'scope': 'exactly four completed validation cases; no test GT used',
              'prediction_source': str(prediction_path), 'gt_source': str(MANIFEST),
              'training_scope_of_old_adapter': 'pilot_train4_v1; not complete train320',
              'cases': results, 'aggregate': totals,
              'interpretation_limit': 'Observed voxel transitions explain the score change; domain shift and small training scope are hypotheses, not separately controlled causes.'}
    output = Path(__file__).parent / 'frozen_gate_val4_error_accounting.json'
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'output': str(output), 'aggregate': totals, 'per_case_WT': [{
        'case_id': r['case_id'], **r['regions']['WT']} for r in results]}, indent=2))


if __name__ == '__main__': main()
