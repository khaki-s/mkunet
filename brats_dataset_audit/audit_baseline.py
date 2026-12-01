#!/usr/bin/env python3
"""Summarize existing nnU-Net fold-0 validation without touching training data."""
import json
from pathlib import Path

import numpy as np

ROOT = Path('/root/autodl-tmp/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_200epochs__nnUNetPlans__3d_fullres')
OUT = Path('/data02/chujingyi/data/SAM_unet')


def stats(a):
    a = np.asarray(a, dtype=float)
    return {'n': len(a), 'median': float(np.median(a)), 'q25': float(np.quantile(a, .25)),
            'q75': float(np.quantile(a, .75)), 'mean': float(np.mean(a)),
            'min': float(np.min(a)), 'max': float(np.max(a))}


def main():
    obj = json.loads((ROOT / 'fold_0/validation/summary.json').read_text())
    cases = []
    for item in obj['metric_per_case']:
        m = item['metrics']
        wt, tc, et = (m[k] for k in ('(1, 2, 3)', '(2, 3)', '(3,)'))
        row = {'case': Path(item['prediction_file']).stem.replace('.nii', '')}
        for name, v in (('WT', wt), ('TC', tc), ('ET', et)):
            for key in ('Dice', 'FN', 'FP', 'TP', 'n_ref', 'n_pred'):
                row[f'{name}_{key}'] = v[key]
        row['NCR_ref'] = tc['n_ref'] - et['n_ref']
        row['ED_ref'] = wt['n_ref'] - tc['n_ref']
        row['ET_ref'] = et['n_ref']
        cases.append(row)
    out = {'n_cases': len(cases), 'note': 'Fold 0 only. Dice are region Dice, not exclusive-class Dice.',
           'summary': {}, 'cases': cases}
    for name in ('WT', 'TC', 'ET'):
        out['summary'][f'{name}_Dice'] = stats([r[f'{name}_Dice'] for r in cases])
        out['summary'][f'{name}_n_ref'] = stats([r[f'{name}_n_ref'] for r in cases])
        out['summary'][f'{name}_empty'] = sum(r[f'{name}_n_ref'] == 0 for r in cases)
    for name in ('NCR', 'ED', 'ET'):
        out['summary'][f'{name}_ref'] = stats([r[f'{name}_ref'] for r in cases])
        out['summary'][f'{name}_empty'] = sum(r[f'{name}_ref'] == 0 for r in cases)
    for name in ('WT', 'TC', 'ET'):
        q = np.quantile([r[f'{name}_n_ref'] for r in cases], [0, .25, .5, .75, 1])
        by = {}
        for i in range(4):
            subset = [r[f'{name}_Dice'] for r in cases if q[i] <= r[f'{name}_n_ref'] <= q[i + 1]]
            by[f'Q{i+1}'] = stats(subset)
        out['summary'][f'{name}_dice_by_volume_quartile'] = by
    (OUT / 'baseline_summary.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out['summary'], indent=2))


if __name__ == '__main__':
    main()
