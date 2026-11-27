"""Paired Dice of baseline vs. new label maps (WT/TC/ET/ED/NCR), with bootstrap CI.

For test100 pass --allow-test; the baseline mean is checked against
fold_0/test100_15_modalities/summary.json (mask_15) to make sure both use the same masks.
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

import ag_common as C

REGIONS = {'WT': (1, 2, 3), 'TC': (2, 3), 'ET': (3,), 'ED': (1,), 'NCR': (2,)}
SUMMARY = Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/'
               'nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/'
               'fold_0/test100_15_modalities/summary.json')


def dice(a, b):
    s = a.sum() + b.sum()
    return 1. if s == 0 else 2. * (a & b).sum() / s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', required=True, choices=('validation', 'test'))
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--allow-test', action='store_true')
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    truth = C.truth_rows(a.split, allow_test=a.allow_test)
    records = []
    for row in C.rows(a.split):
        key = row['case_id']
        ref = nib.load(row['prediction']['path'])
        before = C.read_labels(ref)
        after_img = nib.load(Path(a.predictions) / f'{key}.nii.gz')
        C.same_grid(after_img, ref)
        after = C.read_labels(after_img)
        gt = C.load_truth(truth[key], ref)
        for region, values in REGIONS.items():
            g = np.isin(gt, values)
            d0, d1 = dice(np.isin(before, values), g), dice(np.isin(after, values), g)
            records.append({'case_id': key, 'region': region, 'baseline': d0, 'new': d1, 'gain_pp': 100 * (d1 - d0)})
    df = pd.DataFrame(records)
    df.to_csv(Path(a.output).with_suffix('.per_case.csv'), index=False)
    report = {'split': a.split, 'n_cases': int(df['case_id'].nunique()), 'regions': {}}
    for region, sub in df.groupby('region', sort=False):
        report['regions'][region] = {'baseline_dice': float(100 * sub['baseline'].mean()),
                                     'new_dice': float(100 * sub['new'].mean()), **C.bootstrap(sub['gain_pp'].values)}
    if a.split == 'test':
        ref = {x['region']: 100 * x['dice_mean'] for x in C.read_json(SUMMARY)['by_mask'] if x['mask_code'] == 15}
        report['summary_json_baseline'] = ref
        for region in ('WT', 'TC', 'ET'):
            if abs(ref[region] - report['regions'][region]['baseline_dice']) > 1e-3:
                raise ValueError(f'{region} baseline differs from summary.json: {ref[region]} vs '
                                 f'{report["regions"][region]["baseline_dice"]}')
    C.write_json(a.output, report)
    for region, r in report['regions'].items():
        print(f"{region}: {r['baseline_dice']:.4f} -> {r['new_dice']:.4f} ({r['mean']:+.4f} pp, "
              f"CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}], {r['n_improved']} up / {r['n_worsened']} down)")


if __name__ == '__main__':
    main()
