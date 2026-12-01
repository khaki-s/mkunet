"""Zero-training-cost NCR/ET decision-boundary sweep on the 80-case fold-0 validation set.

Reuses the probabilities nnU-Net already saved (validation/*.npz, sigmoid WT/TC/ET at
original resolution). Export rule is nnU-Net's own overwrite cascade with
regions_class_order=[1,2,3]: label 1 where p_WT>t, then 2 where p_TC>t, then 3 where
p_ET>t. Therefore NCR = {p_TC>t_TC} \\ {p_ET>t_ET} and the NCR/ET border is a threshold.

Read-only: nothing under nnUNet_results is modified.
"""
import json
from pathlib import Path

import nibabel as nib
import numpy as np

GT = Path('/root/autodl-tmp/data/nnUNet_preprocessed/Dataset137_BraTS2021/gt_segmentations')
RES = Path('/root/autodl-tmp/data/nnUNet_results/Dataset137_BraTS2021')
RUNS = {'baseline': 'nnUNetTrainer_BraTSAuditBaseline200__nnUNetPlans__3d_fullres',
        'hard': 'nnUNetTrainer_BraTSHard200__nnUNetPlans__3d_fullres'}
OUT = Path('/data02/chujingyi/data/SAM_unet/hard200_followup_20260914')

T_TC = [0.30, 0.40, 0.50, 0.60]
T_ET = [0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90]
MASK_T = 0.25  # strictly below min(T_TC + T_ET), so no positive voxel is dropped


def case_counts(gt_path, npz_path):
    # nibabel gives x,y,z; nnU-Net stores probabilities in SimpleITK z,y,x order.
    gt = np.asarray(nib.load(str(gt_path)).dataobj).transpose(2, 1, 0)
    prob = np.load(str(npz_path))['probabilities']
    if prob.shape[1:] != gt.shape:
        raise ValueError(f'shape mismatch {npz_path.name}: {prob.shape} vs {gt.shape}')
    keep = (gt > 0) | (prob > MASK_T).any(0)
    g = gt[keep]
    p_tc, p_et = prob[1][keep], prob[2][keep]
    del prob, gt
    ref = {'NCR': g == 2, 'ET': g == 3, 'TC': (g == 2) | (g == 3)}
    out = {}
    for t_tc in T_TC:
        tc_pred = p_tc > t_tc
        for t_et in T_ET:
            et_pred = p_et > t_et
            pred = {'NCR': tc_pred & ~et_pred, 'ET': et_pred, 'TC': tc_pred | et_pred}
            entry = {}
            for name in ref:
                r, q = ref[name], pred[name]
                nr, nq = int(r.sum()), int(q.sum())
                inter = int(np.count_nonzero(r & q))
                entry[name] = [inter, nq, nr]
            out[f'{t_tc:.2f}|{t_et:.2f}'] = entry
    return out


def main():
    ids = sorted(p.name[:-4] for p in (RES / RUNS['baseline'] / 'fold_0/validation').glob('*.npz'))
    print(f'{len(ids)} validation cases', flush=True)

    # Sanity gate: thresholding the stored probabilities at 0.50/0.50 must reproduce the
    # NCR/ET Dice already computed from the exported NIfTI labels. If it does not, the
    # sweep is measuring something other than nnU-Net's export rule.
    known = {c['case']: c for c in json.loads((OUT / 'validation_cases.json').read_text())}
    for key in ids[:5]:
        for run in RUNS:
            got = case_counts(GT / f'{key}.nii.gz',
                              RES / RUNS[run] / 'fold_0/validation' / f'{key}.npz')['0.50|0.50']
            for name in ('NCR', 'ET'):
                inter, nq, nr = got[name]
                dice = 2 * inter / (nq + nr) if nq + nr else 1.
                want = known[key][run]['metrics'][name]['dice']
                if abs(dice - want) > 2e-3:
                    raise ValueError(f'{run} {key} {name}: sweep {dice:.5f} vs exported {want:.5f}')
    print('sanity check passed: 0.50/0.50 reproduces exported NIfTI Dice', flush=True)

    counts = {run: {} for run in RUNS}
    for i, key in enumerate(ids):
        for run, folder in RUNS.items():
            counts[run][key] = case_counts(GT / f'{key}.nii.gz',
                                           RES / folder / 'fold_0/validation' / f'{key}.npz')
        if (i + 1) % 10 == 0:
            print(f'  {i + 1}/{len(ids)}', flush=True)
    (OUT / 'threshold_counts.json').write_text(json.dumps(counts) + '\n')
    print('wrote threshold_counts.json', flush=True)


if __name__ == '__main__':
    main()
