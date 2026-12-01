#!/usr/bin/env python3
"""Fold-0 region-probability audit, stratified by prediction correctness and boundary."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion

ROOT = Path('/root/autodl-tmp/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_200epochs__nnUNetPlans__3d_fullres/fold_0/validation')
OUT = Path('/data02/chujingyi/data/SAM_unet')
CHANNELS = [('WT', lambda y: y > 0), ('TC', lambda y: (y == 2) | (y == 3)), ('ET', lambda y: y == 3)]


def summary(values):
    a = np.asarray(values, dtype=float)
    return {'n': int(len(a)), 'median': float(np.median(a)) if len(a) else None,
            'q25': float(np.quantile(a, .25)) if len(a) else None,
            'q75': float(np.quantile(a, .75)) if len(a) else None}


def main():
    accum = {key: [] for n, _ in CHANNELS for key in (f'{n}_tp_p', f'{n}_fn_p', f'{n}_fp_p',
                                                     f'{n}_edge_p', f'{n}_inner_p', f'{n}_edge_ambiguous',
                                                     f'{n}_inner_ambiguous')}
    n_cases = 0
    for path in sorted(ROOT.glob('*.npz')):
        # nnU-Net stores probabilities as (channels, z, y, x); nibabel returns (x, y, z).
        gt_path = Path('/root/autodl-tmp/data/nnUNet_preprocessed/Dataset137_BraTS2021/gt_segmentations') / (path.stem + '.nii.gz')
        y = np.asarray(nib.load(str(gt_path)).dataobj, dtype=np.uint8).transpose(2, 1, 0)[::2, ::2, ::2]
        with np.load(path) as z:
            p_all = z['probabilities'][:, ::2, ::2, ::2]
        assert p_all.shape[1:] == y.shape
        foreground = y > 0
        box = np.argwhere(foreground)
        lo = np.maximum(box.min(axis=0) - 8, 0)
        hi = np.minimum(box.max(axis=0) + 9, y.shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        y = y[sl]
        for i, (name, gt_fn) in enumerate(CHANNELS):
            p = p_all[i][sl]
            gt = gt_fn(y)
            pred = p >= .5
            edge = gt & ~binary_erosion(gt, iterations=1)
            inner = gt & ~edge
            for kind, mask in (('tp', gt & pred), ('fn', gt & ~pred), ('fp', ~gt & pred),
                               ('edge', edge), ('inner', inner)):
                vals = p[mask]
                if len(vals):
                    accum[f'{name}_{kind}_p'].append(float(np.median(vals)))
            for kind, mask in (('edge', edge), ('inner', inner)):
                if mask.any():
                    accum[f'{name}_{kind}_ambiguous'].append(float(np.mean(np.abs(p[mask] - .5) < .15)))
        n_cases += 1
        if n_cases % 20 == 0:
            print(f'processed {n_cases} validation probabilities', flush=True)
    out = {'n_cases': n_cases, 'sampling': 'Every second voxel in x,y,z; tumor bounding box plus 16 mm margin; one-voxel edge on downsampled grid.',
           'metrics': {key: summary(vals) for key, vals in accum.items()}}
    (OUT / 'confidence_summary.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
