#!/usr/bin/env python3
"""Reproducible descriptive audit of raw BraTS2021 volumes (no model training)."""
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path('/root/autodl-tmp/data/BraTS2021_Training_Data-500')
OUT = Path('/data02/chujingyi/data/SAM_unet')
MODS = ('t1', 't1ce', 't2', 'flair')
LABELS = (0, 1, 2, 4)
RNG = np.random.default_rng(20260913)


def sample_indices(mask, n=12000):
    ix = np.flatnonzero(mask)
    if len(ix) > n:
        ix = RNG.choice(ix, size=n, replace=False)
    return ix


def qsummary(rows, field):
    a = np.array([r[field] for r in rows if r.get(field) is not None], dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return None
    return {'n': len(a), 'median': float(np.median(a)),
            'q25': float(np.quantile(a, .25)), 'q75': float(np.quantile(a, .75)),
            'mean': float(np.mean(a))}


def main():
    OUT.mkdir(exist_ok=True)
    partial = OUT / 'per_case_partial.jsonl'
    failure_file = OUT / 'failed_cases.jsonl'
    rows = [json.loads(line) for line in partial.read_text().splitlines()] if partial.exists() else []
    failures = [json.loads(line) for line in failure_file.read_text().splitlines()] if failure_file.exists() else []
    seen = {r['case'] for r in rows} | {r['case'] for r in failures}
    cases = sorted(p for p in ROOT.iterdir() if p.is_dir())
    for ci, case in enumerate(cases):
        if case.name in seen:
            continue
        try:
            seg_img = nib.load(str(case / f'{case.name}_seg.nii.gz'))
            seg = np.asarray(seg_img.dataobj).astype(np.uint8)
            brain = np.zeros(seg.shape, dtype=bool)
            images = {}
            for mod in MODS:
                images[mod] = np.asarray(nib.load(str(case / f'{case.name}_{mod}.nii.gz')).dataobj, dtype=np.float32)
                brain |= images[mod] != 0
            nbrain = int(brain.sum())
            counts = {k: int(np.count_nonzero(seg == k)) for k in LABELS}
            base = {'case': case.name, 'shape': str(seg.shape),
                    'spacing': str(seg_img.header.get_zooms()[:3]),
                    'brain_n': nbrain, 'unknown_n': int(np.count_nonzero(~np.isin(seg, LABELS)))}
            for k in LABELS:
                base[f'n_{k}'] = counts[k]
                base[f'frac_brain_{k}'] = counts[k] / nbrain if k != 0 else int(np.count_nonzero((seg == 0) & brain)) / nbrain
            base['ed_wt_frac'] = counts[2] / max(1, counts[1] + counts[2] + counts[4])
            base['et_wt_frac'] = counts[4] / max(1, counts[1] + counts[2] + counts[4])
            base['ncr_wt_frac'] = counts[1] / max(1, counts[1] + counts[2] + counts[4])
            class_ix = {k: sample_indices((seg == k) & brain) for k in LABELS}
            segflat = seg.ravel()
            shape = seg.shape
            strides = (shape[1] * shape[2], shape[2], 1)
            for mod in MODS:
                x = images[mod]
                vals = x[brain]
                mu = float(np.mean(vals, dtype=np.float64))
                sd = float(np.std(vals, dtype=np.float64))
                z = (x - mu) / max(sd, 1e-6)
                zflat = z.ravel()
                base[f'{mod}_brain_mean_raw'] = mu
                base[f'{mod}_brain_sd_raw'] = sd
                for k, ix in class_ix.items():
                    prefix = f'{mod}_{k}'
                    if not len(ix):
                        continue
                    v = zflat[ix]
                    base[f'{prefix}_zmed'] = float(np.median(v))
                    base[f'{prefix}_ziqr'] = float(np.quantile(v, .75) - np.quantile(v, .25))
                    # The 6-neighbour residual is a local high-spatial-frequency / sharpness proxy.
                    xyz = np.unravel_index(ix, shape)
                    valid = np.ones(len(ix), dtype=bool)
                    for d in range(3):
                        valid &= (xyz[d] > 0) & (xyz[d] < shape[d] - 1)
                    ix2 = ix[valid]
                    if len(ix2) == 0:
                        continue
                    neigh = np.stack([zflat[ix2 + s] for s in strides] +
                                     [zflat[ix2 - s] for s in strides], axis=0)
                    neigh_seg = np.stack([segflat[ix2 + s] for s in strides] +
                                         [segflat[ix2 - s] for s in strides], axis=0)
                    interior = np.all(neigh_seg == k, axis=0)
                    base[f'{prefix}_interior_frac'] = float(np.mean(interior))
                    if np.any(interior):
                        hf = np.abs(zflat[ix2[interior]] - neigh[:, interior].mean(axis=0))
                        base[f'{prefix}_hfmed'] = float(np.median(hf))
                    boundary = ~interior
                    if np.any(boundary):
                        different = neigh_seg[:, boundary] != k
                        diff = np.abs(neigh[:, boundary] - zflat[ix2[boundary]][None])
                        base[f'{prefix}_boundary_contrast'] = float(np.median(diff[different]))
                del x, z, vals
            rows.append(base)
            with partial.open('a') as f:
                f.write(json.dumps(base) + '\n')
            if (ci + 1) % 25 == 0:
                print(f'processed {ci + 1}/{len(cases)}', flush=True)
        except Exception as exc:
            failure = {'case': case.name, 'error': str(exc)}
            failures.append(failure)
            with failure_file.open('a') as f:
                f.write(json.dumps(failure) + '\n')
            print(f'FAILED {case.name}: {exc}', flush=True)
    with (OUT / 'per_case.csv').open('w', newline='') as f:
        cols = sorted(set().union(*(r.keys() for r in rows)))
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    fields = sorted(set().union(*(r.keys() for r in rows)) - {'case', 'shape', 'spacing'})
    summary = {'n_cases': len(rows), 'n_scanned_cases': len(cases), 'failed_cases': failures, 'shape_counts': {}, 'spacing_counts': {},
               'metrics': {key: qsummary(rows, key) for key in fields}}
    for r in rows:
        summary['shape_counts'][r['shape']] = summary['shape_counts'].get(r['shape'], 0) + 1
        summary['spacing_counts'][r['spacing']] = summary['spacing_counts'].get(r['spacing'], 0) + 1
    (OUT / 'dataset_summary.json').write_text(json.dumps(summary, indent=2))
    print('done', flush=True)


if __name__ == '__main__':
    main()
