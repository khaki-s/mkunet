"""Feasibility check per modality subset on val80 (GT used only to compute bounds).

For every mask code and region (WT/TC/ET), relative to the exported baseline:
  base       baseline Dice
  add_or{t}  voxel oracle: add only true-tumour voxels among p>=t outside the region
  add_all{t} add every p>=t voxel outside the region
  prec{t}    candidate precision; cov{t} fraction of missed GT voxels that are candidates
  del_or     perfect deletion of false-positive voxels inside the region (upper bound)
  thr{t}     re-threshold the probability at t (GT-free, can be chosen on val80)
Output: <out>/per_case.csv and summary.csv/json.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ag_common as C  # noqa: E402

TAUS = (0.1, 0.2, 0.3)
THRS = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)
REGIONS = ('WT', 'TC', 'ET')


def region(lab, r):
    return lab > 0 if r == 'WT' else (lab >= 2 if r == 'TC' else lab == 3)


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 1. if s == 0 else 2. * int((a & b).sum()) / s


def one(job):
    code, row, truth_row = job
    C.configure(code)
    _, lab, prob, _, ref = C.load_case('validation', row, mri=False)
    gt = C.load_truth(truth_row, ref)
    recs = []
    for i, r in enumerate(REGIONS):
        b, g, p = region(lab, r), region(gt, r), prob[i]
        d0, fn = dice(b, g), int((g & ~b).sum())
        rec = {'mask': code, 'case_id': row['case_id'], 'region': r, 'base': 100 * d0,
               'del_or': 100 * (dice(b & g, g) - d0)}
        for t in TAUS:
            cand = (p >= t) & ~b
            hit = cand & g
            rec[f'add_or{t}'] = 100 * (dice(b | hit, g) - d0)
            rec[f'add_all{t}'] = 100 * (dice(b | cand, g) - d0)
            rec[f'prec{t}'] = int(hit.sum()) / max(int(cand.sum()), 1)
            rec[f'cov{t}'] = int(hit.sum()) / max(fn, 1)
        for t in THRS:
            rec[f'thr{t}'] = 100 * (dice(p >= t, g) - d0)
        recs.append(rec)
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--masks', type=int, nargs='+', default=list(range(1, 16)))
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--output', default=str(C.ROOT / 'sam_protocol/addition_gate_missing15/bounds_val80'))
    a = ap.parse_args()
    truth = C.truth_rows('validation')
    jobs = []
    for code in a.masks:
        C.configure(code)
        jobs += [(code, r, truth[r['case_id']]) for r in C.rows('validation')]
    with Pool(a.workers) as pool:
        frame = pd.DataFrame([x for recs in pool.imap_unordered(one, jobs, chunksize=2) for x in recs])
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    frame.sort_values(['mask', 'region', 'case_id']).to_csv(out / 'per_case.csv', index=False)
    summary = frame.drop(columns='case_id').groupby(['mask', 'region']).mean().reset_index()
    summary['n'] = frame.groupby(['mask', 'region']).size().values
    thr_cols = [f'thr{t}' for t in THRS]
    summary['best_thr'] = [THRS[int(np.argmax(v))] for v in summary[thr_cols].values]
    summary['best_thr_gain'] = summary[thr_cols].max(1)
    summary.to_csv(out / 'summary.csv', index=False)
    C.write_json(out / 'summary.json', summary.to_dict(orient='records'))
    cols = ['mask', 'region', 'n', 'base', 'add_or0.2', 'add_all0.2', 'prec0.2', 'cov0.2', 'del_or', 'best_thr',
            'best_thr_gain']
    print(summary[cols].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
