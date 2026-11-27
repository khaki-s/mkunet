"""Step 1: GT-free addition candidates and cheap features (probability, shape, MRI).

Candidate voxels: p_WT >= tau, outside the baseline WT, inside visible brain.
Components (26-connected, >= MIN_COMPONENT voxels) are split into pieces by a
16-voxel grid so that the gate can accept part of a long rim around the tumour.
Output per case: candidates_tau<t>/<split>/<case>.npz with
  flat   int32 [V]  flat (x,y,z) C-order indices of candidate voxels
  piece  int32 [V]  piece id of each voxel
  comp   int32 [N]  component id of each piece
  X      f32  [N,F] cheap features, names in feature_names
"""
import argparse
from multiprocessing import Pool

import numpy as np
from scipy import ndimage

import ag_common as C

NAMES = ['n_vox', 'log_n_vox', 'p_mean', 'p_max', 'p_min', 'p_std', 'ptc_mean',
         'dist_mean', 'dist_min', 'dist_max', 'dist_tc_mean',
         'comp_n_vox', 'comp_p_mean', 'comp_dist_min', 'piece_frac_comp', 'comp_n_pieces',
         'm0_z_brain', 'm1_z_brain', 'm2_z_brain', 'm3_z_brain',
         'm0_z_ed', 'm1_z_ed', 'm2_z_ed', 'm3_z_ed', 'm3_rim_diff', 'm2_rim_diff',
         'case_base_ml', 'case_ed_frac', 'case_unc_frac', 'case_cand_ml', 'case_cand_over_wt',
         'case_n_pieces', 'case_ring_p']


def _mean(values, index, n):
    count = np.bincount(index, minlength=n)
    return np.bincount(index, weights=values, minlength=n) / np.maximum(count, 1)


def build(split, row, tau):
    images, labels, prob, spacing, _ = C.load_case(split, row)
    base, p, ptc = labels > 0, prob[0], prob[1]
    brain = images.any(0)
    cand = (p >= tau) & ~base & brain
    comp_map, n = ndimage.label(cand, ndimage.generate_binary_structure(3, 3))
    sizes = np.bincount(comp_map.ravel(), minlength=n + 1)
    keep = sizes >= C.MIN_COMPONENT
    keep[0] = False
    remap = np.zeros(n + 1, np.int32)
    remap[keep] = np.arange(1, keep.sum() + 1)
    comp_map = remap[comp_map]
    flat = np.flatnonzero(comp_map).astype(np.int32)
    voxel_ml = float(np.prod(spacing)) / 1e3
    if not len(flat):
        return {'flat': flat, 'piece': flat.copy(), 'comp': np.zeros(0, np.int32),
                'X': np.zeros((0, len(NAMES)), np.float32), 'feature_names': np.asarray(NAMES)}
    xyz = np.unravel_index(flat, base.shape)
    blocks = [int(np.ceil(s / C.BLOCK)) for s in base.shape]
    block = (xyz[0] // C.BLOCK) * blocks[1] * blocks[2] + (xyz[1] // C.BLOCK) * blocks[2] + xyz[2] // C.BLOCK
    vcomp = comp_map.ravel()[flat]
    keys, piece = np.unique(vcomp.astype(np.int64) * int(np.prod(blocks)) + block, return_inverse=True)
    piece = piece.astype(np.int32)
    N = len(keys)
    pcomp = (keys // int(np.prod(blocks))).astype(np.int32)

    dist = ndimage.distance_transform_edt(~base, sampling=spacing) if base.any() else np.full(base.shape, 99.)
    core = labels >= 2
    dist_tc = ndimage.distance_transform_edt(~core, sampling=spacing) if core.any() else np.full(base.shape, 99.)
    inner = ndimage.distance_transform_edt(base, sampling=spacing) if base.any() else np.zeros(base.shape)
    rim = base & (inner <= 3.)
    ed = labels == 1
    ed = ed if ed.sum() >= 50 else base
    pv, dv = p.ravel()[flat], dist.ravel()[flat]
    count = np.bincount(piece, minlength=N).astype(float)
    idx = np.arange(1, N + 1)
    F = {'n_vox': count, 'log_n_vox': np.log1p(count),
         'p_mean': _mean(pv, piece, N),
         'p_max': ndimage.maximum(pv, piece + 1, idx), 'p_min': ndimage.minimum(pv, piece + 1, idx),
         'ptc_mean': _mean(ptc.ravel()[flat], piece, N),
         'dist_mean': _mean(dv, piece, N),
         'dist_min': ndimage.minimum(dv, piece + 1, idx), 'dist_max': ndimage.maximum(dv, piece + 1, idx),
         'dist_tc_mean': _mean(dist_tc.ravel()[flat], piece, N)}
    F['p_std'] = np.sqrt(np.maximum(_mean(pv ** 2, piece, N) - F['p_mean'] ** 2, 0))
    ccount = np.bincount(vcomp, minlength=pcomp.max() + 1).astype(float)
    cpmean = np.bincount(vcomp, weights=pv, minlength=len(ccount)) / np.maximum(ccount, 1)
    cdmin = np.full(len(ccount), np.inf)
    np.minimum.at(cdmin, vcomp, dv)
    cpieces = np.bincount(pcomp, minlength=len(ccount)).astype(float)
    F.update({'comp_n_vox': ccount[pcomp], 'comp_p_mean': cpmean[pcomp], 'comp_dist_min': cdmin[pcomp],
              'piece_frac_comp': count / ccount[pcomp], 'comp_n_pieces': cpieces[pcomp]})
    for m in range(4):
        image = images[m]
        values = image[brain]
        mu, sd = float(values.mean()), float(values.std()) + 1e-6
        mu_ed, sd_ed = float(image[ed].mean()) if ed.any() else mu, float(image[ed].std()) + 1e-6 if ed.any() else sd
        iv = image.ravel()[flat]
        F[f'm{m}_z_brain'] = _mean((iv - mu) / sd, piece, N)
        F[f'm{m}_z_ed'] = _mean((iv - mu_ed) / sd_ed, piece, N)
        if m in (2, 3):
            ref = float(image[rim].mean()) if rim.any() else mu
            F[f'm{m}_rim_diff'] = _mean((iv - ref) / sd, piece, N)
    ring = (~base) & brain & (dist <= 2.)
    case = {'case_base_ml': base.sum() * voxel_ml, 'case_ed_frac': (labels == 1).sum() / max(base.sum(), 1),
            'case_unc_frac': float((p[base] < .8).mean()) if base.any() else 0.,
            'case_cand_ml': len(flat) * voxel_ml, 'case_cand_over_wt': len(flat) / max(base.sum(), 1),
            'case_n_pieces': N, 'case_ring_p': float(p[ring].mean()) if ring.any() else 0.}
    for k, v in case.items():
        F[k] = np.full(N, v, float)
    X = np.stack([np.asarray(F[k], float) for k in NAMES], 1).astype(np.float32)
    return {'flat': flat, 'piece': piece, 'comp': pcomp, 'X': X, 'feature_names': np.asarray(NAMES)}


def run_one(job):
    split, row, tau = job
    path = C.candidate_path(split, tau, row['case_id'])
    if path.is_file():
        return row['case_id'], 'cached'
    path.parent.mkdir(parents=True, exist_ok=True)
    out = build(split, row, tau)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **out)
    tmp.replace(path)
    return row['case_id'], f'{len(out["comp"])} pieces, {len(out["flat"])} voxels'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', required=True, choices=('train', 'validation', 'test'))
    ap.add_argument('--tau', type=float, nargs='+', default=[0.2])
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--mask-code', type=int, help='modality subset 1..15 (missing15 exports); default legacy mask 15')
    a = ap.parse_args()
    C.configure(a.mask_code)
    selected = C.rows(a.split)[:a.limit]
    jobs = [(a.split, r, t) for t in a.tau for r in selected]
    with Pool(a.workers) as pool:
        for key, msg in pool.imap_unordered(run_one, jobs):
            print(f'{a.split} {key}: {msg}', flush=True)


if __name__ == '__main__':
    main()
