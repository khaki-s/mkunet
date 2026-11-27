"""Shared helpers for the addition-gate pipeline (steps 1-5).

Array convention: every volume is a NIfTI array (x, y, z). Probability npz files are
(channel, z, y, x) with channels WT/TC/ET and are transposed on load.
GT is only read through truth_rows(); test GT additionally requires allow_test=True.
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, '/data02/chujingyi/nnUNet')
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.common import (  # noqa: E402
    check_file, file_identity, manifest, read_json, read_labels, same_grid, write_json)
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol import dense  # noqa: E402

ROOT = Path('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113')
MANIFESTS = ROOT / 'manifests'
PROB = ROOT / 'sam_protocol/legacy_prob_v21/probabilities'
WORK = ROOT / 'sam_protocol/addition_gate'
DEPLOY = {'train': ('train320.json', False), 'validation': ('val80.deployment.json', True),
          'test': ('test100.deployment.json', True)}
TRUTH = {'train': 'train320.json', 'validation': 'val80.json', 'test': 'test100.json'}
ED_LABEL = 1          # internal labels: 0 BG, 1 ED, 2 NCR, 3 ET
BLOCK = 16            # piece = candidate component x 16-voxel block
MIN_COMPONENT = 10    # voxels
EPS = 1e-8


MISSING15 = ROOT / 'sam_protocol/legacy_prob_missing15'
MASK_CODE = None      # None: legacy mask-15 pipeline (legacy_prob_v21); 1..15: export_missing15.py outputs
MODALITY_NAMES = ('T1', 'T1ce', 'T2', 'FLAIR')


def configure(mask_code=None):
    """Switch every path and row to one modality subset (bits 1=T1, 2=T1ce, 4=T2, 8=FLAIR)."""
    global MASK_CODE, PROB, WORK
    if mask_code is None:
        MASK_CODE, PROB, WORK = None, ROOT / 'sam_protocol/legacy_prob_v21/probabilities', ROOT / 'sam_protocol/addition_gate'
        return
    if not 1 <= int(mask_code) <= 15:
        raise ValueError('mask code must be 1..15')
    MASK_CODE = int(mask_code)
    PROB = MISSING15                                     # PROB/<split>/mask_XX/<case>.*
    WORK = ROOT / f'sam_protocol/addition_gate_missing15/mask_{MASK_CODE:02d}'


def prob_dir(split):
    return PROB / split if MASK_CODE is None else PROB / split / f'mask_{MASK_CODE:02d}'


def subset_row(row, code):
    """Same construction as export_missing15.subset_row (the receipt binding)."""
    keep = [n for i, n in enumerate(MODALITY_NAMES) if (code >> i) & 1]
    return {'case_id': row['case_id'], 'modalities': {m: row['modalities'][m] for m in keep},
            'availability': [int((code >> i) & 1) for i in range(4)], 'mask_code': int(code)}


def rows(split):
    name, deployment = DEPLOY[split]
    value = manifest(MANIFESTS / name, deployment=deployment, allowed=(split,))
    if MASK_CODE is None:
        return [{**{k: v for k, v in r.items() if k != 'gt'}, 'mask_code': 15} for r in value['cases']]
    out = []
    for r in value['cases']:
        sub = subset_row(r, MASK_CODE)
        receipt = read_json(prob_dir(split) / f'{r["case_id"]}.json')
        if receipt['binding']['row'] != sub or receipt['gt_used'] is not False:
            raise ValueError(f'{r["case_id"]}: mask-{MASK_CODE} export does not match the manifest')
        out.append({**sub, 'prediction': receipt['mask']})
    return out


def truth_rows(split, *, allow_test=False):
    if split == 'test' and not allow_test:
        raise ValueError('Test GT may only be read by score_test100.py')
    value = manifest(MANIFESTS / TRUTH[split], allowed=(split,))
    return {r['case_id']: r for r in value['cases']}


def load_probability(split, row):
    receipt = read_json(prob_dir(split) / f'{row["case_id"]}.json')
    expected = row if MASK_CODE is None else {k: v for k, v in row.items() if k != 'prediction'}
    if receipt['binding']['row'] != expected or receipt['gt_used'] is not False:
        raise ValueError(f'{row["case_id"]}: probability map was made from another input')
    check_file(receipt['probabilities'])
    with np.load(receipt['probabilities']['path']) as z:
        p = z['probabilities']
    return np.ascontiguousarray(p.transpose(0, 3, 2, 1))  # (3, x, y, z)


def load_case(split, row, *, mri=True):
    """Baseline labels, WT/TC probability, optional MRI (4, x, y, z), spacing, reference image."""
    if mri:
        images, labels, reference = dense.load_native(row)
    else:
        check_file(row['prediction'])
        reference = nib.load(row['prediction']['path'])
        labels, images = read_labels(reference), None
    prob = load_probability(split, row)
    if prob.shape[1:] != labels.shape:
        raise ValueError('Probability grid differs from the baseline mask')
    spacing = np.linalg.norm(reference.affine[:3, :3], axis=0)
    return images, labels, prob, spacing, reference


def load_truth(truth_row, reference):
    check_file(truth_row['gt'])
    image = nib.load(truth_row['gt']['path'])
    same_grid(image, reference)
    return read_labels(image)


def candidate_path(split, tau, key):
    return WORK / f'candidates_tau{tau:g}' / split / f'{key}.npz'


def feature_path(split, tau, key):
    return WORK / f'features_tau{tau:g}' / split / f'{key}.npz'


def dice_counts(tp, pred, ref):
    return 1. if pred + ref == 0 else 2. * tp / (pred + ref)


def bootstrap(values, n=10000, seed=0):
    x = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return {'mean': float(x.mean()), 'ci_low': float(np.percentile(means, 2.5)),
            'ci_high': float(np.percentile(means, 97.5)), 'n': int(len(x)),
            'n_improved': int((x > 1e-9).sum()), 'n_worsened': int((x < -1e-9).sum())}


def ball(radius_vox):
    r = int(np.ceil(radius_vox))
    g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    return (g ** 2).sum(0) <= radius_vox ** 2 + 1e-6


__all__ = ['check_file', 'file_identity', 'read_json', 'write_json', 'dense']


# ---------------------------------------------------------------- tables and labels
def piece_truth(split, row, tau, truth_row, reference=None):
    """GT counts per piece and per case (WT). Cached; test only via allow_test upstream."""
    path = WORK / f'labels_tau{tau:g}' / split / f'{row["case_id"]}.npz'
    if path.is_file():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    if reference is None:
        reference = nib.load(row['prediction']['path'])
    base = read_labels(reference) > 0
    gt = load_truth(truth_row, reference) > 0
    with np.load(candidate_path(split, tau, row['case_id'])) as z:
        flat, piece, n_piece = z['flat'], z['piece'], len(z['comp'])
    hit = gt.ravel()[flat]
    out = {'t': np.bincount(piece, weights=hit, minlength=n_piece), 'n': np.bincount(piece, minlength=n_piece).astype(float),
           'T': np.asarray(float((base & gt).sum())), 'P': np.asarray(float(base.sum())), 'G': np.asarray(float(gt.sum())),
           'gt_flat': np.flatnonzero(gt).astype(np.int32)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def load_split(split, tau, *, gpu=True, labels=False, allow_test=False):
    """One row per piece: case_id, piece, comp, cheap (+GPU) features, optional GT counts."""
    import pandas as pd
    truth = truth_rows(split, allow_test=allow_test) if labels else None
    frames, cases = [], {}
    for row in rows(split):
        key = row['case_id']
        with np.load(candidate_path(split, tau, key)) as z:
            X, names, comp = z['X'], [str(n) for n in z['feature_names']], z['comp']
        frame = pd.DataFrame(X, columns=names)
        if gpu:
            with np.load(feature_path(split, tau, key)) as g:
                frame = pd.concat([frame, pd.DataFrame(g['X'], columns=[str(n) for n in g['names']])], axis=1)
        frame.insert(0, 'comp', comp)
        frame.insert(0, 'piece', np.arange(len(comp)))
        frame.insert(0, 'case_id', key)
        info = {'row': row}
        if labels:
            lab = piece_truth(split, row, tau, truth[key])
            frame['t'], frame['n'] = lab['t'], lab['n']
            info.update(T=float(lab['T']), P=float(lab['P']), G=float(lab['G']), gt_flat=lab['gt_flat'])
            D = dice_counts(info['T'], info['P'], info['G'])
            frame['D'] = D
        frames.append(frame)
        cases[key] = info
    return pd.concat(frames, ignore_index=True), cases


FEATURE_SETS = {
    'cheap': lambda cols: [c for c in cols if not c.startswith(('sam', 'nni'))],
    'sam': lambda cols: [c for c in cols if not c.startswith('nni')],
    'nni': lambda cols: [c for c in cols if not c.startswith('sam')],
    'all': lambda cols: list(cols),
}
META = ('case_id', 'piece', 'comp', 't', 'n', 'D', 'score')


def feature_columns(frame, name):
    return FEATURE_SETS[name]([c for c in frame.columns if c not in META and not c.startswith('oof_')])


# ---------------------------------------------------------------- execution of accepted pieces
def case_arrays(split, tau, key, nni=True):
    with np.load(candidate_path(split, tau, key)) as z:
        cand = {'flat': z['flat'], 'piece': z['piece'], 'comp': z['comp']}
    if not nni:
        return cand
    with np.load(feature_path(split, tau, key)) as g:
        cand.update(nni_comp=g['nni_comp'], nni_offsets=g['nni_offsets'], nni_flat=g['nni_flat'],
                    nni_prompts=json.loads(str(g['nni_prompts'])))
    return cand


def _near(points_flat, anchor_flat, shape, radius):
    """Boolean mask: which points lie within `radius` voxels of any anchor voxel."""
    if not len(points_flat) or not len(anchor_flat):
        return np.zeros(len(points_flat), bool)
    from scipy import ndimage
    a = np.stack(np.unravel_index(anchor_flat, shape), 1)
    p = np.stack(np.unravel_index(points_flat, shape), 1)
    r = int(np.ceil(radius))
    lo = np.maximum(np.minimum(a.min(0), p.min(0)) - r, 0)
    hi = np.maximum(a.max(0), p.max(0)) + r + 1
    local = np.zeros(hi - lo, bool)
    local[tuple((a - lo).T)] = True
    local = ndimage.binary_dilation(local, structure=ball(radius))
    return local[tuple((p - lo).T)]


def added_voxels(arm, arrays, accepted, shape, radius=2.):
    """Flat indices (outside baseline WT) added by an execution arm for accepted pieces.

    A  : accepted candidate voxels
    B  : nnInteractive response of a component, limited to `radius` voxels around its accepted pieces
    AB : A union B
    C  : whole nnInteractive response of components whose accepted pieces hold >= 50% of the voxels
    """
    flat, piece, comp = arrays['flat'], arrays['piece'], arrays['comp']
    acc = np.zeros(len(comp), bool)
    acc[accepted] = True
    vox_acc = acc[piece]
    a_set = flat[vox_acc]
    if arm == 'A':
        return a_set
    parts = []
    vcomp = comp[piece]
    for rank, k in enumerate(arrays['nni_comp']):
        resp = arrays['nni_flat'][arrays['nni_offsets'][rank]:arrays['nni_offsets'][rank + 1]]
        in_k = vcomp == k
        k_acc = flat[in_k & vox_acc]
        if not len(k_acc) or not len(resp):
            continue
        if arm in ('B', 'AB'):
            parts.append(resp[_near(resp, k_acc, shape, radius)])
        elif arm == 'C' and len(k_acc) >= .5 * in_k.sum():
            parts.append(resp)
    if arm == 'AB':
        parts.append(a_set)
    if arm not in ('B', 'AB', 'C'):
        raise ValueError(f'Unknown arm {arm}')
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int32)


def gain_pp(info, added):
    """WT Dice change (pp) after adding voxels outside the baseline WT."""
    gt = info['gt_flat']
    pos = np.searchsorted(gt, added)
    hit = int(((pos < len(gt)) & (gt[np.minimum(pos, len(gt) - 1)] == added)).sum()) if len(gt) else 0
    before = dice_counts(info['T'], info['P'], info['G'])
    after = dice_counts(info['T'] + hit, info['P'] + len(added), info['G'])
    return 100. * (after - before)


import json  # noqa: E402  (used by case_arrays)
