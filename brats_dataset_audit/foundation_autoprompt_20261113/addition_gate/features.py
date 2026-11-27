"""Step 2: GT-free SAM3 and nnInteractive evidence for each addition candidate piece.

SAM3 (frozen, 2D, official 1008 encoder): on every axial slice that holds candidate
voxels, prompt with the baseline WT slice (SDF soft mask + distance-centre positive
points) and a box covering baseline+candidates. Feature = fraction of a piece that SAM3
labels tumour, plus SAM3's IoU score.

nnInteractive (frozen, original 192^3): for the top-K candidate components (by
probability mass), one positive point (deepest high-probability voxel) + same-slice box
on top of the baseline WT seed. The added voxels are cached for execution arms B/C/D.
"""
import argparse
import fcntl
from time import monotonic

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

import ag_common as C
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_dense import prompt_geometry
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol import (
    background, image_memory)
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol import \
    candidates as native

WT_PREFERENCE = C.dense.PREFERRED_MODALITIES[0]   # FLAIR > T2 > T1ce > T1 for whole tumour
GPU_NAMES_BASE = ['nni_ran', 'nni_cov', 'nni_ratio', 'nni_spill', 'nni_rank']


def wt_channel(availability):
    """Best available modality for WT evidence (index into T1/T1ce/T2/FLAIR)."""
    return next(i for i in WT_PREFERENCE if availability[i])


def sam_channels(requested, availability):
    """Requested SAM3 modalities that exist; fall back to the WT channel. Names keep the slot index."""
    if requested == ['auto']:
        return [wt_channel(availability)]
    present = [int(m) for m in requested if availability[int(m)]]
    return present or [wt_channel(availability)]


def gpu_names(sam_modalities):
    names = []
    for m in sam_modalities:
        names += [f'sam{m}_frac', f'sam{m}_score', f'sam{m}_slice_grow']
    return names + GPU_NAMES_BASE


def prompt_for_component(local, prob_local, origin, spacing):
    depth = ndimage.distance_transform_edt(np.pad(local, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    priority = np.where(local, depth * (0.5 + prob_local), -1)
    point_local = np.asarray(np.unravel_index(np.argmax(priority), local.shape))
    z = int(point_local[2])
    xy = np.argwhere(local[:, :, z])
    lo = np.maximum(xy.min(0) - 3, point_local[:2] - 24)
    hi = np.minimum(xy.max(0) + 4, point_local[:2] + 25)
    point = point_local + origin
    box = [[int(a + o), int(b + o)] for a, b, o in zip(lo, hi, origin[:2])] + [[int(point[2]), int(point[2]) + 1]]
    return {'point': [int(v) for v in point], 'box': box, 'positive': True}


@torch.inference_mode()
def sam_slices(model, processor, mask_size, gray_volume, base, cand, spacing):
    """Return per-voxel SAM3 tumour flag, slice score and growth for candidate voxels."""
    fg = np.zeros(base.shape, bool)
    score = np.zeros(base.shape[2], np.float32)
    grow = np.zeros(base.shape[2], np.float32)
    for z in np.flatnonzero(cand.any(axis=(0, 1))):
        seed, c = base[:, :, z], cand[:, :, z]
        union = seed | c
        coords = np.argwhere(union)
        lo, hi = np.maximum(coords.min(0) - 4, 0), np.minimum(coords.max(0) + 4, np.asarray(union.shape) - 1)
        box = np.asarray([lo[1], lo[0], hi[1], hi[0]], np.float32)
        points, _ = prompt_geometry(seed if seed.any() else c, padding=4, max_points=3)
        labels = np.ones(len(points), np.int32)
        prior = C.dense.soft_prompts(seed, mask_size, spacing[:2])[0] if seed.any() else None
        gray = (gray_volume[:, :, z] * 255).astype(np.uint8)
        with torch.autocast('cuda', dtype=torch.float16):
            state = processor.set_image(Image.fromarray(np.repeat(gray[..., None], 3, axis=-1)))
            masks, iou, _ = model.predict_inst(state, point_coords=points, point_labels=labels, box=box,
                                               mask_input=prior, multimask_output=True, return_logits=False,
                                               normalize_coords=True)
        masks, iou = np.asarray(masks) > 0, np.asarray(iou).reshape(-1)
        best = int(np.argmax(np.where(np.isfinite(iou), iou, -np.inf)))
        fg[:, :, z] = masks[best]
        score[z] = iou[best]
        grow[z] = (masks[best] & ~seed).sum() / max(seed.sum(), 1)
    return fg, score, grow


def nni_components(backend, image, base, prob_wt, flat, piece, pcomp, spacing, top_k, min_vox):
    """Run one positive point+box per top component; return added-voxel sets."""
    vcomp = pcomp[piece]
    mass = np.bincount(vcomp, weights=prob_wt.ravel()[flat])
    size = np.bincount(vcomp)
    order = [k for k in np.argsort(-mass) if size[k] >= min_vox][:top_k]
    backend.engine.set_image(np.ascontiguousarray(image[None], dtype=np.float32))
    run, offsets, added_all, prompts = [], [0], [], []
    for k in order:
        voxels = np.unravel_index(flat[vcomp == k], base.shape)
        origin = np.asarray([v.min() for v in voxels])
        stop = np.asarray([v.max() + 1 for v in voxels])
        local = np.zeros(stop - origin, bool)
        local[tuple(v - o for v, o in zip(voxels, origin))] = True
        window = tuple(slice(a, b) for a, b in zip(origin, stop))
        prompt = prompt_for_component(local, prob_wt[window], origin, spacing)
        out = backend.finite(base, prompt)
        added = np.flatnonzero(out & ~base).astype(np.int32)
        run.append(int(k))
        added_all.append(added)
        offsets.append(offsets[-1] + len(added))
        prompts.append(prompt)
    flat_added = np.concatenate(added_all) if added_all else np.zeros(0, np.int32)
    return np.asarray(run, np.int32), np.asarray(offsets, np.int64), flat_added, prompts


def build(split, row, tau, sam, backend, args):
    source = C.candidate_path(split, tau, row['case_id'])
    for _ in range(360):  # step 1 may still be writing this split
        if source.is_file():
            break
        __import__('time').sleep(10)
    cand_file = np.load(source)
    flat, piece, pcomp = cand_file['flat'], cand_file['piece'], cand_file['comp']
    N = len(pcomp)
    modalities = sam_channels(args.sam_modalities, row['availability'])
    names = gpu_names(modalities)
    out = {'names': np.asarray(names)}
    if N == 0:
        out.update(X=np.zeros((0, len(names)), np.float32), nni_comp=np.zeros(0, np.int32),
                   nni_offsets=np.zeros(1, np.int64), nni_flat=np.zeros(0, np.int32), nni_prompts=np.asarray('[]'))
        return out
    images, labels, prob, spacing, _ = C.load_case(split, row)
    base = labels > 0
    cand = np.zeros(base.shape, bool)
    cand.ravel()[flat] = True
    count = np.bincount(piece, minlength=N).astype(float)
    F = {}
    model, processor, mask_size = sam
    scaled = background._normalize(images, set(modalities))
    z_of = np.unravel_index(flat, base.shape)[2]
    for m in modalities:
        fg, score, grow = sam_slices(model, processor, mask_size, scaled[m], base, cand, spacing)
        F[f'sam{m}_frac'] = np.bincount(piece, weights=fg.ravel()[flat], minlength=N) / count
        F[f'sam{m}_score'] = np.bincount(piece, weights=score[z_of], minlength=N) / count
        F[f'sam{m}_slice_grow'] = np.bincount(piece, weights=grow[z_of], minlength=N) / count
    run, offsets, flat_added, prompts = nni_components(backend, images[wt_channel(row['availability'])], base, prob[0],
                                                       flat, piece,
                                                       pcomp, spacing, args.top_k, args.min_component)
    nni_ran, nni_cov = np.zeros(N), np.full(N, np.nan)
    nni_ratio, nni_spill, nni_rank = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
    vcomp = pcomp[piece]
    for rank, k in enumerate(run):
        added = flat_added[offsets[rank]:offsets[rank + 1]]
        members = np.flatnonzero(pcomp == k)
        inside = np.isin(flat, added) & (vcomp == k)
        cov = np.bincount(piece[inside], minlength=N)[members] / count[members]
        comp_size = (vcomp == k).sum()
        nni_ran[members], nni_cov[members], nni_rank[members] = 1., cov, rank
        nni_ratio[members] = len(added) / comp_size
        nni_spill[members] = (~cand.ravel()[added]).sum() / max(len(added), 1)
    F.update(nni_ran=nni_ran, nni_cov=nni_cov, nni_ratio=nni_ratio, nni_spill=nni_spill, nni_rank=nni_rank)
    import json
    out.update(X=np.stack([F[n] for n in names], 1).astype(np.float32), nni_comp=run, nni_offsets=offsets,
               nni_flat=flat_added, nni_prompts=np.asarray(json.dumps(prompts)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', required=True, choices=('train', 'validation', 'test'))
    ap.add_argument('--tau', type=float, default=0.2)
    ap.add_argument('--sam-modalities', nargs='+', default=['3'],
                    help="slot indices 0=T1 1=T1ce 2=T2 3=FLAIR, or 'auto' (best available for WT)")
    ap.add_argument('--mask-code', type=int, help='modality subset 1..15 (missing15 exports); default legacy mask 15')
    ap.add_argument('--top-k', type=int, default=8)
    ap.add_argument('--min-component', type=int, default=30)
    ap.add_argument('--shard-index', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--reverse', action='store_true')
    args = ap.parse_args()
    C.configure(args.mask_code)
    selected = C.rows(args.split)[args.shard_index::args.num_shards]
    selected = (selected[::-1] if args.reverse else selected)[:args.limit]
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    sam, backend, started = None, None, monotonic()
    for row in selected:
        key = row['case_id']
        path = C.feature_path(args.split, args.tau, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path.with_suffix('.lock'), 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file():
                continue
            if sam is None:
                model, processor = image_memory.load_image_only(device)
                sam = (model, processor, model.inst_interactive_predictor.model.sam_prompt_encoder.mask_input_size)
                backend = native.NativeExecutor(str(device))
            t = monotonic()
            out = build(args.split, row, args.tau, sam, backend, args)
            tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, **out)
            tmp.replace(path)
            print(f'{args.split} {key}: {len(out["X"])} pieces, {len(out["nni_comp"])} nnInteractive calls, '
                  f'{monotonic() - t:.1f}s (total {monotonic() - started:.0f}s, '
                  f'peak {torch.cuda.max_memory_reserved(device) / 2**30:.2f} GiB)', flush=True)


if __name__ == '__main__':
    main()
