"""Export LegacyV2Loss300 masks + probabilities for every modality subset (mask codes 1..15).

Same predictor path as fold_0/test100_15_modalities (MissingModalityPredictor: missing
channels are never opened, zeroed after normalisation, modality_mask passed to the network,
mirror TTA). Jobs = (mask, case) pairs, sharded; per-job file lock; finished jobs are skipped.
Output: <output>/<split>/mask_XX/<case>.{nii.gz,npz,json}. GT is never read.
Mask code bits: 1=T1, 2=T1ce, 4=T2, 8=FLAIR.
"""
import argparse
import fcntl
import os
import sys
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import nibabel as nib  # noqa: E402
import torch

from nnunetv2.inference.export_prediction import export_prediction_from_logits
from nnunetv2.utilities.brats2021_audit.missing_modality import MASK_CODES, MODALITIES, mask_codes
from nnunetv2.utilities.brats2021_audit.missing_predictor import load_predictor, preprocess_available_case
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.common import (
    FOUNDATION_OUTPUT_ROOT, file_identity, manifest, read_json, read_labels, write_json)

ROOT = FOUNDATION_OUTPUT_ROOT
MANIFESTS = {'train': ('train320.json', False), 'validation': ('val80.deployment.json', True),
             'test': ('test100.deployment.json', True)}
MODEL = Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/'
             'nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres')


def subset_row(row, code):
    """Label-free row restricted to the modalities of `code` (no baseline prediction field)."""
    keep = [name for i, name in enumerate(MODALITIES) if (code >> i) & 1]
    return {'case_id': row['case_id'], 'modalities': {m: row['modalities'][m] for m in keep},
            'availability': [int((code >> i) & 1) for i in range(4)], 'mask_code': int(code)}


def split_rows(split, project=ROOT):
    name, deployment = MANIFESTS[split]
    value = manifest(project / 'manifests' / name, deployment=deployment, allowed=(split,))
    return value['cases']


def assigned_codes(index, per_case):
    """Balanced design: case i gets per_case consecutive codes of MASK_CODES (cyclic).
    With 320 cases and per_case=6 every code appears exactly 128 times."""
    if not per_case:
        return set(MASK_CODES)
    return {MASK_CODES[(index * per_case + j) % len(MASK_CODES)] for j in range(per_case)}


def run(args):
    cases = split_rows(args.split, args.project)
    jobs = [(code, row) for code in args.masks for i, row in enumerate(cases)
            if code in assigned_codes(i, args.per_case)]
    jobs = jobs[args.shard_index::args.num_shards]
    jobs = (jobs[::-1] if args.reverse else jobs)[:args.limit]
    out_root = (args.output or args.project / 'sam_protocol/legacy_prob_missing15') / args.split
    source = {n: file_identity(MODEL / n) for n in ('plans.json', 'dataset.json', 'fold_0/' + args.checkpoint)}
    predictor, started, done = None, monotonic(), 0
    for code, row in jobs:
        key, folder = row['case_id'], out_root / f'mask_{code:02d}'
        folder.mkdir(parents=True, exist_ok=True)
        receipt = folder / f'{key}.json'
        sub = subset_row(row, code)
        binding = {'row': sub, 'model': source, 'mirroring': True, 'probabilities_exported': True}
        with open(folder / f'.{key}.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if receipt.is_file():
                if read_json(receipt)['binding'] != binding:
                    raise ValueError(f'{receipt}: made from another input or model')
                continue
            t = monotonic()
            if predictor is None:
                predictor = load_predictor(MODEL, args.checkpoint, folds=(0,), device=torch.device('cuda'),
                                           mirroring=True)
            data, properties, mask = preprocess_available_case({m: v['path'] for m, v in sub['modalities'].items()},
                                                               predictor.plans_manager, predictor.configuration_manager,
                                                               predictor.dataset_json)
            if int(mask_codes(mask[None])[0]) != code:
                raise ValueError('Modality mask does not match the requested subset')
            logits, _ = predictor.predict_with_mask(data, mask, case_id=key, collect_routes=False)
            tmp = folder / f'{key}.partial'
            export_prediction_from_logits(logits, properties, predictor.configuration_manager, predictor.plans_manager,
                                          predictor.dataset_json, str(tmp), True, num_threads_torch=4)
            labels = read_labels(nib.load(folder / f'{key}.partial.nii.gz'))
            (folder / f'{key}.partial.nii.gz').replace(folder / f'{key}.nii.gz')
            (folder / f'{key}.partial.npz').replace(folder / f'{key}.npz')
            (folder / f'{key}.partial.pkl').unlink(missing_ok=True)
            write_json(receipt, {'binding': binding, 'gt_used': False, 'mask': file_identity(folder / f'{key}.nii.gz'),
                                 'probabilities': file_identity(folder / f'{key}.npz'), 'seconds': monotonic() - t})
            done += 1
            print(f'{args.split} mask {code:2d} {key}: WT {(labels > 0).sum()} vox, {monotonic() - t:.1f}s '
                  f'({done} new, {monotonic() - started:.0f}s total)', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', required=True, choices=tuple(MANIFESTS))
    ap.add_argument('--project', type=Path, default=ROOT)
    ap.add_argument('--masks', type=int, nargs='+', default=list(MASK_CODES))
    ap.add_argument('--checkpoint', default='checkpoint_best.pth')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--shard-index', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--reverse', action='store_true', help='walk the shard from the end (helper worker)')
    ap.add_argument('--per-case', type=int, default=0,
                    help='export only this many balanced mask codes per case (0 = all 15); used for train320')
    a = ap.parse_args()
    if any(c not in MASK_CODES for c in a.masks):
        ap.error('mask codes must be in 1..15')
    torch.set_num_threads(4)
    if os.environ.get('R3D_DISABLE_CUDNN') == '1':
        torch.backends.cudnn.enabled = False
    run(a)


if __name__ == '__main__':
    main()
