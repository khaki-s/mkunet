"""Step 5: apply a frozen addition gate to a split, GT-free. Writes new label maps.

Arms A/B/AB/C reuse the cached step-2 nnInteractive responses. Arm D is multi-round:
one nnInteractive session on the baseline WT seed; accepted components are prompted one
after another (highest gate score first, up to --rounds), each round's point+box adds
to the previous interactions; the final response is limited to 2 voxels around the
accepted pieces (as arm B). New voxels get label ED (1); TC/ET are untouched.
"""
import argparse
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np

import ag_common as C


def multi_round(backend, image, base, arrays, accepted, scores, rounds, shape, constrain=True):
    from nnunetv2.utilities.brats2021_audit_v2.interactive.inference_runtime import prediction_context
    comp_of_piece = arrays['comp']
    run = list(arrays['nni_comp'])
    best = {}
    for p in accepted:
        k = int(comp_of_piece[p])
        if k in run:
            best[k] = max(best.get(k, 0.), float(scores[p]))
    order = sorted(best, key=lambda k: -best[k])[:rounds]
    if not order:
        return np.zeros(0, np.int32), 0
    engine = backend.engine
    engine.set_image(np.ascontiguousarray(image[None], dtype=np.float32))
    output = np.zeros(base.shape, np.uint8)
    engine.set_target_buffer(output)
    with prediction_context(engine):
        engine.add_initial_seg_interaction(base.astype(np.uint8), run_prediction=False)
        for k in order:
            prompt = arrays['nni_prompts'][run.index(k)]
            engine.add_bbox_interaction(prompt['box'], include_interaction=True, run_prediction=False)
            engine.add_point_interaction(prompt['point'], include_interaction=True, run_prediction=True)
    added = np.flatnonzero(output.astype(bool) & ~base).astype(np.int32)
    if constrain:
        acc = np.zeros(len(comp_of_piece), bool)
        acc[accepted] = True
        anchor = arrays['flat'][acc[arrays['piece']]]
        added = added[C._near(added, anchor, shape, 2.)]
    return added, len(order)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--frozen', required=True)
    ap.add_argument('--split', required=True, choices=('validation', 'test'))
    ap.add_argument('--output', required=True)
    ap.add_argument('--arm', help='override the frozen arm (A/B/AB/C/D) for a validation comparison')
    ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--unconstrained', action='store_true', help='arm D without the 2-voxel limit')
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    frozen = C.read_json(a.frozen)
    if a.split == 'test' and a.arm and a.arm != frozen['arm']:
        raise SystemExit('test100 must use the frozen arm')
    arm, tau, thr = a.arm or frozen['arm'], frozen['tau'], frozen['threshold']
    C.check_file(frozen['gate'])
    gate = joblib.load(frozen['gate']['path'])
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    frame, _ = C.load_split(a.split, tau, labels=False)
    frame['score'] = gate['model'].predict_proba(frame[gate['columns']].values)[:, 1]
    backend = None
    for row in C.rows(a.split):
        key = row['case_id']
        reference = nib.load(row['prediction']['path'])
        raw = np.asanyarray(reference.dataobj).copy()
        if not np.isin(raw, (0, 1, 2, 3)).all():
            raise ValueError('Expected internal labels 0/1/2/3')
        base = raw > 0
        sub = frame[frame['case_id'] == key]
        accepted = sub['piece'].values[sub['score'].values >= thr]
        arrays = C.case_arrays(a.split, tau, key)
        rounds = 0
        if not len(accepted):
            added = np.zeros(0, np.int32)
        elif arm == 'D':
            if backend is None:
                import torch
                from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol import \
                    candidates as native
                torch.cuda.set_device(torch.device(a.device))
                backend = native.NativeExecutor(a.device)
            from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol import dense
            mri, _, _ = dense.load_native(row)
            scores = np.zeros(len(arrays['comp']))
            scores[sub['piece'].values] = sub['score'].values
            added, rounds = multi_round(backend, mri[3], base, arrays, accepted, scores, a.rounds, base.shape,
                                        constrain=not a.unconstrained)
        else:
            added = C.added_voxels(arm, arrays, accepted, base.shape)
        if base.ravel()[added].any():
            raise ValueError('Additions must lie outside the baseline WT')
        raw.ravel()[added] = C.ED_LABEL
        path = out / f'{key}.nii.gz'
        nib.save(nib.Nifti1Image(raw.astype(np.uint8), reference.affine, reference.header), str(path))
        C.write_json(out / f'{key}.json', {'row': row, 'frozen': C.file_identity(a.frozen), 'arm': arm,
                                           'accepted_pieces': int(len(accepted)), 'added_voxels': int(len(added)),
                                           'rounds': rounds, 'gt_used': False, 'mask': C.file_identity(path)})
        print(f'{a.split} {key}: arm {arm} accepted {len(accepted)} pieces, +{len(added)} voxels', flush=True)


if __name__ == '__main__':
    main()
