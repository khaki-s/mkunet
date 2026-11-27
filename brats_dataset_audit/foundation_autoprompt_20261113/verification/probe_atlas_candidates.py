"""Fixed train-only Atlas-style mask-prompt probe; not the active proposal pipeline.

Frozen nnInteractive receives MRI+current binary mask, predicts a dense candidate,
and its largest positive/negative disagreement components produce finite points.
The current FrozenCorrector executes every point independently from the original
mask. Train GT is opened only after all case candidates/predictions are saved.
"""
import argparse
import copy
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np
from scipy.ndimage import label, distance_transform_edt
import torch

ROOT = Path('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113')
REPO = Path('/data02/chujingyi/nnUNet')
sys.path[:] = [p for p in sys.path if Path(p or '.').resolve() != REPO]
folder = REPO / 'nnunetv2/utilities/brats2021_audit_v2/interactive'
name = 'brats_atlas_probe_runtime'
spec = importlib.util.spec_from_file_location(name, folder / '__init__.py', submodule_search_locations=[str(folder)])
module = importlib.util.module_from_spec(spec)
sys.modules[name] = module
spec.loader.exec_module(module)
common = importlib.import_module(name + '.foundation_prompt_v2.common')
executor = importlib.import_module(name + '.foundation_prompt_v2.executor')
from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

HEADS = ('WT', 'TC', 'ET')
FIXED_CASES = ('BraTS2021_00002', 'BraTS2021_00005', 'BraTS2021_00006', 'BraTS2021_00008')


def region(mask, head):
    return mask > 0 if head == 'WT' else (mask >= 2 if head == 'TC' else mask == 3)


def point_from_disagreement(difference, head, positive, affine):
    components, n = label(difference)
    if n == 0:
        return None
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    index = int(sizes.argmax())
    if sizes[index] < 3:
        return None
    component = components == index
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    distance = distance_transform_edt(np.pad(component, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    coordinate = [int(v) for v in np.unravel_index(distance.argmax(), distance.shape)]
    return {'kind': 'point', 'head': head, 'positive': bool(positive),
            'operation': 'include' if positive else 'exclude',
            'voxel': coordinate, 'anchor': coordinate,
            'source': 'frozen_nninteractive_maskprompt_disagreement',
            'gt_geometry_used': False, 'component_voxels_3d': int(sizes[index]),
            'distance_mm': float(distance[tuple(coordinate)])}


@torch.inference_mode()
def propose_and_execute(row, session, config, output):
    """No GT argument, no GT file reads, no scoring-based selection."""
    mri, current, reference = common.load_case(row)
    records = []
    output.mkdir(parents=True, exist_ok=True)
    for head in HEADS:
        channel = 3 if head == 'WT' else 1
        initial = region(current, head).astype(np.uint8)
        record = {'head': head, 'modality_index': channel, 'initial_voxels': int(initial.sum()), 'actions': []}
        if initial.sum() == 0:
            record['status'] = 'empty_initial_mask; no invented location'
            records.append(record)
            continue
        started = time.monotonic()
        session.set_image(np.ascontiguousarray(mri[channel:channel+1]))
        buffer = torch.zeros(current.shape, dtype=torch.uint8, device='cpu')
        session.set_target_buffer(buffer)
        session.reset_interactions()
        session.add_initial_seg_interaction(initial, run_prediction=True)
        predicted = buffer.cpu().numpy().copy().astype(bool)
        record['maskprompt_seconds'] = time.monotonic() - started
        record['dense_candidate_voxels'] = int(predicted.sum())
        record['dense_candidate_path'] = str(output / f'{head}_nninteractive_maskprompt_binary.nii.gz')
        nib.save(nib.Nifti1Image(predicted.astype(np.uint8), reference.affine, reference.header), record['dense_candidate_path'])
        action_list = [point_from_disagreement(predicted & ~initial.astype(bool), head, True, reference.affine),
                       point_from_disagreement(initial.astype(bool) & ~predicted, head, False, reference.affine)]
        cfg = copy.deepcopy(config)
        cfg['modality_index'] = channel
        corrector = executor.FrozenCorrector(mri, row.get('availability', [1]*4), reference.affine,
                                            cfg, device='cuda:0', engine=session)
        for action in action_list:
            if action is None:
                continue
            started = time.monotonic()
            updated, execution = corrector(current, action, [])
            execution['prompt_source'] = 'frozen_nninteractive_maskprompt_disagreement'
            tag = 'positive' if action['positive'] else 'negative'
            mask_path = output / f'{head}_{tag}_point.nii.gz'
            nib.save(nib.Nifti1Image(updated.astype(np.uint8), reference.affine, reference.header), mask_path)
            record['actions'].append({'prompt': action, 'output': str(mask_path),
                                      'seconds': time.monotonic() - started,
                                      'changed_voxels': int(np.count_nonzero(updated != current)),
                                      'execution': execution})
        record['status'] = 'completed'
        records.append(record)
        print(f"{row['case_id']} {head}: {len(record['actions'])} automatic candidates", flush=True)
        (output / 'prediction_records.json').write_text(json.dumps(records, indent=2, default=str))
    (output / 'prediction_records.json').write_text(json.dumps(records, indent=2, default=str))
    return current, reference, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit-cases', type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument('--output', type=Path, default=ROOT / 'verification/probe_atlas_train4')
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        raise RuntimeError('Probe restricted to physical GPU 1')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one visible GPU; use approved CUDA access')
    torch.set_num_threads(4)
    full = common.manifest(ROOT / 'manifests/train320.json', allowed=('train',))
    deploy = common.manifest(ROOT / 'manifests/train320.deployment.json', allowed=('train',), deployment=True)
    ids = [r['case_id'] for r in deploy['cases'][:4]]
    if tuple(ids) != FIXED_CASES:
        raise ValueError(f'Train order changed: {ids}')
    config = json.loads((ROOT / 'config_point.json').read_text())['correction_protocol']
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'fixed_cases': ids[:args.limit_cases], 'test100_used': False,
              'gt_in_candidates': False, 'gt_in_execution': False, 'formal_training': False,
              'source': 'AtlasSegFM step2 mask prompt, then 3D disagreement points; adaptation not paper reproduction',
              'min_component_voxels': 3, 'modality_by_head': {'WT':3,'TC':1,'ET':1},
              'candidate_point': 'maximum physical EDT in largest 6-connected disagreement component',
              'point_executor_protocol': config, 'cases': []}
    session = nnInteractiveInferenceSession(device=torch.device('cuda:0'), use_torch_compile=False,
                                            verbose=False, torch_n_threads=4, do_autozoom=True)
    session.initialize_from_trained_model_folder(config['model_folder'])
    session.network.eval().requires_grad_(False)
    report['nninteractive_trainable_parameters'] = sum(p.numel() for p in session.network.parameters() if p.requires_grad)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    for row in deploy['cases'][:args.limit_cases]:
        current, reference, records = propose_and_execute(row, session, config, args.output / row['case_id'])
        # Offline train-only scoring begins after case candidate files are fixed.
        truth_row = next(r for r in full['cases'] if r['case_id'] == row['case_id'])
        common.check_file(truth_row['gt'])
        truth_image = nib.load(truth_row['gt']['path'])
        common.same_grid(truth_image, reference)
        gt = common.read_labels(truth_image)
        before = common.region_metrics(current, gt)
        for record in records:
            if 'dense_candidate_path' in record:
                candidate = np.asarray(nib.load(record['dense_candidate_path']).dataobj) > 0
                target = region(gt, record['head'])
                denom = int(candidate.sum() + target.sum())
                record['dense_head_dice_offline'] = 2*int((candidate & target).sum())/denom if denom else None
            for action in record['actions']:
                after = common.read_labels(nib.load(action['output']))
                gain, delta = common.reward(current, after, gt)
                action['offline_score'] = {'mean_gain_pp': gain,
                                          'region_delta_pp': dict(zip(common.REGIONS, delta.tolist())),
                                          'after': common.region_metrics(after, gt)}
        report['cases'].append({'case_id': row['case_id'], 'before': before, 'heads': records})
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, default=str))
        concise = [(h['head'], [(a['prompt']['positive'], round(a['offline_score']['mean_gain_pp'],6),
                                  a['offline_score']['region_delta_pp']['ET']) for a in h['actions']]) for h in records]
        print(json.dumps({'case_id':row['case_id'], 'scores':concise}), flush=True)
        del gt, current, records
    report['status'] = 'completed'
    summary = {}
    for head in HEADS:
        actions = [a for case in report['cases'] for h in case['heads'] if h['head']==head for a in h['actions']]
        gains = [a['offline_score']['mean_gain_pp'] for a in actions]
        own = [a['offline_score']['region_delta_pp'][head] for a in actions]
        summary[head] = {'candidate_count':len(actions), 'positive_macro_reward':sum(g>1e-6 for g in gains),
                         'negative_macro_reward':sum(g < -1e-6 for g in gains),
                         'positive_target_gain':sum(g>1e-6 for g in own),
                         'mean_macro_gain_pp': float(np.mean(gains)) if gains else None,
                         'mean_target_gain_pp': float(np.mean(own)) if own else None}
    report['summary'] = summary
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
