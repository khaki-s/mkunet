"""Separate GT teacher export, policy training, GT-free deployment, and scoring."""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import csv
import numpy as np
import nibabel as nib
import torch

from ..evaluation_manifest import (read_json, write_json, file_identity, object_digest,
                                    load_protocol, check_file)
from ..evaluation import read_labels, same_grid, stable_seed
from ..prompt_sampling import select_prompt
from ..interaction_metrics import region_metrics, prompt_budget_metadata
from .data import (prepare, validate_manifest, load_case, error_targets, finite_prompt)
from .policy import normalize_mri, resize, encode_state, propose_from_output
from .executor import FrozenExecutor
from .training import train, load_policy


def save_mask(path, labels, reference):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(labels.astype(np.uint8), reference.affine, header), path)


def protocol_identity(config):
    # Hash all upstream parameter files, in addition to adapter settings. This
    # is done once per run, not once per patient or interaction.
    folder = Path(config['model_folder'])
    paths = sorted(set(folder.rglob('*.pth')) | set(folder.rglob('*.pt')) |
                   set(folder.rglob('dataset.json')) | set(folder.rglob('plans.json')) |
                   set(folder.rglob('inference_info.json')))
    return {'config': config, 'model_files': [file_identity(path) for path in paths]}


def source_identity():
    folder = Path(__file__).resolve().parents[1]
    return [file_identity(path) for path in sorted(folder.rglob('*.py'))]


def begin_run(output, contract, resume):
    output = Path(output)
    manifest = output / 'run_contract.json'
    if output.exists() and any(output.iterdir()):
        if not resume or not manifest.exists() or read_json(manifest) != contract:
            raise FileExistsError('Output exists or resume contract changed; use a new directory')
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(manifest, contract)
    return output


def _cases(manifest, limit):
    if limit is not None and limit < 1:
        raise ValueError('limit-cases must be positive')
    return manifest['cases'] if limit is None else manifest['cases'][:limit]


def export_teacher(args):
    manifest = validate_manifest(args.manifest)
    if manifest['split'] not in ('train', 'validation') or not manifest.get('contains_gt'):
        raise ValueError('Teacher export is restricted to train/validation; never test')
    if any(size < 16 or size % 8 for size in args.grid):
        raise ValueError('All grid dimensions must be >=16 and divisible by 8')
    config = load_protocol(args.protocol)
    if config['box_axis'] != 2:
        raise ValueError('First policy implementation learns native axis-2 boxes only')
    if args.rounds < 1:
        raise ValueError('rounds must be positive')
    torch.set_num_threads(args.threads)
    contract = {'command': 'export-teacher', 'manifest': file_identity(args.manifest),
                'protocol': protocol_identity(config), 'grid': args.grid, 'kind': args.kind,
                'rounds': args.rounds, 'initial_only': args.initial_only, 'limit_cases': args.limit_cases,
                'automatic_prompt_constraints': 'soft_history_no_hard_confirmation',
                'implementation': source_identity(),
                'version': 1}
    output = begin_run(args.output, contract, args.resume)
    records, engine = [], None
    selected = _cases(manifest, args.limit_cases)
    for case_number, row in enumerate(selected):
        case_id = row['case_id']
        case_folder = output / case_id
        receipt = case_folder / 'teacher_receipt.json'
        if args.resume and receipt.exists():
            previous = read_json(receipt)
            for identity in previous['artifacts']:
                check_file(identity)
            records.extend(previous['records'])
            print(f'resume teacher {case_id}', flush=True)
            continue
        case_folder.mkdir(parents=True, exist_ok=True)
        mri, current, reference, gt = load_case(row, with_gt=True)
        normalized = normalize_mri(mri, row['availability'], args.grid)
        mri_path = case_folder / 'mri_grid.npy'
        np.save(mri_path, normalized.numpy().astype(np.float16))
        history, case_records = [], []
        executor = None
        if not args.initial_only:
            executor = FrozenExecutor(mri, row['availability'], reference.affine, config,
                                      device=args.device, engine=engine)
            engine = executor.backend.engine
        for step in range(args.rounds):
            prompt = select_prompt(current, gt, reference.affine, target='joint', kind=args.kind,
                                   seed=stable_seed(config['seed'], case_id, 'joint', args.kind, step + 1),
                                   box_axis=2, box_padding=config['box_padding'],
                                   box_max_extent=config['box_max_extent'])
            # Save the precise PRE-action native state, including rounds 2/4.
            native_path = case_folder / f'state_{step:02d}.nii.gz'
            state_path = case_folder / f'state_{step:02d}.npz'
            save_mask(native_path, current, reference)
            np.savez_compressed(state_path,
                                current=resize(current, args.grid, nearest=True)[0].numpy().astype(np.uint8),
                                errors=error_targets(current, gt, args.grid))
            record = {'case_id': case_id, 'step': step, 'native_shape': list(current.shape),
                      'affine': reference.affine.tolist(), 'availability': row['availability'],
                      'mri_grid': str(mri_path.relative_to(output)),
                      'state': str(state_path.relative_to(output)),
                      'mri_identity': file_identity(mri_path), 'state_identity': file_identity(state_path),
                      'native_pre_state': str(native_path.relative_to(output)),
                      'history': [finite_prompt(item) for item in history],
                      'teacher_prompt': finite_prompt(prompt),
                      'teacher_provenance': prompt, 'actual_response': None}
            case_records.append(record)
            if prompt is None or args.initial_only:
                break
            before = region_metrics(current, gt)
            begin = time.perf_counter()
            updated, response = executor(current, finite_prompt(prompt), history)
            after = region_metrics(updated, gt)
            record['actual_response'] = {
                'before': before, 'after': after,
                'delta_dice': {region: (after[region]['dice'] - before[region]['dice']
                                       if before[region]['dice'] is not None and after[region]['dice'] is not None
                                       else None) for region in before},
                'elapsed_seconds': time.perf_counter() - begin, 'backend_record': response,
                'gt_used_for_scoring_only': True,
                'accepted_regardless_of_gt_gain': True}
            current = updated
            history.append(finite_prompt(prompt))
        final_path = case_folder / 'final_teacher_mask.nii.gz'
        save_mask(final_path, current, reference)
        artifacts = [file_identity(path) for path in [mri_path, final_path] +
                     [case_folder / f'state_{index:02d}{suffix}' for index in range(len(case_records))
                      for suffix in ('.npz', '.nii.gz')]]
        write_json(receipt, {'records': case_records, 'artifacts': artifacts})
        records.extend(case_records)
        print(f'teacher {case_number + 1}/{len(selected)} {case_id}: {len(case_records)} states', flush=True)
    result = {'schema': 'autoprompt_teacher_v1', 'split': manifest['split'],
              'source_manifest': file_identity(args.manifest), 'grid': args.grid, 'kind': args.kind,
              'protocol': contract['protocol'], 'box_max_extent': config['box_max_extent'],
              'initial_only': args.initial_only, 'rounds': args.rounds,
              'patients': len(selected), 'states': len(records),
              'expected_cohort_cases': len(manifest['cases']),
              'full_cohort': len(selected) == len(manifest['cases']),
              'limited': len(selected) != len(manifest['cases']),
              'stop_positive_states': sum(row['teacher_prompt'] is None for row in records),
              'initial_predictions_kind': manifest['initial_predictions_kind'], 'records': records}
    write_json(output / 'dataset.json', result)
    print(f'Teacher dataset: {output / "dataset.json"}; STOP-positive states={result["stop_positive_states"]}', flush=True)


@torch.inference_mode()
def predict(args):
    manifest = validate_manifest(args.manifest, no_gt=True)
    config = load_protocol(args.protocol)
    torch.set_num_threads(args.threads)
    model, metadata = load_policy(args.checkpoint, args.device)
    identity = protocol_identity(config)
    if metadata['teacher_protocol'] != identity:
        raise ValueError('Predict protocol or actual nnInteractive weight files differ from training')
    if metadata['kind'] != args.kind:
        raise ValueError('Prompt kind must match the policy training dataset')
    contract = {'command': 'predict', 'manifest': file_identity(args.manifest),
                'policy': file_identity(args.checkpoint), 'protocol': identity,
                'kind': args.kind, 'score_threshold': args.score_threshold,
                'stop_threshold': args.stop_threshold, 'nms_mm': args.nms_mm,
                'limit_cases': args.limit_cases, 'budgets': [0, 1, 3, 5], 'version': 1,
                'implementation': source_identity()}
    output = begin_run(args.output, contract, args.resume)
    engine, case_receipts = None, []
    selected = _cases(manifest, args.limit_cases)
    for number, row in enumerate(selected):
        case_folder = output / row['case_id']
        receipt = case_folder / 'prediction.json'
        if args.resume and receipt.exists():
            previous = read_json(receipt)
            for identity in previous['snapshots'].values():
                check_file(identity)
            case_receipts.append(str(receipt))
            print(f'resume predict {row["case_id"]}', flush=True)
            continue
        case_folder.mkdir(parents=True, exist_ok=True)
        mri, current, reference = load_case(row, with_gt=False)
        normalized = normalize_mri(mri, row['availability'], metadata['grid'])
        history, steps, snapshots, counts = [], [], {}, {}
        executor = None
        stop_reason = 'budget_exhausted'
        started = time.perf_counter()
        cumulative = 0.

        def snapshot(budget):
            path = case_folder / f'budget_{budget}.nii.gz'
            save_mask(path, current, reference)
            snapshots[str(budget)] = file_identity(path)
            counts[str(budget)] = {'actual_rounds': len(history),
                                   'actual_points': len(history) if args.kind in ('point', 'point_box') else 0,
                                   'actual_boxes': len(history) if args.kind in ('box', 'point_box') else 0,
                                   'actual_annotations': len(history) * (2 if args.kind == 'point_box' else 1),
                                   'interaction_seconds': cumulative}

        snapshot(0)
        for step in range(1, 6):
            step_start = time.perf_counter()
            state = encode_state(normalized, row['availability'], current, history, current.shape)
            output_heads = model(state[None].to(args.device))
            prompt, stop_reason = propose_from_output(
                output_heads, current_labels=current, affine=reference.affine, history=history,
                kind=args.kind, score_threshold=args.score_threshold, stop_threshold=args.stop_threshold,
                nms_mm=args.nms_mm, max_box_extent=metadata['box_max_extent'])
            if prompt is None:
                cumulative += time.perf_counter() - step_start
                break
            if executor is None:
                executor = FrozenExecutor(mri, row['availability'], reference.affine, config,
                                          device=args.device, engine=engine)
                engine = executor.backend.engine
            current, response = executor(current, prompt, history)
            history.append(finite_prompt(prompt))
            elapsed = time.perf_counter() - step_start
            cumulative += elapsed
            steps.append({'round': step, 'prompt': prompt, 'response': response, 'elapsed_seconds': elapsed})
            if step in (1, 3, 5):
                snapshot(step)
            stop_reason = 'budget_exhausted'
        # STOP carries forward the same current mask, without consulting GT.
        for budget in (1, 3, 5):
            if str(budget) not in snapshots:
                snapshot(budget)
        write_json(receipt, {'case_id': row['case_id'], 'split': manifest['split'],
                             'status': 'complete', 'no_gt_inference': True,
                             'steps': steps, 'stop_reason': stop_reason, 'snapshots': snapshots,
                             'counts': counts, 'wall_seconds': time.perf_counter() - started,
                             **prompt_budget_metadata(args.kind)})
        case_receipts.append(str(receipt))
        print(f'predict {number + 1}/{len(selected)} {row["case_id"]}: {len(history)} actions; {stop_reason}', flush=True)
    write_json(output / 'summary.json', {'status': 'complete', 'n_cases': len(case_receipts),
                                        'expected_cohort_cases': len(manifest['cases']),
                                        'full_cohort': len(selected) == len(manifest['cases']),
                                        'limited': len(selected) != len(manifest['cases']),
                                        'case_receipts': case_receipts, 'gt_used': False})


def score(args):
    """Evaluation after deployment; this function never loads or chooses prompts."""
    manifest = validate_manifest(args.manifest)
    if not manifest.get('contains_gt'):
        raise ValueError('Scoring needs the evaluation-only manifest with GT')
    run = read_json(Path(args.predictions) / 'run_contract.json')
    if run['command'] != 'predict':
        raise ValueError('Expected GT-free policy prediction directory')
    deployment = validate_manifest(run['manifest']['path'], no_gt=True)
    check_file(run['manifest'])
    left = {row['case_id']: {key: value for key, value in row.items() if key != 'gt'} for row in manifest['cases']}
    right = {row['case_id']: row for row in deployment['cases']}
    if left != right or manifest['split'] != deployment['split']:
        raise ValueError('Scoring manifest differs from the actual deployment inputs/split')
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError('Use a new scoring output directory')
    summary = read_json(Path(args.predictions) / 'summary.json')
    if summary.get('status') != 'complete' or summary.get('n_cases') != len(summary['case_receipts']):
        raise ValueError('Prediction summary is incomplete')
    records = []
    lookup = {row['case_id']: row for row in manifest['cases']}
    seen = set()
    for path in summary['case_receipts']:
        receipt = read_json(path)
        if receipt.get('status') != 'complete' or receipt['case_id'] in seen:
            raise ValueError('Incomplete or duplicate case receipt')
        seen.add(receipt['case_id'])
        case = lookup[receipt['case_id']]
        check_file(case['gt'])
        reference = nib.load(case['gt']['path'])
        gt = read_labels(reference)
        baseline = None
        for budget in (0, 1, 3, 5):
            identity = receipt['snapshots'][str(budget)]
            check_file(identity)
            prediction = nib.load(identity['path'])
            same_grid(prediction, reference)
            if budget == 0:
                check_file(case['prediction'])
                original = nib.load(case['prediction']['path'])
                same_grid(original, reference)
                if not np.array_equal(read_labels(prediction), read_labels(original)):
                    raise ValueError('Budget-0 mask is not the declared initial prediction')
            metrics = region_metrics(read_labels(prediction), gt)
            if budget == 0:
                baseline = metrics
            for region, values in metrics.items():
                before, after = baseline[region]['dice'], values['dice']
                records.append({'case_id': receipt['case_id'], 'budget': budget, 'region': region,
                                'dice': after, 'baseline_dice': before,
                                'delta_pp': 100 * (after - before) if after is not None and before is not None else None,
                                **receipt['counts'][str(budget)]})
    expected_evaluated = {row['case_id'] for row in _cases(deployment, run['limit_cases'])}
    if seen != expected_evaluated:
        raise ValueError('Prediction receipts do not cover the declared cohort/limit')
    destination.mkdir(parents=True)
    with (destination / 'per_case.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    aggregates = []
    for budget in (0, 1, 3, 5):
        for region in ('WT', 'TC', 'ET', 'ED', 'NCR'):
            group = [row for row in records if row['budget'] == budget and row['region'] == region and row['dice'] is not None]
            paired = [row for row in group if row['delta_pp'] is not None]
            aggregates.append({'budget': budget, 'region': region, 'n_dice': len(group), 'n_paired': len(paired),
                               'mean_dice': float(np.mean([row['dice'] for row in group])) if group else None,
                               'mean_delta_pp': float(np.mean([row['delta_pp'] for row in paired])) if paired else None,
                               'improved': sum(row['delta_pp'] > 1e-4 for row in paired),
                               'worsened': sum(row['delta_pp'] < -1e-4 for row in paired)})
    write_json(destination / 'summary.json', {'groups': aggregates,
                                             'n_cases': len(seen),
                                             'expected_cohort_cases': len(manifest['cases']),
                                             'full_cohort': len(seen) == len(manifest['cases']),
                                             'scoring_manifest': file_identity(args.manifest),
                                             'prediction_contract': file_identity(Path(args.predictions) / 'run_contract.json')})
    print(f'Scores: {destination}', flush=True)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Fixed split, hashed inputs, and a separate deployment manifest without GT')
    prep.add_argument('--split', choices=('train', 'validation', 'test'), required=True)
    prep.add_argument('--splits-file', required=True)
    prep.add_argument('--fold', type=int, default=0)
    prep.add_argument('--test-manifest')
    prep.add_argument('--images', required=True)
    prep.add_argument('--predictions', required=True)
    prep.add_argument('--labels')
    prep.add_argument('--initial-checkpoint', required=True)
    prep.add_argument('--prediction-provenance', required=True)
    prep.add_argument('--initial-predictions-kind', choices=('in-sample', 'held-out'), required=True)
    prep.add_argument('--output', required=True)
    prep.set_defaults(function=prepare)
    export = sub.add_parser('export-teacher', help='Offline train/validation teacher states; never test')
    export.add_argument('--manifest', required=True)
    export.add_argument('--protocol', required=True)
    export.add_argument('--kind', choices=('point', 'box', 'point_box'), default='point')
    export.add_argument('--grid', nargs=3, type=int, default=[96, 96, 64])
    export.add_argument('--rounds', type=int, default=5)
    export.add_argument('--initial-only', action='store_true', help='Cheap one-state pilot: no nnInteractive calls or response gains')
    export.add_argument('--limit-cases', type=int)
    export.add_argument('--device', default='cuda:0')
    export.add_argument('--threads', type=int, default=4)
    export.add_argument('--output', required=True)
    export.add_argument('--resume', action='store_true')
    export.set_defaults(function=export_teacher)
    training = sub.add_parser('train', help='Only train split contributes optimizer updates')
    training.add_argument('--dataset', required=True)
    training.add_argument('--validation-dataset')
    training.add_argument('--output', required=True)
    training.add_argument('--epochs', type=int, default=100)
    training.add_argument('--width', type=int, default=16)
    training.add_argument('--batch-size', type=int, default=1)
    training.add_argument('--workers', type=int, default=0)
    training.add_argument('--lr', type=float, default=1e-3)
    training.add_argument('--seed', type=int, default=20261111)
    training.add_argument('--threads', type=int, default=4)
    training.add_argument('--device', default='cuda:0')
    training.set_defaults(function=train)
    inference = sub.add_parser('predict', help='No GT argument; deployment manifest must not contain GT')
    inference.add_argument('--manifest', required=True)
    inference.add_argument('--checkpoint', required=True)
    inference.add_argument('--protocol', required=True)
    inference.add_argument('--kind', choices=('point', 'box', 'point_box'), default='point')
    inference.add_argument('--score-threshold', type=float, default=.25)
    inference.add_argument('--stop-threshold', type=float, default=.9)
    inference.add_argument('--nms-mm', type=float, default=5.)
    inference.add_argument('--limit-cases', type=int)
    inference.add_argument('--device', default='cuda:0')
    inference.add_argument('--threads', type=int, default=4)
    inference.add_argument('--output', required=True)
    inference.add_argument('--resume', action='store_true')
    inference.set_defaults(function=predict)
    scoring = sub.add_parser('score', help='Read GT only after predictions are complete')
    scoring.add_argument('--manifest', required=True)
    scoring.add_argument('--predictions', required=True)
    scoring.add_argument('--output', required=True)
    scoring.set_defaults(function=score)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    args.function(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
