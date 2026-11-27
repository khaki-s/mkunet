#!/usr/bin/env python3
"""One real validation case, two real adapter trajectories; not a val80 run.

Allows one already-finished prediction file from a still-running export solely
for this isolated smoke check. Never edits that export or forges a completed
production manifest. No training, install, download, or full-cohort execution.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

from check_installed_weights import gpu_snapshot, sha256


def private_runtime(repository):
    sys.path[:] = [entry for entry in sys.path if Path(entry or '.').resolve() != repository]
    path = repository / 'nnunetv2/utilities/brats2021_audit_v2/interactive'
    name = 'brats_one_case_smoke_runtime'
    spec = importlib.util.spec_from_file_location(name, path / '__init__.py',
                                                submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return importlib.import_module(name + '.evaluation')


def main(argv=None):
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=root / 'verification_real_case_20261105')
    parser.add_argument('--source-export', type=Path, default=root / 'legacy_best_val80_mask15')
    parser.add_argument('--source-cases', type=Path, default=Path('/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/manifests/val80_full.json'))
    parser.add_argument('--splits-file', type=Path, default=Path('/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json'))
    parser.add_argument('--gt-folder', type=Path, default=Path('/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTr'))
    parser.add_argument('--protocol', type=Path, default=root / 'protocol.json')
    parser.add_argument('--case-id', default='BraTS2021_00020')
    parser.add_argument('--physical-gpu', type=int, default=4)
    parser.add_argument('--memory-fraction', type=float, default=0.28)
    parser.add_argument('--minimum-free-mib', type=int, default=11264)
    parser.add_argument('--timeout-seconds', type=int, default=230)
    args = parser.parse_args(argv)
    if not 0 < args.memory_fraction <= 0.28:
        parser.error('Memory fraction must be in (0,0.28]')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.physical_gpu):
        parser.error('CUDA_VISIBLE_DEVICES must contain only --physical-gpu')
    if args.output.exists():
        parser.error('Isolated output already exists; choose a fresh --output')
    args.output.mkdir(parents=True)
    start = time.perf_counter()
    report = {'status': 'running', 'stage': 'preflight',
              'started_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'one-case partial-input integration smoke, never complete val80',
              'pilot': True, 'valid_for_val80_reporting': False, 'expected_cases': 1,
              'case_id': args.case_id, 'targets': ['joint'], 'kinds': ['point', 'box'],
              'budgets': [0, 1, 3, 5], 'training': False, 'parameter_update': False,
              'qwen_used': False, 'downloads': False, 'installs': False,
              'source_modified': False, 'physical_gpu': args.physical_gpu,
              'logical_device': 'cuda:0', 'memory_fraction': args.memory_fraction,
              'timeout_seconds': args.timeout_seconds, 'conditions': {}}
    torch = None

    def write_json(path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)

    def persist(stage=None):
        if stage is not None:
            report['stage'] = stage
            print(stage, flush=True)
        report['elapsed_seconds'] = time.perf_counter() - start
        write_json(args.output / 'verification_report.json', report)

    def timeout_handler(signum, frame):
        raise TimeoutError('One-case smoke reached its bounded time limit or termination signal')

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.signal(signal.SIGTERM, timeout_handler)
    signal.alarm(args.timeout_seconds)
    persist()
    try:
        report['gpu_before'] = gpu_snapshot(args.physical_gpu)
        if report['gpu_before']['free_mib'] < args.minimum_free_mib:
            raise RuntimeError('GPU free memory below 11 GiB; no inference started')
        split = json.loads(args.splits_file.read_text())[0]
        rows = json.loads(args.source_cases.read_text())['cases']
        lookup = {row['case_id']: row for row in rows}
        if len(rows) != len(lookup) or set(lookup) != set(split['val']):
            raise ValueError('Source case manifest must exactly match original fold0 validation')
        if args.case_id not in lookup or args.case_id in split['train']:
            raise ValueError('Requested case is not in original fold0 validation')
        source_manifest = args.source_export / 'manifest.json'
        metadata = json.loads(source_manifest.read_text())
        report['source_export_status_at_start'] = metadata.get('status')
        report['source_export_manifest_path'] = str(source_manifest)
        report['source_export_manifest_snapshot_sha256'] = sha256(source_manifest)
        write_json(args.output / 'source_export_manifest_at_start.json', metadata)
        report['source_initial_checkpoint'] = metadata.get('contract', {}).get('provenance', {})
        prediction_path = args.source_export / 'predictions/mask_15' / (args.case_id + '.nii.gz')
        gt_path = args.gt_folder / (args.case_id + '.nii.gz')
        mri_path = Path(lookup[args.case_id]['modalities']['T1ce'])
        before = prediction_path.stat()
        if time.time() - before.st_mtime < 2:
            raise RuntimeError('Prediction was just modified; wait until stable before this smoke test')
        time.sleep(2)
        again = prediction_path.stat()
        if (before.st_size, before.st_mtime_ns) != (again.st_size, again.st_mtime_ns):
            raise RuntimeError('Prediction file changed during stability check')
        persist('loading_one_case_and_adapter_code')
        import numpy as np
        import nibabel as nib
        import torch as imported_torch
        torch = imported_torch
        runtime = private_runtime(Path('/data02/chujingyi/nnUNet'))
        config = runtime.load_protocol(args.protocol)
        if config['modality_index'] != 1:
            raise ValueError('This harness uses T1ce as its primary raw image; modality_index must remain 1')
        reference = nib.load(prediction_path)
        gt_image = nib.load(gt_path)
        mri_image = nib.load(mri_path)
        runtime.same_grid(gt_image, reference)
        runtime.same_grid(mri_image, reference)
        pred, gt = runtime.read_labels(reference), runtime.read_labels(gt_image)
        raw = mri_image.get_fdata(dtype=np.float32)[None]
        if not np.isfinite(raw).all():
            raise ValueError('MRI contains nonfinite values')
        after = prediction_path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError('Prediction changed while reading its complete NIfTI data')
        report['source_files'] = {name: {'path': str(path), 'sha256': sha256(path),
                                        'size_bytes': path.stat().st_size}
                                  for name, path in [('prediction', prediction_path), ('gt', gt_path), ('T1ce', mri_path)]}
        wrapped_row = {'case_id': args.case_id, 'modalities': {
            name: {'path': str(path)} for name, path in lookup[args.case_id]['modalities'].items()}}
        mri, available_modalities = runtime.load_session_mri(wrapped_row, raw, reference, config)
        report['model_input_modalities'] = [runtime.MODALITIES[index] for index, available in
                                            enumerate(available_modalities) if available]
        for name in report['model_input_modalities']:
            if name not in report['source_files']:
                path = Path(wrapped_row['modalities'][name]['path'])
                report['source_files'][name] = {'path': str(path), 'sha256': sha256(path),
                                               'size_bytes': path.stat().st_size}
        report['split_verification'] = {'fold': 0, 'in_original_val': True, 'in_original_train': False,
                                        'splits_sha256': sha256(args.splits_file),
                                        'source_cases_sha256': sha256(args.source_cases)}
        report['geometry'] = {'shape': list(pred.shape), 'affine': reference.affine.tolist(),
                              'prediction_labels': np.unique(pred).tolist(), 'gt_labels': np.unique(gt).tolist(),
                              'native_grid_identical': True}
        report['protocol'] = config
        source_folder = Path(runtime.__file__).parent
        report['implementation_sha256'] = {name: sha256(source_folder / name) for name in (
            'evaluation.py', 'backends.py', 'local_backend.py', 'session.py', 'prompt_sampling.py',
            'prompts.py', 'interaction_metrics.py', 'evaluation_manifest.py', 'schemas.py')}
        report['smoke_script_sha256'] = sha256(__file__)
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
        import nnunetv2
        report['versions'] = {name: importlib.metadata.version(name) for name in (
            'nnInteractive', 'nninteractive-client', 'nnunetv2', 'torch', 'numpy', 'scipy', 'nibabel')}
        report['import_locations'] = {'official_session': inspect.getfile(nnInteractiveInferenceSession),
                                      'nnunetv2': nnunetv2.__file__, 'adapter': runtime.__file__}
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device=0)
        torch.cuda.reset_peak_memory_stats(0)
        persist('loading_real_weights')
        model_start = time.perf_counter()
        engine = nnInteractiveInferenceSession(device=torch.device('cuda:0'), use_torch_compile=False,
            verbose=False, torch_n_threads=4, do_autozoom=True, enable_undo=False)
        torch.backends.cudnn.benchmark = False
        with torch.inference_mode():
            engine.initialize_from_trained_model_folder(config['model_folder'], use_fold=0)
        engine.network.eval()
        torch.cuda.synchronize(0)
        report['model_load_and_warmup_seconds'] = time.perf_counter() - model_start
        report['model_sha256'] = sha256(Path(config['model_folder']) / 'fold_0/checkpoint_final.pth')
        report['network_training'] = bool(engine.network.training)
        forward_count = [0]
        forward_finite = []
        prediction_centers = []
        correction_constraints = []
        current_annotation = {}
        original_predict = engine._predict

        def audited_predict(*call_args, **call_kwargs):
            # Observe the upstream queue without changing it. Installed 2.6.0
            # uses its last queued center; old hints must precede the new hint.
            centers = [[int(v) for v in center] for center in engine.new_interaction_centers]
            expected = current_annotation.get('expected_center')
            event = {'queued_centers': centers, 'expected_new_prompt_center': expected,
                     'last_center_matches_new_prompt': bool(centers and centers[-1] == expected),
                     'action': current_annotation.get('action')}
            prediction_centers.append(event)
            return original_predict(*call_args, **call_kwargs)

        engine._predict = audited_predict

        def count_forward(module, inputs, outputs):
            forward_count[0] += 1
            values = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            forward_finite.append(bool(torch.isfinite(values).all().item()))

        hook = engine.network.register_forward_hook(count_forward)
        for kind in ('point', 'box'):
            persist('running_joint_' + kind)
            before_forwards = forward_count[0]
            before_predictions = len(prediction_centers)
            before_constraints = len(correction_constraints)
            backend = runtime.make_backend(config, raw, reference.affine,
                                           device='cuda:0', inference_session=engine)
            backend.is_trained_checkpoint = True
            original_delta = backend.predict_delta

            def audited_delta(model_input, *, session, action, roi, implementation=original_delta,
                              backend_instance=backend):
                points = action.positive_point_ids + action.negative_point_ids
                full_context = config.get('correction', {}).get('full_image_context', False)
                origin = (0, 0, 0) if full_context else roi.start
                if points:
                    point = session.points[points[-1]]
                    expected = [int(v) - int(r) for v, r in zip(point.voxel, origin)]
                else:
                    box = session.boxes[action.box_id]
                    expected = [round(((a-r) + (b-r)) / 2) for a, b, r in zip(box.start, box.stop, origin)]
                current_annotation.update(expected_center=expected, action=action.to_dict())
                result = implementation(model_input, session=session, action=action, roi=roi)
                constraints = getattr(backend_instance, 'last_constraints', None)
                if constraints is not None:
                    correction_constraints.append(json.loads(json.dumps(constraints, allow_nan=False)))
                return result

            backend.predict_delta = audited_delta
            session = runtime.CorrectionSession(mri, available_modalities, runtime.labels_to_logits(pred),
                reference.affine, backend, case_id=args.case_id, split='validation', enforce_clicks=True,
                taper_voxels=3)
            condition_dir = args.output / kind

            def snapshot(budget, labels):
                destination = condition_dir / 'predictions' / f'budget_{budget}' / (args.case_id + '.nii.gz')
                destination.parent.mkdir(parents=True, exist_ok=True)
                header = reference.header.copy()
                header.set_data_dtype(np.uint8)
                nib.save(nib.Nifti1Image(labels, reference.affine, header), destination)
                if budget == 0 and not np.array_equal(labels, pred):
                    raise AssertionError('Budget zero must equal the original prediction')
                if not np.isin(labels, (0, 1, 2, 3)).all():
                    raise AssertionError('Output labels outside internal BraTS coding')
                # Persist completed budget snapshots even if a later step fails.
                report['conditions'].setdefault(kind, {})['latest_saved_budget'] = budget
                persist()

            condition_start = time.perf_counter()
            with torch.inference_mode():
                record = runtime.evaluate_trajectory(session, gt, target='joint', kind=kind,
                    config=config, device='cuda:0', save_snapshot=snapshot)
            record['pilot'] = True
            record['scope'] = report['scope']
            record['source_export_status_at_start'] = report['source_export_status_at_start']
            record['actual_network_forwards'] = forward_count[0] - before_forwards
            record['prediction_center_audit'] = prediction_centers[before_predictions:]
            record['correction_constraints'] = correction_constraints[before_constraints:]
            record['all_prediction_centers_match_new_prompt'] = all(
                event['last_center_matches_new_prompt'] for event in record['prediction_center_audit'])
            if not record['all_prediction_centers_match_new_prompt']:
                raise RuntimeError('Upstream prediction center did not match the current new prompt')
            record['condition_wall_seconds'] = time.perf_counter() - condition_start
            record_path = condition_dir / 'records/joint' / (args.case_id + '.json')
            write_json(record_path, record)
            summary = runtime.aggregate_results([record], [args.case_id], ['joint'],
                                                budgets=config['budgets'], tolerance=config['tolerance'])
            summary.update({'pilot': True, 'scope': report['scope'], 'valid_for_val80_reporting': False,
                            'source_export_status_at_start': report['source_export_status_at_start']})
            write_json(condition_dir / 'summary.json', summary)
            runtime.write_csv(condition_dir / 'region_summary.csv', summary['groups'])
            runtime.write_csv(condition_dir / 'timing_summary.csv', summary['timing_groups'])
            report['conditions'][kind].update({'status': 'complete', 'record': str(record_path),
                'actual_network_forwards': record['actual_network_forwards'],
                'actual_prompts': record['budgets']['5']['actual_prompts'],
                'all_prediction_centers_match_new_prompt': record['all_prediction_centers_match_new_prompt'],
                'correction_constraints': record['correction_constraints'],
                'condition_wall_seconds': record['condition_wall_seconds'],
                'baseline': record['baseline'], 'budgets': record['budgets']})
            del session, backend
            persist()
        hook.remove()
        if not forward_count[0] or not all(forward_finite):
            raise RuntimeError('Expected finite logits from real network forwards')
        report['all_real_logits_finite'] = all(forward_finite)
        report['actual_network_forwards_total'] = forward_count[0]
        report['all_prediction_centers_match_new_prompt'] = all(
            event['last_center_matches_new_prompt'] for event in prediction_centers)
        report['parameter_gradients_created'] = any(p.grad is not None for p in engine.network.parameters())
        report['original_prediction_unchanged'] = sha256(prediction_path) == report['source_files']['prediction']['sha256']
        if report['parameter_gradients_created'] or not report['original_prediction_unchanged']:
            raise RuntimeError('Frozen/source-integrity invariant failed')
        report['source_export_status_at_end'] = json.loads(source_manifest.read_text()).get('status')
        report['status'] = 'passed'
        report['stage'] = 'complete'
        report['interpretation'] = 'The real one-case pipeline ran; improvements or regressions are descriptive only, not stable val80 evidence'
    except BaseException as exc:
        report['status'] = 'failed'
        report['error_type'] = type(exc).__name__
        report['error'] = str(exc)
        report['traceback'] = traceback.format_exc()
        print(report['traceback'], file=sys.stderr, flush=True)
    finally:
        signal.alarm(0)
        if torch is not None and torch.cuda.is_initialized():
            report['gpu_peak_allocated_mib'] = torch.cuda.max_memory_allocated(0) / 1024 ** 2
            report['gpu_peak_reserved_mib'] = torch.cuda.max_memory_reserved(0) / 1024 ** 2
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        persist()
    print(json.dumps({'status': report['status'], 'output': str(args.output)}), flush=True)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
