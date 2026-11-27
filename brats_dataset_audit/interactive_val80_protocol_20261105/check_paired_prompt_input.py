#!/usr/bin/env python3
"""Bounded synthetic paired-point/box input audit using the real local backend.

No patient images, GT, training, model downloads or package installation.
Hooks observe the actual tensor entering official pretrained nnInteractive.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

from check_installed_weights import gpu_snapshot, sha256
from check_one_val_case import private_runtime


def main(argv=None):
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=root / 'verification_paired_prompt_channels_20261105')
    parser.add_argument('--protocol', type=Path, default=root / 'protocol_local_correction_v2.json')
    parser.add_argument('--physical-gpu', type=int, default=4)
    parser.add_argument('--memory-fraction', type=float, default=.28)
    parser.add_argument('--minimum-free-mib', type=int, default=11264)
    parser.add_argument('--timeout-seconds', type=int, default=170)
    args = parser.parse_args(argv)
    if not 0 < args.memory_fraction <= .28:
        parser.error('Memory fraction must be in (0, .28]')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.physical_gpu):
        parser.error('CUDA_VISIBLE_DEVICES must contain only --physical-gpu')
    if args.output.exists():
        parser.error('Preserve previous results: choose a fresh output directory')
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    report = {'status': 'running', 'stage': 'preflight',
              'started_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'one synthetic paired action through project register_prompt/local backend and real official weights',
              'patient_images_read': False, 'patient_gt_read': False, 'synthetic_gt_created': False,
              'training': False, 'parameter_update': False, 'downloads': False, 'installs': False,
              'qwen_used': False, 'physical_gpu': args.physical_gpu, 'logical_device': 'cuda:0',
              'memory_fraction': args.memory_fraction, 'timeout_seconds': args.timeout_seconds,
              'python': sys.executable, 'network_inputs': [], 'network_outputs': [],
              'api_interactions': [], 'prediction_calls': []}
    torch = None

    def persist(stage=None):
        if stage is not None:
            report['stage'] = stage
            print(stage, flush=True)
        report['elapsed_seconds'] = time.perf_counter() - started
        output = args.output / 'verification_report.json'
        temporary = output.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temporary.replace(output)

    def timeout_handler(signum, frame):
        raise TimeoutError('Bounded paired synthetic test timed out or received termination')

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.signal(signal.SIGTERM, timeout_handler)
    signal.alarm(args.timeout_seconds)
    persist()
    try:
        report['gpu_before'] = gpu_snapshot(args.physical_gpu)
        if report['gpu_before']['free_mib'] < args.minimum_free_mib:
            report['status'] = 'skipped'
            report['reason'] = 'GPU free memory below 11 GiB; did not wait or initialize CUDA'
            return 2
        import numpy as np
        import torch as imported_torch
        torch = imported_torch
        runtime = private_runtime(Path('/data02/chujingyi/nnUNet'))
        config = runtime.load_protocol(args.protocol)
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
        import nnunetv2
        source = Path(runtime.__file__).parent
        report['implementation_sha256'] = {name: sha256(source / name) for name in
            ('evaluation.py', 'prompt_sampling.py', 'interaction_metrics.py', 'backends.py',
             'local_backend.py', 'session.py', 'schemas.py')}
        report['script_sha256'] = sha256(__file__)
        report['protocol_sha256'] = sha256(args.protocol)
        report['protocol'] = config
        report['versions'] = {name: importlib.metadata.version(name) for name in
                             ('nnInteractive', 'nnunetv2', 'torch', 'numpy')}
        report['imports'] = {'official_session': inspect.getfile(nnInteractiveInferenceSession),
                             'official_nnunet': nnunetv2.__file__, 'project_evaluation': runtime.__file__}
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA not available')
        torch.set_num_threads(4)
        torch.manual_seed(0)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
        torch.cuda.reset_peak_memory_stats(0)
        persist('loading_real_weights_and_official_warmup')
        load_start = time.perf_counter()
        engine = nnInteractiveInferenceSession(device=torch.device('cuda:0'), use_torch_compile=False,
            verbose=False, torch_n_threads=4, do_autozoom=True, enable_undo=False)
        torch.backends.cudnn.benchmark = False
        with torch.inference_mode():
            engine.initialize_from_trained_model_folder(config['model_folder'], use_fold=0)
        engine.network.eval()
        torch.cuda.synchronize(0)
        report['model_load_and_warmup_seconds'] = time.perf_counter() - load_start
        report['model_sha256'] = sha256(Path(config['model_folder']) / 'fold_0/checkpoint_final.pth')
        report['network_training'] = bool(engine.network.training)
        report['cudnn_benchmark'] = bool(torch.backends.cudnn.benchmark)
        report['official_channel_mapping'] = engine.channel_mapping
        report['warmup_excluded_from_audited_forward_counts'] = True
        image_channels = 1
        point_positive, point_negative = engine._resolve_channel_pair('points', False)
        box_positive, box_negative = engine._resolve_channel_pair('bbox2d', False)
        prev_seg = engine._get_prev_seg_channel()
        expected_channels = {'MRI': 0, 'previous_mask': image_channels + prev_seg,
                             'positive_box': image_channels + box_positive,
                             'negative_box': image_channels + box_negative,
                             'positive_point': image_channels + point_positive,
                             'negative_point': image_channels + point_negative}
        for name in ('scribble',):
            positive, negative = engine._resolve_channel_pair(name, False)
            expected_channels['positive_' + name] = image_channels + positive
            expected_channels['negative_' + name] = image_channels + negative
        report['network_channel_indices'] = expected_channels
        names = {index: name for name, index in expected_channels.items()}

        def before_network(module, inputs):
            tensor = inputs[0]
            channels = []
            for index in range(tensor.shape[1]):
                channel = tensor[0, index]
                channels.append({'index': index, 'meaning': names.get(index, 'unknown'),
                                 'nonzero_voxels': int(torch.count_nonzero(channel).item()),
                                 'min': float(channel.min().item()), 'max': float(channel.max().item()),
                                 'finite': bool(torch.isfinite(channel).all().item())})
            report['network_inputs'].append({'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
                                            'requires_grad': bool(tensor.requires_grad), 'channels': channels})

        def after_network(module, inputs, output):
            value = output[0] if isinstance(output, (tuple, list)) else output
            report['network_outputs'].append({'shape': list(value.shape), 'dtype': str(value.dtype),
                'finite': bool(torch.isfinite(value).all().item()), 'requires_grad': bool(value.requires_grad)})

        pre_hook = engine.network.register_forward_pre_hook(before_network)
        post_hook = engine.network.register_forward_hook(after_network)
        original_predict = engine._predict

        def observe_prediction(*positional, **keywords):
            report['prediction_calls'].append({'queued_centers': [[int(v) for v in c]
                                                                  for c in engine.new_interaction_centers]})
            return original_predict(*positional, **keywords)

        engine._predict = observe_prediction
        for kind, method_name in [('box', 'add_bbox_interaction'), ('point', 'add_point_interaction')]:
            method = getattr(engine, method_name)

            def observe_annotation(coordinates, *positional, _method=method, _kind=kind, **keywords):
                report['api_interactions'].append({'kind': _kind, 'coordinates': coordinates,
                    'include_interaction': keywords.get('include_interaction'),
                    'run_prediction': keywords.get('run_prediction')})
                return _method(coordinates, *positional, **keywords)

            setattr(engine, method_name, observe_annotation)

        shape = (64, 64, 64)
        grid = np.indices(shape, dtype=np.float32)
        radius_squared = sum((grid[i] - 31.5) ** 2 for i in range(3))
        raw = (30 + 120 * np.exp(-radius_squared / (2 * 12 ** 2)) + .15 * grid[0]
               + np.random.default_rng(0).normal(0, .8, shape)).astype(np.float32)[None]
        labels = np.where(radius_squared < 8 ** 2, 3, 0).astype(np.uint8)
        mri = np.zeros((4, *shape), dtype=np.float32)
        mri[1] = raw[0]
        backend = runtime.make_backend(config, raw, np.eye(4), device='cuda:0', inference_session=engine)
        backend.is_trained_checkpoint = True
        session = runtime.CorrectionSession(mri, [False, True, False, False], runtime.labels_to_logits(labels),
                    np.eye(4), backend, case_id='synthetic_paired_input', split='validation',
                    enforce_clicks=True, taper_voxels=3)
        # Hand-specified finite annotations: no synthetic or patient GT is used.
        prompt = {'kind': 'point_box', 'head': 'ET', 'positive': True, 'operation': 'include',
                  'voxel': [42, 32, 32], 'box_start': [36, 28, 32], 'box_stop': [47, 39, 33]}
        action = runtime.register_prompt(session, prompt, 1, config['roi_size'])
        report['prompt'] = prompt
        report['action'] = action.to_dict()
        report['backend_class'] = type(backend).__name__
        report['synthetic_image'] = {'shape': list(raw.shape), 'initial_ET_voxels': int((labels == 3).sum()),
                                    'min': float(raw.min()), 'max': float(raw.max())}
        persist('real_paired_action_with_input_pre_hook')
        with torch.inference_mode():
            torch.cuda.synchronize(0)
            prediction_start = time.perf_counter()
            action_result = session.apply_action(action)
            torch.cuda.synchronize(0)
            report['action_seconds_including_audit_hooks'] = time.perf_counter() - prediction_start
        pre_hook.remove()
        post_hook.remove()
        output_labels = runtime.labels_from_logits(session.logits)
        report['output'] = {'shape': list(output_labels.shape), 'dtype': str(output_labels.dtype),
                            'unique': np.unique(output_labels).tolist(),
                            'logits_finite': bool(torch.isfinite(session.logits).all().item()),
                            'changed_voxels': int(np.count_nonzero(output_labels != labels))}
        report['actual_prediction_calls'] = len(report['prediction_calls'])
        report['actual_network_forwards'] = len(report['network_inputs'])
        report['actual_rounds'] = 1
        report['actual_prompts'] = 2
        report['actual_points'] = report['actual_boxes'] = 1
        report['last_constraints'] = backend.last_constraints
        report['parameter_gradients_created'] = any(p.grad is not None for p in engine.network.parameters())
        if not report['network_inputs'] or not report['network_outputs']:
            raise AssertionError('No real network forward captured')
        first = report['network_inputs'][0]
        counts = {row['index']: row['nonzero_voxels'] for row in first['channels']}
        annotation_channels = set(range(1, first['shape'][1])) - {expected_channels['previous_mask']}
        expected_nonzero = {expected_channels['positive_box'], expected_channels['positive_point']}
        observed_nonzero = {index for index in annotation_channels if counts[index] > 0}
        report['paired_channels_present_in_same_first_network_input'] = observed_nonzero == expected_nonzero
        report['other_annotation_channels_empty_in_first_input'] = all(
            counts[index] == 0 for index in annotation_channels - expected_nonzero)
        report['last_prediction_center_matches_new_point'] = bool(report['prediction_calls'] and
            report['prediction_calls'][-1]['queued_centers'][-1] == prompt['voxel'])
        expected_shape = [1, 8, *engine.configuration_manager.patch_size]
        if (first['shape'] != expected_shape
                or not report['paired_channels_present_in_same_first_network_input']
                or not report['other_annotation_channels_empty_in_first_input']
                or not report['last_prediction_center_matches_new_point']
                or [item['kind'] for item in report['api_interactions']] != ['box', 'point']
                or [item['run_prediction'] for item in report['api_interactions']] != [False, True]
                or not all(item['include_interaction'] for item in report['api_interactions'])
                or report['actual_prediction_calls'] != 1
                or report['parameter_gradients_created'] or engine.network.training
                or not all(channel['finite'] for item in report['network_inputs'] for channel in item['channels'])
                or not all(item['finite'] and not item['requires_grad'] for item in report['network_outputs'])
                or not report['output']['logits_finite']):
            raise AssertionError('Paired real-input audit did not meet expected channel/API/finite/eval checks')
        report['status'] = 'passed'
        report['stage'] = 'complete'
        report['interpretation'] = ('Real paired channels and project action path verified on synthetic input only; '
            'no patient Dice claim. One prediction call may contain multiple network forwards.')
    except BaseException as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc())
        print(report['traceback'], file=sys.stderr, flush=True)
    finally:
        signal.alarm(0)
        if torch is not None and torch.cuda.is_initialized():
            report['gpu_peak_allocated_mib'] = torch.cuda.max_memory_allocated(0) / 1024 ** 2
            report['gpu_peak_reserved_mib'] = torch.cuda.max_memory_reserved(0) / 1024 ** 2
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        persist()
    print(json.dumps({'status': report['status'], 'output': str(args.output)}, ensure_ascii=False), flush=True)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
