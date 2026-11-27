#!/usr/bin/env python3
"""Bounded real-checkpoint smoke test on synthetic data; never reads patient GT.

This checks installation, checkpoint loading and actual point/2D-box inference.
It does NOT measure segmentation quality, run val80, train, or download anything.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def gpu_snapshot(index):
    process = subprocess.run([
        'nvidia-smi', f'--id={index}',
        '--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True)
    index, name, total, used, free, util = [item.strip() for item in process.stdout.strip().split(',')]
    return {'physical_index': int(index), 'name': name, 'total_mib': int(total),
            'used_mib': int(used), 'free_mib': int(free), 'utilization_percent': int(util)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-folder', default='/data02/chujingyi/model/nnInteractive/nnInteractive_v1.0')
    parser.add_argument('--output', default=str(Path(__file__).with_name('installed_weights_smoke_report.json')))
    parser.add_argument('--physical-gpu', type=int, default=4)
    parser.add_argument('--memory-fraction', type=float, default=0.28)
    parser.add_argument('--minimum-free-mib', type=int, default=11264)
    parser.add_argument('--timeout-seconds', type=int, default=170)
    args = parser.parse_args(argv)
    if not 0 < args.memory_fraction <= 0.28:
        parser.error('This bounded test permits a memory fraction in (0, 0.28] only')
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error('Report exists. Preserve it and choose a new --output path.')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.physical_gpu):
        parser.error('CUDA_VISIBLE_DEVICES must contain only --physical-gpu')
    start = time.perf_counter()
    report = {
        'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'real pretrained nnInteractive checkpoint; synthetic image + initial mask + point/2D box',
        'patient_images_read': False, 'patient_gt_read': False, 'training': False,
        'parameter_update': False,
        'downloads': False, 'installs': False, 'qwen_used': False,
        'python': sys.executable, 'python_version': sys.version,
        'model_folder': str(Path(args.model_folder).resolve()),
        'physical_gpu': args.physical_gpu, 'logical_device': 'cuda:0',
        'memory_fraction_limit': args.memory_fraction, 'timeout_seconds': args.timeout_seconds,
        'stage': 'preflight', 'inferences': [],
    }
    torch = None

    def persist():
        report['elapsed_seconds'] = time.perf_counter() - start
        temporary = output.with_suffix(output.suffix + '.tmp')
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temporary.replace(output)

    def stage(name):
        report['stage'] = name
        persist()
        print(name, flush=True)

    def timeout_handler(signum, frame):
        raise TimeoutError(f'Smoke test exceeded {args.timeout_seconds}s or received termination')

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.signal(signal.SIGTERM, timeout_handler)
    signal.alarm(args.timeout_seconds)
    persist()
    try:
        report['gpu_before'] = gpu_snapshot(args.physical_gpu)
        if report['gpu_before']['free_mib'] < args.minimum_free_mib:
            raise RuntimeError('Insufficient free GPU memory; skipped without touching other processes')
        model = Path(args.model_folder).resolve()
        report['model_files'] = {name: {'size_bytes': (model / name).stat().st_size,
                                      'sha256': sha256(model / name)}
                                 for name in ('plans.json', 'dataset.json', 'inference_session_class.json',
                                              'fold_0/checkpoint_final.pth')}
        stage('importing_official_packages')
        import numpy as np
        import torch as imported_torch
        torch = imported_torch
        import nnunetv2
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
        report['versions'] = {name: importlib.metadata.version(name) for name in (
            'nnInteractive', 'nninteractive-client', 'nnunetv2', 'torch', 'numpy', 'scipy',
            'nibabel', 'dynamic-network-architectures', 'acvl-utils')}
        report['import_locations'] = {'nnInteractiveInferenceSession': inspect.getfile(nnInteractiveInferenceSession),
                                      'nnunetv2': nnunetv2.__file__, 'torch': torch.__file__}
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable in the requested environment')
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device=0)
        torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(0)
        stage('loading_real_checkpoint_and_official_warmup')
        load_start = time.perf_counter()
        session = nnInteractiveInferenceSession(device=torch.device('cuda:0'),
            use_torch_compile=False, verbose=False, torch_n_threads=4, do_autozoom=True,
            enable_undo=False)
        # The official constructor enables benchmark; disable it BEFORE the
        # checkpoint initializer's built-in warmup to avoid large autotune workspaces.
        torch.backends.cudnn.benchmark = False
        with torch.inference_mode():
            session.initialize_from_trained_model_folder(str(model), use_fold=0)
        # Inference mode disables autograd; eval() also makes the model's
        # runtime state explicit rather than relying on the checkpoint's
        # InstanceNorm/no-dropout configuration.
        report['network_training_on_official_initialization'] = bool(session.network.training)
        session.network.eval()
        torch.cuda.synchronize(0)
        report['load_and_warmup_seconds'] = time.perf_counter() - load_start
        report['network_class'] = type(session.network).__module__ + '.' + type(session.network).__name__
        report['network_parameter_count'] = sum(p.numel() for p in session.network.parameters())
        report['network_training'] = bool(session.network.training)
        report['patch_size'] = list(session.configuration_manager.patch_size)
        report['cudnn_benchmark'] = bool(torch.backends.cudnn.benchmark)
        report['supported_interactions'] = session.supported_interactions
        forward_outputs = []

        def capture_forward(module, inputs, outputs):
            value = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            forward_outputs.append({'shape': list(value.shape), 'dtype': str(value.dtype),
                                    'finite': bool(torch.isfinite(value).all().item()),
                                    'requires_grad': bool(value.requires_grad)})

        hook = session.network.register_forward_hook(capture_forward)
        shape = (64, 64, 64)
        coords = np.indices(shape, dtype=np.float32)
        radius2 = sum((coords[i] - 31.5) ** 2 for i in range(3))
        rng = np.random.default_rng(0)
        raw = (30 + 120 * np.exp(-radius2 / (2 * 12 ** 2))
               + 0.15 * coords[0] + rng.normal(0, 0.8, size=shape)).astype(np.float32)[None]
        initial = (radius2 < 8 ** 2).astype(np.uint8)
        report['synthetic_input'] = {'shape': list(raw.shape), 'dtype': str(raw.dtype),
                                    'minimum': float(raw.min()), 'maximum': float(raw.max()),
                                    'initial_mask_voxels': int(initial.sum())}
        for kind in ('point', 'box2d'):
            stage('real_forward_' + kind)
            target = torch.zeros(shape, dtype=torch.uint8)
            with torch.inference_mode():
                session.set_image(np.ascontiguousarray(raw))
                session.set_target_buffer(target)
                session.add_initial_seg_interaction(initial.copy(), run_prediction=False)
                count_before = len(forward_outputs)
                torch.cuda.synchronize(0)
                prediction_start = time.perf_counter()
                if kind == 'point':
                    annotation = [42, 32, 32]
                    changed_bbox = session.add_point_interaction(tuple(annotation), include_interaction=True,
                                                                 run_prediction=True)
                else:
                    annotation = [[23, 41], [23, 41], [32, 33]]
                    changed_bbox = session.add_bbox_interaction(annotation, include_interaction=True,
                                                                run_prediction=True)
                torch.cuda.synchronize(0)
                seconds = time.perf_counter() - prediction_start
            values = target.cpu().numpy()
            outputs = forward_outputs[count_before:]
            result = {'kind': kind, 'positive': True, 'annotation': annotation,
                      'seconds': seconds, 'actual_network_forwards': len(outputs),
                      'network_outputs': outputs, 'shape': list(values.shape),
                      'dtype': str(values.dtype), 'unique': np.unique(values).tolist(),
                      'finite': bool(np.isfinite(values).all()), 'foreground_voxels': int(values.sum()),
                      'changed_from_initial_voxels': int(np.count_nonzero(values != initial)),
                      'returned_changed_bbox': changed_bbox,
                      'peak_allocated_mib': torch.cuda.max_memory_allocated(0) / 1024 ** 2,
                      'peak_reserved_mib': torch.cuda.max_memory_reserved(0) / 1024 ** 2}
            report['inferences'].append(result)
            if (not outputs or any(not item['finite'] for item in outputs)
                    or values.shape != shape or not result['finite']
                    or not np.isin(values, (0, 1)).all()):
                raise RuntimeError('Real forward output did not meet shape/finite/binary checks')
            persist()
        hook.remove()
        report['parameter_gradients_created'] = any(p.grad is not None for p in session.network.parameters())
        if session.network.training or report['parameter_gradients_created']:
            raise RuntimeError('Expected explicit eval mode and no parameter gradients')
        report['status'] = 'passed'
        report['stage'] = 'complete'
        report['interpretation'] = 'Installation, weights and point/2D-box API work on synthetic input; no BraTS Dice claim'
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
    print(json.dumps({'status': report['status'], 'report': str(output)}, ensure_ascii=False), flush=True)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
