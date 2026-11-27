#!/usr/bin/env python3
"""Read existing results only; recompute case-equal paired model comparisons.

Requires numpy. No images/checkpoints are written and no inference/training runs.
Bootstrap resamples patients (not 1,500 correlated patient-mask pairs).
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

MODELS = {
    'ModDrop': 'BraTSModDrop300',
    'SmallGeneralist': 'BraTSAgentGeneralistLegacyV2Loss300',
    'FullSizeGeneralist': 'BraTSAgentGeneralistFullSizeLegacyV2Loss300',
    'SharedJoint': 'BraTSAgentSharedJointLegacyV2Loss300',
}
REGIONS = ('WT', 'TC', 'ET')
GROUPS = {'all15': list(range(1, 16)), 'missing14': list(range(1, 15)),
          **{f'{k}mod': [c for c in range(1, 16) if c.bit_count() == k] for k in range(1, 5)}}


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021'))
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--bootstrap', type=int, default=20000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {'date': '2026-11-04', 'metric': 'patient-equal Dice; within each group every mask equally weighted',
              'regions': list(REGIONS), 'bootstrap_seed': 20261104,
              'bootstrap_repetitions': args.bootstrap, 'models': {}, 'compatibility': {},
              'limitations': ['single seed; bootstrap covers patient variation, not training randomness',
                             'GT and input hashes compared from recorded evaluation manifests, not rehashing image files',
                             'ModDrop lacks ExclusiveLoss and expert auxiliary losses: not architecture-only ablation']}
    manifests, arrays, case_ids = {}, {}, None
    long_summary, all_masks, route_summary, training_rows, raw_case_deltas, atomic_rows = [], [], [], [], [], []
    for key, trainer in MODELS.items():
        fold = args.results / f'nnUNetTrainer_{trainer}__nnUNetPlans__3d_fullres' / 'fold_0'
        folder = fold / 'test100_15_modalities'
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['status'] == 'complete', key
        contract = manifest['contract']
        manifests[key] = contract
        ids = sorted(contract['case_ids'])
        if case_ids is None:
            case_ids = ids
        assert ids == case_ids and len(ids) == 100
        assert sorted(contract['mask_codes']) == list(range(1, 16))
        rows = read_csv(folder / 'per_case_metrics.csv')
        lookup = {(r['case_id'], int(r['mask_code']), r['region']): r for r in rows}
        assert len(lookup) == len(rows) == 7500, key
        arr = np.array([[[float(lookup[(case, code, region)]['dice'])
                          for region in REGIONS] for code in range(1, 16)] for case in case_ids])
        assert np.isfinite(arr).all() and arr.shape == (100, 15, 3)
        arrays[key] = arr
        summary = json.loads((folder / 'summary.json').read_text())
        atomic_values = {}
        for group in ('4mod', 'all15'):
            codes = GROUPS[group]
            atomic_values[group] = {}
            for region in ('ED', 'NCR', 'ET'):
                selected_summaries = [r for r in summary['by_mask'] if r['mask_code'] in codes and r['region'] == region]
                value = float(np.mean([r['dice_mean'] for r in selected_summaries]))
                selected = [r for r in rows if int(r['mask_code']) in codes and r['region'] == region]
                nonempty = [float(r['dice']) for r in selected if float(r['ref_mm3']) > 0]
                atomic = dict(model=key, group=group, region=region, dice_mean=value,
                              nonempty_gt_dice_mean=float(np.mean(nonempty)),
                              n_cases=100, n_masks=len(codes),
                              n_empty_gt_cases=selected_summaries[0]['n_empty_gt'],
                              valid_case_count_per_mask_min=min(r['n_valid_dice'] for r in selected_summaries),
                              valid_case_count_per_mask_max=max(r['n_valid_dice'] for r in selected_summaries))
                atomic_rows.append(atomic)
                atomic_values[group][region] = atomic
        for r in summary['by_mask']:
            if r['region'] in REGIONS:
                value = arr[:, int(r['mask_code']) - 1, REGIONS.index(r['region'])].mean()
                assert abs(value - r['dice_mean']) < 1e-12
                all_masks.append(dict(model=key, mask_code=r['mask_code'], n_modalities=r['n_modalities'],
                                      region=r['region'], dice_mean=float(value)))
        group_values = {}
        for group, codes in GROUPS.items():
            value = arr[:, np.array(codes) - 1, :].mean((0, 1))
            group_values[group] = dict(zip(REGIONS, value.tolist()))
            group_values[group]['region_macro'] = float(value.mean())
            long_summary.append(dict(model=key, group=group, n_cases=100, n_masks=len(codes),
                                     **group_values[group]))
        experiment = json.loads((fold / 'agent_experiment.json').read_text())
        log_info, latest_records, phases, nonfinite, skipped = [], {}, {}, 0, 0
        for logfile in sorted(fold.glob('training_log*.txt'), key=lambda p: p.stat().st_mtime):
            text = logfile.read_text()
            epochs = [int(n) for n in re.findall(r': Epoch (\d+)\s*\n', text)]
            log_info.append(dict(file=str(logfile), max_epoch=max(epochs, default=-1),
                                 training_done='Training done.' in text,
                                 tracebacks=text.count('Traceback (most recent call last)')))
            if 'Training done.' not in text:
                continue
            for line in text.splitlines():
                start = line.find('{"kind":')
                if start < 0:
                    continue
                try:
                    item = json.loads(line[start:])
                except ValueError:
                    continue
                latest_records[item['kind']] = item
                if item['kind'] == 'AGENT_PHASE' and item['epoch'] in (0, 49, 50, 99, 100, 299):
                    phases[str(item['epoch'])] = item
                if item['kind'] == 'AGENT_STEP':
                    skipped += int(item.get('amp_step_skipped', False))
                    nonfinite += sum(int(v.get('nonfinite_gradient', False)) for v in item.get('gradients', {}).values())
        assert any(l['training_done'] and l['max_epoch'] == 299 for l in log_info)
        last_probe = next((v for k, v in latest_records.items() if '15_MASK_PATCH_PROBE' in k), None)
        compact_probe = None
        if last_probe:
            compact_probe = {code: {k: v for k, v in last_probe['masks'][code].items()
                                   if k in ('final', 'joint_only', 'generalist_only', 'local', 'interventions')}
                             for code in ('1', '3', '15')}
        routing = read_csv(folder / 'routing_per_case.csv')
        for code in range(1, 16):
            for region in REGIONS:
                rr = [r for r in routing if int(r['mask_code']) == code and r['region'] == region]
                for modality in sorted(set(r['modality'] for r in rr)):
                    selected = [r for r in rr if r['modality'] == modality]
                    assert len(selected) == 100
                    route_summary.append(dict(model=key, mask_code=code, region=region, node=modality,
                        weight_mean=float(np.mean([float(r['weight']) for r in selected])),
                        beta_mean=float(np.mean([float(r['beta']) for r in selected])),
                        effective_weight_mean=float(np.mean([float(r['effective_weight']) for r in selected])),
                        bypass_weight_mean=float(np.mean([float(r['joint_weight']) for r in selected]))))
        audit = dict(trainer=trainer, folder=str(folder), groups=group_values, atomic_regions=atomic_values, contract=experiment,
                     checkpoint=contract['provenance']['checkpoint'],
                     checkpoint_sha256=contract['provenance']['checkpoint_sha256'],
                     logs=log_info, training_phases=phases, sampled_nonfinite_gradients=nonfinite,
                     sampled_amp_skips=skipped, latest_patch_probe=compact_probe,
                     inputs_fingerprints={p.name: sha(p) for p in [folder/'manifest.json', folder/'summary.json',
                                          folder/'per_case_metrics.csv', fold/'agent_experiment.json']})
        result['models'][key] = audit
        training_rows.append(dict(model=key, seed=experiment['seed'], epochs=experiment['epochs'],
            iterations_per_epoch=experiment['iterations_per_epoch'], batch_size=experiment['data_and_plans']['batch_size'],
            patch_size=str(experiment['data_and_plans']['patch_size']), exclusive_loss=experiment['exclusive_loss'],
            sampled_nonfinite_gradients=nonfinite, sampled_amp_skips=skipped, epoch299_complete=True))
    base = manifests['ModDrop']
    for key, contract in manifests.items():
        checks = {k: contract.get(k) == base.get(k) for k in ('case_ids', 'mask_codes', 'modalities', 'regions',
            'protocol', 'tile_step', 'mirroring', 'mirror_axes', 'save_probabilities', 'gt_folder', 'gt_sha256',
            'empty_both_dice', 'hd95_empty_policy', 'accumulation')}
        checks['input_file_hashes'] = contract['provenance']['inputs'] == base['provenance']['inputs']
        checks['checkpoint_policy_best'] = Path(contract['provenance']['checkpoint']).name == 'checkpoint_best.pth'
        assert all(checks.values()), (key, checks)
        result['compatibility'][key] = checks
    rng = np.random.default_rng(20261104)
    indices = rng.integers(0, 100, (args.bootstrap, 100))
    paired = []
    comparisons = [('SmallGeneralist', 'ModDrop'), ('FullSizeGeneralist', 'ModDrop'),
                   ('SharedJoint', 'ModDrop'), ('SharedJoint', 'SmallGeneralist'),
                   ('FullSizeGeneralist', 'SmallGeneralist')]
    for newer, older in comparisons:
        delta = arrays[newer] - arrays[older]
        for ci, case in enumerate(case_ids):
            for mi in range(15):
                for ri, region in enumerate(REGIONS):
                    raw_case_deltas.append(dict(model=newer, comparator=older, case_id=case, mask_code=mi+1,
                        region=region, delta_dice=float(delta[ci, mi, ri])))
        for group, codes in GROUPS.items():
            patient_delta = delta[:, np.array(codes)-1, :].mean(1)
            patient_delta = np.column_stack([patient_delta, patient_delta.mean(1)])
            for ri, region in enumerate((*REGIONS, 'region_macro')):
                d = patient_delta[:, ri]
                low, high = np.quantile(d[indices].mean(1), [.025, .975])
                paired.append(dict(model=newer, comparator=older, group=group, region=region,
                    mean_delta_pp=float(d.mean()*100), ci95_low_pp=float(low*100), ci95_high_pp=float(high*100),
                    patient_wins=int(np.sum(d > 1e-12)), patient_losses=int(np.sum(d < -1e-12)),
                    patient_ties=int(np.sum(np.abs(d) <= 1e-12)), n_patients=100))
    result['paired_comparisons'] = paired
    result['case_ids'] = case_ids
    (args.output/'four_model_analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    write_csv(args.output/'ablation_summary.csv', long_summary)
    write_csv(args.output/'ablation_by_mask.csv', all_masks)
    write_csv(args.output/'paired_differences.csv', paired)
    write_csv(args.output/'case_differences.csv', raw_case_deltas)
    write_csv(args.output/'routing_summary.csv', route_summary)
    write_csv(args.output/'training_audit.csv', training_rows)
    write_csv(args.output/'atomic_region_summary.csv', atomic_rows)
    print(json.dumps({'status': 'pass', 'cases': len(case_ids), 'models': list(MODELS),
                      'output': str(args.output), 'all_manifests_matched': True}, ensure_ascii=False))


if __name__ == '__main__':
    main()
