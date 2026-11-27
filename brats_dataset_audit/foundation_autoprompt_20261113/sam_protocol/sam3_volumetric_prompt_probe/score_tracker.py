"""Score frozen volumetric SAM3 evidence separately from mask generation."""
from collections import defaultdict
from pathlib import Path
import argparse

import numpy as np

from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.common import (
    check_file, manifest, read_json, write_json,
)
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol import (
    candidates, dense, residual, scoring,
)
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol.cohorts import rows


def run(args):
    baseline_truth = {r['case_id']: r for r in manifest(args.truth, allowed=('validation',))['cases']}
    records, coverage = defaultdict(list), []
    selected = rows(args.cohort, 'validation')
    for case in selected:
        key = case['case_id']
        tracker = read_json(Path(args.tracker) / key / 'tracker.json')
        if tracker['row'] != case or tracker['gt_used'] is not False or tracker['tracker_resolution'] != 1008:
            raise ValueError(f'{key}: invalid volumetric evidence')
        check_file(tracker['tracker_arrays'])
        labels, truth, _, voxel = scoring._image_pair(case, baseline_truth[key])
        base = labels > 0
        sam, _, config = dense.read_masks(args.dense, case)
        replies, native = candidates.read_responses(args.responses, case)
        if tracker['sam'] != config['arrays'] or native['sam'] != config['arrays']:
            raise ValueError(f'{key}: volumetric and native candidates use different prompts')
        with np.load(config['arrays']['path'], allow_pickle=False) as data:
            independent = data['components'][0] != 0
        with np.load(tracker['tracker_arrays']['path'], allow_pickle=False) as data:
            contoured = {k: data[k] for k in data.files}
        for v, variant in enumerate(dense.VARIANTS):
            original = np.stack((base, labels > 1, labels > 2))
            tracked = base.copy()
            observed = np.zeros(base.shape, bool)
            for action in tracker['edits']:
                if v not in action['variants']:
                    continue
                window = np.s_[:, :, action['start']:action['stop']]
                volume = contoured[action['name']][v]
                if action['positive']:
                    tracked[window] |= (volume & ~base[window])
                else:
                    target = volume if tracker.get('seed_mode') == 'signed_component' else ~volume
                    tracked[window] &= ~target
                observed[window] = True
            native_point = residual.combine_native_point_box(original, replies[v, :, 1], replies[v, :, 2])
            native_wt = native_point[0]
            tracker_diff = tracked != base
            native_diff = native_wt != base
            candidates_ = {
                'native_point_box': native_wt,
                'native_remove_only': replies[v, 0, 2],
                'tracked_signed_edits': tracked,
                'tracked_within_independent_support': np.where(independent, tracked, base),
                'native_with_tracker_confirmation': np.where(native_diff & observed & ~tracker_diff, base, native_wt),
                'native_plus_supported_tracker': np.where(tracker_diff & independent, tracked, native_wt),
            }
            coverage.append({'case_id': key, 'variant': variant,
                'native': residual._coverage(base, truth > 0, native_diff),
                'native_plus_tracker': residual._coverage(base, truth > 0, native_diff | tracker_diff)})
            comparison_volume = base | (truth > 0) | tracked | native_wt
            extent = residual._window(comparison_volume, padding=0)
            for name, improved in candidates_.items():
                # The old core is used in the tracker-only views.
                if name == 'native_remove_only':
                    heads = replies[v, :, 2].copy()
                else:
                    heads = native_point.copy() if name.startswith('native') else original.copy()
                heads[0] = improved
                prediction = residual.merge_heads(heads[(slice(None), *extent)])
                records[f'{variant}/{name}'].extend({'case_id':key, **r}
                    for r in scoring._measure(labels[extent], prediction, truth[extent], voxel))
    metrics = {k: scoring.summary(v) for k, v in records.items()}
    write_json(args.output, {'scope':'frozen val25 prompt evidence diagnostic', 'n_cases': len(selected),
                            'comparison':metrics, 'coverage':coverage, 'per_case':records})
    for name, report in metrics.items():
        print(name, {h: report[h]['gain_pp'] for h in ('WT', 'TC', 'ET')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'truth', 'dense', 'responses', 'tracker', 'output'):
        parser.add_argument('--' + name, required=True)
    run(parser.parse_args())
