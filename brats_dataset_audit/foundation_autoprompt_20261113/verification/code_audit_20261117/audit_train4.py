"""Read-only train4 diagnosis; never call a model or inspect val/test labels."""
import hashlib
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def identity(path):
    path = Path(path)
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default=str(ROOT / 'verification/real_train4_feedback/dataset.json'))
    parser.add_argument('--output', default=str(OUT / 'train4_point_diagnosis.json'))
    args = parser.parse_args()
    feedback_path = Path(args.dataset)
    feedback = json.loads(feedback_path.read_text())
    source_path = Path(feedback['binding']['source_manifest']['path'])
    profile = feedback['binding']['contract']['config'].get('reward_profile', 'macro')
    assert identity(source_path) == feedback['binding']['source_manifest']
    source = json.loads(source_path.read_text())
    split_path = Path(source['splits_file']['path'])
    assert identity(split_path) == source['splits_file']
    split = json.loads(split_path.read_text())[source['fold']]
    assert source['split'] == 'train'
    assert set(feedback['completed']) <= set(split['train'])
    rows = {r['case_id']: r for r in source['cases']}
    slots = {head + sign: [] for head in ('WT', 'TC', 'ET') for sign in ('+', '-')}
    cases, best = [], []
    for key, case in feedback['completed'].items():
        gt_path = Path(rows[key]['gt']['path'])
        assert identity(gt_path) == rows[key]['gt']
        gt = np.asanyarray(nib.load(gt_path).dataobj)
        for record in case['records']:
            assert identity(record['state']['path']) == record['state']
            with np.load(record['state']['path'], allow_pickle=False) as data:
                scores = data['utility'][data['valid']].tolist() + data['pairs'][data['pair_valid']].tolist()
                maximum = max([0., *scores]); best.append(maximum)
                points = []
                for i, action in enumerate(record['actions']):
                    if action is None:
                        continue
                    h = ('WT', 'TC', 'ET').index(action['head'])
                    coordinate = tuple(action['anchor'])
                    correct = bool(gt[coordinate] > h) == action['positive']
                    name = action['head'] + ('+' if action['positive'] else '-')
                    deltas = data['region_delta'][i]
                    item = {'slot': name, 'modality': action['sam_modality'],
                            'coordinate': list(coordinate), 'gt_label': int(gt[coordinate]),
                            'annotation_correct': correct, 'macro_gain_pp': float(deltas.mean()),
                            'reward_pp': float(data['utility'][i]),
                            'region_delta_pp': dict(zip(('WT', 'TC', 'ET', 'ED', 'NCR'),
                                                       deltas.tolist()))}
                    if 'box_start' in action:
                        box = tuple(slice(a, b) for a, b in zip(action['box_start'], action['box_stop']))
                        item['box_gt_polarity_fraction'] = float(np.mean((gt[box] > h) == action['positive']))
                    slots[name].append(item)
                    points.append(item)
                cases.append({'case_id': key, 'turn': record['turn'], 'best_reward_pp': maximum,
                              **({'best_macro_gain_pp': maximum} if profile == 'macro' else {}),
                              'has_candidate_above_default_margin_0_1': any(x > .1 for x in scores),
                              'points': points, 'gt': rows[key]['gt']})
    result = {'inputs': [identity(feedback_path), identity(source_path), identity(split_path)],
              'train_only': True, 'gpu_used': False, 'models_trained': False, 'reward_profile': profile,
              'summary': {'cases': len(cases), 'points': sum(map(len, slots.values())),
                          'correct_points': sum(x['annotation_correct'] for v in slots.values() for x in v),
                          'best_reward_mean_pp': float(np.mean(best)),
                          **({'best_macro_gain_mean_pp': float(np.mean(best))} if profile == 'macro' else {}),
                          'states_above_default_margin_0_1': sum(c['has_candidate_above_default_margin_0_1'] for c in cases)},
              'slots': {name: {'count': len(items),
                               'correct_points': sum(x['annotation_correct'] for x in items),
                               'positive_gain_count': sum(x['macro_gain_pp'] > 0 for x in items),
                               'mean_macro_gain_pp': float(np.mean([x['macro_gain_pp'] for x in items])) if items else None}
                        for name, items in slots.items()},
              'cases': cases}
    path = Path(args.output)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
