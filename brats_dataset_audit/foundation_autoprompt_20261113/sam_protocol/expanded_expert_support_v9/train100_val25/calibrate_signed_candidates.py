"""Fit per-direction native SAM3 prompt rules on train100 GT."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np

from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.common import (
    check_file, file_identity, manifest, read_json, read_labels, same_grid, save_mask, write_json,
)
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol import (
    dense, expert_features, residual, scoring,
)
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol.cohorts import rows

ADD = [None, *product((-2, 0, 2, 4, 6, 8), (1, 2, 3), (.35, .60))]
REMOVE = [None, *product((2, 0, -2, -4, -6, -8), (0, 1, 2), (.35, .60))]
MODALITY_ADD = [*ADD, *product((0, 2, 4, 6), (2, 3), (.35, .60), (.75, 1.))]
MODALITY_REMOVE = [*REMOVE, *product((0, -2, -4, -6), (0, 1), (.35, .60), (.75, 1.))]


def evidence(row, args):
    case = row['case_id']
    sam = read_json(Path(args.dense) / case / 'sam.json')
    native = read_json(Path(args.responses) / case / 'responses.json')
    if sam['row'] != row or native['row'] != row or native['sam'] != sam['arrays']:
        raise ValueError('Candidates must use the exact same input and prompts')
    check_file(row['prediction'])
    ref = nib.load(row['prediction']['path'])
    labels = read_labels(ref)
    features, identity = expert_features.read_features(args.features, row, sam, native)
    return ref, labels, features, identity


def positions(before, features, arm, head):
    selected = features[f'indices_{arm}_{head}']
    values = features[f'x_{arm}_{head}']
    columns = expert_features.EXTRA_COLUMNS + (features['schema'] == expert_features.MODALITY_SCHEMA)
    if len(selected):
        margin, available, votes, agreement = values[:, -columns:-columns+4].T
    else:
        margin, available, votes, agreement = (np.empty(0) for _ in range(4))
    initial = before.ravel()[selected] > head
    supplement = (values[:, -1] if columns > expert_features.EXTRA_COLUMNS and len(selected)
                  else np.zeros(len(selected), dtype=np.float32))
    return selected, initial, margin, available.astype(bool), np.rint(votes * 3), agreement, supplement


def take_action(data, rule, positive):
    _, initial, margin, has_margin, votes, agreement, supplement = data
    if rule is None:
        return np.zeros(len(initial), dtype=bool)
    logit, count, minimum_agreement = rule[:3]
    confidence = (votes >= count) if positive else (votes <= count)
    if len(rule) > 3:
        confidence |= supplement >= rule[3]
    directed = (~initial & (margin > logit)) if positive else (initial & (margin <= logit))
    return has_margin & directed & confidence & (agreement >= minimum_agreement)


def counts(target, data, rules, positive):
    hit, size = [], []
    for rule in rules:
        mask = take_action(data, rule, positive)
        hit.append(int(target[mask].sum()))
        size.append(int(mask.sum()))
    return np.asarray(hit), np.asarray(size)


def fit(args):
    patient_rows = rows(args.cohort, 'train', truth=True)
    curves = defaultdict(list)
    identities = {}
    schema = None
    for row in patient_rows:
        clean = {key: value for key, value in row.items() if key != 'gt'}
        ref, before, features, identity = evidence(clean, args)
        if schema is None:
            schema = features['schema']
        if schema != features['schema']:
            raise ValueError('All calibrated cases must use the same evidence')
        add_options = MODALITY_ADD if schema == expert_features.MODALITY_SCHEMA else ADD
        remove_options = MODALITY_REMOVE if schema == expert_features.MODALITY_SCHEMA else REMOVE
        truth = residual._truth(row, ref)
        identities[row['case_id']] = identity
        for v in range(len(dense.VARIANTS)):
            for h in range(len(dense.HEADS)):
                data = positions(before, features, v, h)
                gt = truth > h
                base = before > h
                y = gt.ravel()[data[0]]
                plus, n_plus = counts(y, data, add_options, True)
                minus, n_minus = counts(y, data, remove_options, False)
                tp = int((base & gt).sum())
                union = int(base.sum() + gt.sum())
                denominator = union + n_plus[:,None] - n_minus[None,:]
                numerator = 2 * (tp + plus[:,None] - minus[None,:])
                base_dice = 2 * tp / union if union else 1.
                final = np.ones(denominator.shape, dtype=np.float64)
                np.divide(numerator, denominator, where=denominator>0, out=final)
                curves[v,h].append(100. * (final - base_dice))
        print('Calibrated rules on', row['case_id'], flush=True)
    results = {}
    for (v,h), items in curves.items():
        arr = np.stack(items)
        objective = arr.mean(axis=0) - .4 * np.maximum(-arr,0.).mean(axis=0)
        i,j = np.unravel_index(objective.argmax(), objective.shape)
        results[f'{v}/{h}'] = {'add':add_options[i], 'remove':remove_options[j],
                               'train_gain_pp':float(arr[:,i,j].mean()),
                               'objective':float(objective[i,j])}
    best = max(range(len(dense.VARIANTS)), key=lambda v: results[f'{v}/0']['objective'])
    write_json(args.output, {'cohort':file_identity(args.cohort), 'rules':results, 'train_features':identities,
                             'variant':dense.VARIANTS[best], 'feature_schema':schema})
    return args.output


def predict(args):
    rules = read_json(args.rules)
    if rules['cohort'] != file_identity(args.cohort):
        raise ValueError('The rule fit uses a different patient split')
    for row in rows(args.cohort, 'validation'):
        ref, before, features, identity = evidence(row,args)
        if rules.get('feature_schema', expert_features.SCHEMA) != features['schema']:
            raise ValueError('Prediction feature schema differs from train100')
        output = Path(args.output)/row['case_id']
        output.mkdir(parents=True, exist_ok=True)
        final = {}
        for v, name in enumerate(dense.VARIANTS):
            results = []
            for h in range(len(dense.HEADS)):
                choice = rules['rules'][f'{v}/{h}']
                data = positions(before,features,v,h)
                updated = (before>h).copy()
                updated.ravel()[data[0][take_action(data,choice['add'],True)]] = True
                updated.ravel()[data[0][take_action(data,choice['remove'],False)]] = False
                results.append(updated)
            final[name] = save_mask(output/f'{name}.nii.gz',residual.merge_heads(results),ref)
        write_json(output/'prediction.json', {'row':row, 'rules':file_identity(args.rules), 'features':identity,
                                              'gt_used':False, 'masks':final})
    return args.output


def score(args):
    rules = read_json(args.rules)
    truth = {r['case_id']:r for r in manifest(args.truth,allowed=('validation',))['cases']}
    results = defaultdict(list)
    selected = rows(args.cohort, 'validation')
    for row in selected:
        key = row['case_id']
        record = read_json(Path(args.predictions)/key/'prediction.json')
        if record['row'] != row or record['rules'] != file_identity(args.rules) or record['gt_used'] is not False:
            raise ValueError('Predictions differ from the frozen rule candidate')
        before,target,ref,volume = scoring._image_pair(row,truth[key])
        for name,mask in record['masks'].items():
            check_file(mask)
            image = nib.load(mask['path'])
            same_grid(image,ref)
            updated = read_labels(image)
            active = (before>0) | (target>0) | (updated>0)
            view = residual._window(active,padding=0)
            results[name].extend({'case_id':key,**item}
                     for item in scoring._measure(before[view],updated[view],target[view],volume))
    summaries = {mode:scoring.summary(values) for mode,values in results.items()}
    write_json(args.output, {'n_cases':len(selected), 'variant_selected_on_train':rules['variant'],
                             'comparison':summaries, 'per_case':results, 'rules':file_identity(args.rules)})
    for mode,value in summaries.items():
        print(mode, {k:value[k]['gain_pp'] for k in dense.HEADS})
    return args.output


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('fit','predict','score'))
    for name in ('cohort','dense','responses','features','rules','predictions','truth','output'):
        parser.add_argument('--'+name)
    args=parser.parse_args()
    print({'fit':fit,'predict':predict,'score':score}[args.stage](args),flush=True)
