"""Patient-separated preparation and offline teacher supervision."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import nibabel as nib
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from ..evaluation_manifest import read_json, write_json, file_identity, check_file, MODALITIES
from ..evaluation import read_labels, same_grid
from .policy import encode_state, native_to_grid, action_index


def guard_ids(ids, folds, fold, split, test_ids=None):
    ids = list(ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Empty or duplicate case IDs')
    train, val = set(folds[fold]['train']), set(folds[fold]['val'])
    if train & val:
        raise ValueError('Train/validation overlap')
    expected = train if split == 'train' else val if split == 'validation' else set(test_ids or [])
    if set(ids) != expected:
        raise ValueError('Cases must exactly match the declared fixed patient split')
    if split == 'test' and (not expected or expected & (train | val)):
        raise ValueError('Test whitelist required and must exclude train/validation')
    if any(Path(case).name != case or case in ('.', '..') for case in ids):
        raise ValueError('Unsafe case ID')


def bind_prediction_provenance(args, ids, checkpoint):
    provenance_path = Path(args.prediction_provenance).resolve()
    provenance = read_json(provenance_path)
    if provenance.get('status') != 'complete':
        raise ValueError('Initial prediction export is not complete')
    contract = provenance.get('contract', provenance)
    origin = contract.get('provenance', contract)
    if origin.get('checkpoint_sha256') != checkpoint['sha256']:
        raise ValueError('Initial prediction checkpoint SHA does not match the supplied checkpoint')
    checkpoint_name = Path(origin['checkpoint'])
    if not checkpoint_name.is_absolute():
        model = Path(origin['model_folder'])
        checkpoint_name = (model if model.name.startswith('fold_') else model / f'fold_{origin["fold"]}') / checkpoint_name
    if checkpoint_name.resolve() != Path(checkpoint['path']).resolve():
        raise ValueError('Initial prediction checkpoint path does not match')
    recorded_ids = contract.get('case_ids')
    if recorded_ids is None:
        recorded_ids = [row['case_id'] for row in contract.get('cases', [])]
    if set(recorded_ids) != set(ids) or len(recorded_ids) != len(ids):
        raise ValueError('Initial export IDs must exactly match the requested fixed split')
    expected_folder = provenance_path.parent
    if 'mask_codes' in contract:
        if 15 not in contract['mask_codes']:
            raise ValueError('Initial evaluation lacks full-modality mask 15')
        expected_folder = expected_folder / 'predictions' / 'mask_15'
    if Path(args.predictions).resolve() != expected_folder:
        raise ValueError('Predictions must belong to the bound provenance folder')
    # Legacy exporter stores file paths; evaluator stores paths + SHA256.
    inputs = origin.get('inputs')
    if inputs is None:
        inputs = {row['case_id']: row['modalities'] for row in contract.get('cases', [])}
    for case in ids:
        for index, name in enumerate(MODALITIES):
            identity = inputs[case][name]
            recorded_path = identity['path'] if isinstance(identity, dict) else identity
            actual = Path(args.images) / f'{case}_{index:04d}.nii.gz'
            if Path(recorded_path).resolve() != actual.resolve():
                raise ValueError(f'{case}: initial MRI path differs for {name}')
            if isinstance(identity, dict) and 'sha256' in identity:
                check_file(identity)
    return file_identity(provenance_path)


def prepare(args):
    destination = Path(args.output)
    deployment = destination.with_name(destination.stem + '.deployment.json')
    if destination.exists() or deployment.exists():
        raise FileExistsError('Use new manifest output paths')
    folds = read_json(args.splits_file)
    test_ids = None
    if args.split == 'test':
        if not args.test_manifest:
            raise ValueError('Test requires --test-manifest with the original fixed whitelist')
        test_ids = [row['case_id'] for row in read_json(args.test_manifest)['cases']]
        ids = test_ids
    else:
        ids = folds[args.fold]['train' if args.split == 'train' else 'val']
    guard_ids(ids, folds, args.fold, args.split, test_ids)
    checkpoint = file_identity(args.initial_checkpoint)
    prediction_provenance = bind_prediction_provenance(args, ids, checkpoint)
    if args.split == 'train' and args.initial_predictions_kind != 'in-sample':
        raise ValueError('This baseline requires explicitly declared in-sample train predictions')
    if args.split != 'train' and args.initial_predictions_kind != 'held-out':
        raise ValueError('Validation/test predictions must be declared held-out')
    if args.split != 'test' and not args.labels:
        raise ValueError('Training/validation preparation needs labels; deployment copy removes them')
    rows = []
    for case in sorted(ids):
        row = {'case_id': case,
               'modalities': {name: file_identity(Path(args.images) / f'{case}_{index:04d}.nii.gz')
                              for index, name in enumerate(MODALITIES)},
               'prediction': file_identity(Path(args.predictions) / f'{case}.nii.gz'),
               'availability': [1, 1, 1, 1]}
        if args.labels:
            row['gt'] = file_identity(Path(args.labels) / f'{case}.nii.gz')
        rows.append(row)
        print(f'prepare {len(rows)}/{len(ids)} {case}', flush=True)
    common = {'schema': 'autoprompt_cases_v1', 'split': args.split, 'fold': args.fold,
              'splits_file': file_identity(args.splits_file),
              'test_whitelist': file_identity(args.test_manifest) if args.test_manifest else None,
              'initial_checkpoint': checkpoint, 'prediction_provenance': prediction_provenance,
              'initial_predictions_kind': args.initial_predictions_kind,
              'modality_order': list(MODALITIES), 'label_order': ['BG', 'ED', 'NCR', 'ET']}
    write_json(destination, {**common, 'contains_gt': bool(args.labels), 'cases': rows})
    clean = [{key: value for key, value in row.items() if key != 'gt'} for row in rows]
    write_json(deployment, {**common, 'contains_gt': False, 'cases': clean})
    print(f'Deployment (no GT): {deployment}', flush=True)


def validate_manifest(path, *, no_gt=False):
    manifest = read_json(path)
    if manifest.get('schema') != 'autoprompt_cases_v1':
        raise ValueError('Use auto_prompt.py prepare to create a manifest')
    check_file(manifest['splits_file'])
    folds = read_json(manifest['splits_file']['path'])
    test_ids = None
    if manifest['split'] == 'test':
        check_file(manifest['test_whitelist'])
        test_ids = [row['case_id'] for row in read_json(manifest['test_whitelist']['path'])['cases']]
    guard_ids([row['case_id'] for row in manifest['cases']], folds, manifest['fold'], manifest['split'], test_ids)
    if no_gt and (manifest.get('contains_gt') or any('gt' in row for row in manifest['cases'])):
        raise ValueError('predict accepts only the .deployment.json manifest without GT references')
    return manifest


def load_case(row, *, with_gt=False, verify=True):
    if verify:
        for identity in [row['prediction'], *row['modalities'].values()]:
            check_file(identity)
        if with_gt:
            check_file(row['gt'])
    reference = nib.load(row['prediction']['path'])
    current = read_labels(reference)
    channels = []
    for name in MODALITIES:
        image = nib.load(row['modalities'][name]['path'])
        same_grid(image, reference)
        channels.append(image.get_fdata(dtype=np.float32))
    mri = np.stack(channels)
    if not np.isfinite(mri).all():
        raise ValueError('Nonfinite MRI')
    if with_gt:
        image = nib.load(row['gt']['path'])
        same_grid(image, reference)
        gt = read_labels(image)
        return mri, current, reference, gt
    return mri, current, reference


def error_targets(current, gt, grid):
    errors = np.stack([array for index in range(3) for array in
                       (((gt > index) & (current <= index)), ((gt <= index) & (current > index)))])
    # Max pooling preserves small errors for supervision on the coarse grid;
    # targets are stored separately and never concatenated to model inputs.
    return F.adaptive_max_pool3d(torch.from_numpy(errors.astype(np.float32))[None], grid)[0].numpy().astype(np.uint8)


def finite_prompt(prompt):
    if prompt is None:
        return None
    return {key: prompt[key] for key in ('kind', 'head', 'positive', 'operation', 'anchor',
                                        'voxel', 'box_start', 'box_stop', 'box_axis') if key in prompt}


class TeacherDataset(Dataset):
    def __init__(self, manifest_path, expected_split):
        self.path = Path(manifest_path).resolve()
        self.manifest = read_json(self.path)
        if self.manifest.get('schema') != 'autoprompt_teacher_v1' or self.manifest['split'] != expected_split:
            raise ValueError(f'Expected a {expected_split} teacher dataset')
        source = validate_manifest(self.manifest['source_manifest']['path'])
        check_file(self.manifest['source_manifest'])
        if source['split'] != expected_split:
            raise ValueError('Teacher label does not match the actual source patient split')
        allowed = {row['case_id'] for row in source['cases']}
        self.records = self.manifest['records']
        if not self.records or any(row['case_id'] not in allowed for row in self.records):
            raise ValueError('Empty teacher dataset or foreign patient')
        self.grid = tuple(self.manifest['grid'])
        self.cache = {}
        verified = set()
        for row in self.records:
            for key in ('state_identity', 'mri_identity'):
                identity = row[key]
                if identity['path'] not in verified:
                    check_file(identity)
                    verified.add(identity['path'])
            if Path(row['state_identity']['path']).resolve() != (self.path.parent / row['state']).resolve():
                raise ValueError('State path differs from its checksum identity')
            if Path(row['mri_identity']['path']).resolve() != (self.path.parent / row['mri_grid']).resolve():
                raise ValueError('MRI path differs from its checksum identity')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        mri_path = self.path.parent / record['mri_grid']
        # Keep at most one patient's coarse MRI per worker, avoiding a 320-case
        # RAM cache and duplicate MRI arrays in every trajectory state file.
        if str(mri_path) not in self.cache:
            self.cache = {str(mri_path): torch.from_numpy(np.load(mri_path).astype(np.float32))}
        with np.load(self.path.parent / record['state']) as data:
            current, errors = data['current'], torch.from_numpy(data['errors'].astype(np.float32))
        state = encode_state(self.cache[str(mri_path)], record['availability'], current,
                             record['history'], record['native_shape'])
        prompt = record['teacher_prompt']
        point = torch.zeros((6, *self.grid), dtype=torch.float32)
        anchor = (0, 0, 0)
        action = 0
        distances = torch.zeros(4)
        if prompt is not None:
            action = action_index(prompt)
            anchor = native_to_grid(prompt['anchor'], record['native_shape'], self.grid)
            axes = torch.meshgrid(*(torch.arange(n) for n in self.grid), indexing='ij')
            distance = sum((axis - p).square() for axis, p in zip(axes, anchor))
            point[action] = torch.exp(-distance.float() / (2 * 1.5**2))
            if 'box_start' in prompt:
                values = []
                for axis in (0, 1):
                    values.extend((prompt['anchor'][axis] - prompt['box_start'][axis],
                                   prompt['box_stop'][axis] - prompt['anchor'][axis] - 1))
                distances = torch.tensor(values, dtype=torch.float32) / self.manifest['box_max_extent']
        return {'state': state, 'errors': errors, 'point': point,
                'anchor': torch.tensor(anchor, dtype=torch.long), 'action': torch.tensor(action),
                'distances': distances, 'has_action': torch.tensor(prompt is not None),
                'has_box': torch.tensor(prompt is not None and 'box_start' in prompt),
                'stop': torch.tensor(float(prompt is None))}
