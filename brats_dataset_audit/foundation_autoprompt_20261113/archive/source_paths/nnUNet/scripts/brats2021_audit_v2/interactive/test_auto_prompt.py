"""CPU regressions: split separation, native geometry, soft prompts and CLI flow."""
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / 'nnunetv2/utilities/brats2021_audit_v2/interactive'
NAME = 'brats_autoprompt_test_runtime'
spec = importlib.util.spec_from_file_location(NAME, PACKAGE / '__init__.py', submodule_search_locations=[str(PACKAGE)])
module = importlib.util.module_from_spec(spec)
import sys
sys.modules[NAME] = module
spec.loader.exec_module(module)
policy = importlib.import_module(NAME + '.autoprompt_v1.policy')
data = importlib.import_module(NAME + '.autoprompt_v1.data')
training = importlib.import_module(NAME + '.autoprompt_v1.training')
cli = importlib.import_module(NAME + '.autoprompt_v1.cli')
executor = importlib.import_module(NAME + '.autoprompt_v1.executor')
manifest_tools = importlib.import_module(NAME + '.evaluation_manifest')


def heads(grid=(8, 8, 8)):
    return {'error': torch.full((1, 6, *grid), -20.), 'point': torch.full((1, 6, *grid), -20.),
            'box': torch.zeros((1, 24, *grid)), 'stop': torch.tensor([-20.])}


class AutoPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_center_resize_agrees_with_native_decoder_and_thin_lesion(self):
        labels = np.zeros((32, 32, 32), np.uint8)
        labels[1, 3, 5] = 3
        coarse = policy.resize(labels, (16, 16, 16), nearest=True)[0].numpy()
        self.assertEqual(coarse[0, 1, 2], 3)
        self.assertEqual(policy.grid_to_native((0, 1, 2), labels.shape, coarse.shape), (1, 3, 5))
        self.assertEqual(policy.native_to_grid((1, 3, 5), labels.shape, coarse.shape), (0, 1, 2))
        for point in ((0, 0, 0), (15, 15, 15), (7, 4, 3)):
            native = policy.grid_to_native(point, labels.shape, coarse.shape)
            self.assertEqual(policy.native_to_grid(native, labels.shape, coarse.shape), point)

    def test_small_errors_preserved_as_targets(self):
        gt = np.zeros((32, 32, 32), np.uint8)
        gt[2, 2, 2] = 3
        targets = data.error_targets(np.zeros_like(gt), gt, (16, 16, 16))
        self.assertEqual(int(targets[::2].sum()), 3)

    def test_state_channels_and_missing_modality(self):
        mri = np.ones((4, 16, 16, 16), np.float32)
        with self.assertRaises(ValueError):
            policy.normalize_mri(mri, [1, 0, 1, 1], (16, 16, 16))
        mri[1] = 0
        normalized = policy.normalize_mri(mri, [1, 0, 1, 1], (16, 16, 16))
        state = policy.encode_state(normalized, [1, 0, 1, 1], np.zeros((16, 16, 16), np.uint8), [], (16, 16, 16))
        self.assertEqual(tuple(state.shape), (17, 16, 16, 16))
        self.assertTrue(torch.all(state[5] == 0))
        self.assertTrue(torch.all(state[4] == 1))

    def test_proposal_does_not_accept_gt(self):
        self.assertNotIn('gt', inspect.signature(policy.propose_from_output).parameters)
        args = cli.parser().parse_args(['predict', '--manifest', 'x', '--checkpoint', 'x', '--protocol', 'x', '--output', 'x'])
        self.assertFalse(hasattr(args, 'gt'))

    def test_stop_and_native_pair(self):
        output = heads()
        output['error'][0, 4, 2, 3, 4] = 20
        output['point'][0, 4, 2, 3, 4] = 20
        output['box'][0, 16:20, 2, 3, 4] = torch.tensor([.6, .05, .1, .6])
        current = np.zeros((64, 64, 64), np.uint8)
        prompt, reason = policy.propose_from_output(output, current_labels=current, affine=np.eye(4), history=[], kind='point_box')
        self.assertEqual(prompt['head'], 'ET')
        self.assertTrue(prompt['positive'])
        self.assertFalse(prompt['gt_geometry_used'])
        self.assertEqual(prompt['box_stop'][2] - prompt['box_start'][2], 1)
        self.assertTrue(all(a <= p < b for a, p, b in zip(prompt['box_start'], prompt['voxel'], prompt['box_stop'])))
        stopped, reason = policy.propose_from_output(output, current_labels=current, affine=np.eye(4), history=[prompt], kind='point', nms_mm=20)
        self.assertIsNone(stopped)
        output['stop'][0] = 20
        self.assertIsNone(policy.propose_from_output(output, current_labels=current, affine=np.eye(4), history=[])[0])

    def test_asymmetric_box_not_clipped_to_half_extent(self):
        output = heads((16, 16, 16))
        output['error'][0, 0, 8, 8, 8] = 20
        output['point'][0, 0, 8, 8, 8] = 20
        output['box'][0, 0:4, 8, 8, 8] = torch.tensor([.8, .01, .01, .01])
        prompt, _ = policy.propose_from_output(output, current_labels=np.zeros((128, 128, 128), np.uint8),
                                               affine=np.eye(4), history=[], kind='box')
        self.assertGreater(prompt['anchor'][0] - prompt['box_start'][0], 32)

    def test_patient_guard(self):
        folds = [{'train': ['a'], 'val': ['b']}]
        data.guard_ids(['a'], folds, 0, 'train')
        with self.assertRaises(ValueError):
            data.guard_ids(['b'], folds, 0, 'train')
        with self.assertRaises(ValueError):
            data.guard_ids(['a'], folds, 0, 'test', ['a'])

    def test_automatic_positive_not_hard_clamped_and_frozen_parameters(self):
        class ZeroBackend(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.))

            def predict_delta(self, x, **kwargs):
                return torch.zeros((1, 3, *x.shape[2:]))
        backend = ZeroBackend()
        # Standard backend carries .engine.network; this mock deliberately
        # exercises the transaction without loading the large actual network.
        backend.engine = type('Engine', (), {'network': backend})()
        frozen = executor.FrozenExecutor(np.ones((4, 16, 16, 16), np.float32), [1] * 4, np.eye(4),
                                         {'roi_size': [16] * 3}, backend=backend)
        before = np.zeros((16, 16, 16), np.uint8)
        prompt = {'kind': 'point', 'head': 'ET', 'positive': True, 'operation': 'include', 'voxel': [8, 8, 8]}
        after, record = frozen(before, prompt, [])
        self.assertTrue(np.array_equal(before, after))
        self.assertFalse(record['hard_click_constraints'])
        self.assertFalse(backend.weight.requires_grad)

    def test_supervised_backward_updates_policy(self):
        model = policy.PromptPolicy3D(2)
        state = torch.randn((1, 17, 16, 16, 16))
        batch = {'state': state, 'errors': torch.zeros((1, 6, 16, 16, 16)),
                 'point': torch.zeros((1, 6, 16, 16, 16)), 'has_box': torch.tensor([True]),
                 'action': torch.tensor([2]), 'anchor': torch.tensor([[6, 6, 6]]),
                 'distances': torch.ones((1, 4)) * .1, 'stop': torch.zeros(1)}
        batch['errors'][0, 2, 6:8, 6:8, 6:8] = 1
        batch['point'][0, 2, 6, 6, 6] = 1
        before = next(model.parameters()).detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss, _ = training.supervised_loss(model(state), batch)
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(torch.equal(before, next(model.parameters()).detach()))

    def test_cli_prepare_teacher_train_stop_predict_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images, labels, predictions = [root / item for item in ('images', 'labels', 'predictions')]
            for folder in (images, labels, predictions):
                folder.mkdir()
            case = 'tiny_train'
            gt = np.zeros((16, 16, 16), np.uint8)
            gt[5:10, 5:10, 5:10] = 3
            initial = gt.copy()
            initial[5:7] = 0
            nib.save(nib.Nifti1Image(initial, np.eye(4)), predictions / f'{case}.nii.gz')
            nib.save(nib.Nifti1Image(gt, np.eye(4)), labels / f'{case}.nii.gz')
            modalities = {}
            for index, name in enumerate(data.MODALITIES):
                path = images / f'{case}_{index:04d}.nii.gz'
                image = np.random.default_rng(index).normal(size=gt.shape).astype(np.float32)
                nib.save(nib.Nifti1Image(image, np.eye(4)), path)
                modalities[name] = str(path)
            checkpoint = root / 'base' / 'fold_0' / 'checkpoint_best.pth'
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b'tiny provenance placeholder, never deserialized')
            splits = root / 'splits.json'
            manifest_tools.write_json(splits, [{'train': [case], 'val': ['different_validation_case']}])
            provenance = predictions / 'manifest.json'
            manifest_tools.write_json(provenance, {'status': 'complete', 'model_folder': str(checkpoint.parent.parent),
                'checkpoint': checkpoint.name, 'fold': '0', 'checkpoint_sha256': manifest_tools.file_identity(checkpoint)['sha256'],
                'cases': [{'case_id': case, 'modalities': modalities}]})
            prepared = root / 'train.json'
            cli.main(['prepare', '--split', 'train', '--splits-file', str(splits), '--images', str(images),
                      '--labels', str(labels), '--predictions', str(predictions), '--initial-checkpoint', str(checkpoint),
                      '--prediction-provenance', str(provenance), '--initial-predictions-kind', 'in-sample', '--output', str(prepared)])
            with self.assertRaises(ValueError):
                data.validate_manifest(prepared, no_gt=True)
            protocol = root / 'protocol.json'
            manifest_tools.write_json(protocol, {'budgets': [0, 1, 3, 5], 'targets': ['ED', 'ET', 'NCR', 'joint'],
                'seed': 0, 'roi_size': [16] * 3, 'modality_index': 1, 'model_folder': str(root / 'base'),
                'box_axis': 2, 'box_padding': 2, 'box_max_extent': 64, 'tolerance': 1e-6})
            teacher = root / 'teacher'
            cli.main(['export-teacher', '--manifest', str(prepared), '--protocol', str(protocol), '--kind', 'point',
                      '--initial-only', '--grid', '16', '16', '16', '--device', 'cpu', '--output', str(teacher)])
            ds = data.TeacherDataset(teacher / 'dataset.json', 'train')
            self.assertEqual(len(ds), 1)
            self.assertEqual(tuple(ds[0]['state'].shape), (17, 16, 16, 16))
            with self.assertRaises(ValueError):
                data.TeacherDataset(teacher / 'dataset.json', 'validation')
            # Even rewriting the dataset's label cannot turn train patients
            # into validation (or validation patients into optimizer inputs).
            spoofed = manifest_tools.read_json(teacher / 'dataset.json')
            spoofed['split'] = 'validation'
            manifest_tools.write_json(teacher / 'spoofed.json', spoofed)
            with self.assertRaises(ValueError):
                data.TeacherDataset(teacher / 'spoofed.json', 'validation')
            class FiniteOnlyExecutor:
                def __init__(self, mri, availability, affine, config, *, device, engine=None):
                    self.backend = type('Backend', (), {'engine': object()})()

                def __call__(self, current, prompt, history):
                    changed = current.copy()
                    voxel = tuple(prompt['voxel'])
                    head = policy.HEADS.index(prompt['head'])
                    changed[voxel] = max(int(current[voxel]), head + 1) if prompt['positive'] else min(int(current[voxel]), head)
                    return changed, {'hard_click_constraints': False, 'test_double': True}
            multi = root / 'teacher_multiround'
            with patch.object(cli, 'FrozenExecutor', FiniteOnlyExecutor):
                cli.main(['export-teacher', '--manifest', str(prepared), '--protocol', str(protocol), '--kind', 'point',
                          '--rounds', '5', '--grid', '16', '16', '16', '--device', 'cpu', '--output', str(multi)])
            trajectory = manifest_tools.read_json(multi / 'dataset.json')['records']
            self.assertEqual([row['step'] for row in trajectory], list(range(5)))
            for step, row in enumerate(trajectory):
                self.assertTrue((multi / row['native_pre_state']).is_file())
                self.assertEqual(len(row['history']), step)
                self.assertEqual(set(row['actual_response']['delta_dice']), {'WT', 'TC', 'ET', 'ED', 'NCR'})
            next_state = nib.load(multi / trajectory[1]['native_pre_state']).get_fdata()
            self.assertEqual(np.count_nonzero(next_state != initial), 1)
            model_output = root / 'model'
            cli.main(['train', '--dataset', str(teacher / 'dataset.json'), '--output', str(model_output),
                      '--epochs', '1', '--width', '2', '--device', 'cpu', '--threads', '2'])
            predicted = root / 'auto_predictions'
            # A forced threshold of zero tests the GT-free STOP path and mask
            # carry-forward without invoking nnInteractive or claiming quality.
            cli.main(['predict', '--manifest', str(root / 'train.deployment.json'),
                      '--checkpoint', str(model_output / 'checkpoint_last.pth'), '--protocol', str(protocol),
                      '--stop-threshold', '0', '--device', 'cpu', '--output', str(predicted)])
            cli.main(['score', '--manifest', str(prepared), '--predictions', str(predicted), '--output', str(root / 'scores')])
            summary = manifest_tools.read_json(root / 'scores' / 'summary.json')
            self.assertEqual(len(summary['groups']), 20)
            self.assertTrue(all(row['mean_delta_pp'] in (0., None) for row in summary['groups']))
            # State corruption must fail before any optimizer step.
            row = ds.records[0]
            (teacher / row['state']).write_bytes(b'corrupted')
            with self.assertRaises(ValueError):
                data.TeacherDataset(teacher / 'dataset.json', 'train')


if __name__ == '__main__':
    unittest.main()
