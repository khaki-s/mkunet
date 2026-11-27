"""4/5-expert routing and real evaluation bookkeeping, without model inference."""
import ast
import copy
import json
import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

os.environ['MPLCONFIGDIR'] = tempfile.mkdtemp(prefix='brats_eval_mpl_')
import nibabel as nib
import numpy as np
import torch
from nnunetv2.utilities.brats2021_audit import agent_evaluate as old_entry
from nnunetv2.utilities.brats2021_audit_v2 import agent_evaluate as v2

ROOT = Path('/data02/chujingyi')
HERE = Path(__file__).resolve().parent
OUT = HERE / 'verification/evaluation_checks.json'


def routes_for(count, code):
    mask = old_entry.mask_from_code(code).numpy()
    if count == 5:
        mask = np.r_[mask, True]
    weights = np.broadcast_to(mask / mask.sum(), (1, 3, count)).copy()
    return [dict(weights=weights.tolist(), beta=[[.1, .2, .3]],
                 local_logit_rms=np.ones((count, 1, 3)).tolist(),
                 refined_logit_rms=np.full((count, 1, 3), 2.).tolist()) for _ in range(2)]


def main():
    tree = ast.parse((HERE / 'before/agent_evaluate.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'aggregate_case_routes')
    scope = {'np': np, 'MODALITIES': old_entry.MODALITIES, 'mask_from_code': old_entry.mask_from_code}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<before-fix>', 'exec'), scope)
    before = scope['aggregate_case_routes']
    try:
        before(routes_for(5, 1), 'synthetic', 1)
    except IndexError:
        pass
    else:
        raise AssertionError('Original five-expert crash did not reproduce')
    for count in (4, 5):
        for code in range(1, 16):
            raw = routes_for(count, code)
            rows = old_entry.aggregate_case_routes(raw, 'synthetic', code)
            assert rows == v2.aggregate_case_routes(raw, 'synthetic', code)
            if count == 4:
                assert rows == before(raw, 'synthetic', code)
            assert len(rows) == 3 * count
            assert all(r['weight'] == 0 for r in rows if not r['present'])
            if count == 5:
                assert all(r['present'] == 1 for r in rows if r['modality'] == 'Generalist')
    invalid = routes_for(5, 1)
    invalid[0]['weights'][0][0][1] = .1
    try:
        old_entry.aggregate_case_routes(invalid, 'synthetic', 1)
    except ValueError:
        pass
    else:
        raise AssertionError('Missing-expert nonzero route accepted')
    entry = runpy.run_path(str(ROOT / 'nnUNet/scripts/brats2021_audit/evaluate_15_modalities.py'))
    assert entry['evaluate_available'] is old_entry.evaluate_available

    real_records = []
    base = ROOT / 'data/nnUNet_results/Dataset137_BraTS2021'
    for trainer in ('AgentGeneralistLegacyLocalV2Loss300', 'AgentGeneralistLegacyV2Loss300'):
        folder = base / ('nnUNetTrainer_BraTS' + trainer + '__nnUNetPlans__3d_fullres') / 'fold_0/validation_15m'
        path = next((folder / 'completed/mask_01').glob('*.json'))
        record = json.loads(path.read_text())
        rows = old_entry.aggregate_case_routes(record['raw_routing'], path.stem, 1)
        assert rows == record['routing']
        real_records.append({'trainer': trainer, 'record': str(path), 'rows': len(rows)})

    work = Path(tempfile.mkdtemp(prefix='brats_eval_lifecycle_'))
    gt = work / 'gt'; gt.mkdir()
    labels = np.zeros((8, 9, 10), np.uint8); labels[2:6, 2:7, 2:8] = 1
    labels[3:5, 3:6, 3:7] = 2; labels[4, 4, 4] = 3
    for key in ('case_a', 'case_b'):
        nib.save(nib.Nifti1Image(labels, np.eye(4)), gt / (key + '.nii.gz'))
    def export(logits, properties, configuration, plans, dataset, prefix, save_probabilities, **kwargs):
        nib.save(nib.Nifti1Image(logits.numpy().astype(np.uint8), np.eye(4)), prefix + '.nii.gz')
    counts = {}
    for count in (4, 5):
        calls = []
        def predict(data, mask, case_id):
            code = sum(int(v) << i for i, v in enumerate(mask.tolist()))
            calls.append((case_id, code))
            return torch.from_numpy(labels.copy()), routes_for(count, code)
        predictor = SimpleNamespace(network=torch.nn.Conv3d(1, 1, 1), tile_step_size=.5,
            use_mirroring=True, allowed_mirroring_axes=(0, 1, 2),
            dataset_json={'file_ending': '.nii.gz'}, configuration_manager=None,
            plans_manager=None, predict_with_mask=predict)
        folder = work / ('experts_' + str(count))
        with patch.object(old_entry, 'export_prediction_from_logits', export):
            def run():
                return old_entry.evaluate_cases(predictor, ['case_a', 'case_b'],
                    lambda key, code: (torch.zeros(4, 8, 9, 10), {}), gt, folder, codes=(1, 15))
            result = run()
            assert len(calls) == 4 and result['n_cases'] == 2 and result['n_masks'] == 2
            assert run() == result and len(calls) == 4
            manifest = folder / 'manifest.json'
            changed = json.loads(manifest.read_text())
            changed['contract']['code_sha256']['agent_evaluate.py'] = 'different-code'
            manifest.write_text(json.dumps(changed))
            try:
                run()
            except ValueError as error:
                assert 'different inputs/model/code' in str(error)
            else:
                raise AssertionError('Mismatched code fingerprint accepted')
        counts[str(count)] = {'first_run': 4, 'resume_additional_inference': 0,
                              'code_mismatch_rejected': True}
    OUT.write_text(json.dumps({'status': 'passed', 'old_crash_reproduced': True,
        'four_expert_rows_bitwise_unchanged': True, 'all15_four_and_five_experts': True,
        'legacy_cli_import_verified': True, 'real_five_expert_records': real_records,
        'bookkeeping': counts, 'fixture_limits': 'Synthetic predictor/export; real scoring, aggregation and resume checks. No GPU inference.',
        'temporary_outputs': str(work)}, indent=2) + '\n')
    print('Evaluation regression checks passed', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
