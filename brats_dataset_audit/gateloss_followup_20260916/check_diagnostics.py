"""Synthetic diagnostic tests; temporary trainers only, never full training."""
import copy
import importlib.util
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

os.environ['nnUNet_preprocessed'] = '/root/autodl-tmp/data/nnUNet_preprocessed'
os.environ['nnUNet_raw'] = '/root/autodl-tmp/data/nnUNet_raw'
os.environ['nnUNet_wandb_enabled'] = 'False'
os.environ['nnUNet_compile'] = 'False'
os.environ['BRATS_DIAG_EVERY'] = '1'
os.environ['BRATS_ABLATE_EVERY'] = '1'

from nnunetv2.utilities.brats2021_audit.diagnostics import ModuleDiagnostics, patch_metrics
from nnunetv2.training.nnUNetTrainer.variants.brats2021_audit.nnUNetTrainer_BraTSAudit200 import (
    nnUNetTrainer_BraTSModGateLoss200,
)


class Multiply(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, x):
        return self.scale * x


class Toy(nn.Module):
    def __init__(self, scale=1.):
        super().__init__()
        self.context = Multiply(scale)

    def forward(self, x):
        return self.context(x) - 1.5


def check_toy():
    x = torch.ones(1, 3, 4, 4, 4)
    y = torch.ones_like(x)
    net = Toy(2).eval()
    state_keys = list(net.state_dict())
    monitor = ModuleDiagnostics(net)
    assert list(net.state_dict()) == state_keys
    monitor.capture_output = True
    net(x)
    monitor.capture_output = False
    rng = torch.random.get_rng_state().clone()
    report = monitor.ablate(x, y)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert report['modules']['context']['delta_dice_pp_full_minus_bypass']['ET'] == 100.
    # Bypass hooks are removed and original behavior is restored.
    assert torch.equal(net(x), torch.full_like(x, .5))
    monitor.close()
    assert not net._forward_hooks and not net.context._forward_hooks
    # A truly identity module must have zero paired effect.
    net = Toy(1).eval()
    monitor = ModuleDiagnostics(net)
    monitor.capture_output = True
    net(x)
    monitor.capture_output = False
    report = monitor.ablate(x, y)
    assert report['modules']['context']['mean_abs_region_probability_change'] == 0
    assert report['modules']['context']['delta_dice_pp_full_minus_bypass']['ET'] == 0
    monitor.close()
    # Exported masks correctly handle ET outside the TC/WT threshold masks.
    logits = torch.tensor([-4., -4., 4.]).reshape(1, 3, 1, 1, 1)
    scores = patch_metrics(logits, torch.ones_like(logits))
    assert scores['WT']['dice'] == scores['TC']['dice'] == scores['ET']['dice'] == 1
    assert scores['NCR']['dice'] is None


def main():
    torch.set_num_threads(4)
    check_toy()
    root = Path(os.environ['nnUNet_preprocessed']) / 'Dataset137_BraTS2021'
    plans = json.loads((root / 'nnUNetPlans.json').read_text())
    data_json = json.loads((root / 'dataset.json').read_text())
    # Load exact pre-diagnostics trainer snapshot with its original relative imports.
    snapshot = Path(__file__).parent / 'trainer_before_diagnostics.py'
    spec = importlib.util.spec_from_file_location('nnunetv2.utilities.brats2021_audit._before_diag', snapshot)
    old_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_module)
    class BeforeGateLoss(old_module.BraTSAuditTrainer200):
        mode = 'gate'
        exclusive_loss = True
    results = {}
    with tempfile.TemporaryDirectory(prefix='brats_diagnostic_checks_') as tmp:
        os.environ['nnUNet_results'] = tmp
        trainers = []
        for cls in (BeforeGateLoss, nnUNetTrainer_BraTSModGateLoss200):
            p = copy.deepcopy(plans)
            p['continue_training'] = False
            trainer = cls(p, '3d_fullres', 0, data_json, device=torch.device('cuda'))
            trainer.initialize()
            trainers.append(trainer)
        before, after = trainers
        torch.manual_seed(34)
        x = torch.randn(1, 4, 32, 32, 32)
        labels = torch.randint(0, 4, (1, 32, 32, 32))
        y = torch.stack((labels > 0, labels >= 2, labels == 3), 1).float()
        targets = [torch.nn.functional.interpolate(y, size=(s, s, s), mode='nearest') for s in (32, 16, 8, 4, 2)]
        batch = {'data': x, 'target': targets}
        assert all(torch.equal(v, after.network.state_dict()[k]) for k, v in before.network.state_dict().items())
        # Actual inherited AMP/clip/SGD path, one synthetic update for each copy.
        torch.manual_seed(53)
        old_out = before.train_step(batch)
        torch.manual_seed(53)
        new_out = after.train_step(batch)
        assert float(old_out['loss']) == float(new_out['loss'])
        assert all(torch.equal(v, after.network.state_dict()[k]) for k, v in before.network.state_dict().items()), 'Diagnostics changed optimizer result'
        after.on_train_epoch_end([new_out])
        path = Path(after.output_folder) / 'module_diagnostics.jsonl'
        grad_record = json.loads(path.read_text().splitlines()[-1])
        g = grad_record['modules']['modality_gate']
        assert g['grad_l2_after_unscale_clip_mean'] > 0 and g['update_l2_mean'] > 0
        assert g['feature_delta_rms_over_input_rms_mean'] == 0  # initial gate identity
        before.network.eval()
        after.network.eval()
        torch.manual_seed(74)
        with torch.no_grad():
            old_val = before.validation_step(batch)
        torch.manual_seed(74)
        rng_before = torch.random.get_rng_state().clone()
        with torch.no_grad():
            new_val = after.validation_step(batch)
        assert torch.equal(rng_before, torch.random.get_rng_state())
        for key in old_val:
            assert np.array_equal(old_val[key], new_val[key]), key
        count = len(path.read_text().splitlines())
        with torch.no_grad():
            after.validation_step(batch)
        assert len(path.read_text().splitlines()) == count, 'Ablation repeated within epoch'
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert records[-1]['kind'] == 'MODULE_ABLATION'
        assert 'NCR' in records[-1]['modules']['modality_gate']['delta_dice_pp_full_minus_bypass']
        # Preserve an actual example of the log schema; this is synthetic, not a trained result.
        (Path(__file__).parent / 'diagnostics_example_synthetic.jsonl').write_text(path.read_text())
        results['actual_trainer'] = {'one_synthetic_update_unchanged': True, 'validation_metrics_unchanged': True,
                                     'gradient_and_update_logged': True, 'ablation_once_per_epoch': True,
                                     'rng_preserved': True, 'initial_identity_perturbation_zero': True}
        after._module_diag.close()
        del before, after, trainers
        torch.cuda.empty_cache()
        # Check every added module family, including official CUDA Mamba.
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
        from nnunetv2.utilities.brats2021_audit.network import build_audit_network
        pm = PlansManager(plans)
        cm = pm.get_configuration('3d_fullres')
        for mode in ('moe_no_prior', 'frequency', 'mamba'):
            net = build_audit_network(cm, 4, 3, False, mode).cuda()
            monitor = ModuleDiagnostics(net)
            monitor.begin_step()
            optimizer = torch.optim.SGD(net.parameters(), lr=.001)
            with torch.autocast('cuda'):
                out = net(x.cuda())
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y.cuda())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 12)
            optimizer.step()
            monitor.end_step()
            stats = monitor.epoch_summary()
            assert stats and all(r['grad_l2_after_unscale_clip_mean'] > 0 for r in stats.values())
            net.eval()
            monitor.capture_output = True
            with torch.no_grad(), torch.autocast('cuda'):
                net(x.cuda())
            monitor.capture_output = False
            ablation = monitor.ablate(x.cuda(), y.cuda())
            assert set(ablation['modules']) == set(monitor.modules)
            json.dumps(ablation, allow_nan=False)
            results[mode] = {'modules': list(stats), 'gradient_logged': True, 'bypass_probe': True}
            monitor.close()
            del monitor, optimizer, net, out, loss
            torch.cuda.empty_cache()
    (Path(__file__).parent / 'diagnostics_checks.json').write_text(json.dumps(results, indent=2))
    print('PASS', results, flush=True)


if __name__ == '__main__':
    main()
