"""Exercise real epoch hooks with synthetic CPU batches, isolated from training results.

--before-fix reproduces the tuple failure in both reported trainers.
Default checks all six trainers at epoch 0 and both Legacy trainers at later phases.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--before-fix', action='store_true')
args = parser.parse_args()
HERE = Path(__file__).resolve().parent
WORK = Path(tempfile.mkdtemp(prefix='brats_generalist_epoch_'))
os.environ['nnUNet_results'] = str(WORK / 'results')
os.environ['nnUNet_preprocessed'] = '/data02/chujingyi/data/nnUNet_preprocessed'
os.environ['nnUNet_raw'] = '/data02/chujingyi/data/nnUNet_raw'
os.environ['nnUNet_wandb_enabled'] = '0'
os.environ['BRATS_DIAG_EVERY'] = '1'
os.environ['BRATS_ABLATE_EVERY'] = '25'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['MPLCONFIGDIR'] = str(WORK / 'matplotlib')

import numpy as np
import torch
from nnunetv2.training.nnUNetTrainer.variants.brats2021_audit import nnUNetTrainer_BraTSAgentGeneralistV2Loss300 as registry
from nnunetv2.utilities.brats2021_audit_v2.agent_integration_check import batch_for
from nnunetv2.utilities.brats2021_audit_v2.agent_v2.generalist.blocks import EXPERT_NAMES
from nnunetv2.utilities.brats2021_audit_v2.reproducibility import state_digest
from nnunetv2.utilities.collate_outputs import collate_outputs
from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name

REPORT = {'status': 'running', 'device': 'cpu', 'synthetic_patch': [64, 64, 32],
          'formal_training_started': False, 'temporary_outputs': str(WORK), 'trainers': {}}
OUT = HERE / ('before_fix_reproduction.json' if args.before_fix else 'epoch_lifecycle_checks.json')


def save():
    OUT.write_text(json.dumps(REPORT, indent=2, allow_nan=False) + '\n')


def make(cls, plans, dataset):
    t = cls(copy.deepcopy(plans), '3d_fullres', 0, dataset, device=torch.device('cpu'))
    t.num_iterations_per_epoch = 2
    t.num_val_iterations_per_epoch = 1
    t.save_every = 1
    t.initialize()
    assert Path(t.output_folder).is_relative_to(WORK / 'results')
    assert t.num_epochs == 300 and t.lr_scheduler.max_steps == 300
    return t


def lifecycle(t, batch, epoch):
    # Phase jumps are test fixtures, not completed training epochs. The stock
    # logger requires contiguous history; pad only this temporary test logger.
    for values in t.logger.get_checkpoint().values():
        if len(values) < epoch:
            assert values
            values.extend(copy.deepcopy(values[-1]) for _ in range(epoch - len(values)))
    t.current_epoch = epoch
    t._agent_steps = epoch * t.num_iterations_per_epoch
    t.on_epoch_start()
    t.on_train_epoch_start()
    train_outputs = [t.train_step(batch) for _ in range(t.num_iterations_per_epoch)]
    assert all(np.isfinite(r['loss']) for r in train_outputs)
    if args.before_fix:
        assert all(r['expert_names'] == EXPERT_NAMES for r in train_outputs)
        assert all(isinstance(r['expert_names'], tuple) for r in train_outputs)
        try:
            t.on_train_epoch_end(train_outputs)
        except ValueError as error:
            assert "Cannot collate input of type <class 'tuple'>" in str(error)
            return {'epoch': epoch, 'reproduced': True, 'bad_key': 'expert_names',
                    'bad_type': 'tuple', 'error': str(error)}
        raise AssertionError('Expected epoch-end tuple failure was not reproduced')

    assert all('expert_names' not in r for r in train_outputs)
    collated = collate_outputs(train_outputs)
    assert collated['loss'].shape[0] == t.num_iterations_per_epoch
    t.on_train_epoch_end(train_outputs)
    np.testing.assert_allclose(t.logger.get_value('train_losses', step=-1),
                               np.mean([r['loss'] for r in train_outputs]))
    assert not t._agent_routes.rows
    with torch.no_grad():
        t.on_validation_epoch_start()
        val_outputs = [t.validation_step(batch)]
        t.on_validation_epoch_end(val_outputs)
    assert np.isfinite(t.logger.get_value('val_losses', step=-1))
    t.on_epoch_end()
    assert t.current_epoch == epoch + 1
    latest = Path(t.output_folder) / 'checkpoint_latest.pth'
    assert latest.exists() and (Path(t.output_folder) / 'checkpoint_best.pth').exists()
    assert (Path(t.output_folder) / 'progress.png').exists()
    records = [json.loads(line) for line in
               (Path(t.output_folder) / 'module_diagnostics.jsonl').read_text().splitlines()]
    records = [r for r in records if r['epoch'] == epoch]
    kinds = {r['kind'] for r in records}
    assert {'AGENT_STEP', 'AGENT_ROUTING_BY_MASK', 'AGENT_LOSS', 'AGENT_V2_LOSS'} <= kinds
    steps = [r for r in records if r['kind'] == 'AGENT_STEP']
    assert all(r['expert_names'] == list(EXPERT_NAMES) for r in steps)
    assert all(len(r['losses']['expert_losses']) == 5 for r in steps)
    if (epoch + 1) % 25 == 0:
        probes = [r for r in records if r['kind'] == 'GENERALIST_15_MASK_PATCH_PROBE']
        assert len(probes) == 1
        assert set(probes[0]['masks']) == {str(c) for c in range(1, 16)}
    return {'epoch': epoch, 'train_epoch_aggregation': True, 'validation_aggregation': True,
            'checkpoint_and_progress_saved': True, 'expert_names_preserved_in_diagnostics': True,
            'all15_validation_probe': (epoch + 1) % 25 == 0,
            'mask_codes': [r['mask_codes'] for r in steps],
            'train_loss': float(t.logger.get_value('train_losses', step=-1))}


def main():
    torch.set_num_threads(2)
    root = Path('/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021')
    plans = json.loads((root / 'nnUNetPlans.json').read_text())
    plans['continue_training'] = False
    dataset = json.loads((root / 'dataset.json').read_text())
    config = plans['configurations']['3d_fullres']
    config['patch_size'] = [64, 64, 32]
    config['batch_size'] = 2
    config['architecture']['arch_kwargs']['features_per_stage'] = [8, 16, 32, 64, 80, 80]
    names = [n for n in dir(registry) if n.startswith('nnUNetTrainer_')]
    if args.before_fix:
        names = [n for n in names if 'Legacy' in n]
    for name in names:
        cls = getattr(registry, name)
        assert recursive_find_trainer_class_by_name(name) is cls
        trainer = make(cls, plans, dataset)
        batch = batch_for(trainer, batch_size=2)
        epochs = (0, 1, 50, 100, 124) if 'Legacy' in name and not args.before_fix else (0,)
        rows = []
        REPORT['trainers'][name] = rows
        for epoch in epochs:
            rows.append(lifecycle(trainer, batch, epoch))
            save()
            print('CHECK', name, epoch, 'passed', flush=True)
        if not args.before_fix and 'Legacy' in name:
            checkpoint = Path(trainer.output_folder) / 'checkpoint_latest.pth'
            restored = make(cls, plans, dataset)
            restored.load_checkpoint(checkpoint)
            assert restored.current_epoch == trainer.current_epoch
            assert restored._agent_steps == trainer._agent_steps
            assert state_digest(restored.network) == state_digest(trainer.network)
            for t in (trainer, restored):
                t.on_train_epoch_start()
                t.train_step(batch)
            assert state_digest(restored.network) == state_digest(trainer.network)
            rows[-1]['resumed_next_step_bitwise_equal'] = True
            del restored
        del trainer, batch
        gc.collect()
        save()
    source = Path(registry.__file__).parents[4] / 'utilities/brats2021_audit_v2/agent_v2/generalist/trainer.py'
    REPORT['trainer_source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    REPORT['status'] = 'passed'


if __name__ == '__main__':
    save()
    try:
        main()
    except BaseException:
        REPORT['status'] = 'failed'
        REPORT['error'] = traceback.format_exc()
        raise
    finally:
        save()
