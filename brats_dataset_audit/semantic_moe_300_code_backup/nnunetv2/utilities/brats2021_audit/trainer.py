"""200-epoch controlled ablations. Network, blocks and trainer are separated.

Discoverable public subclasses live in variants/brats2021_audit. No legacy
trainer, optimizer mixin, custom augmentation, or checkpoint is inherited.
"""
import json
import os
import random
import numpy as np
from pathlib import Path

import torch
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from .blocks import ExclusiveHierarchyLoss
from .network import build_audit_network
from .sampling import ExclusiveClassDataLoader, validate_index, digest
from .diagnostics import ModuleDiagnosticsMixin, finite_number


class BraTSAuditTrainer300(ModuleDiagnosticsMixin, nnUNetTrainer):
    mode = 'baseline'
    class_sampling = False
    exclusive_loss = False

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300
        self.audit_seed = int(os.environ.get('BRATS_AUDIT_SEED', '0'))
        if configuration != '3d_fullres' or self.is_cascaded or self.is_ddp:
            raise ValueError('First ablations support single-GPU 3d_fullres only')
        channels = [str(dataset_json['channel_names'][str(i)]).lower() for i in range(4)]
        if channels != ['t1', 't1ce', 't2', 'flair']:
            raise ValueError('Required modality order: T1/T1ce/T2/FLAIR')
        regions = [tuple(r) if isinstance(r, (list, tuple)) else (r,)
                   for r in self.label_manager.foreground_regions]
        if regions != [(1, 2, 3), (2, 3), (3,)] or self.label_manager.has_ignore_label:
            raise ValueError('Required regions WT=(1,2,3), TC=(2,3), ET=(3), without ignore label')
        if list(dataset_json.get('regions_class_order', [])) != [1, 2, 3]:
            raise ValueError('Required export overwrite order: ED=1, NCR=2, ET=3')

    def _do_i_compile(self):
        return False

    def initialize(self):
        random.seed(self.audit_seed)
        np.random.seed(self.audit_seed)
        torch.manual_seed(self.audit_seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(self.audit_seed)
        super().initialize()

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        return build_audit_network(configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision, cls.mode)

    def _build_loss(self):
        loss = super()._build_loss()
        if self.exclusive_loss:
            if isinstance(loss, DeepSupervisionWrapper):
                loss.loss = ExclusiveHierarchyLoss(loss.loss)
            else:
                loss = ExclusiveHierarchyLoss(loss)
        return loss

    def get_dataloaders(self):
        if not self.class_sampling:
            return super().get_dataloaders()
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch = self.configuration_manager.patch_size
        scales = self._get_deep_supervision_scales()
        rotation, dummy2d, initial_patch, mirrors = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        train_transform = self.get_training_transforms(
            patch, rotation, scales, mirrors, dummy2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=False, foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions, ignore_label=None)
        val_transform = self.get_validation_transforms(
            scales, is_cascaded=False, foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions, ignore_label=None)
        train, val = self.get_tr_and_val_datasets()
        index = Path(self.preprocessed_dataset_folder).parent / f'brats2021_audit_sampling_fold{self.fold}'
        manifest = validate_index(index, self.preprocessed_dataset_folder, train.identifiers)
        self.print_to_log_file('Training-only class sampling index:', str(index))
        shared = dict(oversample_foreground_percent=self.oversample_foreground_percent,
                      sampling_probabilities=None, pad_sides=None,
                      probabilistic_oversampling=self.probabilistic_oversampling)
        dl_train = ExclusiveClassDataLoader(train, self.batch_size, initial_patch, patch, self.label_manager,
                                            transforms=train_transform, index_folder=index, manifest=manifest, **shared)
        dl_val = nnUNetDataLoader(val, self.batch_size, patch, patch, self.label_manager,
                                 transforms=val_transform, **shared)
        workers = get_allowed_n_proc_DA()
        if workers == 0:
            train_aug = SingleThreadedAugmenter(dl_train, None)
            val_aug = SingleThreadedAugmenter(dl_val, None)
        else:
            train_aug = NonDetMultiThreadedAugmenter(
                dl_train, None, num_processes=workers, num_cached=max(6, workers // 2),
                seeds=None, pin_memory=self.device.type == 'cuda', wait_time=.002)
            val_aug = NonDetMultiThreadedAugmenter(
                dl_val, None, num_processes=max(1, workers // 2), num_cached=max(3, workers // 4),
                seeds=None, pin_memory=self.device.type == 'cuda', wait_time=.002)
        next(train_aug)
        next(val_aug)
        return train_aug, val_aug

    def on_train_start(self):
        super().on_train_start()
        root = Path(self.preprocessed_dataset_folder).parent
        sources = Path(__file__).parent
        record = {'trainer': type(self).__name__, 'mode': self.mode, 'class_sampling': self.class_sampling,
                  'exclusive_loss': self.exclusive_loss, 'epochs': self.num_epochs, 'seed': self.audit_seed,
                  'torch': torch.__version__, 'patch_size': list(self.configuration_manager.patch_size),
                  'batch_size': self.batch_size,
                  'data_hashes': {p: digest(root / p) for p in
                                  ('splits_final.json', 'dataset.json', 'nnUNetPlans.json')},
                  'code_hashes': {p.name: digest(p) for p in sources.glob('*.py')},
                  'mamba_source': json.loads((sources / 'vendor/provenance.json').read_text())}
        (Path(self.output_folder) / 'audit_experiment.json').write_text(json.dumps(record, indent=2) + '\n')
        self.print_to_log_file('BraTS audit experiment:', record)

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        moe = self.network.moe
        if moe is not None and moe.route_count.item() > 0:
            weights = (moe.route_sum / moe.route_count).cpu().tolist()
            self._write_module_record('MODULE_ROUTING', {
                'module': 'moe', 'queries': ['q0', 'q1', 'q2'],
                'query_semantics': 'latent queries; no guaranteed ED/NCR/ET correspondence',
                'experts': ['T1', 'T1ce', 'T2', 'FLAIR', 'joint'],
                'scope': 'mean over training patches, including background; not causal importance',
                'training_batches': int(moe.route_count.item()),
                'mean_weights': [[finite_number(w) for w in row] for row in weights]})
            moe.route_sum.zero_()
            moe.route_count.zero_()
