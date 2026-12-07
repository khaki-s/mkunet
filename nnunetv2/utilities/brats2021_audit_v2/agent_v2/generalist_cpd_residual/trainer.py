"""Train the original partition and the Generalist CP residual independently."""

import hashlib
import os
from pathlib import Path

import torch

from nnunetv2.training.nnUNetTrainer.variants.brats2021_audit.nnUNetTrainer_BraTSAgentGeneralistV2Loss300 import (
    nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300,
)

from ...agent_v1.losses import positive_region_loss
from .network import CPD_BOUND, CPD_RANK, build_cpd_residual_generalist_legacy_network


class BraTSGeneralistCPDResidualLegacyTrainer300(nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300):
    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        return build_cpd_residual_generalist_legacy_network(
            configuration_manager, num_input_channels, num_output_channels,
            enable_deep_supervision, **cls.network_options())

    def initialize(self):
        if self.was_initialized:
            return
        super().initialize()
        registry = (Path(__file__).resolve().parents[4] /
                    'training/nnUNetTrainer/variants/brats2021_audit' /
                    'nnUNetTrainer_BraTSAgentGeneralistCPDResidualLegacyV2Loss300.py')
        self._v2_source_hashes['cpd_residual_generalist_trainer_registry'] = hashlib.sha256(
            registry.read_bytes()).hexdigest()

    def configure_optimizers(self):
        optimizer, scheduler = super().configure_optimizers()
        cpd_parameters = tuple(self.network.cpd_residual.parameters())
        cpd_ids = {id(parameter) for parameter in cpd_parameters}
        for group in optimizer.param_groups:
            group['params'] = [p for p in group['params'] if id(p) not in cpd_ids]
        self.cpd_optimizer = torch.optim.AdamW(cpd_parameters, lr=3e-4, weight_decay=0.)
        self.cpd_grad_scaler = torch.cuda.amp.GradScaler() if self.device.type == 'cuda' else None
        return optimizer, scheduler

    def training_contract(self):
        contract = super().training_contract()
        contract.update(version=9, architecture='agent_v2_generalist_cpd_residual_legacy')
        contract['generalist_cpd_residual'] = {
            'upstream_commit': 'c3b6f9ab3c8e512466349adc0625eae2b520a00d',
            'rank': CPD_RANK,
            'mask_codes': list(range(1, 15)),
            'placement': 'Generalist only, after expert communication',
            'start_epoch': 100,
            'logit_bound_before_fusion': CPD_BOUND,
            'supervision': 'BCE and soft Dice on missing-input fused candidate',
            'legacy_patch_probes': 'compensation disabled',
            'optimizer': 'AdamW',
            'lr': 3e-4,
            'weight_decay': 0.,
            'independent_backward_and_amp': True,
        }
        return contract

    def compute_agent_loss(self, parts, target):
        loss, components = super().compute_agent_loss(parts, target)
        candidate = parts.get('cpd_logits')
        if candidate is not None and self.network.training:
            highest = target[0] if isinstance(target, (tuple, list)) else target
            missing = ~parts['modality_mask'].all(1)
            self._pending_cpd_loss = positive_region_loss(candidate[missing], highest[missing])
        return loss, components

    def train_step(self, batch):
        self._pending_cpd_loss = None
        self.cpd_optimizer.zero_grad(set_to_none=True)
        # During the inherited backward and clipping all CPD gradients are None.
        result = super().train_step(batch)
        cpd_loss = self._pending_cpd_loss
        self._pending_cpd_loss = None
        if cpd_loss is None:
            return result
        if not torch.isfinite(cpd_loss).item():
            raise FloatingPointError(f'Nonfinite CPD loss at step {self._agent_steps - 1}')
        scaler = self.cpd_grad_scaler
        if scaler is None:
            cpd_loss.backward()
        else:
            scaler.scale(cpd_loss).backward()
            scaler.unscale_(self.cpd_optimizer)
        torch.nn.utils.clip_grad_norm_(self.network.cpd_residual.parameters(), 12)
        if scaler is None:
            self.cpd_optimizer.step()
        else:
            scaler.step(self.cpd_optimizer)
            scaler.update()
        self.cpd_optimizer.zero_grad(set_to_none=True)
        if self._agent_diag_every and (self._agent_steps - 1) % self._agent_diag_every == 0:
            self._write_module_record('GENERALIST_CPD_STEP', {
                'logical_step': self._agent_steps - 1,
                'loss': float(cpd_loss.detach()),
            })
        return result

    def on_validation_epoch_end(self, val_outputs):
        # The inherited piecewise probes rebuild Legacy fusion from uncorrected
        # expert parts. Use the same Legacy reference for those probes.
        enabled = self.network.cpd_enabled
        self.network.cpd_enabled = False
        try:
            super().on_validation_epoch_end(val_outputs)
        finally:
            self.network.cpd_enabled = enabled

    def save_checkpoint(self, filename):
        if self.disable_checkpointing or self.local_rank != 0:
            return
        state = {
            'network_weights': self.network.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'grad_scaler_state': self.grad_scaler.state_dict() if self.grad_scaler is not None else None,
            'logging': self.logger.get_checkpoint(),
            '_best_ema': self._best_ema,
            'current_epoch': self.current_epoch + 1,
            'init_args': self.my_init_kwargs,
            'trainer_name': type(self).__name__,
            'inference_allowed_mirroring_axes': self.inference_allowed_mirroring_axes,
            'agent_training': self.training_contract(),
            'next_mask_step': self._agent_steps,
            'cpd_optimizer_state': self.cpd_optimizer.state_dict(),
            'cpd_grad_scaler_state': (
                self.cpd_grad_scaler.state_dict() if self.cpd_grad_scaler is not None else None
            ),
        }
        path = Path(filename)
        temporary = str(path) + '.tmp'
        torch.save(state, temporary)
        os.replace(temporary, path)

    def load_checkpoint(self, filename_or_checkpoint):
        state = (torch.load(filename_or_checkpoint, map_location=self.device, weights_only=False)
                 if isinstance(filename_or_checkpoint, (str, Path)) else filename_or_checkpoint)
        if 'cpd_optimizer_state' not in state or 'cpd_grad_scaler_state' not in state:
            raise ValueError('Expected a checkpoint with the CPD optimizer and scaler state')
        super().load_checkpoint(state)
        self.cpd_optimizer.load_state_dict(state['cpd_optimizer_state'])
        if self.cpd_grad_scaler is not None and state['cpd_grad_scaler_state'] is not None:
            self.cpd_grad_scaler.load_state_dict(state['cpd_grad_scaler_state'])
