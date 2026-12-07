"""Retain LegacyV2 and add a detached modality-subset CPD logit residual."""

import torch
from torch import nn
from torch.nn import functional as F

from ...agent_resize import resize_trilinear
from ...baseline.network import build_audit_network
from ...missing_modality import mask_codes
from ..generalist.network import BraTSGeneralistAgentUNet
from .largo_cpd import CPDConv3d


CPD_RANK = 4
CPD_BOUND = 0.5


class BraTSGeneralistCPDResidualUNet(BraTSGeneralistAgentUNet):
    """Fit a side head on mature Generalist states without backpropagating into LegacyV2."""

    def __init__(self, backbone, configuration_manager, **options):
        super().__init__(backbone, configuration_manager, **options)
        # Keep the seeded base initialization and ambient RNG identical to LegacyV2.
        with torch.random.fork_rng(devices=[]):
            self.cpd_residual = CPDConv3d(
                self.semantic.feature_channels, 3, 1, rank=CPD_RANK, num_models=14, bias=False
            )
        nn.init.zeros_(self.cpd_residual.weight_model)
        self.cpd_enabled = True
        self.architecture_version.fill_(9)

    def _cpd_logits(self, parts):
        """Add only the fifth expert's routed residual after cross-expert communication."""
        codes = mask_codes(parts['modality_mask'])
        rows, corrections = [], []
        features = parts['states'][4].detach()
        base_final = parts['final'].detach()
        gain = (parts['beta'] * parts['weights'][:, :, 4]).detach()
        for code in codes.unique().tolist():
            if code == 15:
                continue
            selected = torch.where(codes == code)[0]
            # The upstream scalar selector is made explicit for a mixed-mask batch.
            kernel = self.cpd_residual.reconstruct_kernel(code - 1)
            coarse_delta = F.conv3d(features.index_select(0, selected), kernel).float()
            delta = CPD_BOUND * resize_trilinear(coarse_delta.tanh(), base_final.shape[2:])
            delta = delta * gain.index_select(0, selected)[:, :, None, None, None]
            rows.append(selected)
            corrections.append(base_final.index_select(0, selected) + delta)
        if not corrections:
            return None
        return base_final.index_copy(0, torch.cat(rows), torch.cat(corrections))

    def forward(self, x, return_aux=False, *, modality_mask=None, cpd_enabled=None):
        enabled = self.cpd_enabled if cpd_enabled is None else cpd_enabled
        if not enabled or not bool(self.communication_active) or (self.training and not return_aux):
            parts = super().forward(x, return_aux, modality_mask=modality_mask)
            if return_aux:
                parts.update(cpd_logits=None, base_final=parts['final'])
            return parts

        parts = super().forward(x, True, modality_mask=modality_mask)
        corrected = self._cpd_logits(parts)
        if return_aux:
            parts.update(cpd_logits=corrected, base_final=parts['final'])
        if self.training or corrected is None:
            return parts if return_aux else parts['output']

        original_output = parts['output']
        output = [corrected, *original_output[1:]] if isinstance(original_output, (list, tuple)) else corrected
        if return_aux:
            parts.update(output=output, final=corrected)
            return parts
        return output


def build_cpd_residual_generalist_legacy_network(
    configuration_manager, num_input_channels=4, num_output_channels=3,
    enable_deep_supervision=True, **options,
):
    options = {'include_self': False, 'output_gate': False, **options}
    if options['include_self'] or options['output_gate']:
        raise ValueError('CPD Generalist uses LegacyV2 peer-only, ungated communication')
    backbone = build_audit_network(
        configuration_manager, num_input_channels, num_output_channels, enable_deep_supervision, 'baseline'
    )
    with torch.random.fork_rng(devices=[]):
        return BraTSGeneralistCPDResidualUNet(backbone, configuration_manager, **options)
