"""LegacyV2 training with a low-frequency residual in the fifth expert."""

import hashlib
from pathlib import Path

from nnunetv2.training.nnUNetTrainer.variants.brats2021_audit.nnUNetTrainer_BraTSAgentGeneralistV2Loss300 import (
    nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300,
)

from .network import build_lowfreq_generalist_legacy_network


class BraTSLowFreqGeneralistLegacyTrainer300(nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300):
    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        return build_lowfreq_generalist_legacy_network(
            configuration_manager, num_input_channels, num_output_channels,
            enable_deep_supervision, **cls.network_options())

    def initialize(self):
        if self.was_initialized:
            return
        super().initialize()
        registry = (Path(__file__).resolve().parents[4] /
                    'training/nnUNetTrainer/variants/brats2021_audit' /
                    'nnUNetTrainer_BraTSAgentGeneralistLowFreqLegacyV2Loss300.py')
        self._v2_source_hashes['lowfreq_generalist_trainer_registry'] = hashlib.sha256(
            registry.read_bytes()).hexdigest()

    def training_contract(self):
        contract = super().training_contract()
        contract.update(version=8, architecture='agent_v2_generalist_lowfreq_legacy')
        contract['generalist_lowfreq'] = {
            'decoder_level': self.network.semantic.feature_level,
            'filter': 'separable 3D [1, 2, 1] / 4, replicated boundaries',
            'remove_spatial_mean': True,
            'projection_rank': 8,
            'projection_bias': False,
            'output_projection_zero_init': True,
            'apply_when': 'at least one MRI modality is absent',
            'placement': 'before capturing the Generalist communication state',
        }
        return contract
