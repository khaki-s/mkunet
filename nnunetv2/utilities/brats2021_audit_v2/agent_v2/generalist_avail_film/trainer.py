"""Use the LegacyV2 training recipe with an availability-conditioned fifth expert."""

import hashlib
from pathlib import Path

from nnunetv2.training.nnUNetTrainer.variants.brats2021_audit.nnUNetTrainer_BraTSAgentGeneralistV2Loss300 import (
    nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300,
)

from .network import build_avail_film_generalist_legacy_network


class BraTSAvailFiLMGeneralistLegacyTrainer300(nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300):
    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        return build_avail_film_generalist_legacy_network(
            configuration_manager, num_input_channels, num_output_channels,
            enable_deep_supervision, **cls.network_options())

    def initialize(self):
        if self.was_initialized:
            return
        super().initialize()
        registry = (Path(__file__).resolve().parents[4] /
                    'training/nnUNetTrainer/variants/brats2021_audit' /
                    'nnUNetTrainer_BraTSAgentGeneralistAvailFiLMLegacyV2Loss300.py')
        self._v2_source_hashes['avail_film_generalist_trainer_registry'] = hashlib.sha256(
            registry.read_bytes()).hexdigest()

    def training_contract(self):
        contract = super().training_contract()
        contract.update(version=10, architecture='agent_v2_generalist_avail_film_legacy')
        film = self.network.semantic.experts[4].avail_film
        contract['generalist_avail_film'] = {
            'placement': 'fifth expert encoder_stages[-1] output',
            'conditioning': 'FP32 bottleneck channel means and four availability bits',
            'hidden_dim': film.mlp[0].out_features,
            'first_layer_bias': film.mlp[0].bias is not None,
            'bound': film.bound,
            'zero_init': True,
            'apply_when': 'all_15_modality_combinations',
        }
        return contract
