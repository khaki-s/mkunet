"""Register the availability-conditioned FiLM Generalist experiment."""

from nnunetv2.utilities.brats2021_audit_v2.agent_v2.generalist_avail_film.trainer import (
    BraTSAvailFiLMGeneralistLegacyTrainer300,
)


class nnUNetTrainer_BraTSAgentGeneralistAvailFiLMLegacyV2Loss300(BraTSAvailFiLMGeneralistLegacyTrainer300):
    """Train the FiLM bottleneck variant using the LegacyV2 300-epoch protocol."""
