"""Register the Generalist-only low-frequency residual experiment."""

from nnunetv2.utilities.brats2021_audit_v2.agent_v2.generalist_lowfreq.trainer import (
    BraTSLowFreqGeneralistLegacyTrainer300,
)


class nnUNetTrainer_BraTSAgentGeneralistLowFreqLegacyV2Loss300(BraTSLowFreqGeneralistLegacyTrainer300):
    """Train the LegacyV2 architecture with a low-frequency fifth expert for 300 epochs."""
