"""Register the shared-head Generalist with LARGO-style CP compensation."""

from nnunetv2.utilities.brats2021_audit_v2.agent_v2.generalist_cpd_residual.trainer import (
    BraTSGeneralistCPDResidualLegacyTrainer300,
)


class nnUNetTrainer_BraTSAgentGeneralistCPDResidualLegacyV2Loss300(BraTSGeneralistCPDResidualLegacyTrainer300):
    """Train the LegacyV2 baseline path and isolated CP compensation for 300 epochs."""
