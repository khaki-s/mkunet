"""Availability-conditioned bottleneck FiLM for the LegacyV2 Generalist."""

from .network import (
    AvailabilityFiLMBottleneck3D,
    AvailFiLMFeatureUNet,
    build_avail_film_generalist_legacy_network,
)
from .trainer import BraTSAvailFiLMGeneralistLegacyTrainer300

__all__ = [
    'AvailabilityFiLMBottleneck3D',
    'AvailFiLMFeatureUNet',
    'build_avail_film_generalist_legacy_network',
    'BraTSAvailFiLMGeneralistLegacyTrainer300',
]
