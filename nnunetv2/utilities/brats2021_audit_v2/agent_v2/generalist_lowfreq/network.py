"""Add a spatial low-frequency residual only to the fifth LegacyV2 expert."""
import torch
from torch import nn

from ...agent_v1.blocks import FeatureUNet
from ..generalist.network import build_generalist_network


def _binomial_blur_axis(features, axis):
    """Apply [1, 2, 1] / 4 along one axis with replicated endpoints."""
    size = features.size(axis)
    first = features.narrow(axis, 0, 1)
    last = features.narrow(axis, size - 1, 1)
    previous = torch.cat((first, features.narrow(axis, 0, size - 1)), dim=axis)
    following = torch.cat((features.narrow(axis, 1, size - 1), last), dim=axis)
    return 0.25 * previous + 0.5 * features + 0.25 * following


class LowFrequencyResidual3D(nn.Module):
    """Extract coarse spatial variation and project it into the decoder state."""

    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Conv3d(channels, 8, 1, bias=False)
        self.expand = nn.Conv3d(8, channels, 1, bias=False)
        nn.init.zeros_(self.expand.weight)

    def forward(self, features, missing):
        low_frequency = features
        for axis in (2, 3, 4):
            low_frequency = _binomial_blur_axis(low_frequency, axis)
        low_frequency = low_frequency - low_frequency.mean((2, 3, 4), keepdim=True)
        delta = self.expand(self.reduce(low_frequency)).to(features.dtype)
        return torch.where(missing[:, None, None, None, None], features + delta, features)


class LowFrequencyFeatureUNet(FeatureUNet):
    """Use the adapted state for both the later decoder and expert messages."""

    def __init__(self, original):
        super().__init__(original, original.feature_level)
        self.low_frequency = LowFrequencyResidual3D(self.n_features_per_stage[self.feature_level])

    def forward(self, x, return_features=False):
        logits, feature = self.forward_with_features(x)
        return (logits, feature) if return_features else logits

    def forward_with_features(self, x):
        # The last four input channels are spatially broadcast availability bits.
        missing = ~x[:, 4:, 0, 0, 0].bool().all(dim=1)
        encoded = []
        for stage in self.encoder_stages:
            x = stage(x)
            encoded.append(x)

        x, feature = encoded[-1], None
        for i, stage in enumerate(self.decoder_stages):
            x = stage(torch.cat((self.connect_layers[i](x), encoded[-i - 2]), dim=1))
            if self.n_stages - i - 2 == self.feature_level:
                x = self.low_frequency(x, missing)
                feature = x
        if feature is None:
            raise RuntimeError('Selected feature level is not a decoder level')
        return self.seg_layers[-1](x), feature


def build_lowfreq_generalist_legacy_network(configuration_manager, num_input_channels=4,
                                            num_output_channels=3,
                                            enable_deep_supervision=True, **options):
    options = {'include_self': False, 'output_gate': False, **options}
    if options['include_self'] or options['output_gate']:
        raise ValueError('Low-frequency Generalist uses LegacyV2 peer-only, ungated communication')

    network = build_generalist_network(configuration_manager, num_input_channels, num_output_channels,
                                       enable_deep_supervision, **options)
    with torch.random.fork_rng(devices=[]):
        network.semantic.experts[4] = LowFrequencyFeatureUNet(network.semantic.experts[4])
    network.architecture_version.fill_(8)
    return network
