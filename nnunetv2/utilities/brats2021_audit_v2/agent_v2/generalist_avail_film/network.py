"""Apply availability-conditioned FiLM only at the fifth expert's bottleneck."""

import torch
from torch import nn

from ...agent_v1.blocks import FeatureUNet
from ..generalist.network import build_generalist_network


class AvailabilityFiLMBottleneck3D(nn.Module):
    """Learn a bounded channel-wise affine transform from features and modality bits."""

    def __init__(self, channels, hidden_dim=32, bound=0.15):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels + 4, hidden_dim),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(hidden_dim, channels * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        # A saturated FP32 coefficient must not round above the requested bound.
        fp32_bound = torch.tensor(bound, dtype=torch.float32)
        if fp32_bound.item() > bound:
            fp32_bound = torch.nextafter(fp32_bound, torch.zeros_like(fp32_bound))
        self.bound = bound
        self._fp32_bound = fp32_bound.item()
        self.last_gamma = None
        self.last_beta = None

    def forward(self, x, avail_bits):
        with torch.autocast(device_type=x.device.type, enabled=False):
            cond = torch.cat((x.float().mean((2, 3, 4)), avail_bits.float()), dim=1)
            gamma, beta = self.mlp(cond).chunk(2, dim=1)
            gamma = self._fp32_bound * gamma.tanh()
            beta = self._fp32_bound * beta.tanh()
            self.last_gamma = gamma.detach().float()
            self.last_beta = beta.detach().float()
            gamma_view = gamma[:, :, None, None, None]
            beta_view = beta[:, :, None, None, None]
            return (x * (1.0 + gamma_view) + beta_view).to(dtype=x.dtype)


class AvailFiLMFeatureUNet(FeatureUNet):
    """Keep the original decoder and its feature tap downstream of FiLM."""

    def __init__(self, original):
        super().__init__(original, original.feature_level)
        self.avail_film = AvailabilityFiLMBottleneck3D(self.n_features_per_stage[-1])

    def forward(self, x, return_features=False):
        logits, feature = self.forward_with_features(x)
        return (logits, feature) if return_features else logits

    def forward_with_features(self, x):
        avail_bits = x[:, 4:, 0, 0, 0]
        encoded = []
        for stage in self.encoder_stages:
            x = stage(x)
            encoded.append(x)

        encoded[-1] = self.avail_film(encoded[-1], avail_bits)
        x, feature = encoded[-1], None
        for i, stage in enumerate(self.decoder_stages):
            x = stage(torch.cat((self.connect_layers[i](x), encoded[-i - 2]), 1))
            if self.n_stages - i - 2 == self.feature_level:
                feature = x
        if feature is None:
            raise RuntimeError('Selected feature level is not a decoder level')
        return self.seg_layers[-1](x), feature


def build_avail_film_generalist_legacy_network(
    configuration_manager, num_input_channels=4, num_output_channels=3,
    enable_deep_supervision=True, **options,
):
    options = {'include_self': False, 'output_gate': False, **options}
    if options['include_self'] or options['output_gate']:
        raise ValueError('Availability FiLM uses LegacyV2 peer-only, ungated communication')

    network = build_generalist_network(
        configuration_manager, num_input_channels, num_output_channels,
        enable_deep_supervision, **options,
    )
    with torch.random.fork_rng(devices=[]):
        network.semantic.experts[4] = AvailFiLMFeatureUNet(network.semantic.experts[4])
    network.architecture_version.fill_(10)
    return network
