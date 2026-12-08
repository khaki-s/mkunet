#!/usr/bin/env python
"""CPU regression checks for the availability-conditioned fifth expert."""

import torch

from nnunetv2.training.nnUNetTrainer.variants.brats2021_audit.nnUNetTrainer_BraTSAgentGeneralistAvailFiLMLegacyV2Loss300 import (
    nnUNetTrainer_BraTSAgentGeneralistAvailFiLMLegacyV2Loss300 as AvailFiLM,
)
from nnunetv2.training.nnUNetTrainer.variants.brats2021_audit.nnUNetTrainer_BraTSAgentGeneralistV2Loss300 import (
    nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300 as Legacy,
)
from nnunetv2.utilities.brats2021_audit_v2.missing_modality import mask_from_code
from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager


FILM_PREFIX = 'semantic.experts.4.avail_film.'
EXPECTED_ADDED_PARAMETERS = 8000
SYNTHETIC_PATCH = (32, 64, 16)
DATASET137_PATCH = (128, 160, 112)


def configuration(patch_size):
    # Dataset137 stage topology with a smaller patch for all synthetic forwards.
    # The last level and router each retain two spatial elements for InstanceNorm.
    return ConfigurationManager({
        'patch_size': list(patch_size),
        'architecture': {
            'network_class_name': 'dynamic_network_architectures.architectures.unet.PlainConvUNet',
            'arch_kwargs': {
                'n_stages': 6,
                'features_per_stage': [32, 64, 128, 256, 320, 320],
                'conv_op': 'torch.nn.modules.conv.Conv3d',
                'kernel_sizes': [[3, 3, 3]] * 6,
                'strides': [[1, 1, 1], *([[2, 2, 2]] * 4), [2, 2, 1]],
                'n_conv_per_stage': [2] * 6,
                'n_conv_per_stage_decoder': [2] * 5,
                'conv_bias': True,
                'norm_op': 'torch.nn.modules.instancenorm.InstanceNorm3d',
                'norm_op_kwargs': {'eps': 1e-5, 'affine': True},
                'dropout_op': None,
                'dropout_op_kwargs': None,
                'nonlin': 'torch.nn.LeakyReLU',
                'nonlin_kwargs': {'inplace': True},
            },
            '_kw_requires_import': ['conv_op', 'norm_op', 'dropout_op', 'nonlin'],
        },
    })


def build(trainer, patch_size):
    torch.manual_seed(0)
    return trainer.build_network_architecture(None, configuration(patch_size), 4, 3)


def masks(*codes):
    return torch.stack([mask_from_code(code) for code in codes])


def parameter_counts(model):
    return (
        sum(parameter.numel() for parameter in model.parameters()),
        sum(parameter.numel() for parameter in model.semantic.experts[4].parameters()),
    )


def verify_shared_state(legacy, model, legacy_rng):
    assert torch.equal(torch.get_rng_state(), legacy_rng), 'FiLM changed ambient CPU RNG'
    assert int(model.architecture_version) == 10
    source, adapted = legacy.state_dict(), model.state_dict()
    assert source.keys() == {key for key in adapted if not key.startswith(FILM_PREFIX)}
    for name, value in source.items():
        if name != 'architecture_version':
            assert torch.equal(value, adapted[name]), f'Legacy tensor changed at initialization: {name}'


def verify_initial_forward(legacy, model, images):
    legacy.eval()
    model.eval()
    legacy.set_epoch(100)
    model.set_epoch(100)
    maximum_errors = {'final': 0.0, 'local_experts[4]': 0.0, 'states[4]': 0.0}
    with torch.inference_mode():
        for code in (1, 3, 7, 15):
            baseline = legacy(images[:1], return_aux=True, modality_mask=masks(code))
            candidate = model(images[:1], return_aux=True, modality_mask=masks(code))
            pairs = (
                ('final', baseline['final'], candidate['final']),
                ('local_experts[4]', baseline['local_experts'][4], candidate['local_experts'][4]),
                ('states[4]', baseline['states'][4], candidate['states'][4]),
            )
            for name, expected, actual in pairs:
                maximum = (actual - expected).abs().max().item()
                assert maximum == 0.0 and torch.equal(actual, expected), (code, name, maximum)
                maximum_errors[name] = max(maximum_errors[name], maximum)
    print(f'Identical initialization on codes 1, 3, 7, 15: {maximum_errors}', flush=True)


def verify_masks_and_gradients(model, images):
    model.eval()
    with torch.inference_mode():
        for code in range(1, 16):
            parts = model(images[:1], return_aux=True, modality_mask=masks(code))
            for value in (parts['final'], parts['local_experts'][4], parts['states'][4]):
                assert torch.isfinite(value).all(), f'Nonfinite result for mask code {code}'
        mixed = model(images, return_aux=True, modality_mask=masks(1, 15))
        for value in (mixed['final'], mixed['local_experts'][4], mixed['states'][4]):
            assert value.shape[0] == 2 and torch.isfinite(value).all(), 'Invalid mixed-mask output'

    model.train()
    film = model.semantic.experts[4].avail_film
    for epoch, codes in ((0, (15,)), (50, (3,)), (100, (1, 15))):
        model.set_epoch(epoch)
        model.zero_grad(set_to_none=True)
        parts = model(images[:len(codes)], return_aux=True, modality_mask=masks(*codes))
        # Warmup supervises the local Generalist before fusion is enabled.
        logits = parts['local_experts'][4] if epoch == 0 else parts['final']
        assert torch.isfinite(logits).all()
        logits.square().mean().backward()
        for parameter in film.mlp[-1].parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), (epoch, codes)
            assert torch.count_nonzero(parameter.grad).item() > 0, (epoch, codes)
    print('All 15 masks and a mixed batch are finite. FiLM gradients pass at epochs 0, 50, 100.', flush=True)


def verify_bounds(model, images):
    model.eval()
    film = model.semantic.experts[4].avail_film
    with torch.no_grad():
        generator = torch.Generator().manual_seed(91)
        film.mlp[-1].weight.copy_(torch.randn(film.mlp[-1].weight.shape, generator=generator) * 100)
        film.mlp[-1].bias.fill_(1000)
        film.mlp[-1].bias.chunk(2)[1].fill_(-1000)
        model(images, return_aux=True, modality_mask=masks(1, 15))
    for name, value in (('gamma', film.last_gamma), ('beta', film.last_beta)):
        assert value.dtype == torch.float32 and not value.requires_grad, name
        assert value.shape == (2, 80) and torch.isfinite(value).all(), name
        maximum = value.abs().max().item()
        assert .14 < maximum <= .15, (name, maximum)
        print(f'Maximum absolute {name} after saturation: {maximum:.10f}', flush=True)


def main():
    torch.set_num_threads(2)
    assert recursive_find_trainer_class_by_name(AvailFiLM.__name__) is AvailFiLM
    assert AvailFiLM.network_options() == Legacy.network_options()
    assert AvailFiLM.train_step is Legacy.train_step
    assert AvailFiLM.compute_agent_loss is Legacy.compute_agent_loss
    assert AvailFiLM.configure_optimizers is Legacy.configure_optimizers
    print(f'Trainer discovery: {AvailFiLM.__name__}', flush=True)

    legacy = build(Legacy, SYNTHETIC_PATCH)
    legacy_rng = torch.get_rng_state().clone()
    model = build(AvailFiLM, SYNTHETIC_PATCH)
    verify_shared_state(legacy, model, legacy_rng)
    film = model.semantic.experts[4].avail_film
    assert all(parameter.requires_grad for parameter in film.parameters())
    assert sum(parameter.numel() for parameter in film.parameters()) == EXPECTED_ADDED_PARAMETERS
    images = torch.randn(2, 4, *SYNTHETIC_PATCH, generator=torch.Generator().manual_seed(17))
    verify_initial_forward(legacy, model, images)
    del legacy
    verify_masks_and_gradients(model, images)
    verify_bounds(model, images)
    del film, model

    legacy_total, legacy_fifth = parameter_counts(build(Legacy, DATASET137_PATCH))
    film_total, film_fifth = parameter_counts(build(AvailFiLM, DATASET137_PATCH))
    assert film_total - legacy_total == film_fifth - legacy_fifth == EXPECTED_ADDED_PARAMETERS
    print(f'Dataset137 parameters: total {legacy_total:,} -> {film_total:,}; '
          f'fifth expert {legacy_fifth:,} -> {film_fifth:,}; added {EXPECTED_ADDED_PARAMETERS:,}')
    print('PASS: all Availability-Conditioned FiLM CPU regression checks.')


if __name__ == '__main__':
    main()
