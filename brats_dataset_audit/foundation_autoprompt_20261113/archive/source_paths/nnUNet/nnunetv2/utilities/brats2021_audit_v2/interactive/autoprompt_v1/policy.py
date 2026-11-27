"""GT-free state encoding, library UNet, and finite prompt decoding."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HEADS = ('WT', 'TC', 'ET')
INPUT_CHANNELS = 17  # 4 MRI + 4 availability + 3 current masks + 6 prompt history


def resize(values, grid, *, nearest=False):
    tensor = torch.as_tensor(np.asarray(values).copy(), dtype=torch.float32)
    if tensor.ndim == 3:
        tensor = tensor[None]
    return F.interpolate(tensor[None], size=tuple(grid),
                         mode='nearest-exact' if nearest else 'trilinear',
                         **({} if nearest else {'align_corners': False}))[0]


def normalize_mri(mri, availability, grid):
    mri = np.asarray(mri, dtype=np.float32)
    availability = np.asarray(availability, dtype=bool)
    if mri.ndim != 4 or mri.shape[0] != 4 or availability.shape != (4,) or not availability.any():
        raise ValueError('Require four MRI channels and four explicit availability bits')
    if not np.isfinite(mri).all() or np.any(mri[~availability] != 0):
        raise ValueError('MRI must be finite; missing channels must be exactly zero')
    output = np.zeros_like(mri)
    for index in np.flatnonzero(availability):
        foreground = mri[index] != 0
        values = mri[index][foreground]
        if len(values):
            lo, hi = np.percentile(values, (0.5, 99.5))
            values = np.clip(values, lo, hi)
            output[index][foreground] = (values - values.mean()) / max(float(values.std()), 1e-6)
    return resize(output, grid)


def native_to_grid(voxel, native_shape, grid):
    # align_corners=False: voxel centers, followed by nearest grid index.
    point = np.floor((np.asarray(voxel) + .5) * np.asarray(grid) / np.asarray(native_shape))
    return tuple(np.clip(point, 0, np.asarray(grid) - 1).astype(int))


def grid_to_native(voxel, native_shape, grid):
    point = np.floor((np.asarray(voxel) + .5) * np.asarray(native_shape) / np.asarray(grid))
    return tuple(int(v) for v in np.clip(point, 0, np.asarray(native_shape) - 1))


def action_index(prompt):
    return HEADS.index(prompt['head']) * 2 + (0 if prompt['positive'] else 1)


def history_maps(history, native_shape, grid):
    maps = torch.zeros((6, *grid))
    for prompt in history:
        channel = action_index(prompt)
        if prompt['kind'] in ('point', 'point_box'):
            point = native_to_grid(prompt['voxel'], native_shape, grid)
            maps[(channel, *point)] = 1.
        if prompt['kind'] in ('box', 'point_box'):
            start = np.floor(np.asarray(prompt['box_start']) * np.asarray(grid) / native_shape).astype(int)
            stop = np.ceil(np.asarray(prompt['box_stop']) * np.asarray(grid) / native_shape).astype(int)
            start = np.clip(start, 0, np.asarray(grid) - 1)
            stop = np.maximum(start + 1, np.minimum(stop, grid))
            maps[(channel, *(slice(int(a), int(b)) for a, b in zip(start, stop)))] = 1.
    # Dilation retains sparse points after coarse-grid encoding. History is
    # annotation intent, not a dense ground-truth mask.
    return F.max_pool3d(maps[None], 3, stride=1, padding=1)[0]


def encode_state(normalized_mri, availability, current_labels, history, native_shape):
    grid = tuple(normalized_mri.shape[1:])
    labels = np.asarray(current_labels)
    if labels.shape != grid:
        labels = resize(labels, grid, nearest=True)[0].numpy()
    if not np.isin(labels, (0, 1, 2, 3)).all():
        raise ValueError('Expected internal BG/ED/NCR/ET labels 0/1/2/3')
    nested = torch.from_numpy(np.stack([labels > index for index in range(3)]).astype(np.float32))
    flags = torch.as_tensor(availability, dtype=torch.float32)[:, None, None, None].expand(4, *grid)
    return torch.cat((normalized_mri.float(), flags, nested, history_maps(history, native_shape, grid)))


class PromptPolicy3D(nn.Module):
    """Official dynamic-network-architectures PlainConvUNet + explicit heads.

    Architecture implementation is imported, not copied. Our output semantics
    and supervised prompt losses are task-specific adaptations.
    """
    def __init__(self, width=16):
        super().__init__()
        from dynamic_network_architectures.architectures.unet import PlainConvUNet
        self.width = int(width)
        self.unet = PlainConvUNet(
            input_channels=INPUT_CHANNELS, n_stages=4,
            features_per_stage=[width, width * 2, width * 4, width * 8],
            conv_op=nn.Conv3d, kernel_sizes=[3] * 4, strides=[1, 2, 2, 2],
            n_conv_per_stage=[2] * 4, num_classes=37,
            n_conv_per_stage_decoder=[2] * 3, conv_bias=True,
            norm_op=nn.InstanceNorm3d, norm_op_kwargs={'affine': True, 'eps': 1e-5},
            nonlin=nn.LeakyReLU, nonlin_kwargs={'negative_slope': .01, 'inplace': True},
            deep_supervision=False)

    def forward(self, state):
        output = self.unet(state)
        return {'error': output[:, :6], 'point': output[:, 6:12],
                'box': F.softplus(output[:, 12:36]),
                'stop': output[:, 36].mean(dim=(1, 2, 3))}


def propose_from_output(output, *, current_labels, affine, history, kind='point',
                        score_threshold=.5, stop_threshold=.9, nms_mm=5., max_box_extent=64):
    """Decode without GT, GT polarity, GT-pure boxes, or posthoc Dice rollback.

    Model outputs are scores, not calibrated confidence or expected Dice gain.
    The same frozen decoder is used on train/validation/test trajectories.
    """
    if kind not in ('point', 'box', 'point_box'):
        raise ValueError('kind must be point, box, or point_box')
    if not (0 <= score_threshold <= 1 and 0 <= stop_threshold <= 1) or nms_mm < 0:
        raise ValueError('Invalid thresholds or NMS radius')
    if torch.sigmoid(output['stop'][0]).item() >= stop_threshold:
        return None, 'predicted_stop'
    scores = (torch.sigmoid(output['point'][0]) * torch.sigmoid(output['error'][0])).detach().cpu()
    grid, shape = tuple(scores.shape[1:]), np.asarray(current_labels.shape)
    coarse = resize(current_labels, grid, nearest=True)[0]
    # An include action must be outside that current nested region; an exclude
    # must be inside. This uses prediction only, not truth.
    for head in range(3):
        scores[head * 2][coarse > head] = 0
        scores[head * 2 + 1][coarse <= head] = 0
    axis_coords = [(torch.arange(n).float() + .5) * float(s) / n - .5 for n, s in zip(grid, shape)]
    mesh = torch.stack(torch.meshgrid(*axis_coords, indexing='ij'))
    linear = torch.as_tensor(np.asarray(affine)[:3, :3], dtype=torch.float32)
    for prior in history:
        anchor = prior.get('voxel', prior.get('anchor'))
        if anchor is None:
            anchor = ((np.array(prior['box_start']) + prior['box_stop'] - 1) / 2).tolist()
        diff = mesh - torch.tensor(anchor)[:, None, None, None]
        distance = torch.einsum('ij,jdhw->idhw', linear, diff).square().sum(0).sqrt()
        scores[action_index(prior)][distance <= nms_mm] = 0
    # Search multiple coarse candidates in case native-center mapping lands on
    # the other side of a thin anatomical boundary.
    for flat in torch.topk(scores.flatten(), min(128, scores.numel())).indices.tolist():
        value = float(scores.flatten()[flat])
        if value < score_threshold or value <= 0:
            break
        index = np.unravel_index(flat, scores.shape)
        action, coordinate = int(index[0]), index[1:]
        voxel = grid_to_native(coordinate, shape, grid)
        head, positive = action // 2, action % 2 == 0
        if bool(current_labels[voxel] > head) == positive:
            continue
        prompt = {'kind': kind, 'head': HEADS[head], 'positive': positive,
                  'operation': 'include' if positive else 'exclude', 'anchor': list(voxel),
                  'source': 'learned_automatic_prompt', 'score_uncalibrated': value,
                  'gt_geometry_used': False}
        if kind in ('point', 'point_box'):
            prompt['voxel'] = list(voxel)
        if kind in ('box', 'point_box'):
            # Four normalized native-voxel distances, learned at this anchor.
            distances = output['box'][0, action * 4:(action + 1) * 4, *coordinate].detach().cpu().numpy()
            distances = np.clip(np.rint(distances * max_box_extent), 0, max_box_extent - 1).astype(int)
            start, stop = list(voxel), [v + 1 for v in voxel]
            for axis in (0, 1):
                start[axis] = max(0, voxel[axis] - int(distances[axis * 2]))
                stop[axis] = min(int(shape[axis]), voxel[axis] + 1 + int(distances[axis * 2 + 1]))
                if stop[axis] - start[axis] > max_box_extent:
                    # Keep the anchor even for strongly asymmetric proposals.
                    start[axis] = max(start[axis], min(voxel[axis] - max_box_extent // 2,
                                                     stop[axis] - max_box_extent))
                    stop[axis] = start[axis] + max_box_extent
            prompt.update(box_start=start, box_stop=stop, box_axis=2,
                          box_semantics='predicted_slice_localization_not_dense_supervision')
        return prompt, 'action'
    return None, 'low_score_or_repeated_or_invalid'
