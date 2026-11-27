from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import torch
from torch.nn import functional as F

from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.common import (
    check_file, file_identity, read_json, write_json,
)
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_dense import (
    SAM_CHECKPOINT, SAM_SOURCE,
)
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol import (
    background, dense, image_memory,
)
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol.cohorts import rows


def build():
    sys.path.insert(0, SAM_SOURCE)
    from sam3.model_builder import build_sam3_video_model

    autocast = torch.autocast

    def available_autocast(device_type, dtype=None, *args, **kwargs):
        if device_type == 'cuda' and dtype == torch.bfloat16:
            dtype = torch.float16
        return autocast(device_type, dtype, *args, **kwargs)

    with patch.object(torch, 'autocast', available_autocast):
        model = build_sam3_video_model(checkpoint_path=SAM_CHECKPOINT, load_from_HF=False, device='cpu')
    model.tracker.bf16_context.__exit__(None, None, None)
    tracker = model.tracker
    tracker.backbone = model.detector.backbone
    tracker.backbone.language_backbone = None
    blocks = tracker.backbone.vision_backbone.trunk.blocks
    first = len(blocks) - 16
    streamed = list(blocks[first:])
    for index in range(first, len(blocks)):
        blocks[index] = torch.nn.Identity()
    tracker.to(torch.device('cuda', torch.cuda.current_device())).eval().requires_grad_(False)
    for index, block in enumerate(streamed, first):
        blocks[index] = image_memory._StreamedVisionBlock(block).eval()
    assert tracker.image_size == 1008
    return tracker


def slab(predictor, mri, mask, z, start, stop):
    frames = np.ascontiguousarray(np.moveaxis(mri[..., start:stop], -1, 0), dtype=np.float32)
    frames = torch.from_numpy(frames[:, None]).expand(-1, 3, -1, -1)
    frames = F.interpolate(frames, size=(1008, 1008), mode='bilinear',
                           align_corners=False, antialias=True).mul_(2).sub_(1)
    result = np.zeros((*mask.shape, stop-start), bool)
    with torch.autocast('cuda', dtype=torch.float16):
        state = predictor.init_state(video_height=mask.shape[0], video_width=mask.shape[1],
                                     num_frames=stop-start, offload_video_to_cpu=True, offload_state_to_cpu=True)
        state['images'] = frames
        predictor.add_new_mask(state, frame_idx=z-start, obj_id=0, mask=torch.from_numpy(mask.copy()))
        for reverse in (False, True):
            sequence = predictor.propagate_in_video(state, start_frame_idx=z-start,
                        max_frame_num_to_track=stop-start, reverse=reverse, tqdm_disable=True,
                        propagate_preflight=not reverse)
            for index, ids, _, output, _ in sequence:
                if ids != [0] or tuple(output.shape[-2:]) != mask.shape:
                    raise ValueError('Unexpected native video mask output')
                result[..., index] = (output[0, 0] > 0).cpu().numpy()
    return result


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    torch.cuda.set_device(torch.device(args.device))
    torch.cuda.reset_peak_memory_stats()
    model = None
    patients = rows(args.cohort, args.split)[args.shard_index::args.num_shards]
    for row in patients[:args.count]:
        masks, _, receipt = dense.read_masks(args.dense, row)
        key = row['case_id']
        folder = Path(args.output) / key
        metadata = folder / 'tracker.json'
        if metadata.exists():
            record = read_json(metadata)
            if (record['row'] != row or record['sam'] != receipt['arrays'] or record['gt_used'] is not False
                    or record.get('seed_mode', 'whole_mask') != args.seed_mode):
                raise ValueError(f'{key}: tracked volumes came from different MRI or SAM3 evidence')
            check_file(record['tracker_arrays'])
            continue
        actions = [a for a in receipt['actions'] if a['head'] == 0 and all(v['accept'] for v in a['variants'])]
        arrays, edits = {}, []
        if actions:
            mri, labels, _ = dense.load_native(row)
            scaled = background._normalize(mri, {3})[3]
            if model is None:
                model = build()
            if args.seed_mode == 'signed_component':
                with np.load(receipt['arrays']['path'], allow_pickle=False) as data:
                    core = data['core_components'][0]
            for positive in (True, False):
                eligible = [a for a in actions if a['positive'] == positive]
                if not eligible:
                    continue
                selected = max(eligible, key=lambda a: min(v['agreement'] for v in a['variants']))
                # Hold the propagation bounds and anchor fixed between soft inputs.
                z = int(selected['variants'][0]['prompt']['point'][2])
                low, high = max(0, z - 4), min(labels.shape[2], z + 5)
                if args.seed_mode == 'signed_component':
                    seed = core[..., z] == selected['id']
                    seeds = np.stack((seed, seed))
                else:
                    seeds = masks[:, 0, ..., z]
                estimates = [slab(model, scaled, seeds[0], z, low, high)] if seeds[0].any() else [None]
                if np.array_equal(seeds[0], seeds[1]):
                    estimates.append(estimates[0])
                else:
                    estimates.append(slab(model, scaled, seeds[1], z, low, high) if seeds[1].any() else None)
                name = 'add' if positive else 'remove'
                destination = np.broadcast_to(labels[None, ..., low:high] > 0, (2, *labels.shape[:2], high - low)).copy()
                active = []
                for v, tracked in enumerate(estimates):
                    if tracked is not None:
                        destination[v] = tracked
                        active.append(v)
                arrays[name] = destination
                edits.append({'name': name, 'action': selected['id'], 'positive': positive,
                              'start': low, 'stop': high, 'center': z, 'variants': active})
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / 'tracker.npz'
        dense._atomic_npz(output, **arrays)
        write_json(metadata, {'row': row, 'gt_used': False, 'sam': receipt['arrays'],
                              'tracker_arrays': file_identity(output), 'tracker_resolution': 1008, 'edits': edits,
                              'seed_mode': args.seed_mode,
                              'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30})
        print(f'{key}: SAM3 bidirectional volume evidence, {len(edits)} signed cues', flush=True)


if __name__ == '__main__':
    p = ArgumentParser()
    for name in ('cohort', 'dense', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--count', type=int)
    p.add_argument('--split', choices=('train', 'validation'), required=True)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed-mode', choices=('whole_mask', 'signed_component'), default='whole_mask')
    run(p.parse_args())
