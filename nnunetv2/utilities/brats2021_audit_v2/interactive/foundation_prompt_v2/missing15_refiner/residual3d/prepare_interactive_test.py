"""Build label-free R3D evidence for the original test100 four-modal cases."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from ...common import file_identity, read_json, relocate_identity, write_json
from ..dataset import PROJECT, Pair, split_manifest
from . import data3d, infer3d, prepare3d
from .model3d import restore
from .writeback import OFFICIAL, verified_official


ARCHIVED_R3D = Path('sam_protocol/refiner/residual3d_v2_3gpu_20261128')
PROBABILITIES = Path('sam_protocol/legacy_prob_v21/probabilities/test')
DEFAULT_OUTPUT = PROJECT.parent / 'r3d_nninteractive_autoprompt_20261204/test_r3d'


def archived_test_pairs(project):
    """Return case ID → Pair, using the old export's mask and probability on one grid."""
    project = Path(project)
    rows = {row['case_id']: row for row in split_manifest(project, 'test')}
    if len(rows) != 100:
        raise ValueError('Expected the original test100 deployment cohort')
    completed = read_json(project / ARCHIVED_R3D / 'training3d/completed.json')
    model = completed['baseline_model']
    verified_official(OFFICIAL, rows, model)
    archive = project / PROBABILITIES
    pairs = {}
    for case_id, row in rows.items():
        path = archive / f'{case_id}.json'
        receipt = read_json(path)
        binding = receipt['binding']
        official_mask = OFFICIAL / 'predictions/mask_15' / f'{case_id}.nii.gz'
        if (receipt['gt_used'] is not False or row['availability'] != [1, 1, 1, 1]
                or Path(row['prediction']['path']).resolve() != official_mask.resolve()
                or binding['row'] != {**row, 'mask_code': 15}
                or binding['model'] != model or binding['mirroring'] is not True
                or binding['probabilities_exported'] is not True):
            raise ValueError(f'{path}: export differs from the checkpoint_best mask15 contract')
        # The earlier probability bundle was moved together. Preserve each
        # file's recorded digest, but bind to its current sibling location.
        mask = {**receipt['mask'], 'path': str(path.with_suffix('.nii.gz').resolve())}
        probability = {**receipt['probabilities'], 'path': str(path.with_suffix('.npz').resolve())}
        pairs[case_id] = Pair(case_id, 15, row['modalities'], mask, probability, model)
    return pairs


def run(args):
    torch.set_num_threads(args.cpu_threads)
    output = args.output.resolve()
    pairs = archived_test_pairs(args.project)
    case_ids = sorted(pairs)[args.shard::args.shards]
    prepare_sha = file_identity(Path(prepare3d.__file__))['sha256']
    binding = data3d.packet_binding('test', prepare_sha)
    completed = read_json(args.project / ARCHIVED_R3D / 'training3d/completed.json')
    completed_path = output / 'training3d/completed.json'
    if completed_path.exists():
        if read_json(completed_path) != completed:
            raise ValueError(f'{completed_path}: R3D checkpoint binding differs from the archive')
    elif args.shard == 0:
        write_json(completed_path, completed)
    checkpoint = relocate_identity(completed['checkpoint'])
    geometry = SimpleNamespace(patch=128, step=64, no_mirror=False)
    device = torch.device(args.device)
    model = None
    if not args.prepare_only:
        model, _ = restore(checkpoint, device)

    with torch.inference_mode():
        for i, case_id in enumerate(case_ids, 1):
            pair = pairs[case_id]
            written = prepare3d.encode_patient([pair], output, 'test', binding, None)
            if model is not None:
                packet = data3d.read_packet(data3d.packet_path(output, 'test', case_id), binding)
                infer3d.infer_patient(output, 'test', case_id, packet, model, device, checkpoint, geometry)
            print(f'test mask15 {i}/{len(case_ids)} {case_id}: {written} new window', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error('Invalid shard index')
    run(args)


if __name__ == '__main__':
    main()
