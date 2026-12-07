"""Aligned Legacy and R3D fields and frozen SAM3 votes for automatic prompts."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ...common import check_file, load_case, read_json, relocate_identity
from ...sam_domain_data import slice_rgb
from ..dataset import MODALITIES, channel, load_probability
from ..prompts import slice_prompt
from ..raw_sam3_train import CachedSliceFeatures, load_trained_decoder
from . import data3d as D
from .sam_branch import native_region


ARCHIVED_R3D = D.PROJECT / "sam_protocol/refiner/residual3d_v2_3gpu_20261128"
CHECKPOINT_KEY = "fold_0/checkpoint_best.pth"


def case_inputs(row, pair, checkpoint):
    """Use the original exported hard segmentation as the interaction seed."""
    model = pair.baseline_model[CHECKPOINT_KEY]
    if model["sha256"] != checkpoint["sha256"]:
        raise ValueError(f"{pair.case_id}: probability cache uses a different checkpoint_best")
    mri, baseline, reference = load_case(row)
    probabilities = load_probability(pair, baseline.shape)
    return mri, baseline, reference, probabilities


def residual_probability(root, split, pair, baseline_probability):
    """Read frozen R3D scores and project onto the exact native mask grid."""
    root = Path(root)
    record = read_json(root / "r3d_scores" / split / f"{pair.case_id}.json")
    completed = read_json(root / "training3d/completed.json")
    binding = record["binding"]
    if (binding["gt_used"] is not False
            or binding["checkpoint"]["sha256"] != completed["checkpoint"]["sha256"]
            or completed["baseline_model"] != pair.baseline_model):
        raise ValueError(f"{pair.case_id}: R3D scores have another model or GT binding")
    packet = D.packet_path(root, split, pair.case_id)
    check_file({**binding["window_packet"], "path": str(packet)})
    entry, = (entry for entry in record["pairs"] if entry["code"] == pair.code)
    if (entry["probability"]["sha256"] != pair.probability["sha256"]
            or entry["baseline"]["sha256"] != pair.mask["sha256"]):
        raise ValueError(f"{pair.case_id}: R3D scores use a different Legacy export")
    scores = relocate_identity(entry["scores"])
    local = root / "r3d_scores" / split / pair.case_id / f"mask_{pair.code:02d}.npz"
    scores["path"] = str(local)
    check_file(scores)
    with np.load(local, allow_pickle=False) as values:
        region = values["region"]
    return native_region(entry["box"], region, D.nested_projection_region(baseline_probability))


def candidate_slice_prompt(coarse, probability, hypothesis):
    """Ask SAM3 about the actual proposed correction on this native slice."""
    if hypothesis is None:
        return slice_prompt(coarse, probability) if coarse.any() else None
    row, col, _ = hypothesis["point"]
    positive = hypothesis["positive"]
    if not positive and not coarse.any():
        return None
    coarse = coarse.copy()
    probability = probability.copy()
    coarse[row, col] = positive
    probability[row, col] = .8 if positive else .2
    prompt = slice_prompt(coarse, probability)
    point = np.array([col, row], dtype=np.float32)
    distinct = np.any(prompt["points"] != point, axis=1) & (prompt["point_labels"] != -1)
    prompt["points"] = np.vstack((prompt["points"][distinct], point))
    prompt["point_labels"] = np.r_[prompt["point_labels"][distinct], int(positive)]
    if positive:
        (r0, r1), (c0, c1), _ = hypothesis["box"]
        box = prompt["box"]
        box[:2] = np.minimum(box[:2], [c0, r0])
        box[2:] = np.maximum(box[2:], [c1 - 1, r1 - 1])
    return prompt


class SamVotes:
    """Score a proposed axial slice with frozen SAM3; output is evidence only."""

    def __init__(self, project, cache, archived, device, split):
        self.device = torch.device(device)
        self.decoder = load_trained_decoder(None, self.device)
        self.store = CachedSliceFeatures(cache, archived, project, self.device, split=split)

    def for_patient(self, pair, mri, prior, residual, context_evidence=None):
        channels = {}
        modality_indices = {channel(head, pair.code) for head in range(3)}
        for index in modality_indices:
            image = mri[index]
            observed = image[image != 0]
            low, high = np.percentile(observed, (1, 99)) if observed.size else (0., 1.)
            channels[index] = (float(low), max(float(high - low), 1e-6))
        encoded = {}

        def vote(head, z, current, *, hypothesis=None):
            index = channel(head, pair.code)
            name = MODALITIES[index]
            coarse = current | (residual[head, :, :, z] >= .5)
            probability = .5 * (residual[head, :, :, z].astype(np.float32) + prior[head, :, :, z])
            excluded = None
            if context_evidence is not None:
                context, scope = (field[head, :, :, z] for field in context_evidence)
                excluded = scope & (context <= .35)
                coarse = (coarse | (scope & (context >= .65))) & ~excluded
                probability = np.where(scope, .5 * (probability + context), probability)
            if not coarse.any():
                coarse = ((residual[head, :, :, z] >= .28)
                          & (prior[head, :, :, z] >= .20))
                if excluded is not None:
                    coarse &= ~excluded
            prompt = candidate_slice_prompt(coarse, probability, hypothesis)
            if prompt is None:
                return None
            key = (index, z)
            if key not in encoded:
                rgb = slice_rgb(mri[index:index + 1], 0, z, [channels[index]])
                row = {"case_id": pair.case_id, "modality": index, "mri": pair.modalities[name], "z": z}
                encoded[key] = self.store.get(row, rgb)
            dense = torch.from_numpy(prompt["dense"])[None, None]
            prompts = {"box": prompt["box"][None], "points": prompt["points"][None],
                       "point_labels": prompt["point_labels"][None],
                       "mask_input": F.interpolate(dense, size=self.decoder.mask_input_size,
                                                   mode="bilinear", align_corners=False)}
            with torch.inference_mode(), torch.autocast(self.device.type, enabled=self.device.type == "cuda",
                                                        dtype=torch.float16):
                out = self.decoder.forward_cached(encoded[key], prompts, current.shape)
            return out[0, 0].float().sigmoid().cpu().numpy()

        return vote
