"""Shared helpers for the SAM3-LoRA refiner (paths, rows, region masks, probability)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/data02/chujingyi/nnUNet')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # addition_gate/
import ag_common as C   # noqa: E402

ROOT = C.ROOT
REFINER = ROOT / 'sam_protocol/refiner'
REGIONS = ('WT', 'TC', 'ET')
REGION_THRESHOLD = {'WT': 0, 'TC': 1, 'ET': 2}   # internal labels: baseline > threshold
# contrast channel preference per region (index into T1,T1ce,T2,FLAIR), from dense.PREFERRED_MODALITIES
REGION_MODALITY = {'WT': (3, 2, 1, 0), 'TC': (1, 0, 2, 3), 'ET': (1, 0, 2, 3)}


def region_mask(labels, region):
    return np.asarray(labels) > REGION_THRESHOLD[region]


def region_prob(prob, region):
    """prob is (3, X, Y, Z) WT/TC/ET in native order (see ag_common.load_probability)."""
    return prob[{'WT': 0, 'TC': 1, 'ET': 2}[region]]


def contrast_channel(region, availability):
    return next(i for i in REGION_MODALITY[region] if availability[i])


def modality_ranges(mri):
    """Volume-level 1-99 percentile scaling per channel (independent of any label)."""
    out = []
    for image in np.asarray(mri, np.float32):
        nz = image[image != 0]
        lo, hi = np.percentile(nz, (1, 99)) if nz.size else (0.0, 1.0)
        out.append((float(lo), max(float(hi - lo), 1e-6)))
    return out


def slice_rgb(mri, modality, z, ranges):
    lo, span = ranges[modality]
    gray = (np.clip((mri[modality, :, :, z] - lo) / span, 0, 1) * 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def feature_key(case_id, mask_code, modality, z):
    return f'{case_id}__c{int(mask_code):02d}__m{modality}__z{int(z):03d}'


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int((a & b).sum()) / s
