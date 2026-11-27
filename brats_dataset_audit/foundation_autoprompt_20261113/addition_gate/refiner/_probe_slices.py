"""Measure the real per-(case,combo) slice workload for the refiner cache.

For each mask code, sample a few train cases and count, per region, the number of
axial slices whose baseline mask is nonempty. The SAM encoder runs once per
(contrast-channel, slice); regions that share a channel share the encode.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # addition_gate/
sys.path.insert(0, str(Path(__file__).resolve().parent))      # refiner/
import ag_common as C  # noqa: E402
import rf_common as R  # noqa: E402

SAMPLE = 6
rng = np.random.default_rng(0)
enc_per_combo = {}
slices_region = defaultdict(float)
manifest_rows = {r['case_id']: r for r in C.manifest(C.MANIFESTS / 'train320.json', allowed=('train',))['cases']}
for code in range(1, 16):
    C.configure(code)
    exported = sorted(p.stem for p in C.prob_dir('train').glob('*.json'))
    pick_ids = [exported[i] for i in rng.choice(len(exported), min(SAMPLE, len(exported)), replace=False)]
    rows = [{**C.subset_row(manifest_rows[cid], code),
             'prediction': C.read_json(C.prob_dir('train') / f'{cid}.json')['mask']} for cid in pick_ids]
    enc = []
    for row in rows:
        _, lab, _, _, _ = C.load_case('train', row, mri=False)
        avail = row['availability']
        channels = set()
        for r in R.REGIONS:
            mask = R.region_mask(lab, r)
            zs = np.flatnonzero(mask.any(axis=(0, 1)))
            slices_region[r] += len(zs)
            ch = R.contrast_channel(r, avail)
            for z in zs:
                channels.add((ch, int(z)))
        enc.append(len(channels))
    enc_per_combo[code] = np.mean(enc)
    print(f'mask {code:2d} avail={row["availability"]} mean_encodes/case={np.mean(enc):6.1f}')

total_encodes = sum(v for v in enc_per_combo.values()) / 15 * 1920
print('\nmean encodes per case (over combos):', np.mean(list(enc_per_combo.values())))
print('projected total encodes train320 (1920 cases):', int(total_encodes))
print('region nonempty-slice totals over sample:', dict(slices_region))

# Scoped to deployment-relevant deletion units (bounds_val80): C-group TC/ET and B-group WT.
C_GROUP = (1, 4, 5, 8, 9, 12, 13)
B_GROUP = (2, 3)
DEPLOY_UNITS = {code: ('TC', 'ET') for code in C_GROUP}
DEPLOY_UNITS.update({code: ('WT',) for code in B_GROUP})
scoped = 0.0
for code, regions in DEPLOY_UNITS.items():
    C.configure(code)
    exported = sorted(p.stem for p in C.prob_dir('train').glob('*.json'))
    pick_ids = [exported[i] for i in rng.choice(len(exported), min(SAMPLE, len(exported)), replace=False)]
    for cid in pick_ids:
        row = {**C.subset_row(manifest_rows[cid], code),
               'prediction': C.read_json(C.prob_dir('train') / f'{cid}.json')['mask']}
        _, lab, _, _, _ = C.load_case('train', row, mri=False)
        channels = set()
        for r in regions:
            zs = np.flatnonzero(R.region_mask(lab, r).any(axis=(0, 1)))
            ch = R.contrast_channel(r, row['availability'])
            channels.update((ch, int(z)) for z in zs)
        scoped += len(channels) / SAMPLE * 128
print('\nSCOPED (deletion-deployable units) encodes train320:', int(scoped),
      '-> cache GiB:', scoped * bytes_each / 2**30)
# one cached feature = image_embed 256*72*72 + high0 32*288*288 + high1 64*144*144, fp16
bytes_each = (256*72*72 + 32*288*288 + 64*144*144) * 2
print('bytes per cached slice feature (fp16):', bytes_each, '=', bytes_each/2**20, 'MiB')
print('projected cache size (GiB):', total_encodes * bytes_each / 2**30)
