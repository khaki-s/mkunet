"""Decompose the NCR error into its two channels and test whether the NCR->ED channel is
inherited from a TC-extent failure.

Region encoding is nested: NCR = TC \\ ET and ED = WT \\ TC. So every true-NCR voxel
predicted as ED is a voxel the model excluded from TC while keeping it in WT, i.e. a TC
under-segmentation. Every true-NCR voxel predicted as ET is a TC-internal split error.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path('/data02/chujingyi/data/SAM_unet/hard200_followup_20260914')

for split, path in (('validation 80', 'validation_cases.json'),
                    ('predictions 100', 'predictions_cases.json')):
    cases = json.loads((OUT / path).read_text())
    print('=' * 98)
    print(f'{split}')
    for tag in ('baseline', 'hard'):
        tot = np.array([sum(c[tag]['confusion'][2]) for c in cases], dtype=float)
        to_et = np.array([c[tag]['confusion'][2][3] for c in cases], dtype=float)
        to_ed = np.array([c[tag]['confusion'][2][1] for c in cases], dtype=float)
        to_bg = np.array([c[tag]['confusion'][2][0] for c in cases], dtype=float)
        print(f'  {tag:9} pooled true-NCR mass: ->ET {100*to_et.sum()/tot.sum():5.2f}%  '
              f'->ED {100*to_ed.sum()/tot.sum():5.2f}%  ->bg {100*to_bg.sum()/tot.sum():5.2f}%  '
              f'correct {100*(tot.sum()-to_et.sum()-to_ed.sum()-to_bg.sum())/tot.sum():5.2f}%')

    # Per-case share of the NCR error that is the ED channel, vs that case's TC Dice.
    ncr_dice, tc_dice, ed_share = [], [], []
    for c in cases:
        conf = c['baseline']['confusion'][2]
        err = conf[0] + conf[1] + conf[3]
        if sum(conf) < 200 or err < 50:
            continue
        ncr_dice.append(c['baseline']['metrics']['NCR']['dice'])
        tc_dice.append(c['baseline']['metrics']['TC']['dice'])
        ed_share.append((conf[0] + conf[1]) / err)  # leaked OUT of TC entirely
    ncr_dice, tc_dice, ed_share = map(np.array, (ncr_dice, tc_dice, ed_share))
    print(f'\n  n={len(ncr_dice)} cases with a measurable NCR error.')
    print(f'  corr(NCR Dice, TC Dice)                 = {np.corrcoef(ncr_dice, tc_dice)[0,1]:+.3f}')
    print(f'  corr(share of NCR error leaving TC, TC Dice) = '
          f'{np.corrcoef(ed_share, tc_dice)[0,1]:+.3f}')

    for name, lo, hi in (('TC Dice < 0.85  (TC-extent failures)', 0, .85),
                         ('TC Dice >= 0.85 (TC essentially right)', .85, 1.01)):
        m = (tc_dice >= lo) & (tc_dice < hi)
        if not m.any():
            continue
        print(f'    {name:<40} n={m.sum():>3}  mean NCR Dice={ncr_dice[m].mean():.4f}  '
              f'mean share of NCR error that left TC={100*ed_share[m].mean():.1f}%')
    print()
