"""Read threshold_counts.json and answer: is the Hard200 NCR regression only a shifted
NCR/ET decision boundary, or a genuinely worse boundary at every operating point?

Case-mean Dice, matching the project's evaluation convention (empty GT + empty pred = 1).
Threshold selection here is done ON the 80-case validation set, so the resulting numbers
are optimistic-by-selection; they answer a mechanism question, not a leaderboard question.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path('/data02/chujingyi/data/SAM_unet/hard200_followup_20260914')
counts = json.loads((OUT / 'threshold_counts.json').read_text())
RUNS = ['baseline', 'hard']
keys = sorted(counts['baseline'])
grid = sorted(counts['baseline'][keys[0]])
rng = np.random.RandomState(20260914)


def dice_vec(run, combo, region):
    out = []
    for key in keys:
        inter, nq, nr = counts[run][key][combo][region]
        out.append(2 * inter / (nq + nr) if nq + nr else 1.)
    return np.array(out)


def volratio(run, combo, region):
    nq = sum(counts[run][k][combo][region][1] for k in keys)
    nr = sum(counts[run][k][combo][region][2] for k in keys)
    return nq / nr


print('=' * 108)
print('NCR case-mean Dice over the (t_TC, t_ET) grid   [t_TC rows, t_ET columns]')
t_tc_vals = sorted({c.split('|')[0] for c in grid})
t_et_vals = sorted({c.split('|')[1] for c in grid})
for run in RUNS:
    print(f'\n-- {run} --')
    print('t_TC\\t_ET ' + ' '.join(f'{v:>8}' for v in t_et_vals))
    for t_tc in t_tc_vals:
        row = [dice_vec(run, f'{t_tc}|{t_et}', 'NCR').mean() for t_et in t_et_vals]
        star = np.argmax(row)
        cells = [f'{v:>8.4f}' if i != star else f'{v:>7.4f}*' for i, v in enumerate(row)]
        print(f'   {t_tc}   ' + ' '.join(cells))

print('\n' + '=' * 108)
print('Best operating point per run, selected on these same 80 cases (NCR case-mean Dice)')
best = {}
for run in RUNS:
    combo = max(grid, key=lambda c: dice_vec(run, c, 'NCR').mean())
    best[run] = combo
    d_ncr, d_et, d_tc = (dice_vec(run, combo, r) for r in ('NCR', 'ET', 'TC'))
    base = dice_vec(run, '0.50|0.50', 'NCR')
    print(f'  {run:9} best={combo}  NCR={d_ncr.mean():.4f} '
          f'(default 0.50|0.50 = {base.mean():.4f}, gain {100*(d_ncr.mean()-base.mean()):+.3f} pp)  '
          f'ET={d_et.mean():.4f}  TC={d_tc.mean():.4f}  '
          f'NCR vol ratio={volratio(run, combo, "NCR"):.4f}')

print('\n' + '=' * 108)
print('Q1  Does Hard200 still lose when BOTH runs use their own best threshold?')
for region in ('NCR', 'ET', 'TC'):
    b = dice_vec('baseline', best['baseline'], region)
    h = dice_vec('hard', best['hard'], region)
    delta = h - b
    boot = delta[rng.randint(0, len(delta), size=(10000, len(delta)))].mean(1)
    lo, hi = np.quantile(boot, [.025, .975])
    print(f'  {region:3} baseline*={b.mean():.4f}  hard*={h.mean():.4f}  '
          f'delta={100*delta.mean():+.3f} pp  ci95=[{100*lo:+.3f},{100*hi:+.3f}]')

print('\n' + '=' * 108)
print('Q2  Volume-matched comparison: for each run pick the t_ET whose total NCR predicted')
print('    volume is closest to the baseline default (t_TC fixed at 0.50). This removes the')
print('    NCR-shrinkage bias and asks only whether the boundary RANKING improved.')
target = sum(counts['baseline'][k]['0.50|0.50']['NCR'][2] for k in keys)  # GT NCR volume
for run in RUNS:
    combo = min((c for c in grid if c.startswith('0.50')),
                key=lambda c: abs(volratio(run, c, 'NCR') - 1.0))
    d = dice_vec(run, combo, 'NCR')
    print(f'  {run:9} volume-matched combo={combo}  ratio={volratio(run, combo, "NCR"):.4f}  '
          f'NCR={d.mean():.4f}  n<0.5={(d < .5).sum()}  p10={np.quantile(d, .1):.4f}')
print(f'    (GT NCR total = {target} voxels; ratio 1.0 means predicted volume == GT volume)')

print('\n' + '=' * 108)
print('Q3  Paired per-case: at each run\'s own best threshold, how many cases improve?')
b = dice_vec('baseline', best['baseline'], 'NCR')
h = dice_vec('hard', best['hard'], 'NCR')
print(f'  improved={int((h > b + 1e-6).sum())}  worsened={int((h < b - 1e-6).sum())}  '
      f'tied={int((abs(h - b) <= 1e-6).sum())}')
worst = sorted(zip(keys, h - b), key=lambda kv: kv[1])[:5]
print('  worst5:', [(k, round(100 * v, 2)) for k, v in worst])
