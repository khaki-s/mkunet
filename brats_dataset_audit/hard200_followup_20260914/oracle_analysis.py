"""How much headroom does ANY threshold policy have? Global-best vs per-case oracle.

The per-case oracle is an unreachable upper bound (it peeks at GT per case). If it is
small, no adaptive/predicted threshold or post-processing rule can matter much and the
NCR gap has to be attacked representationally instead.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path('/data02/chujingyi/data/SAM_unet/hard200_followup_20260914')
counts = json.loads((OUT / 'threshold_counts.json').read_text())
cases = {c['case']: c for c in json.loads((OUT / 'validation_cases.json').read_text())}
keys = sorted(counts['baseline'])
grid = sorted(counts['baseline'][keys[0]])


def dice(run, key, combo, region):
    inter, nq, nr = counts[run][key][combo][region]
    return 2 * inter / (nq + nr) if nq + nr else 1.


for region in ('NCR', 'ET'):
    print('=' * 96)
    print(f'{region}: threshold-policy headroom on the 80-case validation set')
    for run in ('baseline', 'hard'):
        default = np.array([dice(run, k, '0.50|0.50', region) for k in keys])
        glob = max(grid, key=lambda c: np.mean([dice(run, k, c, region) for k in keys]))
        globv = np.array([dice(run, k, glob, region) for k in keys])
        oracle = np.array([max(dice(run, k, c, region) for c in grid) for k in keys])
        print(f'  {run:9} default={default.mean():.4f}  '
              f'global-best({glob})={globv.mean():.4f} (+{100*(globv.mean()-default.mean()):.2f} pp)  '
              f'per-case-ORACLE={oracle.mean():.4f} (+{100*(oracle.mean()-default.mean()):.2f} pp)')

print('\n' + '=' * 96)
print('Where does the NCR loss actually sit? Cases with baseline NCR Dice < 0.5 at default')
rows = []
for k in keys:
    b = dice('baseline', k, '0.50|0.50', 'NCR')
    h = dice('hard', k, '0.50|0.50', 'NCR')
    orc = max(dice('baseline', k, c, 'NCR') for c in grid)
    m = cases[k]['baseline']['metrics']
    rows.append((k, b, h, orc, m['NCR']['nref'], m['TC']['nref'], m['ET']['nref']))
rows.sort(key=lambda r: r[1])
print(f"{'case':>18} {'base':>7} {'hard':>7} {'oracle':>7} {'NCRvox':>8} {'TCvox':>8} {'ETvox':>8} "
      f"{'NCR/TC':>7}")
for k, b, h, orc, ncr, tc, et in rows[:14]:
    print(f'{k:>18} {b:>7.4f} {h:>7.4f} {orc:>7.4f} {ncr:>8d} {tc:>8d} {et:>8d} '
          f'{ncr/max(tc,1):>7.3f}')

worst = [r for r in rows if r[1] < .5]
allv = np.array([r[1] for r in rows])
print(f'\n  {len(worst)} of 80 cases below 0.5. They hold '
      f'{sum(.5 - r[1] for r in worst) / (80 * (allv.mean())) * 100:.1f}% '
      f'of the distance-to-0.5 mass.')
print(f'  If those {len(worst)} cases were lifted to the cohort median '
      f'({np.median(allv):.3f}), cohort mean would go '
      f'{allv.mean():.4f} -> {(allv.sum() + sum(np.median(allv) - r[1] for r in worst)) / 80:.4f} '
      f'({100 * sum(np.median(allv) - r[1] for r in worst) / 80:+.2f} pp).')
print(f'  For contrast, the best global threshold buys +0.32 pp and the sampling change buys +0.00 pp.')
