"""Quantify the within-run noise floor from the training logs.

If the epoch-to-epoch spread of validation pseudo-Dice over the converged tail is larger
than the effect sizes being compared, a single-seed A/B cannot resolve those effects and
the experiment protocol has to change before any more trainers are run.

Pseudo-Dice here is nnU-Net's own train-time proxy: it is computed on sliding-window-free
single patches of the 80 validation cases with the 3 region heads, so it is NOT the same
quantity as the final case-mean Dice. It is still the right thing to measure run-to-run
jitter with, because it is what the training loop itself sees each epoch.
"""
import re
from pathlib import Path

import numpy as np

RES = Path('/root/autodl-tmp/data/nnUNet_results/Dataset137_BraTS2021')
RUNS = {'baseline': 'nnUNetTrainer_BraTSAuditBaseline200__nnUNetPlans__3d_fullres',
        'hard': 'nnUNetTrainer_BraTSHard200__nnUNetPlans__3d_fullres'}
TAIL = 50

for name, folder in RUNS.items():
    log = next((RES / folder / 'fold_0').glob('training_log_*.txt'))
    text = log.read_text()
    epochs = [int(m) for m in re.findall(r'^Epoch (\d+)$', text, re.M)]
    tr = [float(m) for m in re.findall(r'train_loss (-?[\d.]+)', text)]
    va = [float(m) for m in re.findall(r'val_loss (-?[\d.]+)', text)]
    pd = [[float(x) for x in m.split(', ')]
          for m in re.findall(r'Pseudo dice \[([\d., ]+)\]', text)]
    ema = [(i, float(v)) for i, v in
           enumerate(re.findall(r'New best EMA pseudo Dice: ([\d.]+)', text))]
    pd = np.array(pd)
    print('=' * 92)
    print(f'{name}: {log.name}   epochs logged={len(epochs)}  pseudo-dice rows={len(pd)}')
    print(f'  final epoch train_loss={tr[-1]:.4f}  val_loss={va[-1]:.4f}  '
          f'gap={tr[-1]-va[-1]:+.4f}')
    print(f'  tail{TAIL} mean train_loss={np.mean(tr[-TAIL:]):.4f}  '
          f'val_loss={np.mean(va[-TAIL:]):.4f}  gap={np.mean(tr[-TAIL:])-np.mean(va[-TAIL:]):+.4f}')
    print(f'  best EMA pseudo dice reached {ema[-1][1]:.4f}; '
          f'{len(ema)} improvements, last one at improvement #{ema[-1][0]+1}')
    for j, region in enumerate(('WT', 'TC', 'ET')):
        tail = pd[-TAIL:, j]
        first = pd[:TAIL, j].mean()
        print(f'  {region}: tail{TAIL} mean={tail.mean():.4f} sd={tail.std(ddof=1):.4f}  '
              f'min={tail.min():.4f} max={tail.max():.4f} peak-to-peak={100*(tail.max()-tail.min()):.2f} pp  '
              f'| first{TAIL} mean={first:.4f}')
        half1, half2 = pd[-TAIL:-TAIL//2, j].mean(), pd[-TAIL//2:, j].mean()
        print(f'      tail drift (2nd half - 1st half of tail) = {100*(half2-half1):+.3f} pp '
              f'-> {"still moving" if abs(half2-half1) > 2*tail.std(ddof=1)/np.sqrt(TAIL/2) else "plateaued"}')

print('=' * 92)
print('Standard error of a tail-mean is sd/sqrt(n). Two independent runs differ by roughly')
print('sqrt(2)*sd on any single epoch. Compare that with the deltas under test (0.0-0.4 pp).')
