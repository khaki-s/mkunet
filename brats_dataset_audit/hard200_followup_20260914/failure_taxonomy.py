"""Classify the NCR failures that hold the real Dice mass.

confusion[gt][pred] with internal labels 0=bg, 1=ED, 2=NCR, 3=ET.
Read-only; consumes the already-written per-case JSON.
"""
import json
from pathlib import Path

OUT = Path('/data02/chujingyi/data/SAM_unet/hard200_followup_20260914')
LAB = ['bg', 'ED', 'NCR', 'ET']

for split, path in (('validation 80', 'validation_cases.json'),
                    ('predictions 100', 'predictions_cases.json')):
    cases = json.loads((OUT / path).read_text())
    rows = sorted(cases, key=lambda c: c['baseline']['metrics']['NCR']['dice'])
    print('=' * 100)
    print(f'{split}: 10 worst baseline NCR cases — where the true NCR voxels were sent')
    print(f"{'case':>18} {'bNCR':>6} {'hNCR':>6} {'NCRvox':>8} {'NCR/TC':>7}  "
          f"{'baseline NCR->':<30} {'hard NCR->':<30}")
    for c in rows[:10]:
        m = c['baseline']['metrics']
        ncr, tc = m['NCR']['nref'], m['TC']['nref']
        cells = []
        for tag in ('baseline', 'hard'):
            row = c[tag]['confusion'][2]
            tot = max(sum(row), 1)
            cells.append(' '.join(f'{LAB[j]}={100*row[j]/tot:.0f}%' for j in range(4)))
        print(f"{c['case']:>18} {m['NCR']['dice']:>6.3f} "
              f"{c['hard']['metrics']['NCR']['dice']:>6.3f} {ncr:>8d} {ncr/max(tc,1):>7.3f}  "
              f'{cells[0]:<30} {cells[1]:<30}')

    # Aggregate the two hypothesised regimes.
    print(f'\n  Regime split over all {len(cases)} cases (baseline, default threshold):')
    for name, lo, hi in (('NCR/TC <= 0.05 (sliver in ET core)', 0, .05),
                         ('0.05 < NCR/TC <= 0.35', .05, .35),
                         ('NCR/TC > 0.35 (NCR-dominant core)', .35, 1.01)):
        sel = [c for c in cases
               if lo < c['baseline']['metrics']['NCR']['nref'] / max(c['baseline']['metrics']['TC']['nref'], 1) <= hi
               or (lo == 0 and c['baseline']['metrics']['NCR']['nref'] == 0)]
        if not sel:
            continue
        d = [c['baseline']['metrics']['NCR']['dice'] for c in sel]
        dh = [c['hard']['metrics']['NCR']['dice'] for c in sel]
        n_bad = sum(1 for v in d if v < .5)
        to_et = sum(c['baseline']['confusion'][2][3] for c in sel)
        to_ed = sum(c['baseline']['confusion'][2][1] for c in sel)
        to_bg = sum(c['baseline']['confusion'][2][0] for c in sel)
        tot = max(sum(sum(c['baseline']['confusion'][2]) for c in sel), 1)
        print(f'    {name:<38} n={len(sel):>3}  baseNCR={sum(d)/len(d):.4f}  '
              f'hardNCR={sum(dh)/len(dh):.4f}  n<0.5={n_bad:>2}  '
              f'trueNCR->ET={100*to_et/tot:.1f}% ->ED={100*to_ed/tot:.1f}% ->bg={100*to_bg/tot:.1f}%')
    print()
