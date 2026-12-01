"""Stratify baseline->hard NCR/ED deltas by GT NCR volume. Read-only diagnostic."""
import json
import numpy as np

BINS = [(0, 1), (1, 500), (500, 2000), (2000, 8000), (8000, 25000), (25000, np.inf)]


def load(path):
    return json.load(open(path))


def report(name, cases):
    print(f"\n===== {name}  n={len(cases)} =====")
    print(f"{'NCR GT vol (vox)':>20} {'n':>4} {'base':>8} {'hard':>8} {'delta_pp':>9} "
          f"{'NCR->ET_b':>10} {'NCR->ET_h':>10} {'NCRpred/GT_b':>13} {'NCRpred/GT_h':>13}")
    for lo, hi in BINS:
        sel = [c for c in cases if lo <= c['baseline']['metrics']['NCR']['nref'] < hi]
        if not sel:
            continue
        b = np.array([c['baseline']['metrics']['NCR']['dice'] for c in sel])
        h = np.array([c['hard']['metrics']['NCR']['dice'] for c in sel])
        # confusion[gt][pred], internal labels 0=bg 1=ED 2=NCR 3=ET
        n2e_b = np.mean([c['baseline']['confusion'][2][3] for c in sel])
        n2e_h = np.mean([c['hard']['confusion'][2][3] for c in sel])
        ratio_b = sum(c['baseline']['metrics']['NCR']['npred'] for c in sel) / max(
            1, sum(c['baseline']['metrics']['NCR']['nref'] for c in sel))
        ratio_h = sum(c['hard']['metrics']['NCR']['npred'] for c in sel) / max(
            1, sum(c['hard']['metrics']['NCR']['nref'] for c in sel))
        label = f"{lo}-{'inf' if hi == np.inf else int(hi)}"
        print(f"{label:>20} {len(sel):>4} {b.mean():>8.4f} {h.mean():>8.4f} "
              f"{100*(h.mean()-b.mean()):>+9.3f} {n2e_b:>10.1f} {n2e_h:>10.1f} "
              f"{ratio_b:>13.4f} {ratio_h:>13.4f}")

    # Global recall/precision decomposition for NCR and ET
    for reg, gt_row in (('NCR', 2), ('ET', 3)):
        for tag in ('baseline', 'hard'):
            tp = sum(c[tag]['confusion'][gt_row][gt_row] for c in cases)
            fn = sum(c[tag]['metrics'][reg]['fn'] for c in cases)
            fp = sum(c[tag]['metrics'][reg]['fp'] for c in cases)
            print(f"  {reg:3} {tag:8} recall={tp/(tp+fn):.4f} precision={tp/(tp+fp):.4f}")


for name, path in (('validation 80', 'validation_cases.json'),
                   ('predictions 100', 'predictions_cases.json')):
    report(name, load(f'/data02/chujingyi/data/SAM_unet/hard200_followup_20260914/{path}'))
