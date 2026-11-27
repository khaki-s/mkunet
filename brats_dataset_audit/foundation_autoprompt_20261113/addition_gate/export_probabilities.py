"""Step 0: export LegacyV2Loss300 probabilities for train320 / val80 / test100.

Thin wrapper around scripts/brats2021_audit_v2/interactive/predict_prompt_expert.py.
The only change: patient rows come straight from a hash-bound manifest instead of a
pilot/formal SAM cohort, so all 320/80/100 cases can be exported. Rows are built the
same way as sam_protocol.cohorts.rows (GT removed, mask_code=15), so receipts written
earlier for the same manifest are reused instead of recomputed.

GT is never read: train rows have the 'gt' key dropped, val/test use deployment manifests.
"""
import sys
from pathlib import Path

sys.path.insert(0, '/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive')
import predict_prompt_expert as ppe  # noqa: E402
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.common import manifest  # noqa: E402

ROOT = Path('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113/manifests')
MANIFESTS = {'train': (ROOT / 'train320.json', False),
             'validation': (ROOT / 'val80.deployment.json', True),
             'test': (ROOT / 'test100.deployment.json', True)}


def manifest_rows(_cohort, split):
    path, deployment = MANIFESTS[split]
    value = manifest(path, deployment=deployment, allowed=(split,))
    return [{**{k: v for k, v in r.items() if k != 'gt'}, 'mask_code': 15} for r in value['cases']]


if __name__ == '__main__':
    # Accept --split test in addition to train/validation; --cohort is unused but kept for the CLI.
    argv = sys.argv[1:]
    if '--cohort' not in argv:
        argv = ['--cohort', 'unused'] + argv
    split = argv[argv.index('--split') + 1] if '--split' in argv else 'train'
    if split not in MANIFESTS:
        raise SystemExit(f'--split must be one of {sorted(MANIFESTS)}')
    if split == 'test':
        argv[argv.index('--split') + 1] = 'validation'  # argparse choices; rows() below gets the real split
    ppe.rows = lambda cohort, _s: manifest_rows(cohort, split)
    sys.argv = [sys.argv[0]] + argv
    ppe.main()
