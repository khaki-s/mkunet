"""Lock the val80-selected configuration. Refuses unless acceptance.json is PASS."""
import argparse
from pathlib import Path

import ag_common as C

CODE = ('ag_common.py', 'candidates.py', 'features.py', 'train_gate.py', 'calibrate_val80.py', 'apply.py', 'score.py')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--val80', required=True, help='step 4 output folder')
    ap.add_argument('--gate', required=True, help='step 3 output folder')
    ap.add_argument('--output', required=True)
    ap.add_argument('--arm', help='use another arm (e.g. D after a val80 comparison); recorded in frozen.json')
    a = ap.parse_args()
    report = C.read_json(Path(a.val80) / 'acceptance.json')
    if report['verdict'] != 'PASS':
        raise SystemExit('val80 acceptance FAILED: test100 must not be run with this configuration')
    if Path(a.output).exists():
        raise SystemExit(f'{a.output} exists; a frozen configuration is never overwritten')
    sel = report['selected_config_all80']
    here = Path(__file__).parent
    C.write_json(a.output, {'tau': sel['tau'], 'set': sel['set'], 'arm': a.arm or sel['arm'], 'threshold': sel['threshold'],
                            'gate': C.file_identity(Path(a.gate) / f'gate_{sel["set"]}.joblib'),
                            'acceptance': C.file_identity(Path(a.val80) / 'acceptance.json'),
                            'code': {n: C.file_identity(here / n) for n in CODE}})
    print(C.read_json(a.output))


if __name__ == '__main__':
    main()
