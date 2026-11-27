"""Read existing metrics only; no inference, training, or edits to source results."""
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021')
SRC = Path('/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2')
REGIONS = ['WT', 'TC', 'ET', 'ED', 'NCR']
REPS = 20000
SEED = 20261108


def read_csv(p):
    return list(csv.DictReader(p.open()))


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def number(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return float('nan')


def mean(xs):
    a = np.asarray(xs, dtype=float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else None


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    stamp = datetime.now(timezone.utc).isoformat()
    models, table, provenance, registry = {}, [], {}, []
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir():
            continue
        name = d.name.split('__')[0].replace('nnUNetTrainer_BraTS', '')
        for split in ['validation_15m', 'test100_15_modalities']:
            p = d / 'fold_0' / split
            if not (p / 'per_case_metrics.csv').exists():
                continue
            rows = read_csv(p / 'per_case_metrics.csv')
            index = {(x['case_id'], int(x['mask_code']), x['region']): x for x in rows}
            assert len(index) == len(rows), (name, split, 'duplicate keys')
            models[name, split] = index
            for scope in ['full', 'all15', 'k1', 'k2', 'k3']:
                selected = [x for x in rows if scope == 'all15' or
                            (scope == 'full' and x['mask_code'] == '15') or
                            (scope.startswith('k') and x['n_modalities'] == scope[-1])]
                if not selected:
                    continue
                record = dict(model=name, split=split, scope=scope,
                              n_cases=len({x['case_id'] for x in selected}),
                              n_masks=len({x['mask_code'] for x in selected}))
                record.update({r: mean([number(x['dice']) for x in selected if x['region'] == r]) for r in REGIONS})
                record['mean_WT_TC_ET'] = mean([record[r] for r in REGIONS[:3]])
                table.append(record)
            m = json.loads((p / 'manifest.json').read_text())
            c = m['contract']
            prov = c['provenance']
            provenance[name + '/' + split] = dict(
                status=m['status'], protocol=c['protocol'], case_ids=c['case_ids'],
                mask_codes=c['mask_codes'],
                input_provenance_digest=hashlib.sha256(json.dumps(prov.get('inputs', prov.get('input_sha256')), sort_keys=True).encode()).hexdigest(),
                checkpoint=prov.get('checkpoint'), checkpoint_sha256=prov.get('checkpoint_sha256'),
                stage_epoch=prov.get('stage_epoch'), manifest_sha256=sha(p / 'manifest.json'),
                metrics_sha256=sha(p / 'per_case_metrics.csv'))
        f = d / 'fold_0' / 'agent_v2_source_hashes.json'
        if f.exists():
            hashes = json.loads(f.read_text())
            checked = {k: v for k, v in hashes.items() if k.endswith('.py') and (SRC / k).exists()}
            registry.append(dict(model=name, n_checked=len(checked),
                                 mismatches=[k for k, v in checked.items() if sha(SRC / k) != v]))
    write_csv('all_models_metrics.csv', table)

    g = 'AgentGeneralistLegacyV2Loss300'
    pairs, details, case_rows, errors = [], {}, [], []
    for other in ['AgentSharedJointLegacyV2Loss300', 'AgentCommV2Loss300',
                  'AgentGeneralistLegacyLocalV2Loss300', 'AgentGeneralistFullSizeLegacyV2Loss300']:
        for split in ['validation_15m', 'test100_15_modalities']:
            if (other, split) not in models:
                continue
            a, b = models[g, split], models[other, split]
            assert set(a) == set(b), (g, other, split, 'different case/mask/region keys')
            for k in a:
                assert number(a[k]['ref_mm3']) == number(b[k]['ref_mm3']), (k, 'GT size mismatch')
            ids = sorted({k[0] for k in a})
            masks = sorted({k[1] for k in a})
            rng = np.random.default_rng(SEED)
            boot = rng.integers(0, len(ids), (REPS, len(ids)))
            for scope in ['full', 'all15', 'k1', 'k2', 'k3']:
                codes = [15] if scope == 'full' else masks if scope == 'all15' else [m for m in masks if m.bit_count() == int(scope[-1])]
                for region in REGIONS:
                    per_patient = []
                    for case in ids:
                        changes = [number(a[case, m, region]['dice']) - number(b[case, m, region]['dice']) for m in codes]
                        per_patient.append(mean(changes))
                    d = np.array([np.nan if x is None else x for x in per_patient])
                    estimates = np.nanmean(d[boot], axis=1) * 100
                    row = dict(comparison=g + ' minus ' + other, split=split, scope=scope, region=region,
                               n_patients=int(np.isfinite(d).sum()), delta_pp=mean(d * 100),
                               ci_low_pp=float(np.quantile(estimates, .025)), ci_high_pp=float(np.quantile(estimates, .975)),
                               median_patient_delta_pp=float(np.nanmedian(d * 100)),
                               improved=int((d > 1e-6).sum()), degraded=int((d < -1e-6).sum()),
                               unchanged=int((abs(d) <= 1e-6).sum()))
                    pairs.append(row)
                    if scope == 'full' and split == 'test100_15_modalities':
                        order = sorted([(c, v) for c, v in zip(ids, d) if np.isfinite(v)], key=lambda t: t[1], reverse=True)
                        details[other + '/' + region] = dict(top_gains=[(c, float(x * 100)) for c, x in order[:5]],
                                                            top_losses=[(c, float(x * 100)) for c, x in order[-5:]],
                                                            top5_net_gain_share=float(sum(x for _, x in order[:5]) / np.nansum(d)) if np.nansum(d) else None)
                        for case, delta in zip(ids, d):
                            x, y = a[case, 15, region], b[case, 15, region]
                            case_rows.append(dict(other=other, case_id=case, region=region,
                                                  legacy_dice=x['dice'], other_dice=y['dice'], delta_pp=float(delta * 100),
                                                  legacy_fp_mm3=x['fp_mm3'], other_fp_mm3=y['fp_mm3'],
                                                  legacy_fn_mm3=x['fn_mm3'], other_fn_mm3=y['fn_mm3']))
                        errors.append(dict(other=other, region=region,
                                           legacy_fp_mm3=mean([number(a[c, 15, region]['fp_mm3']) for c in ids]),
                                           other_fp_mm3=mean([number(b[c, 15, region]['fp_mm3']) for c in ids]),
                                           legacy_fn_mm3=mean([number(a[c, 15, region]['fn_mm3']) for c in ids]),
                                           other_fn_mm3=mean([number(b[c, 15, region]['fn_mm3']) for c in ids])))
    write_csv('paired_patient_bootstrap.csv', pairs)
    write_csv('fullmodality_case_deltas.csv', case_rows)
    write_csv('fullmodality_fp_fn.csv', errors)

    routes = []
    for name in [g, 'AgentSharedJointLegacyV2Loss300', 'AgentCommV2Loss300']:
        d = next(ROOT.glob('nnUNetTrainer_BraTS' + name + '__*')) / 'fold_0' / 'test100_15_modalities'
        grouped = defaultdict(list)
        for row in read_csv(d / 'routing_per_case.csv'):
            grouped[('full' if row['mask_code'] == '15' else 'missing', row['region'], row['modality'])].append(row)
        for (scope, region, modality), values in sorted(grouped.items()):
            v = [x for x in values if x['present'].lower() in ('true', '1')]
            record = dict(model=name, scope=scope, region=region, node=modality, n_present=len(v))
            record.update({k: mean([number(x[k]) for x in v]) for k in ['weight', 'beta', 'joint_weight', 'effective_weight', 'local_logit_rms', 'refined_logit_rms']})
            routes.append(record)
    write_csv('routing_means.csv', routes)

    snapshots = {}
    for p in sorted((OUT.parent / 'runs' / 'local_v2_pointbox').iterdir()):
        f = p / 'region_summary.csv'
        if not f.exists():
            continue
        # Read a single byte snapshot because these results may still be running.
        blob = f.read_bytes()
        (OUT / (p.name + '_region_summary_snapshot.csv')).write_bytes(blob)
        rows = list(csv.DictReader(blob.decode().splitlines()))
        run = json.loads((p / 'run.json').read_text())
        snapshots[p.name] = dict(status=run.get('status'),
                                semantics=run.get('science', {}).get('semantics'),
                                counts=sorted(set((x['target'], x['n_complete'], x['n_expected'], x['full_cohort_complete']) for x in rows)),
                                joint5=[{k: x[k] for k in ['region', 'n_complete', 'mean_delta_pp', 'improved_n', 'degraded_n']} for x in rows if x['target'] == 'joint' and x['budget'] == '5'],
                                source_sha256=hashlib.sha256(blob).hexdigest())
    report = dict(snapshot_utc=stamp, bootstrap_repetitions=REPS, bootstrap_seed=SEED,
                  bootstrap_unit='patient; same sampled patient indices for all masks; percentile CI; paired-defined Dice only',
                  note='Exploratory CI conditional on one trained seed and chosen checkpoints; no multiplicity adjustment. NCR empty/empty Dice is excluded, so paired estimates may differ from unpaired reported means.',
                  source_results=provenance, source_hash_checks=registry,
                  fullmodality_top_cases=details, interactive_snapshot=snapshots)
    (OUT / 'audit_provenance.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    for row in sorted([r for r in table if r['split'] == 'test100_15_modalities' and r['scope'] in ['full', 'all15']], key=lambda x: (x['scope'], -x['mean_WT_TC_ET'])):
        print(row['scope'], row['model'], ' '.join(f'{row[r]:.6f}' for r in REGIONS[:3]), f'mean={row["mean_WT_TC_ET"]:.6f}')
    print('PAIRS', json.dumps([x for x in pairs if 'SharedJoint' in x['comparison'] and x['scope'] in ['full', 'all15'] and x['split'].startswith('test')], ensure_ascii=False))
    print('INTERACTIVE', json.dumps(snapshots, ensure_ascii=False))


if __name__ == '__main__':
    main()
