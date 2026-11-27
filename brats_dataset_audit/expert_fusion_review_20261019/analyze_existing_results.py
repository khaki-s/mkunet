"""Read-only validation analysis; test data are reported separately."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021')
OUT = Path(__file__).resolve().parent / 'analysis'
MODELS = {'ModDropLoss': 'ModDropLoss300', 'Local4': 'AgentLocalV2Loss300',
          'Comm4': 'AgentCommV2Loss300', 'Local5': 'AgentGeneralistLegacyLocalV2Loss300',
          'Comm5': 'AgentGeneralistLegacyV2Loss300'}
REGIONS = ('WT', 'TC', 'ET', 'ED', 'NCR')


def write(name, rows):
    with (OUT / name).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def mean(values):
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if v else None


def main():
    data, manifests, paths = {}, {}, {}
    for name, suffix in MODELS.items():
        f = ROOT / ('nnUNetTrainer_BraTS' + suffix + '__nnUNetPlans__3d_fullres') / 'fold_0/validation_15m'
        m = json.loads((f / 'manifest.json').read_text()); assert m['status'] == 'complete'
        manifests[name] = m['contract']; paths[name] = str(f)
        rows = list(csv.DictReader((f / 'per_case_metrics.csv').open()))
        for r in rows:
            for k in ('mask_code', 'n_modalities'): r[k] = int(r[k])
            for k in ('dice', 'ref_mm3', 'pred_mm3', 'fp_mm3', 'fn_mm3', 'hd95_mm', 'NCR_to_ED_mm3', 'NCR_to_ET_mm3'):
                r[k] = float(r[k]) if r[k] else None
        data[name] = rows
        assert len(rows) == 80 * 15 * 5
    reference = manifests['Comm4']
    for name, m in manifests.items():
        for key in ('case_ids', 'mask_codes', 'protocol', 'gt_sha256', 'tile_step', 'mirroring', 'mirror_axes', 'empty_both_dice'):
            assert m[key] == reference[key], (name, key)
        assert m['provenance']['input_sha256'] == reference['provenance']['input_sha256']
        assert m['provenance']['stage_epoch'] == 299
    summary = []
    groups = {'full': lambda r: r['mask_code'] == 15, 'missing14': lambda r: r['mask_code'] != 15,
              'all15': lambda r: True, 'no_T1ce': lambda r: not r['mask_code'] & 2,
              'with_T1ce': lambda r: bool(r['mask_code'] & 2)}
    groups.update({'k' + str(k): lambda r, k=k: r['n_modalities'] == k for k in (1, 2, 3, 4)})
    for name, rows in data.items():
        for group, condition in groups.items():
            for region in REGIONS:
                s = [r for r in rows if r['region'] == region and condition(r)]
                by_mask = [mean([r['dice'] for r in s if r['mask_code'] == code]) for code in sorted({r['mask_code'] for r in s})]
                ref = sum(r['ref_mm3'] for r in s); pred = sum(r['pred_mm3'] for r in s)
                fn = sum(r['fn_mm3'] for r in s); fp = sum(r['fp_mm3'] for r in s)
                summary.append(dict(model=name, group=group, region=region, n_case_masks=len(s),
                    mask_equal_dice=mean(by_mask), n_zero=sum(r['dice'] == 0 for r in s),
                    n_below_0_5=sum(r['dice'] is not None and r['dice'] < .5 for r in s),
                    ref_mm3_sum=ref, fn_mm3_sum=fn, fp_mm3_sum=fp,
                    pooled_recall=(ref-fn)/ref if ref else None,
                    pooled_precision=(pred-fp)/pred if pred else None))
    write('validation_summary.csv', summary)
    lookups = {name: {(r['case_id'], r['mask_code'], r['region']): r for r in rows} for name, rows in data.items()}
    delta_rows, paired, rankings = [], [], []
    cases = reference['case_ids']
    indices = np.random.default_rng(0).integers(0, 80, (2000, 80))
    for current, baseline in [('Local5','Local4'), ('Comm5','Comm4'), ('Comm5','Local5'), ('Comm4','Local4'), ('Comm5','ModDropLoss')]:
        case_delta = []
        for case in cases:
            ds = []
            for (cid, code, region), r in lookups[current].items():
                if cid != case: continue
                b = lookups[baseline][cid, code, region]
                delta = r['dice']-b['dice'] if r['dice'] is not None and b['dice'] is not None else None
                delta_rows.append(dict(current=current, baseline=baseline, case_id=cid, mask_code=code,
                    region=region, current_dice=r['dice'], baseline_dice=b['dice'], delta=delta,
                    ref_mm3=r['ref_mm3'], fp_mm3=r['fp_mm3'], fn_mm3=r['fn_mm3']))
                if code != 15 and region in ('WT','TC','ET') and delta is not None: ds.append(delta)
            value = mean(ds); case_delta.append(value)
            rankings.append(dict(current=current, baseline=baseline, case_id=case, missing14_three_region_delta=value))
        values = np.array(case_delta)
        lo, hi = np.quantile(values[indices].mean(1), [.025, .975])
        paired.append(dict(current=current, baseline=baseline, delta=float(values.mean()),
                           lower95=float(lo), upper95=float(hi), n_improved=int((values>0).sum()),
                           scope='80 validation cases; paired finite Dice; case bootstrap, one training seed'))
    write('validation_pairwise.csv', paired); write('validation_deltas.csv', delta_rows)
    write('validation_case_ranking.csv', sorted(rankings, key=lambda r:r['missing14_three_region_delta']))
    worst = []
    for name in ('Comm4', 'Comm5', 'Local5'):
        for region in REGIONS:
            s = [r for r in data[name] if r['region']==region and r['dice'] is not None]
            for r in sorted(s, key=lambda r:(r['dice'], -r['ref_mm3']))[:20]: worst.append(dict(model=name, **r))
    write('worst_validation_case_masks.csv', worst)
    strata = []
    for name, rows in data.items():
        for region in REGIONS:
            for group, a, b in [('empty',0,0), ('0_to_1ml',0,1000), ('1_to_5ml',1000,5000), ('over_5ml',5000,float('inf'))]:
                s = [r for r in rows if r['region']==region and r['mask_code'] !=15 and
                     (r['ref_mm3']==0 if group=='empty' else a < r['ref_mm3'] <= b)]
                strata.append(dict(model=name, region=region, volume_stratum=group, n_case_masks=len(s),
                    dice=mean([r['dice'] for r in s]), fp_mm3=mean([r['fp_mm3'] for r in s]),
                    fn_mm3=mean([r['fn_mm3'] for r in s])))
    write('validation_volume_strata.csv',strata)
    routes=[]
    for name in ('Local4','Comm4','Local5','Comm5'):
        rr=list(csv.DictReader((Path(paths[name])/'routing_per_case.csv').open()))
        for region in ('WT','TC','ET'):
            for group, cond in [('full',lambda x:int(x['mask_code'])==15),('missing14',lambda x:int(x['mask_code'])!=15)]:
                selected=[r for r in rr if r['region']==region and cond(r)]
                for expert in sorted({r['modality'] for r in selected}):
                    s=[r for r in selected if r['modality']==expert]
                    routes.append(dict(model=name,group=group,region=region,expert=expert,
                        beta=mean([float(r['beta']) for r in s]),weight=mean([float(r['weight']) for r in s]),
                        effective_weight=mean([float(r['effective_weight']) for r in s])))
    write('validation_routing.csv',routes)
    (OUT/'protocol.json').write_text(json.dumps({'split':'val80','paths':paths,'n_cases':80,'n_masks':15,
        'physical_modalities':['T1','T1ce','T2','FLAIR'],'label_map':{'0':'BG','1':'ED','2':'NCR','3':'ET'},
        'stage_epochs':{n:m['provenance']['stage_epoch'] for n,m in manifests.items()},
        'matched_gt_inputs_and_tta':True,'protocol':reference['protocol'],
        'test100_five_experts':'incomplete: one exported mask01 prediction, zero completed records each'},indent=2)+'\n')
    print('VALIDATION SUMMARY',json.dumps([r for r in summary if r['group'] in ('full','missing14') and r['region'] in ('WT','TC','ET')],indent=2))
    print('PAIRED',json.dumps(paired,indent=2))


if __name__=='__main__':main()
