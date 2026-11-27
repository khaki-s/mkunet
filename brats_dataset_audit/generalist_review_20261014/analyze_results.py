"""Read-only paired audit of existing test100 predictions; never trains a model."""
import csv
import json
import hashlib
import sys
from pathlib import Path
import numpy as np

ROOT = Path('/data02/chujingyi')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'nnUNet'))
from nnunetv2.utilities.brats2021_audit_v2.evaluation.comparison import (
    compare_runs, load_run, write_csv, CODES, MODALITIES)

NAMES = ['ModDrop300', 'ModDropLoss300', 'SemanticMissing300', 'AgentCommLoss300',
         'AgentCommV2Loss300', 'AgentLocalV2Loss300']
FOLDERS = {n: ROOT / 'data/nnUNet_results/Dataset137_BraTS2021' /
           f'nnUNetTrainer_BraTS{n}__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities' for n in NAMES}


def save(name, value):
    (OUT / 'analysis' / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def main():
    ids = sorted(json.loads((FOLDERS['ModDrop300']/'manifest.json').read_text())['contract']['case_ids'])
    assert len(ids) == 100
    for reference in ['ModDrop300', 'ModDropLoss300', 'AgentLocalV2Loss300']:
        compare_runs(FOLDERS, ids, OUT/'analysis'/f'vs_{reference}', reference=reference,
                     repetitions=10000, seed=20261014)
    runs = {n: load_run(p, ids) for n,p in FOLDERS.items()}
    metadata = {}
    for n,run in runs.items():
        a,b = run['training']['audit_experiment.json'],run['training']['agent_experiment.json']
        metadata[n] = {k:a.get(k) for k in ['seed','epochs','torch','patch_size','batch_size',
                       'backbone_initial_sha256','data_randomness','data_hashes']}
        metadata[n]['agent_contract'] = b
        metadata[n]['evaluation'] = {k:run['contract'].get(k) for k in ['protocol','tile_step','mirroring','mirror_axes']}
        metadata[n]['checkpoint'] = run['contract']['provenance'].get('checkpoint')
        # Summarize diagnostic records without reading or modifying checkpoint tensors.
        path = FOLDERS[n].parent/'module_diagnostics.jsonl'
        last,counts = {},{}
        if path.exists():
            for line in path.open():
                try: row=json.loads(line)
                except json.JSONDecodeError: continue
                tag = row.get('kind',row.get('event',row.get('tag',row.get('type','unknown'))))
                last[tag]=row;counts[tag]=counts.get(tag,0)+1
        save(f'{n}_last_diagnostics.json', {'counts':counts,'last':last})
    save('training_metadata.json',metadata)
    sm=runs['SemanticMissing300'];base=runs['ModDrop300'];bl=runs['ModDropLoss300']
    missing=[i for i,c in enumerate(CODES) if c!=15]
    per_case=[]
    for i,c in enumerate(ids):
        a=sm['values'][i,missing,:3];b=base['values'][i,missing,:3]
        per_case.append({'case_id':c,'semantic_missing':float(a.mean()),'moddrop':float(b.mean()),
                         'delta_pp':float(100*(a-b).mean()),
                         'semantic_worst_dice':float(a.min()),'worse_entries':int((a<b).sum()),
                         'better_entries':int((a>b).sum())})
    write_csv(OUT/'analysis/case_ranking.csv',sorted(per_case,key=lambda x:x['delta_pp']))
    rowdict={n:{(r['case_id'],int(r['mask_code']),r['region']):r for r in run['rows']} for n,run in runs.items()}
    details=[]
    for key,a in rowdict['SemanticMissing300'].items():
        if key[2] not in ['WT','TC','ET']: continue
        b=rowdict['ModDrop300'][key];l=rowdict['ModDropLoss300'][key]
        ref=float(a['ref_mm3']);pred=float(a['pred_mm3']);fp=float(a['fp_mm3']);fn=float(a['fn_mm3'])
        tp=ref-fn
        details.append({'case_id':key[0],'mask_code':key[1],'modalities':'+'.join(m for j,m in enumerate(MODALITIES) if key[1]>>j&1),
                        'region':key[2],'semantic_dice':float(a['dice']),'moddrop_dice':float(b['dice']),
                        'moddrop_loss_dice':float(l['dice']),'delta_pp':100*(float(a['dice'])-float(b['dice'])),
                        'ref_mm3':ref,'pred_mm3':pred,'fp_mm3':fp,'fn_mm3':fn,
                        'baseline_fp_mm3':float(b['fp_mm3']),'baseline_fn_mm3':float(b['fn_mm3']),
                        'precision':tp/pred if pred else 0.,'recall':tp/ref if ref else 0.,
                        'error_pattern':'empty_prediction' if pred==0 else ('more_false_negative' if fn>fp else 'more_false_positive'),
                        'hd95_status':a['hd95_status']})
    write_csv(OUT/'analysis/case_mask_region_deltas.csv',sorted(details,key=lambda x:x['delta_pp']))
    write_csv(OUT/'analysis/worst_absolute.csv',sorted(details,key=lambda x:x['semantic_dice']))
    aggregates=[]
    for code in CODES:
        for region in ['WT','TC','ET']:
            rows=[r for r in details if r['mask_code']==code and r['region']==region]
            aggregates.append({'mask_code':code,'modalities':rows[0]['modalities'],'region':region,
                **{k:float(np.mean([r[k] for r in rows])) for k in ['semantic_dice','moddrop_dice','moddrop_loss_dice','delta_pp','fp_mm3','fn_mm3','baseline_fp_mm3','baseline_fn_mm3']},
                'n_empty_predictions':sum(r['pred_mm3']==0 for r in rows),
                'n_dice_below_0_5':sum(r['semantic_dice']<.5 for r in rows),
                'n_worse':sum(r['delta_pp']<0 for r in rows),'n_better':sum(r['delta_pp']>0 for r in rows)})
    write_csv(OUT/'analysis/mask_error_summary.csv',aggregates)
    groups=[]
    for region in ['WT','TC','ET']:
        for size,lower,upper in [('small',0,1000),('medium',1000,10000),('large',10000,float('inf'))]:
            rows=[r for r in details if r['mask_code']!=15 and r['region']==region and lower<=r['ref_mm3']<upper]
            if rows: groups.append({'region':region,'volume_group_mm3':size,'n_cases':len(set(r['case_id'] for r in rows)),
                'n_case_masks':len(rows),'delta_pp':float(np.mean([r['delta_pp'] for r in rows])),
                'semantic_dice':float(np.mean([r['semantic_dice'] for r in rows])),
                'moddrop_dice':float(np.mean([r['moddrop_dice'] for r in rows]))})
    write_csv(OUT/'analysis/volume_strata.csv',groups)
    # Correlation is descriptive and must not be interpreted as routing causality.
    routes=list(csv.DictReader((FOLDERS['SemanticMissing300']/'routing_per_case.csv').open()))
    write_csv(OUT/'analysis/semantic_routing_sample.csv',routes[:50]) if routes else None
    save('findings.json',{'worst_cases':sorted(per_case,key=lambda x:x['delta_pp'])[:12],
                          'worst_entries':sorted(details,key=lambda x:x['delta_pp'])[:20],
                          'worst_combinations':sorted(aggregates,key=lambda x:x['delta_pp'])[:12],
                          'volume_strata':groups})
    print('Completed paired comparisons and case/FP/FN audit:',OUT/'analysis')
    print('Worst cases:',[(r['case_id'],round(r['delta_pp'],3)) for r in sorted(per_case,key=lambda x:x['delta_pp'])[:6]])


if __name__=='__main__':main()
