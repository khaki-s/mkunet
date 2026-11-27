"""Read-only snapshot of completed results and training logs; never runs inference."""
from pathlib import Path
import csv, json, hashlib, datetime, collections
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021')
REPO=Path('/data02/chujingyi/nnUNet')
NAMES={'baseline':'nnUNetTrainer_BraTSAuditBaseline300','semantic':'nnUNetTrainer_BraTSSemanticMoELoss300','agent':'nnUNetTrainer_BraTSAgentCommLoss300'}
REGIONS={'WT':'(1, 2, 3)','TC':'(2, 3)','ET':'(3,)'}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
folds={k:ROOT/(n+'__nnUNetPlans__3d_fullres')/'fold_0' for k,n in NAMES.items()}
report={'captured_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'models':{},'scope':'Read-only snapshot; running evaluation is incomplete and must not be ranked as 100-case results.'}
case_metrics={}
for model,f in folds.items():
    p=f/'predictions/summary.json'; doc=json.loads(p.read_text())
    cases={}
    for row in doc['metric_per_case']:
        key=Path(row['reference_file']).name.removesuffix('.nii.gz')
        cases[key]={r:row['metrics'][label]['Dice'] for r,label in REGIONS.items()}
    case_metrics[model]=cases
    evalpath=f/'test100_15_modalities'; manifest=json.loads((evalpath/'manifest.json').read_text()); c=manifest['contract']
    record={'fold_dir':str(f),'summary_sha256':sha(p),'n_cases':len(cases),'full_input_dice':{r:doc['mean'][label]['Dice'] for r,label in REGIONS.items()},
            'evaluation':{'status':manifest['status'],'case_ids':c['case_ids'],'mask_codes':c['mask_codes'],
            'protocol':c['protocol'],'tile_step':c['tile_step'],'mirroring':c['mirroring'],'mirror_axes':c['mirror_axes'],
            'gt_folder':c['gt_folder'],'provenance':{k:v for k,v in c['provenance'].items() if k!='inputs'},
            'completed_counts':{p.name:len(list(p.glob('*.json'))) for p in sorted((evalpath/'completed').iterdir())},
            'code_hashes_match_current':{name:(REPO/'nnunetv2/utilities/brats2021_audit'/name).is_file() and sha(REPO/'nnunetv2/utilities/brats2021_audit'/name)==value for name,value in c.get('code_sha256',{}).items()}}}
    for name in ('agent_experiment.json','audit_experiment.json'):
        p=f/name
        if p.exists():record[name]=json.loads(p.read_text())
    report['models'][model]=record
ids=set(case_metrics['baseline'])
assert all(set(v)==ids for v in case_metrics.values())
split=json.loads(Path('/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json').read_text())[0]
report['case_verification']={'same_100_prediction_cases':len(ids)==100,'train_overlap':sorted(ids&set(split['train'])),'val_overlap':sorted(ids&set(split['val'])),'evaluation_ids_equal_predictions':all(set(v['evaluation']['case_ids'])==ids for v in report['models'].values())}
# Compare complete-input summaries only. These are fixed old prediction folders.
rows=[];rng=np.random.default_rng(20260929);bs=rng.integers(0,len(ids),(10000,len(ids)))
for reference in ('semantic','baseline'):
    for region in REGIONS:
        delta=np.array([case_metrics['agent'][key][region]-case_metrics[reference][key][region] for key in sorted(ids)])
        assert np.isfinite(delta).all()
        ci=np.quantile(delta[bs].mean(1),[.025,.975])*100
        rows.append({'comparison':f'agent_minus_{reference}','region':region,'n':len(ids),'delta_pp':float(delta.mean()*100),'ci95_low_pp':float(ci[0]),'ci95_high_pp':float(ci[1]),'improved':int((delta>0).sum()),'worse':int((delta<0).sum()),'tied':int((delta==0).sum())})
report['paired_full_input']=rows
with (OUT/'full_input_paired_bootstrap.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Baseline final all15 summaries are available. No aggregation of running models.
for name in ('summary_by_mask.csv','summary_by_cardinality.csv'):
    text=(folds['baseline']/'test100_15_modalities'/name).read_text();(OUT/('baseline_'+name)).write_text(text)
logs=collections.defaultdict(list)
for line in (folds['agent']/'module_diagnostics.jsonl').read_text().splitlines():
    row=json.loads(line);logs[row['kind']].append(row)
report['agent_log_counts']={k:len(v) for k,v in logs.items()}
report['last_agent_step']=logs['AGENT_STEP'][-1]
report['last_full_routing']=logs['AGENT_ROUTING_BY_MASK'][-1]['masks']['15']
probe=logs['AGENT_15_MASK_PATCH_PROBE'][-1]
report['last_full_probe']={'epoch':probe['epoch'],**probe['masks']['15']}
message_rows=[]
for row in logs['AGENT_15_MASK_PATCH_PROBE']:
    if row['epoch']<100:continue
    interventions=row['masks']['15']['branch_interventions']['interventions']
    for name,value in interventions.items():
        for region,delta in value['full_minus_intervened_dice'].items():
            message_rows.append({'epoch':row['epoch'],'intervention':name,'region':region,'delta_dice':delta})
with (OUT/'fixed_val_patch_interventions.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(message_rows[0]));w.writeheader();w.writerows(message_rows)
comm_steps=[row for row in logs['AGENT_STEP'] if row['epoch']>=100]
tail=[row for row in comm_steps if row['epoch']>=250]
attention_deviations=[]
for row in tail:
    for code,attention in zip(row['mask_codes'],row.get('message_attention',[])):
        if code==15:
            a=np.array(attention)
            valid=np.broadcast_to((~np.eye(4,dtype=bool))[:,None,:],a.shape)
            attention_deviations.extend(np.abs(a[valid]-1/3).tolist())
report['communication_summary']={'sampled_steps_after_activation':len(comm_steps),'sampled_amp_skips_after_activation':sum(r['amp_step_skipped'] for r in comm_steps),
    'tail_50_epoch_gradient_norm_median':float(np.median([r['gradients']['communication']['gradient_l2'] for r in tail])),
    'tail_50_epoch_full_attention_mean_abs_from_uniform':float(np.mean(attention_deviations)),
    'tail_50_epoch_full_attention_max_abs_from_uniform':float(np.max(attention_deviations)),
    'last_tanh_rho':tail[-1]['communication_rho'],
    'last_probe_message_deltas':{k:v['full_minus_intervened_dice'] for k,v in probe['masks']['15']['branch_interventions']['interventions'].items() if k.startswith('remove_messages')},
    'warning':'Sampled training steps and one fixed validation patch; not a full-case causal estimate or residual-vector RMS.'}
# Sampling/exposure follows the actual training policy, expressed as expected epoch equivalents.
report['expected_exposure']={'full_input_epoch_equivalent':50+250*.25,'per_expert_present_epoch_equivalent':50+250*.625,'post100_attention_with_k_ge_3_epoch_equivalent':200*.5}
(OUT/'local_evidence_snapshot.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print(json.dumps({'case_verification':report['case_verification'],'paired_full_input':rows,'communication_summary':report['communication_summary']},indent=2,ensure_ascii=False))
