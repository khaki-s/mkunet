"""Recompute saved prediction metrics and audit automatic prompts on CPU.

Reads GT only for retrospective analysis. Does not train, run a neural network,
change a prediction, choose a deployment mask, or modify any runtime source.
"""
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
import time

os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MPLCONFIGDIR','/tmp/brats_autoprompt_analysis_mpl_20261112')
import nibabel as nib
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE/'runs/quick_point_e10_r1_09bfbee739'
OUT=RUN/'predictions'
REGIONS={'WT':(1,2,3),'TC':(2,3),'ET':(3,),'ED':(1,),'NCR':(2,)}
LABELS=('BG','ED','NCR','ET')
BUDGETS=(0,1,3,5)
RUNTIME=Path('/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive')


def read(path):return json.loads(Path(path).read_text())


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def check(identity):
    p=Path(identity['path'])
    assert p.is_file(),p
    assert digest(p)==identity['sha256'],('SHA256 differs',p)


def write_json(path,data):
    p=Path(path);temporary=p.with_name(p.name+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(p)


def write_csv(path,rows):
    assert rows,path
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)


def mean(values):
    vals=[float(x) for x in values if x is not None]
    return float(np.mean(vals)) if vals else None


def load_labels(path,reference=None):
    image=nib.load(path);a=np.asanyarray(image.dataobj)
    assert a.ndim==3 and np.issubdtype(a.dtype,np.integer),(path,a.shape,a.dtype)
    assert int(a.min())>=0 and int(a.max())<=3,path
    if reference is not None:
        assert image.shape==reference.shape and np.allclose(image.affine,reference.affine,atol=1e-5,rtol=0),path
    return a.astype(np.uint8,copy=False),image


def matrix_metrics(gt,pred,voxel_volume):
    matrix=np.bincount((gt*4+pred).ravel(),minlength=16).reshape(4,4)
    results={}
    for name,values in REGIONS.items():
        tp=int(matrix[np.ix_(values,values)].sum())
        nr=int(matrix[list(values),:].sum());npred=int(matrix[:,list(values)].sum())
        fp,fn=npred-tp,nr-tp;den=nr+npred
        results[name]={'dice':2*tp/den if den else None,'tp':tp,'fp':fp,'fn':fn,
            'gt_voxels':nr,'pred_voxels':npred,'fp_mm3':fp*voxel_volume,'fn_mm3':fn*voxel_volume,
            'gt_positive':bool(nr),'both_empty':den==0}
    return results


def edits_between(initial,current,gt,split,case,budget,volume):
    cube=np.bincount((initial*16+current*4+gt).ravel(),minlength=64).reshape(4,4,4)
    transitions=[];fixed=broken=wrong_changed=changed=0
    for old,new,truth in np.argwhere(cube>0):
        count=int(cube[old,new,truth])
        if old==new:continue
        changed+=count
        fixed+=count if old!=truth and new==truth else 0
        broken+=count if old==truth and new!=truth else 0
        wrong_changed+=count if old!=truth and new!=truth else 0
        transitions.append({'split':split,'case_id':case,'budget':budget,
            'initial_class':LABELS[old],'final_class':LABELS[new],'gt_class':LABELS[truth],
            'voxels':count,'volume_mm3':count*volume,
            'effect':'fixed' if new==truth else 'broke_correct' if old==truth else 'wrong_to_wrong'})
    row={'split':split,'case_id':case,'budget':budget,'changed_voxels':changed,
         'fixed_wrong_voxels':fixed,'broke_correct_voxels':broken,'wrong_to_wrong_voxels':wrong_changed}
    for name,values in REGIONS.items():
        good_remove=bad_remove=good_add=bad_add=0
        for old,new,truth in np.argwhere(cube>0):
            count=int(cube[old,new,truth]);before=old in values;after=new in values;truth_positive=truth in values
            if before and not after:
                if truth_positive:bad_remove+=count
                else:good_remove+=count
            elif not before and after:
                if truth_positive:good_add+=count
                else:bad_add+=count
        row.update({name+'_false_removed':good_remove,name+'_true_removed':bad_remove,
                    name+'_true_added':good_add,name+'_false_added':bad_add})
    return row,transitions


def analyze_case(task):
    split,row,score_lookup=task
    case=row['case_id'];folder=OUT/split/case
    receipt=read(folder/'prediction.json')
    assert receipt['case_id']==case and receipt['status']=='complete' and receipt['no_gt_inference']
    check(row['gt']);gt,ref=load_labels(row['gt']['path'])
    volume=float(abs(np.linalg.det(ref.affine[:3,:3])))
    arrays={};metrics={};long=[];edits=[];transitions=[];checks=[]
    for budget in BUDGETS:
        identity=receipt['snapshots'][str(budget)];check(identity)
        a,_=load_labels(identity['path'],ref);arrays[budget]=a
        metrics[budget]=matrix_metrics(gt,a,volume)
        checks.append({'path':identity['path'],'sha256':identity['sha256']})
        for region,m in metrics[budget].items():
            expected=score_lookup[(case,budget,region)]
            score=float(expected['dice']) if expected['dice'] else None
            assert (score is None and m['dice'] is None) or (score is not None and m['dice'] is not None and abs(score-m['dice'])<1e-12),(split,case,budget,region)
            baseline=metrics[0][region]['dice']
            delta=100*(m['dice']-baseline) if m['dice'] is not None and baseline is not None else None
            long.append({'split':split,'case_id':case,'budget':budget,'region':region,
                **m,'baseline_dice':baseline,'delta_pp':delta,**receipt['counts'][str(budget)],
                'prediction_path':identity['path']})
        if budget:
            edit,ts=edits_between(arrays[0],a,gt,split,case,budget,volume)
            edits.append(edit);transitions.extend(ts)
    check(row['prediction']);original,_=load_labels(row['prediction']['path'],ref)
    assert np.array_equal(original,arrays[0]),(split,case,'budget0 differs from original')
    prompt_rows=[]
    for step in receipt['steps']:
        p=step['prompt'];number=int(step['round']);head=('WT','TC','ET').index(p['head'])
        assert p['source']=='learned_automatic_prompt' and p['gt_geometry_used'] is False
        point=tuple(p['voxel']);truth=int(gt[point]);positive=bool(p['positive'])
        correct=bool(truth>head)==positive
        before=arrays.get(number-1)
        source=int(before[point]) if before is not None else None
        if source is not None:assert bool(source>head)!=positive,(split,case,number,'native action invalid')
        same=[s['prompt'] for s in receipt['steps'][:number-1]
              if s['prompt']['head']==p['head'] and s['prompt']['positive']==positive]
        distances=[float(np.linalg.norm(ref.affine[:3,:3]@(np.asarray(point)-np.asarray(q['voxel'])))) for q in same]
        prompt_rows.append({'split':split,'case_id':case,'round':number,
            'head':p['head'],'positive':positive,'action':p['head']+('+' if positive else '-'),
            'voxel_i':point[0],'voxel_j':point[1],'voxel_k':point[2],
            'gt_class':LABELS[truth],'initial_class':LABELS[int(arrays[0][point])],
            'pre_step_class':LABELS[source] if source is not None else None,
            'pre_step_mask_saved':before is not None,'binary_prompt_correct':correct,
            'teacher_transition_action_correct':LABELS[truth]=={
                'WT+':'ED','WT-':'BG','TC+':'NCR','TC-':'ED','ET+':'ET','ET-':'NCR'
            }[p['head']+('+' if positive else '-')],
            'score_uncalibrated':p['score_uncalibrated'],
            'min_same_action_distance_mm':min(distances) if distances else None,
            'response_changed_voxels':step['response'].get('changed_voxels'),
            'hard_click_constraints':step['response'].get('hard_click_constraints'),
            'elapsed_seconds':step['elapsed_seconds']})
    wide={'case_id':case}
    for region in ('WT','TC','ET'):
        for budget in BUDGETS:wide[f'{region}_{budget}']=metrics[budget][region]['dice']
        wide[f'{region}_delta5_pp']=100*(metrics[5][region]['dice']-metrics[0][region]['dice'])
    for budget in BUDGETS:
        wide[f'macro_WT_TC_ET_{budget}']=mean(metrics[budget][r]['dice'] for r in ('WT','TC','ET'))
        wide[f'actual_points_{budget}']=receipt['counts'][str(budget)]['actual_points']
    wide['macro_delta5_pp']=100*(wide['macro_WT_TC_ET_5']-wide['macro_WT_TC_ET_0'])
    wide['stop_reason']=receipt['stop_reason']
    detail={'case_id':case,'stop_reason':receipt['stop_reason'],'no_gt_inference':True,
        'metrics':metrics,'counts':receipt['counts'],'snapshots':receipt['snapshots'],
        'prompt_correct_n':sum(x['binary_prompt_correct'] for x in prompt_rows),
        'actual_rounds':len(receipt['steps'])}
    return {'split':split,'wide':wide,'long':long,'detail':detail,'edits':edits,
            'transitions':transitions,'prompts':prompt_rows,'checks':checks}


def teacher_diagnostics():
    path=RUN/'teacher/train320/dataset.json';data=read(path)
    rows=[]
    for r in data['records']:
        p=r['teacher_prompt'];response=r['actual_response']
        action='STOP' if p is None else p['head']+('+' if p['positive'] else '-')
        row={'case_id':r['case_id'],'step':r['step'],'action':action,'history_length':len(r['history']),
             'has_response':response is not None}
        if response:
            for region in REGIONS:row[region+'_delta_pp']=100*response['delta_dice'][region] if response['delta_dice'][region] is not None else None
            row['macro_delta_pp']=mean(row[r+'_delta_pp'] for r in ('WT','TC','ET'))
            row['any_region_worsened']=any(v is not None and v< -1e-4 for k,v in row.items() if k.endswith('_delta_pp') and k!='macro_delta_pp')
        rows.append(row)
    summaries=[]
    for action in ['ALL',*sorted({r['action'] for r in rows})]:
        selected=rows if action=='ALL' else [r for r in rows if r['action']==action]
        entry={'action':action,'n_states':len(selected),'n_response':sum(r['has_response'] for r in selected)}
        for region in REGIONS:
            vals=[r.get(region+'_delta_pp') for r in selected]
            entry[region+'_mean_delta_pp']=mean(vals)
            entry[region+'_improved']=sum(v is not None and v>1e-4 for v in vals)
            entry[region+'_worsened']=sum(v is not None and v< -1e-4 for v in vals)
        entry['macro_mean_delta_pp']=mean(r.get('macro_delta_pp') for r in selected)
        summaries.append(entry)
    return {'metadata':{k:data.get(k) for k in ('patients','states','rounds','initial_only','stop_positive_states','full_cohort','initial_predictions_kind')},
        'nonempty_history_states':sum(bool(r['history']) for r in data['records']),
        'action_distribution':dict(Counter(r['action'] for r in rows)),
        'rows':rows,'response_summary':summaries,'source_manifest':data['source_manifest']}


def main():
    started=time.monotonic();config=read(RUN/'pipeline_config.json')
    changed={name:{'recorded':value,'current':digest(RUNTIME/name)} for name,value in config['runtime_source_sha256'].items()
             if not (RUNTIME/name).is_file() or digest(RUNTIME/name)!=value}
    assert not changed,('Runtime changed since prediction; review before auditing',changed)
    tasks=[];coverage={};manifests={};original_summaries={}
    for split,n in (('val80',80),('test100',100)):
        run_summary=read(OUT/split/'summary.json');contract=read(OUT/split/'run_contract.json')
        scores=RUN/'scores'/f'{split}_001'
        score_summary=read(scores/'summary.json');original_summaries[split]=score_summary
        check(score_summary['scoring_manifest']);manifest=read(score_summary['scoring_manifest']['path'])
        check(contract['manifest']);deployment=read(contract['manifest']['path'])
        assert not deployment['contains_gt'] and all('gt' not in r for r in deployment['cases'])
        assert {r['case_id'] for r in manifest['cases']}=={r['case_id'] for r in deployment['cases']}
        assert run_summary['status']=='complete' and run_summary['n_cases']==n and run_summary['full_cohort']
        assert score_summary['n_cases']==n and score_summary['full_cohort']
        assert len(manifest['cases'])==n and len({r['case_id'] for r in manifest['cases']})==n
        with (scores/'per_case.csv').open() as f:score_rows=list(csv.DictReader(f))
        lookup={(r['case_id'],int(r['budget']),r['region']):r for r in score_rows}
        assert len(lookup)==len(score_rows)==n*4*5
        manifests[split]=manifest
        coverage[split]={'expected_cases':n,'complete_cases':n,'budgets':list(BUDGETS),'expected_masks':n*4,'mask_sha256_checked':True,
                         'scoring_manifest':score_summary['scoring_manifest'],'deployment_manifest':contract['manifest'],
                         'no_gt_deployment_manifest':True}
        tasks.extend((split,row,lookup) for row in manifest['cases'])
    assert not ({r['case_id'] for r in manifests['val80']['cases']}&{r['case_id'] for r in manifests['test100']['cases']})
    results=[]
    with ThreadPoolExecutor(max_workers=2) as executor:
        for i,result in enumerate(executor.map(analyze_case,tasks),1):
            results.append(result)
            if i%10==0:print(f'CPU audit: {i}/{len(tasks)} cases; {i*4} saved masks',flush=True)
    long=[x for r in results for x in r['long']]
    prompts=[x for r in results for x in r['prompts']]
    edits=[x for r in results for x in r['edits']]
    transitions=[x for r in results for x in r['transitions']]
    groups=[];macro=[];action_groups=[]
    for split,n in (('val80',80),('test100',100)):
        selected=[r for r in results if r['split']==split]
        wide=sorted([r['wide'] for r in selected],key=lambda r:r['case_id'])
        write_csv(OUT/f'{split}_per_case_WT_TC_ET_0_1_3_5.csv',wide)
        write_json(OUT/f'{split}_per_case_summary.json',{r['detail']['case_id']:r['detail'] for r in selected})
        for budget in BUDGETS:
            for region in REGIONS:
                rows=[r for r in long if r['split']==split and r['budget']==budget and r['region']==region]
                entry={'split':split,'budget':budget,'region':region,'n_cases':len(rows),
                    'n_dice':sum(r['dice'] is not None for r in rows),'mean_dice':mean(r['dice'] for r in rows),
                    'mean_delta_pp':mean(r['delta_pp'] for r in rows),
                    'improved':sum(r['delta_pp'] is not None and r['delta_pp']>1e-4 for r in rows),
                    'worsened':sum(r['delta_pp'] is not None and r['delta_pp']< -1e-4 for r in rows),
                    'unchanged':sum(r['delta_pp'] is not None and abs(r['delta_pp'])<=1e-4 for r in rows),
                    'gt_positive_n':sum(r['gt_positive'] for r in rows),
                    'gt_positive_mean_dice':mean(r['dice'] for r in rows if r['gt_positive']),
                    'gt_empty_n':sum(not r['gt_positive'] for r in rows),
                    'gt_empty_fp_mm3_mean':mean(r['fp_mm3'] for r in rows if not r['gt_positive']),
                    'fp_mm3_mean':mean(r['fp_mm3'] for r in rows),'fn_mm3_mean':mean(r['fn_mm3'] for r in rows)}
                old=next(x for x in original_summaries[split]['groups'] if x['budget']==budget and x['region']==region)
                assert abs(entry['mean_dice']-old['mean_dice'])<1e-12
                assert abs(entry['mean_delta_pp']-old['mean_delta_pp'])<1e-9
                assert entry['improved']==old['improved'] and entry['worsened']==old['worsened'],(entry,old)
                groups.append(entry)
            deltas=[100*(r[f'macro_WT_TC_ET_{budget}']-r['macro_WT_TC_ET_0']) for r in wide]
            macro.append({'split':split,'budget':budget,'n':n,'mean_dice':mean(r[f'macro_WT_TC_ET_{budget}'] for r in wide),
                'mean_delta_pp':mean(deltas),'improved':sum(x>1e-4 for x in deltas),
                'worsened':sum(x< -1e-4 for x in deltas),'unchanged':sum(abs(x)<=1e-4 for x in deltas)})
        actions=[r for r in prompts if r['split']==split]
        for action in ['ALL',*sorted({r['action'] for r in actions})]:
            for step in [0,1,2,3,4,5]:
                rows=[r for r in actions if (action=='ALL' or r['action']==action) and (step==0 or r['round']==step)]
                if not rows:continue
                action_groups.append({'split':split,'action':action,'round':step or 'ALL','n_prompts':len(rows),
                    'correct_prompts':sum(r['binary_prompt_correct'] for r in rows),
                    'prompt_precision':mean(r['binary_prompt_correct'] for r in rows),
                    'mean_score':mean(r['score_uncalibrated'] for r in rows),
                    **{'gt_'+name:sum(r['gt_class']==name for r in rows) for name in LABELS}})
    teacher=teacher_diagnostics()
    write_csv(OUT/'cohort_summary.csv',groups)
    write_csv(OUT/'per_case_metrics_all_regions.csv',long)
    write_csv(OUT/'WT_TC_ET_macro_summary.csv',macro)
    write_csv(OUT/'per_prompt_diagnostics.csv',prompts)
    write_csv(OUT/'action_precision_summary.csv',action_groups)
    write_csv(OUT/'voxel_edit_audit.csv',edits)
    write_csv(OUT/'voxel_transition_counts.csv',transitions)
    write_csv(OUT/'teacher_response_per_case.csv',teacher['rows'])
    write_csv(OUT/'teacher_response_summary.csv',teacher['response_summary'])
    diagnostics={}
    for split in coverage:
        rs=[r for r in results if r['split']==split];pr=[p for p in prompts if p['split']==split]
        tr=[t for t in transitions if t['split']==split and t['budget']==5]
        diagnostics[split]={'action_distribution':dict(Counter(p['action'] for p in pr)),
            'n_prompts':len(pr),'correct_prompts':sum(p['binary_prompt_correct'] for p in pr),
            'prompt_precision':mean(p['binary_prompt_correct'] for p in pr),
            'stop_reasons':dict(Counter(r['detail']['stop_reason'] for r in rs)),
            'actual_rounds':dict(Counter(r['detail']['actual_rounds'] for r in rs)),
            'all_points_wrong_cases':[r['detail']['case_id'] for r in rs if r['detail']['prompt_correct_n']==0],
            'budget5_gt_ET_changed_to_NCR':sum(t['voxels'] for t in tr if t['initial_class']=='ET' and t['final_class']=='NCR' and t['gt_class']=='ET'),
            'budget5_GT_ET_FP_removed':sum(t['voxels'] for t in tr if t['initial_class']=='ET' and t['final_class']!='ET' and t['gt_class']!='ET'),
            'budget5_GT_ET_TP_removed':sum(t['voxels'] for t in tr if t['initial_class']=='ET' and t['final_class']!='ET' and t['gt_class']=='ET')}
    summary={'schema':'autoprompt_completed_run_analysis_v1','analysis_date':'2026-11-12','run':str(RUN),
        'status':'complete','prediction_scope':'learned point only; no GT inference; not the earlier oracle prompt runs',
        'coverage':coverage,'groups':groups,'macro_WT_TC_ET':macro,'prompt_diagnostics':diagnostics,
        'action_precision_summary':action_groups,
        'teacher_diagnostics':{k:v for k,v in teacher.items() if k!='rows'},
        'training_config':read(RUN/'policies/policy_001/training_config.json'),
        'training_history':read(RUN/'policies/policy_001/training_history.json'),
        'pipeline_config':config,'frozen_test_protocol':read(RUN/'frozen_test_protocol.json'),
        'verification':{'saved_masks_recomputed':len(results)*4,'metric_values_compared_to_existing_scores':len(long),
            'mask_SHA256_verified':True,'GT_SHA256_verified':True,'same_shape_affine_labels_verified':True,
            'budget0_equals_declared_initial_mask':True,'all_cohort_means_and_improvement_counts_match':True,
            'runtime_sources_match_run_hashes':True,'empty_empty_dice':'undefined/null; never silently set to 1',
            'improvement_tolerance_dice':1e-6,'GT_used_only_for_retrospective_analysis':True,
            'new_model_inference':False,'elapsed_seconds':time.monotonic()-started},
        'output_files':sorted(p.name for p in OUT.iterdir() if p.is_file())}
    write_json(OUT/'summary.json',summary)
    print(json.dumps({'output':str(OUT),'verification':summary['verification'],
        'prompt_diagnostics':diagnostics,'teacher':summary['teacher_diagnostics']['response_summary']},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
