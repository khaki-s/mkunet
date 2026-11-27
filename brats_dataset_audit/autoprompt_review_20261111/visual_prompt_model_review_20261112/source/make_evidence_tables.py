from audit_and_figures import *
from scipy.ndimage import label,generate_binary_structure
import shutil


def main():
    comparison=REVIEW/'model_comparison'
    provenance=read(comparison/'provenance.json')
    current=Path('/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2')
    results=Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021')
    source_checks={};diagnostic_differences={};metrics=[];cohorts=[]
    for model,trainer in [('Independent G','nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300'),('SharedJoint','nnUNetTrainer_BraTSAgentSharedJointLegacyV2Loss300')]:
        folder=results/(trainer+'__nnUNetPlans__3d_fullres')/'fold_0'
        saved=read(folder/'agent_v2_source_hashes.json')
        relevant=[k for k in saved if k.startswith(('agent_v1/','agent_v2/','baseline/'))]
        checks={k:hashlib.sha256((current/k).read_bytes()).hexdigest()==saved[k] for k in relevant}
        # Preserve/report a historical diagnostic-only hash change. The model
        # forward, trainer and losses must still match their training snapshots.
        differences=[k for k,v in checks.items() if not v]
        assert all(k.endswith('/diagnostics.py') for k in differences),differences
        diagnostic_differences[model]=differences
        source_checks[model]=checks
        for key in relevant:SOURCES[str(current/key)]=hashlib.sha256((current/key).read_bytes()).hexdigest()
        rows=csv_read(folder/'test100_15_modalities/per_case_metrics.csv')
        cohort=sorted({r['case_id'] for r in rows});assert len(cohort)==100;cohorts.append(cohort)
        for scope,code in [('full_modalities',15),('mean_all15',None)]:
            for region in REGIONS:
                values=[float(r['dice']) for r in rows if r['region']==region and (code is None or int(r['mask_code'])==code)]
                assert len(values)==(1500 if code is None else 100)
                metrics.append(dict(model=model,scope=scope,region=region,mean_dice_percent=float(np.mean(values))*100,n=len(values)))
    assert cohorts[0]==cohorts[1]
    save_csv('model_test100_scores.csv',metrics)
    for name in ['routing_conditional.png','routing_effective_paths.png','fullmodality_coefficients.png']:
        shutil.copy2(comparison/name,OUT/'figures'/name)
    for name in ['weights_by_mask.csv','fullmodality_path_coefficients.csv','shared_raw_joint_expansion.csv']:
        shutil.copy2(comparison/name,OUT/'tables'/name)
    # Verify the "largest component" reason at states actually saved on disk.
    manifest=read(BASE/'manifests/val80.json');lookup={r['case_id']:r for r in manifest['cases']}
    candidates=[]
    for c in ['BraTS2021_00432','BraTS2021_00061']:
        gt,reference=array(lookup[c]['gt']['path'])
        for kind,directory in KINDS.items():
            record=read(RUNS/directory/'records/joint'/f'{c}.json')
            for budget in [0,1,3]:
                pred,_=array(RUNS/directory/'predictions/joint'/f'budget_{budget}'/f'{c}.nii.gz',reference)
                maxima={}
                for target,value in [('ED',1),('NCR',2),('ET',3)]:
                    largest=0
                    for error in [(gt==value)&(pred!=value),(pred==value)&(gt!=value)]:
                        components,n=label(error,structure=generate_binary_structure(3,1))
                        counts=np.bincount(components.ravel());counts[0]=0
                        largest=max(largest,int(counts.max()))
                    maxima[target]=largest
                step=record['steps'][budget]
                assert step['prompt']['error_component_voxels']==max(maxima.values())
                candidates.append(dict(case_id=c,kind=kind,after_budget=budget,next_round=budget+1,
                    ED_largest_error=maxima['ED'],NCR_largest_error=maxima['NCR'],ET_largest_error=maxima['ET'],
                    selected_source=step['prompt']['source_target'],selected_component_voxels=step['prompt']['error_component_voxels']))
            print('Compared largest errors:',c,kind,flush=True)
    save_csv('joint_error_competition_saved_states.csv',candidates)
    payload={'training_source_matches_current':source_checks,
             'forward_trainer_loss_sources_match':True,'historical_diagnostic_hash_differences':diagnostic_differences,
             'same_test100_cohort':True,
             'model_scores':metrics,'error_competition_states_checked':len(candidates),
             'source_sha256':SOURCES,'no_inference_or_training':True}
    (OUT/'model_and_selection_verification.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':main()
