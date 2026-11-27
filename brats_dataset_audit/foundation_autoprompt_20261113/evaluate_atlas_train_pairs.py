#!/usr/bin/env python3
"""Score a fixed native-192 adapter on its training cases; never validation evidence."""
import argparse
import csv
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import torch

from run_atlas192 import ROOT, bootstrap, write_json


def dice(a,b):
    total=int(a.sum())+int(b.sum())
    return 100.*2*int((a&b).sum())/total if total else 100.


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name',required=True)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    if Path(args.run_name).name!=args.run_name or args.run_name in ('.','..'):
        parser.error('run-name must be a single folder name')
    torch.set_num_threads(4)
    p=bootstrap()
    run=ROOT/'atlas_native192'/args.run_name
    pairs_path=Path(json.loads((run/'pairs_location.json').read_text())['path'])
    pairs=p.read_json(pairs_path);p.check_file(pairs['collection_identity'])
    source=p.manifest(pairs['source_manifest'],allowed=('train',))
    assert pairs['dense_contract']==p.contract(source,p.MODEL)
    assert pairs['dense_contract']['nninteractive_patch_size']==[192]*3
    checkpoint=run/'adapter/checkpoint_last.pth'
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert state['metadata']['cohort_contract']==pairs['dense_contract']
    assert state['metadata']['manifest_sha256']==p.file_identity(pairs_path)['sha256']
    completed=p.read_json(pairs['collection_identity']['path'])['completed']
    allowed={r['case_id']:r for r in source['cases']}
    assert set(completed)<=set(allowed)
    out=run/'train_diagnostics';out.mkdir(exist_ok=True)
    rows,files=[],[]
    started=time.monotonic()
    if args.device.startswith('cuda'): torch.cuda.reset_peak_memory_stats()
    for key,case in completed.items():
        for identity in case['files']: p.check_file(identity)
        row=allowed[key]
        mri,current,reference=p.load_case({k:v for k,v in row.items() if k!='gt'})
        by_head={}
        for record in case['pairs']:
            p.check_file({'path':record['file'],'sha256':record['sha256']})
            with np.load(record['file'],allow_pickle=False) as archive:
                h=int(archive['head']);by_head[h]=archive['proposal'].copy()
        assert set(by_head)=={0,1,2}
        probabilities=[]
        for h in range(3):
            result=p.adapter.fuse_adapter(checkpoint,current,by_head[h],mri,h,device=args.device)
            probabilities.append(result['probability'])
        final=p.project_probabilities(probabilities)
        # Save the fixed prediction before loading labels. No GT veto/revert.
        files.append(p.save_mask(out/key/'final.nii.gz',final,reference))
        p.check_file(row['gt'])
        truth=nib.load(row['gt']['path']);p.same_grid(truth,reference)
        gt=p.read_labels(truth)
        for h,head in enumerate(p.HEADS):
            a,f,y=current>h,by_head[h]>h,gt>h
            oracle=np.where(a==y,a,f)
            b=dice(a,y);v=dice(final>h,y)
            rows.append({'case_id':key,'region':head,'baseline_pct':b,'candidate_pct':dice(f,y),
                         'oracle_pct':dice(oracle,y),'fused_pct':v,'gain_pp':v-b})
        for name,label in [('ED',1),('NCR',2)]:
            b=dice(current==label,gt==label);v=dice(final==label,gt==label)
            rows.append({'case_id':key,'region':name,'baseline_pct':b,'fused_pct':v,'gain_pp':v-b})
        print(f'diagnose train {key}',flush=True)
    summary={}
    for region in ('WT','TC','ET','ED','NCR'):
        selected=[r for r in rows if r['region']==region]
        summary[region]={k:float(np.mean([r[k] for r in selected])) for k in selected[0]
                         if k not in ('case_id','region')}
    result={'training_cases':len(completed),'patients_seen_in_training':True,
            'validation_cases':0,'test_cases':0,'not_generalization_evidence':True,
            'nninteractive_patch_size':[192]*3,'adapter_training_crop':state['metadata']['patch_size'],
            'checkpoint':p.file_identity(checkpoint),'pairs':p.file_identity(pairs_path),
            'prediction_files':files,'regions':summary,'per_case':rows,'seconds':time.monotonic()-started,
            'both_empty_policy':'100 percent for train diagnostics; WT/TC/ET in train4 are nonempty'}
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
        result.update(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    write_json(out/'report.json',result)
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'per_case.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
