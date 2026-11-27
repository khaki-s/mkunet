"""Bounded train4/val4 DDP pilot on immutable snapshots of GT-free SAM caches.

This does not alter the full split manifests or evolving parent cache indexes.
No test data are used. A positive number on these four validation patients is
an exploratory pilot result, not full-val80/test100 evidence.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113')
RUN=ROOT/'sam_domain_20261117'
VERIFY=RUN/'verification'
PYTHON='/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python'
ENTRY='/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_sam_domain.py'
OUT=RUN/'pilot_train4_val4_decoder_v1'


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def snapshot(path,output):
    raw=path.read_bytes();data=json.loads(raw)
    # Preserve source-manifest order, not any label- or metric-based selection.
    source=json.loads(Path(data['binding']['source']['path']).read_text())
    chosen=[r['case_id']for r in source['cases']if r['case_id']in data['completed']][:4]
    if len(chosen)!=4:
        raise ValueError('Four completed patients required')
    cases={key:deepcopy(data['completed'][key])for key in chosen}
    samples=[s for c in cases.values()for s in c['samples']]
    feature_keys={s['feature_key']for s in samples}
    trimmed={'binding':deepcopy(data['binding']),
             'completed':cases,'samples':samples,
             'features':{k:deepcopy(v)for k,v in data['features'].items()if k in feature_keys},
             'full_cohort':False,
             'diagnostic_snapshot':{'source_cache_path':str(path),
                 'source_cache_sha256_at_snapshot':hashlib.sha256(raw).hexdigest(),
                 'selected_case_ids':chosen,'selection':'first four completed cases in original source order',
                 'full_source_manifest_preserved':True,'parent_cache_remains_mutable':True}}
    if output.exists():
        raise FileExistsError(output)
    write(output,trimmed)
    return {'path':str(output),'case_ids':chosen,'slice_count':len(samples),
            'feature_count':len(feature_keys),'sha256':hashlib.sha256(output.read_bytes()).hexdigest()}


def main():
    VERIFY.mkdir(parents=True,exist_ok=True)
    if OUT.exists():
        raise FileExistsError(OUT)
    waiting={'train':RUN/'cache_train16_WT/cache.json','val':RUN/'cache_val8_WT/cache.json'}
    started=time.monotonic();previous=None
    while True:
        counts={}
        for name,path in waiting.items():
            try:
                counts[name]=len(json.loads(path.read_text())['completed'])
            except (OSError,ValueError,KeyError):
                counts[name]=0
        if counts!=previous:
            print(json.dumps({'stage':'waiting_for_fixed_train4_val4','completed':counts}),flush=True)
            previous=counts
        if min(counts.values())>=4:
            break
        if time.monotonic()-started>7200:
            raise TimeoutError('Four completed train and validation cases not available after two hours')
        time.sleep(20)
    snapshots={name:snapshot(path,VERIFY/f'pilot4_{name}_cache_snapshot.json')for name,path in waiting.items()}
    environment=os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES='1,2',PYTHONPATH='',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='4')
    command=[PYTHON,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2',
             ENTRY,'train','--train-cache',snapshots['train']['path'],'--val-cache',snapshots['val']['path'],
             '--val-manifest',str(ROOT/'manifests/val80.json'),'--output',str(OUT),
             '--epochs','5','--accumulate','4','--lr','1e-5','--mode','decoder','--workers','0']
    report={'schema':'sam_domain_pilot4_run_v1','snapshots':snapshots,'command':command,
            'gpus':[1,2],'formal_training':False,'full_val80':False,'test100_used':False,
            'fixed_protocol':{'epochs':5,'accumulation_per_rank':4,'learning_rate':1e-5,'mode':'decoder'}}
    write(VERIFY/'pilot4_run.json',report)
    print(json.dumps({'stage':'starting_train4_val4_ddp','command':command,'snapshots':snapshots}),flush=True)
    begin=time.monotonic()
    with (VERIFY/'pilot4_training_gpu12.log').open('w')as logfile:
        child=subprocess.Popen(command,env=environment,cwd='/data02/chujingyi',stdout=logfile,stderr=subprocess.STDOUT)
        while child.poll()is None:
            time.sleep(20)
        exit_code=child.returncode
    report.update(exit_code=exit_code,training_seconds=time.monotonic()-begin)
    if (OUT/'history.json').exists():
        history=json.loads((OUT/'history.json').read_text())
        report['epochs']=[{'epoch':r['epoch'],'train_loss':r['train_loss'],
                          'global_alpha':r['validation']['selected']['alpha'],
                          'WT_gain_pp':r['validation']['selected']['regions']['WT']['mean_gain_pp'],
                          'TC_gain_pp':r['validation']['selected']['regions']['TC']['mean_gain_pp'],
                          'ET_gain_pp':r['validation']['selected']['regions']['ET']['mean_gain_pp'],
                          'peak_allocated_gib':r['peak_cuda_allocated_gib'],
                          'amp_overflow_skips_across_ranks':r['overflow_skips_across_ranks']}
                         for r in history]
    report['resources']={}
    for rank in range(2):
        path=OUT/f'resources_rank{rank}.json'
        if path.exists():report['resources'][str(rank)]=json.loads(path.read_text())
    write(VERIFY/'pilot4_run.json',report)
    print(json.dumps(report,indent=2),flush=True)
    if exit_code:
        raise RuntimeError(f'DDP pilot failed with code {exit_code}; see pilot4_training_gpu12.log')


if __name__=='__main__':main()
