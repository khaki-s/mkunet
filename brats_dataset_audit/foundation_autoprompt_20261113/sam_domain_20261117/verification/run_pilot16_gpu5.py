"""Fixed larger pilot, only after full selected caches and genuinely idle GPU5.

This is single-GPU training (effective batch 8). The separate pilot4 already
verified real two-GPU DDP. No busy GPU is used as a fallback.
"""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113')
RUN=ROOT/'sam_domain_20261117';VERIFY=RUN/'verification'
PYTHON='/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python'
ENTRY='/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_sam_domain.py'
OUT=RUN/'pilot_train16_val8_decoder_v1'


def write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def gpu5_idle():
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.free',
                                   '--format=csv,noheader,nounits'],text=True)
    row=next(line.split(',')for line in query.splitlines()if line.split(',')[0].strip()=='5')
    uuid=row[1].strip();util=int(row[2]);free=int(row[3])
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                  '--format=csv,noheader,nounits'],text=True)
    pids=[int(line.split(',')[1])for line in apps.splitlines()if line.split(',')[0].strip()==uuid]
    return {'gpu':5,'utilization_percent':util,'free_mib':free,'compute_pids':pids,
            'idle':not pids and util<=5 and free>=8192}


def main():
    if OUT.exists():raise FileExistsError(OUT)
    VERIFY.mkdir(parents=True,exist_ok=True)
    paths={'train':RUN/'cache_train16_WT/cache.json','val':RUN/'cache_val8_WT/cache.json'}
    started=time.monotonic();previous=None;idle_samples=[]
    parity=VERIFY/'sam_decoder_official_parity_cpu.json'
    if not parity.exists()or not json.loads(parity.read_text()).get('passed'):
        raise RuntimeError('A passing official/direct decoder parity audit is required first')
    while True:
        counts={}
        for name,path in paths.items():
            try:counts[name]=len(json.loads(path.read_text())['completed'])
            except (OSError,ValueError,KeyError):counts[name]=0
        status={'stage':'wait_for_complete_cache_and_idle_gpu5','completed':counts}
        if counts=={'train':16,'val':8}:
            status['gpu']=gpu5_idle()
            if status['gpu']['idle']:idle_samples.append(status['gpu'])
            else:idle_samples=[]
            if len(idle_samples)>=2:break
        else:idle_samples=[]
        if status!=previous:print(json.dumps(status),flush=True);previous=status
        if time.monotonic()-started>14400:raise TimeoutError('Caches/GPU5 not ready within four hours')
        time.sleep(20)
    # The selected prefixes are now complete, so the original immutable indexes
    # can be bound directly. Source manifests still contain full train320/val80.
    for name,path in paths.items():
        data=json.loads(path.read_text())
        source=json.loads(Path(data['binding']['source']['path']).read_text())
        n=16 if name=='train'else 8
        if set(data['completed'])!={r['case_id']for r in source['cases'][:n]}:
            raise ValueError('Cache is not the fixed original-manifest prefix')
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='5',PYTHONPATH='',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='4')
    train=[PYTHON,ENTRY,'train','--train-cache',str(paths['train']),'--val-cache',str(paths['val']),
           '--val-manifest',str(ROOT/'manifests/val80.json'),'--output',str(OUT),
           '--epochs','8','--accumulate','8','--lr','1e-5','--mode','decoder','--workers','0']
    predict=[PYTHON,ENTRY,'predict','--cache',str(paths['val']),'--checkpoint',str(OUT/'checkpoint_best.pth'),
             '--output',str(OUT/'val8_predictions'),'--device','cuda:0']
    score=[PYTHON,ENTRY,'score','--predictions',str(OUT/'val8_predictions/predictions.json'),
           '--manifest',str(ROOT/'manifests/val80.json'),'--output',str(OUT/'val8_scores')]
    report={'schema':'sam_domain_pilot16_run_v1','commands':{'train':train,'predict':predict,'score':score},
            'gpu':5,'idle_readings_before_launch':idle_samples,'formal_training':False,
            'full_val80':False,'test100_used':False,'effective_batch':8,'ddp_this_run':False,
            'fixed_protocol':{'epochs':8,'lr':1e-5,'accumulate':8,'mode':'decoder'}}
    write(VERIFY/'pilot16_run.json',report)
    print(json.dumps({'stage':'starting_pilot16_on_idle_gpu5','command':train}),flush=True)
    for stage,command in [('train',train),('predict',predict),('score',score)]:
        begin=time.monotonic()
        with (VERIFY/f'pilot16_{stage}_gpu5.log').open('w')as logfile:
            result=subprocess.run(command,env=env,cwd='/data02/chujingyi',stdout=logfile,stderr=subprocess.STDOUT)
        report[stage]={'exit_code':result.returncode,'seconds':time.monotonic()-begin}
        write(VERIFY/'pilot16_run.json',report)
        if result.returncode:raise RuntimeError(f'{stage} failed: see pilot16_{stage}_gpu5.log')
    report['score']=json.loads((OUT/'val8_scores/score.json').read_text())
    report['history']=json.loads((OUT/'history.json').read_text())
    report['resource']=json.loads((OUT/'resources_rank0.json').read_text())
    write(VERIFY/'pilot16_run.json',report)
    print(json.dumps({'stage':'pilot16_completed','regions':report['score']['regions'],
                      'resources':report['resource']},indent=2),flush=True)


if __name__=='__main__':
    raise RuntimeError('Automatic launch retired before any training started. '
                       'Use wait_pilot16_gpu5_readiness.py for read-only readiness; '
                       'launch training separately after resource review.')
