"""Read-only readiness check; NEVER starts training or changes another process."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT=Path('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113/sam_domain_20261117')
VERIFY=ROOT/'verification'
CACHE_PID=1138072


def gpu5():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.free',
                                  '--format=csv,noheader,nounits'],text=True)
    row=next(v.split(',')for v in rows.splitlines()if v.split(',')[0].strip()=='5')
    uuid=row[1].strip()
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory,process_name',
                                  '--format=csv,noheader,nounits'],text=True)
    resident=[]
    for text in apps.splitlines():
        parts=text.split(',')
        if parts[0].strip()==uuid:
            resident.append({'pid':int(parts[1]),'memory_mib':int(parts[2]),'program':parts[3].strip()})
    return {'gpu':5,'utilization_percent':int(row[2]),'free_mib':int(row[3]),'resident_processes':resident}


def own_cache_running():
    path=Path(f'/proc/{CACHE_PID}/cmdline')
    return path.exists()and b'cache_train16_WT'in path.read_bytes()


def main():
    started=time.monotonic();readings=[];last=None
    paths={k:ROOT/name/'cache.json'for k,name in [('train','cache_train16_WT'),('val','cache_val8_WT')]}
    while True:
        counts={}
        for key,path in paths.items():
            try:counts[key]=len(json.loads(path.read_text())['completed'])
            except (OSError,ValueError,KeyError):counts[key]=0
        running=own_cache_running()
        status={'completed':counts,'our_cache_pid':CACHE_PID,'our_cache_running':running}
        if counts=={'train':16,'val':8}and not running:
            state=gpu5();status['gpu']=state
            if state['utilization_percent']<=5 and state['free_mib']>=8192:
                readings.append(state)
            else:readings=[]
            if len(readings)>=3:break
        else:readings=[]
        if status!=last:print(json.dumps(status),flush=True);last=status
        if time.monotonic()-started>14400:raise TimeoutError('Resources not ready after four hours')
        time.sleep(20)
    report={'schema':'sam_domain_pilot16_readiness_v1','ready_for_separate_review':True,
            'automatically_started_training':False,'our_cache_pid':CACHE_PID,'our_cache_exited':True,
            'cache_counts':counts,'gpu_readings_20seconds_apart':readings,
            'caches':{k:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}for k,p in paths.items()},
            'note':'Idle GPU5 can contain external resident processes; these are recorded, never signaled. Training launch requires its own resource review.',
            'seconds_waited':time.monotonic()-started}
    path=VERIFY/'pilot16_gpu5_readiness.json'
    path.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
