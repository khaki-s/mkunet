#!/usr/bin/env python3
"""SAM3 1008 + original-native-volume Atlas fusion; safe independent GPU workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_atlas192 import gpu_state,require_free,write_json,digest

ROOT=Path(__file__).resolve().parent
SCRIPTS=Path('/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive')


def pipeline():
    sys.path.insert(0,str(SCRIPTS))
    import foundation_prompt
    return importlib.import_module(foundation_prompt.name+'.foundation_prompt_v2.sam_fusion_pipeline')


def worker():
    parser=argparse.ArgumentParser();parser.add_argument('--argv',required=True);parser.add_argument('--stats',required=True)
    parser.add_argument('--gpu',type=int,required=True);args=parser.parse_args(sys.argv[2:])
    import torch
    p=pipeline();free,_=torch.cuda.mem_get_info(0);torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    result=p.main(json.loads(args.argv));torch.cuda.synchronize()
    write_json(args.stats,{'status':'completed','physical_gpu':args.gpu,'argv':json.loads(args.argv),
               'sam_encoder_resolution':1008,'fusion_input':'whole native MRI volume; no resize/crop',
               'seconds':time.monotonic()-start,'free_gib_before':free/2**30,
               'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
               'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'result':str(result)})
    print(result,flush=True)


def run_gpu(argv,gpu,tag,run,minimum):
    require_free(gpu,minimum)
    log=run/'logs'/f'{tag}.log';stats=log.with_suffix('.json')
    # Preserve previous attempts rather than erasing their OOM/debug evidence.
    if log.exists():
        history=run/'logs/history';history.mkdir(exist_ok=True)
        stamp=time.strftime('%Y%m%dT%H%M%S',time.gmtime())
        log.rename(history/f'{tag}_{stamp}.log')
        if stats.exists():stats.rename(history/f'{tag}_{stamp}.json')
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH='',PYTHONNOUSERSITE='1')
    env.setdefault('MPLCONFIGDIR','/tmp/brats_sam_full_native_mpl')
    command=[sys.executable,'-u',str(Path(__file__).resolve()),'_worker','--argv',json.dumps(argv),
             '--stats',str(stats),'--gpu',str(gpu)]
    print(f'{tag}: GPU {gpu}; {log}',flush=True)
    with log.open('w') as handle:result=subprocess.run(command,env=env,stdout=handle,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{tag} failed: inspect {log}; completed artifacts remain saved')
    return stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('collect','train','diagnose','predict','score','lock'))
    parser.add_argument('--run-name',required=True)
    parser.add_argument('--gpus',help='Physical GPU IDs, e.g. 4,5,0')
    parser.add_argument('--min-free-gib',type=float,default=10.)
    parser.add_argument('--limit-cases',type=int)
    parser.add_argument('--variant',choices=('mask_box_point','box_point'),default='mask_box_point')
    parser.add_argument('--epochs',type=int,default=30);parser.add_argument('--cache-cases',type=int,default=4)
    parser.add_argument('--split',choices=('validation','test'),default='validation')
    args=parser.parse_args()
    import math
    if Path(args.run_name).name!=args.run_name or args.run_name in ('.','..'):parser.error('Use a single run folder name')
    if (args.epochs<1 or args.cache_cases<0 or not math.isfinite(args.min_free_gib) or args.min_free_gib<0
            or (args.limit_cases is not None and args.limit_cases<1)):parser.error('Invalid positive count/memory setting')
    if args.stage in ('train','diagnose','lock') and args.limit_cases is not None:parser.error('Use the saved collection rather than a training case limit')
    p=pipeline();run=ROOT/'sam_full_native'/args.run_name;(run/'logs').mkdir(parents=True,exist_ok=True)
    gpus=[]
    if args.stage in ('collect','train','diagnose','predict'):
        available=gpu_state()
        gpus=[int(s) for s in args.gpus.split(',')] if args.gpus else [i for i,f in available.items() if f>=args.min_free_gib]
        if not gpus or len(gpus)!=len(set(gpus)):parser.error('Choose unique GPUs with enough free memory')
        for gpu in gpus:require_free(gpu,args.min_free_gib)
    write_json(run/'logs'/f'{args.stage}_launch.json',{'args':vars(args),'gpus':gpus,'launcher_sha256':digest(__file__)})
    pairs=run/f'pairs/merged/pairs_{args.variant}.json';models=run/f'models_{args.variant}'
    if args.stage=='collect':
        tasks=[];shards=[]
        for index,gpu in enumerate(gpus):
            output=run/f'pairs/shard{index}';shards.append(output/'collection.json')
            argv=['collect','--manifest',str(ROOT/'manifests/train320.json'),'--output',str(output),
                  '--num-shards',str(len(gpus)),'--shard-index',str(index),'--device','cuda:0']
            if args.limit_cases:argv+=['--limit-cases',str(args.limit_cases)]
            tasks.append((argv,gpu,f'collect_shard{index}'))
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            jobs=[pool.submit(run_gpu,*task,run,args.min_free_gib) for task in tasks]
            for job in jobs:job.result()
        merged=run/'pairs/merged/collection.json'
        if merged.exists():
            prior=p.read_json(merged)
            if prior['binding']['merged_from']!=[p.file_identity(q) for q in shards]:
                raise ValueError('Merged SAM data differ; use a new run name')
        else:p.main(['merge','--collections',*(str(q) for q in shards),'--output',str(merged.parent)])
        print(merged,flush=True)
    elif args.stage=='train':
        import torch
        pairs_meta=p.read_json(pairs)
        def bucket(index):
            for head in range(index,3,len(gpus)):
                output=models/f'head{head}';saved=output/'checkpoint.pth'
                if saved.exists():
                    meta=torch.load(saved,map_location='cpu',weights_only=True)['metadata']
                    if (meta['pairs']!=p.file_identity(pairs) or meta['epochs']!=args.epochs
                            or meta['cpu_cache_cases']!=args.cache_cases or meta['head']!=head
                            or meta['implementation_sha256']!=p.sam_full_fusion.atlas._sha(p.sam_full_fusion.__file__)):
                        raise ValueError('Existing full-volume checkpoint has different data/config/source')
                    print(f'head{head}: verified completed checkpoint, skipping',flush=True);continue
                run_gpu(['train','--pairs',str(pairs),'--output',str(output),'--head',str(head),
                         '--epochs',str(args.epochs),'--cache-cases',str(args.cache_cases),'--device','cuda:0'],
                         gpus[index],f'train_{args.variant}_head{head}',run,args.min_free_gib)
        with ThreadPoolExecutor(max_workers=min(3,len(gpus))) as pool:
            jobs=[pool.submit(bucket,i) for i in range(min(3,len(gpus)))]
            for job in jobs:job.result()
        write_json(models/'checkpoints.json',{'schema':'sam_fullvolume_heads_v1',
                   'pairs':p.file_identity(pairs),'sam_contract':pairs_meta['sam_contract'],
                   'checkpoints':[p.file_identity(models/f'head{h}/checkpoint.pth') for h in range(3)]})
        print(models,flush=True)
    elif args.stage=='diagnose':
        run_gpu(['diagnose','--pairs',str(pairs),'--checkpoints',str(models),
                 '--output',str(run/f'train_diagnostics_{args.variant}'),'--device','cuda:0'],gpus[0],
                 f'diagnose_{args.variant}',run,args.min_free_gib)
    elif args.stage=='predict':
        name='val80' if args.split=='validation' else 'test100'
        label=name+(f'_pilot{args.limit_cases}' if args.limit_cases else '')
        argv=['predict','--manifest',str(ROOT/f'manifests/{name}.deployment.json'),'--checkpoints',str(models),
              '--output',str(run/label),'--device','cuda:0']
        if args.limit_cases:argv+=['--limit-cases',str(args.limit_cases)]
        if args.split=='test':argv+=['--validation-lock',str(run/'val80_passed_lock.json')]
        run_gpu(argv,gpus[0],f'predict_{label}',run,args.min_free_gib)
    elif args.stage=='score':
        name='val80' if args.split=='validation' else 'test100'
        label=name+(f'_pilot{args.limit_cases}' if args.limit_cases else '')
        print(p.main(['score','--predictions',str(run/label/'predictions.json'),
                      '--manifest',str(ROOT/f'manifests/{name}.json'),'--output',str(run/f'{label}_scores')]))
    else:
        print(p.main(['lock','--score',str(run/'val80_scores/score.json'),'--output',str(run/'val80_passed_lock.json')]))


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='_worker':worker()
    else:main()
