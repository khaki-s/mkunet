#!/usr/bin/env python3
"""Native-192 dense nnInteractive + Atlas adapter workflow, one stage at a time."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/data02/chujingyi/data/SAM_unet/foundation_autoprompt_20261113')
CLI = Path('/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_atlas.py')


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bootstrap():
    sys.path.insert(0, str(CLI.parent))
    import foundation_prompt
    return importlib.import_module(foundation_prompt.name + '.foundation_prompt_v2.atlas_pipeline')


def gpu_state():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                            text=True, capture_output=True, check=True)
    return {int(a): int(b)/1024 for a,b in (line.split(',') for line in result.stdout.strip().splitlines())}


def require_free(gpu, minimum):
    free = gpu_state().get(gpu, -1)
    if free < minimum:
        raise RuntimeError(f'GPU {gpu}: {free:.2f} GiB free, need >= {minimum:.2f} GiB before starting. '
                           'Choose another GPU or retry later; no model forward was started.')


def worker():
    p=argparse.ArgumentParser();p.add_argument('--argv',required=True);p.add_argument('--stats',required=True)
    p.add_argument('--gpu',type=int,required=True);args=p.parse_args(sys.argv[2:])
    import torch
    pipeline=bootstrap()
    free,total=torch.cuda.mem_get_info(0)
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    result=pipeline.main(json.loads(args.argv))
    torch.cuda.synchronize()
    write_json(args.stats, {'status':'completed','physical_gpu':args.gpu,'command':json.loads(args.argv),
               'nninteractive_patch_size':[192,192,192],'seconds':time.monotonic()-started,
               'free_gib_before':free/2**30,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
               'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'result':str(result)})
    print(result,flush=True)


def run_gpu(argv, gpu, tag, run, minimum):
    require_free(gpu,minimum)
    log=run/'logs'/f'{tag}.log';stats=run/'logs'/f'{tag}.json'
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH='',PYTHONNOUSERSITE='1')
    env.setdefault('MPLCONFIGDIR','/tmp/brats_atlas192_mpl')
    command=[sys.executable,'-u',str(Path(__file__).resolve()),'_worker','--argv',json.dumps(argv),
             '--stats',str(stats),'--gpu',str(gpu)]
    print(f'{tag}: GPU {gpu}, log={log}',flush=True)
    with log.open('w') as handle:
        result=subprocess.run(command,env=env,stdout=handle,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{tag} exited with {result.returncode}; inspect {log}. Completed cases/heads remain saved.')
    return json.loads(stats.read_text())


def merge_once(pipeline, run, shards):
    target=run/'pairs/merged'
    if target.exists():
        previous=pipeline.read_json(target/'collection.json')
        expected=[pipeline.file_identity(p) for p in shards]
        if previous['binding'].get('merged_from') != expected:
            raise ValueError('Merged pairs differ from the completed shards; use a new run name')
        for case in previous['completed'].values():
            for identity in case['files']: pipeline.check_file(identity)
        return target/'adapter_pairs.json'
    return pipeline.merge_collections(shards,target,dense=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('collect','train','predict','score','lock'))
    p.add_argument('--run-name',required=True,help='Subdirectory under atlas_native192 in this folder')
    p.add_argument('--gpus',help='Physical GPU IDs, e.g. 4,2; default selects GPUs meeting the free-memory requirement')
    p.add_argument('--min-free-gib',type=float,help='Default 20 for frozen foundation inference, 2 for adapter training')
    p.add_argument('--limit-cases',type=int,help='Collect only: fixed first N train cases; omit for all train320')
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--cache-pairs',type=int,default=4)
    p.add_argument('--steps-per-epoch',type=int,help='Optional pilot override; omit to traverse every training pair per head')
    p.add_argument('--split',choices=('validation','test'),default='validation')
    p.add_argument('--criterion',choices=('wt-primary','all-three'),default='wt-primary')
    args=p.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in ('.','..'):
        p.error('run-name must be a single folder name')
    if (args.epochs<1 or args.cache_pairs<0 or (args.limit_cases is not None and args.limit_cases<1)
            or (args.steps_per_epoch is not None and args.steps_per_epoch<1)):
        p.error('epochs/limit-cases must be positive; cache-pairs must be nonnegative')
    if args.limit_cases is not None and args.stage!='collect':
        p.error('--limit-cases is a collect option; later stages use its saved pairs')
    run=ROOT/'atlas_native192'/args.run_name;(run/'logs').mkdir(parents=True,exist_ok=True)
    pipeline=bootstrap()
    minimum=args.min_free_gib if args.min_free_gib is not None else (2. if args.stage=='train' else 20.)
    if not math.isfinite(minimum) or minimum<0: p.error('min-free-gib must be finite and nonnegative')
    gpus=[]
    if args.stage in ('collect','train','predict'):
        available=gpu_state()
        gpus=[int(v) for v in args.gpus.split(',')] if args.gpus else [g for g,f in sorted(available.items()) if f>=minimum]
        if not gpus or len(set(gpus))!=len(gpus):
            p.error('choose at least one unique GPU with sufficient free memory')
        for gpu in gpus: require_free(gpu,minimum)
    write_json(run/'logs'/f'{args.stage}_launch.json',{'stage':args.stage,'args':vars(args),'physical_gpus':gpus,
               'min_free_gib':minimum,'nninteractive_patch_size':[192]*3,'adapter_training_crop':[64]*3,
               'launcher_sha256':digest(__file__),'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    train_manifest=str(ROOT/'manifests/train320.json')
    pairs=run/'pairs/merged/adapter_pairs.json'
    checkpoint=run/'adapter/checkpoint_last.pth'
    if args.stage=='collect':
        tasks=[];shards=[]
        for index,gpu in enumerate(gpus):
            folder=run/f'pairs/shard{index}';shards.append(folder/'collection.json')
            argv=['collect','--manifest',train_manifest,'--output',str(folder),'--device','cuda:0']
            if len(gpus)>1: argv+=['--num-shards',str(len(gpus)),'--shard-index',str(index)]
            if args.limit_cases: argv+=['--limit-cases',str(args.limit_cases)]
            tasks.append((argv,gpu,f'collect_shard{index}'))
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures=[pool.submit(run_gpu,*task,run,minimum) for task in tasks]
            for future in futures: future.result()
        if len(gpus)==1:
            # Single-process collection needs no synthetic shard metadata.
            print(run/'pairs/shard0/adapter_pairs.json',flush=True)
            write_json(run/'pairs_location.json',{'path':str(run/'pairs/shard0/adapter_pairs.json')})
        else:
            merged=merge_once(pipeline,run,shards)
            write_json(run/'pairs_location.json',{'path':str(merged)})
            print(merged,flush=True)
    elif args.stage=='train':
        import torch
        location=run/'pairs_location.json'
        if location.exists(): pairs=Path(json.loads(location.read_text())['path'])
        pair_meta=pipeline.read_json(pairs)
        expected_contract=pipeline.contract(pipeline.manifest(train_manifest,allowed=('train',)),pipeline.MODEL)
        if pair_meta['dense_contract']!=expected_contract:
            raise ValueError('Pairs belong to different source/weights; recollect under a new run name')
        paths=[run/f'adapter_{h}/checkpoint_last.pth' for h in pipeline.HEADS]
        def train_bucket(index):
            for h in pipeline.HEADS[index::len(gpus)]:
                output=run/f'adapter_{h}';saved=output/'checkpoint_last.pth'
                if saved.exists():
                    meta=torch.load(saved,map_location='cpu',weights_only=True)['metadata']
                    expected={'manifest_sha256':digest(pairs),'epochs':args.epochs,'cache_pairs':args.cache_pairs,
                              'sampling':'disagreement','patch_size':[64]*3,'cohort_contract':expected_contract,
                              'steps_per_epoch':args.steps_per_epoch,
                              'heads':[str(pipeline.HEADS.index(h))]}
                    if any(meta.get(k)!=v for k,v in expected.items()):
                        raise ValueError(f'{h} checkpoint has different data/configuration; use a new run name')
                    print(f'{h}: verified completed checkpoint, skipping',flush=True)
                    continue
                if output.exists():
                    raise FileExistsError(f'{output} is an interrupted training directory. Preserve it under another name before restarting this head.')
                argv=['train','--pairs',str(pairs),'--output',str(output),'--heads',h,'--epochs',str(args.epochs),
                      '--patch-size','64','64','64','--sampling','disagreement','--cache-pairs',str(args.cache_pairs),'--device','cuda:0']
                if args.steps_per_epoch is not None: argv+=['--steps-per-epoch',str(args.steps_per_epoch)]
                run_gpu(argv,gpus[index],f'train_{h}',run,minimum)
        with ThreadPoolExecutor(max_workers=min(len(gpus),3)) as pool:
            futures=[pool.submit(train_bucket,i) for i in range(min(len(gpus),3))]
            for future in futures: future.result()
        if checkpoint.exists():
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            if saved['metadata'].get('merged_from')!=[pipeline.file_identity(q) for q in paths]:
                raise ValueError('Existing merged checkpoint differs from trained heads')
        else:
            pipeline.adapter.merge_adapters(paths,run/'adapter')
        print(checkpoint,flush=True)
    elif args.stage=='predict':
        name='val80' if args.split=='validation' else 'test100'
        argv=['predict','--manifest',str(ROOT/f'manifests/{name}.deployment.json'),
              '--checkpoint',str(checkpoint),'--output',str(run/name),'--device','cuda:0']
        if args.split=='test': argv+=['--validation-lock',str(run/'val80_passed_lock.json')]
        run_gpu(argv,gpus[0],f'predict_{name}',run,minimum)
    elif args.stage=='score':
        name='val80' if args.split=='validation' else 'test100'
        print(pipeline.main(['score','--predictions',str(run/name/'predictions.json'),
                            '--manifest',str(ROOT/f'manifests/{name}.json'),'--output',str(run/f'{name}_scores')]))
    else:
        print(pipeline.main(['lock','--score',str(run/'val80_scores/score.json'),
                            '--output',str(run/'val80_passed_lock.json'),'--criterion',args.criterion]))


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='_worker': worker()
    else: main()
