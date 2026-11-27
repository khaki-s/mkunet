"""Restore one proven truncated case and migrate only unprocessed-case inputs."""
import copy
import csv
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zlib

import nibabel as nib
import numpy as np

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
RUN = ROOT/'runs/quick_point_e10_r1_09bfbee739'
TEACHER = RUN/'teacher/train320'
CASE = 'BraTS2021_00413'
RAW = Path('/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/imagesTr')
SOURCE = Path('/data02/chujingyi/data/BraTS2021_Training_Data-500')/CASE
INITIAL = ROOT/'shared/train320_initial_001'
CLI = Path('/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/auto_prompt.py')
OLD_CLI = CLI.parents[1]/'predict_generalist_missing_modalities.py'
MODEL = Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def identity(path):
    return {'path':str(Path(path).resolve()),'sha256':sha(path)}


def read(path):
    return json.loads(Path(path).read_text())


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.repair_tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)


def backup(path,name):
    dst=WORK/'backups'/name;dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        shutil.copy2(path,dst)
    return dst


def replace_file(source,destination):
    source,destination=Path(source),Path(destination)
    tmp=destination.with_name(destination.name+'.repair_tmp')
    shutil.copy2(source,tmp);tmp.replace(destination)


def command(argv,env,label):
    print(label,flush=True)
    with (WORK/'repair_commands.log').open('a') as log:
        with subprocess.Popen([str(x) for x in argv],env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
            for line in p.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            if p.wait():
                raise RuntimeError(label+' failed; backups and receipts are preserved')


def main():
    if '--apply' not in sys.argv:
        raise SystemExit('Use --apply after reviewing the preserved before-scan and source comparisons.')
    if (WORK/'repair_completed.json').exists():
        print('Repair already completed. No input files modified.');return
    locks=[]
    for name in [RUN/'.pipeline.lock',ROOT/'.initial_export.lock']:
        lock=name.open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
    before=read(WORK/'scan_before.json')
    expected={str(RAW/f'{CASE}_{i:04d}.nii.gz') for i in range(4)}
    assert {r['path'] for r in before['files'] if r['status']=='bad'}==expected
    receipt_paths=sorted(TEACHER.glob('*/teacher_receipt.json'))
    assert len(receipt_paths)==195 and not (TEACHER/CASE/'teacher_receipt.json').exists()
    saved_receipts={str(p):sha(p) for p in receipt_paths}
    for receipt in receipt_paths:
        for item in read(receipt)['artifacts']:
            assert sha(item['path'])==item['sha256'],item['path']
    manifest=ROOT/'manifests/train320.json'
    deploy=ROOT/'manifests/train320.deployment.json'
    contract=TEACHER/'run_contract.json'
    backup(manifest,'train320.json.before')
    backup(deploy,'train320.deployment.json.before')
    backup(contract,'teacher_run_contract.json.before')
    backup(INITIAL/'manifest.json','initial_export_manifest.json.before')
    backup(INITIAL/f'{CASE}.nii.gz',f'initial_{CASE}.nii.gz.before')
    for p in [INITIAL/f'{CASE}.routing.json',INITIAL/'routing_per_case.csv']:
        if p.exists():backup(p,'initial_'+p.name+'.before')
    old_manifest=read(WORK/'backups/train320.json.before')
    old_contract=read(WORK/'backups/teacher_run_contract.json.before')
    assert old_contract['manifest']['sha256']==sha(WORK/'backups/train320.json.before')
    # Source and recipe must be exactly unchanged. This is a data-only repair.
    for item in old_contract['implementation']:
        assert sha(item['path'])==item['sha256'],item['path']
    repaired=[]
    for i,modality in enumerate(['t1','t1ce','t2','flair']):
        destination=RAW/f'{CASE}_{i:04d}.nii.gz'
        source=SOURCE/f'{CASE}_{modality}.nii.gz'
        old=backup(destination,destination.name+'.truncated')
        with gzip.open(source,'rb') as f:full=f.read()
        partial=zlib.decompressobj(16+zlib.MAX_WBITS).decompress(old.read_bytes())
        assert len(full)==17856352 and full[:len(partial)]==partial
        old_header=nib.Nifti1Header.from_fileobj(io.BytesIO(partial))
        assert nib.load(source).shape==old_header.get_data_shape()==(240,240,155)
        assert np.array_equal(nib.load(source).affine,old_header.get_best_affine())
        if sha(destination)!=sha(source):replace_file(source,destination)
        with gzip.open(destination,'rb') as f:assert f.read()==full
        repaired.append({'target':str(destination),'source':str(source),
                         'before_sha256':sha(old),'after_sha256':sha(destination),
                         'before_size':old.stat().st_size,'after_size':destination.stat().st_size,
                         'uncompressed_prefix_matches_source':True})
    write(WORK/'restored_mri.json',repaired)
    # Regenerate the initial prediction: the old reader accepted incomplete MRI,
    # so a readable old mask alone does not establish correct inference inputs.
    single={'cases':[{'case_id':CASE,'modalities':{name:str(RAW/f'{CASE}_{i:04d}.nii.gz')
                      for i,name in enumerate(['T1','T1ce','T2','FLAIR'])}}]}
    write(WORK/'single_case_manifest.json',single)
    repair_gpu=os.environ.get('BRATS_REPAIR_GPU','0')
    env=dict(os.environ,PYTHONPATH='/data02/chujingyi/nnUNet',PYTHONNOUSERSITE='1',
             CUDA_VISIBLE_DEVICES=repair_gpu,LD_LIBRARY_PATH='/database2/chujingyi_env/lightmunet/lib',
             nnUNet_raw='/data02/chujingyi/data/nnUNet_raw',
             nnUNet_preprocessed='/data02/chujingyi/data/nnUNet_preprocessed',
             nnUNet_results='/data02/chujingyi/data/nnUNet_results')
    recomputed=WORK/'recomputed_initial'
    if not (recomputed/'manifest.json').exists() or read(recomputed/'manifest.json').get('status')!='complete':
        if recomputed.exists() and any(recomputed.iterdir()):
            raise RuntimeError('Partial single-case recomputation exists; preserve it and choose a new attempt')
        command(['/database2/chujingyi_env/lightmunet/bin/python',OLD_CLI,'--manifest',
                 WORK/'single_case_manifest.json','--model-folder',MODEL,'--checkpoint',
                 'checkpoint_best.pth','--fold','0','--output',recomputed,'--device','cuda'],
                env,'Recompute only case00413 with original best checkpoint and TTA')
    fresh=nib.load(recomputed/f'{CASE}.nii.gz');fresh.get_fdata()
    replace_file(recomputed/f'{CASE}.nii.gz',INITIAL/f'{CASE}.nii.gz')
    replace_file(recomputed/f'{CASE}.routing.json',INITIAL/f'{CASE}.routing.json')
    routing=INITIAL/'routing_per_case.csv'
    if routing.exists():
        with routing.open() as f:old_rows=list(csv.DictReader(f))
        with (recomputed/'routing_per_case.csv').open() as f:new_rows=list(csv.DictReader(f))
        assert list(old_rows[0])==list(new_rows[0])
        assert all(row['case_id']==CASE for row in new_rows)
        rows=[row for row in old_rows if row['case_id']!=CASE]+new_rows
        tmp=routing.with_name(routing.name+'.repair_tmp')
        with tmp.open('w',newline='') as f:
            writer=csv.DictWriter(f,list(old_rows[0]));writer.writeheader();writer.writerows(rows)
        tmp.replace(routing)
    export=read(WORK/'backups/initial_export_manifest.json.before')
    export['data_repair_20261112']={'case_id':CASE,'mri_restoration':repaired,
        'recomputed_export':identity(recomputed/'manifest.json'),
        'old_prediction':identity(WORK/'backups'/f'initial_{CASE}.nii.gz.before'),
        'new_prediction':identity(INITIAL/f'{CASE}.nii.gz')}
    write(INITIAL/'manifest.json',export)
    updated=ROOT/'manifests/train320_repaired_20261112.json'
    clean=updated.with_name(updated.stem+'.deployment.json')
    nni_env=dict(os.environ,PYTHONPATH='',PYTHONNOUSERSITE='1')
    if not(updated.exists() and clean.exists()):
        command([sys.executable,CLI,'prepare','--split','train','--fold','0','--splits-file',
                 '/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json',
                 '--images',RAW,'--labels',RAW.parent/'labelsTr','--predictions',INITIAL,
                 '--prediction-provenance',INITIAL/'manifest.json','--initial-checkpoint',
                 MODEL/'fold_0/checkpoint_best.pth','--initial-predictions-kind','in-sample',
                 '--output',updated],nni_env,'Rebind train320 manifest to restored inputs')
    new_manifest=read(updated)
    differences=[(a['case_id'],b['case_id']) for a,b in zip(old_manifest['cases'],new_manifest['cases']) if a!=b]
    assert differences==[(CASE,CASE)],differences
    a=next(r for r in old_manifest['cases'] if r['case_id']==CASE)
    b=next(r for r in new_manifest['cases'] if r['case_id']==CASE)
    assert a['gt']==b['gt'] and a['availability']==b['availability']
    for key in ['split','fold','splits_file','initial_checkpoint','initial_predictions_kind']:
        assert old_manifest[key]==new_manifest[key]
    replace_file(updated,manifest);replace_file(clean,deploy)
    migrated=copy.deepcopy(old_contract)
    migrated['manifest']=identity(manifest)
    assert {k:v for k,v in migrated.items() if k!='manifest'}=={k:v for k,v in old_contract.items() if k!='manifest'}
    write(contract,migrated)
    for p,value in saved_receipts.items():assert sha(p)==value
    # Check the exact data-loader path that raised EOFError, without inference.
    import runpy,importlib
    runpy.run_path(str(CLI),run_name='repair_loader_check')
    data=importlib.import_module('brats_auto_prompt_runtime.autoprompt_v1.data')
    images,prediction,reference,gt=data.load_case(b,with_gt=True)
    assert images.shape==(4,240,240,155) and np.isfinite(images).all()
    summary={'status':'complete','repaired_case':CASE,'restored_mri':repaired,
        'initial_prediction_regenerated':True,'checkpoint_and_tta_unchanged':True,
        'changed_manifest_case_ids':[CASE],'completed_teacher_cases_preserved':195,
        'completed_receipt_sha256':saved_receipts,'new_train_manifest':identity(manifest),
        'new_teacher_contract':identity(contract),'failed_data_loader_now_passes':True,
        'raw_loader_shape':list(images.shape),'runtime_source_unchanged':True,
        'single_case_inference_physical_gpu':repair_gpu}
    write(WORK/'repair_completed.json',summary)
    print('Repair complete. 195 teacher cases preserved; case00413 can resume with verified MRI.',flush=True)


if __name__=='__main__':
    main()
