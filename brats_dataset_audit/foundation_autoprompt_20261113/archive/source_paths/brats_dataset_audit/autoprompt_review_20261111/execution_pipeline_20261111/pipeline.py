#!/usr/bin/env python3
"""Concrete CLI pipeline through full test100; subprocesses never use shell=True."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from nifti_integrity import scan as scan_input_integrity

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = Path('/data02/chujingyi/nnUNet')
CLI = REPO / 'scripts/brats2021_audit_v2/interactive/auto_prompt.py'
LEGACY_CLI = REPO / 'scripts/brats2021_audit_v2/predict_generalist_missing_modalities.py'
OLD_PY = Path('/database2/chujingyi_env/lightmunet/bin/python')
MODEL = Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres')
CHECKPOINT = MODEL / 'fold_0/checkpoint_best.pth'
RAW = Path('/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021')
SPLITS = Path('/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json')
PROTOCOL = Path('/data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/protocol_local_correction_v2.json')
TRAIN_LIST = Path('/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/manifests/train320_full.json')
TEST_LIST = Path('/data02/chujingyi/brats_dataset_audit/test100_four_modalities_manifest.json')
VAL_MANIFEST = REVIEW / 'manifests/val80.json'
VAL_DEPLOY = REVIEW / 'manifests/val80.deployment.json'
RUNTIME = REPO / 'nnunetv2/utilities/brats2021_audit_v2/interactive'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for blob in iter(lambda: f.read(4*1024*1024), b''):
            h.update(blob)
    return h.hexdigest()


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S CST')


def new_attempt(parent, prefix):
    for i in range(1, 10000):
        path = parent / f'{prefix}_{i:03d}'
        if not path.exists():
            return path
    raise RuntimeError('Too many attempts')


def parser():
    p = argparse.ArgumentParser(description='默认快速版一路到完整test100；--full切换原教程预算。')
    p.add_argument('--gpu', default=os.environ.get('BRATS_GPU', '1'))
    p.add_argument('--full', action='store_true', help='5轮教师、100epochs，加入pilot8与pilot2检查')
    p.add_argument('--kind', choices=['point','box','point_box'], default='point')
    p.add_argument('--epochs', type=int, help='默认快速10，--full为100')
    p.add_argument('--teacher-rounds', type=int, help='默认快速1，--full为5；测试仍报告0/1/3/5')
    p.add_argument('--score-threshold', type=float, default=.25)
    p.add_argument('--stop-threshold', type=float, default=.9)
    p.add_argument('--nms-mm', type=float, default=5.)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--width', type=int, default=16)
    p.add_argument('--seed', type=int, default=20261111)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--run-name', help='同名不同参数会拒绝；通常使用自动目录即可')
    p.add_argument('--until', choices=['val','test'], default='test')
    p.add_argument('--dry-run', action='store_true', help='打印所有命令，不导出、不训练、不预测')
    p.add_argument('--check-only', action='store_true', help='检查路径、划分、解释器及CUDA，不训练或预测')
    return p


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.py = sys.executable
        self.env = dict(os.environ, PYTHONPATH='', PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1',
                        CUDA_VISIBLE_DEVICES=a.gpu, OMP_NUM_THREADS=str(a.threads))
        self.old_env = dict(self.env, PYTHONPATH=str(REPO),
                            LD_LIBRARY_PATH='/database2/chujingyi_env/lightmunet/lib',
                            nnUNet_raw='/data02/chujingyi/data/nnUNet_raw',
                            nnUNet_preprocessed='/data02/chujingyi/data/nnUNet_preprocessed',
                            nnUNet_results='/data02/chujingyi/data/nnUNet_results')
        self.run = None
        self.log = None

    def say(self, message):
        line = f'[{stamp()}] {message}'
        print(line, flush=True)
        if self.log:
            self.log.write(line + '\n'); self.log.flush()

    def command(self, label, cmd, old=False):
        cmd = [str(v) for v in cmd]
        self.say(label + '\n  ' + shlex.join(cmd))
        if self.a.dry_run:
            return
        with subprocess.Popen(cmd, env=self.old_env if old else self.env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    if self.log:
                        self.log.write(line); self.log.flush()
                code = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
        if code:
            raise RuntimeError(f'{label} failed with exit code {code}; downstream stages were not run')

    def cli(self, label, *args):
        self.command(label, [self.py, CLI, *args])

    def preflight(self):
        required = [CLI, LEGACY_CLI, OLD_PY, CHECKPOINT, SPLITS, PROTOCOL, TRAIN_LIST,
                    TEST_LIST, VAL_MANIFEST, VAL_DEPLOY,
                    MODEL/'fold_0/test100_15_modalities/manifest.json']
        for p in required:
            if not p.is_file():
                raise FileNotFoundError(p)
        folds = read(SPLITS)[0]
        train_ids = set(folds['train']); val_ids = set(folds['val'])
        test_ids = {r['case_id'] for r in read(TEST_LIST)['cases']}
        assert (len(train_ids),len(val_ids),len(test_ids)) == (320,80,100)
        assert not (train_ids&val_ids or train_ids&test_ids or val_ids&test_ids)
        assert train_ids == {r['case_id'] for r in read(TRAIN_LIST)['cases']}
        for ids, image_dir, label_dir in [(train_ids,RAW/'imagesTr',RAW/'labelsTr'),
                                          (test_ids,RAW/'imagesTs',RAW/'labelsTs')]:
            for case in ids:
                for i in range(4):
                    if not (image_dir/f'{case}_{i:04d}.nii.gz').is_file():
                        raise FileNotFoundError(f'{image_dir}/{case}_{i:04d}.nii.gz')
                if not (label_dir/f'{case}.nii.gz').is_file():
                    raise FileNotFoundError(label_dir/f'{case}.nii.gz')
        deploy=read(VAL_DEPLOY)
        assert not deploy['contains_gt'] and all('gt' not in r for r in deploy['cases'])
        assert {r['case_id'] for r in deploy['cases']} == val_ids
        for row in deploy['cases']:
            assert Path(row['prediction']['path']).is_file()
        for case in test_ids:
            assert (MODEL/f'fold_0/test100_15_modalities/predictions/mask_15/{case}.nii.gz').is_file()
        self.say('Paths and fixed 320/80/100 disjoint patient sets: OK')
        # Hashes can faithfully describe an already-truncated gzip file. Read
        # every input through the gzip footer/CRC and check its declared voxel
        # payload before spending GPU time. Unchanged validated files are cached.
        if not self.a.dry_run:
            paths=[]
            for ids, image_dir, label_dir in [
                    (train_ids|val_ids, RAW/'imagesTr', RAW/'labelsTr'),
                    (test_ids, RAW/'imagesTs', RAW/'labelsTs')]:
                for case in ids:
                    paths.extend(image_dir/f'{case}_{i:04d}.nii.gz' for i in range(4))
                    paths.append(label_dir/f'{case}.nii.gz')
            paths.extend(row['prediction']['path'] for row in deploy['cases'])
            paths.extend(MODEL/f'fold_0/test100_15_modalities/predictions/mask_15/{case}.nii.gz'
                         for case in test_ids)
            existing_train=HERE/'manifests/train320.json'
            if existing_train.exists():
                paths.extend(row['prediction']['path'] for row in read(existing_train)['cases'])
            scan_input_integrity(paths, HERE/'input_integrity.json', workers=min(4,self.a.threads))
            self.say('Full gzip CRC/end-of-stream and NIfTI payload checks: OK')
        if not self.a.dry_run:
            self.command('Check automatic CLI', [self.py, CLI, '--help'])
            self.command('Check legacy inference environment', [OLD_PY, LEGACY_CLI, '--help'], old=True)
            self.command('Check selected CUDA device', [self.py, '-c',
                'import torch,numpy,nibabel; from dynamic_network_architectures.architectures.unet import PlainConvUNet; '
                'assert torch.cuda.is_available(), "CUDA unavailable for selected GPU"; '
                'print("CUDA logical 0:",torch.cuda.get_device_name(0),"torch:",torch.__version__)'])

    def initial_predictions(self):
        shared=HERE/'shared'
        candidates=[REVIEW/'legacy_best_train320_mask15', *sorted(shared.glob('train320_initial_*'))]
        expected=read(TRAIN_LIST)['cases']
        for path in candidates:
            m=path/'manifest.json'
            if m.exists():
                j=read(m)
                if (j.get('status')=='complete' and j.get('checkpoint_sha256')==digest(CHECKPOINT)
                    and j.get('tta') is True and j.get('cases')==expected
                    and all((path/f'{r["case_id"]}.nii.gz').is_file() for r in expected)):
                    self.say(f'Reuse completed initial train320 masks: {path}')
                    return path
        path=new_attempt(shared,'train320_initial')
        self.command('1. Export original best train320 masks (TTA; no retraining)',
            [OLD_PY,LEGACY_CLI,'--manifest',TRAIN_LIST,'--model-folder',MODEL,
             '--checkpoint','checkpoint_best.pth','--fold','0','--output',path,'--device','cuda'],old=True)
        return path

    def prepare(self, split, initial=None):
        output=HERE/'manifests'/('train320.json' if split=='train' else 'test100.json')
        deploy=output.with_name(output.stem+'.deployment.json')
        if output.exists() and deploy.exists():
            m=read(output); d=read(deploy)
            expected=320 if split=='train' else 100
            assert len(m['cases'])==expected and m['split']==split
            assert not d['contains_gt'] and all('gt' not in r for r in d['cases'])
            assert m['initial_checkpoint']['sha256']==digest(CHECKPOINT)
            if initial is not None:
                assert Path(m['prediction_provenance']['path'])==initial/'manifest.json'
            self.say(f'Reuse prepared {split} manifest: {output}')
            return output,deploy
        if output.exists() or deploy.exists():
            for number in range(1,10000):
                output=HERE/'manifests'/f'{split}_{number:03d}.json'
                deploy=output.with_name(output.stem+'.deployment.json')
                if not output.exists() and not deploy.exists():
                    break
            else:
                raise RuntimeError('Too many manifest attempts')
        args=['prepare','--split',split,'--fold','0','--splits-file',SPLITS]
        if split=='test':
            args += ['--test-manifest',TEST_LIST]
            initial=MODEL/'fold_0/test100_15_modalities/predictions/mask_15'
            provenance=MODEL/'fold_0/test100_15_modalities/manifest.json'
        else:
            provenance=initial/'manifest.json'
        args += ['--images',RAW/('imagesTr' if split=='train' else 'imagesTs'),
                 '--labels',RAW/('labelsTr' if split=='train' else 'labelsTs'),
                 '--predictions',initial,'--prediction-provenance',provenance,
                 '--initial-checkpoint',CHECKPOINT,'--initial-predictions-kind',
                 'in-sample' if split=='train' else 'held-out','--output',output]
        self.cli(f'Prepare {split} manifest and GT-free deployment copy',*args)
        return output,deploy

    def train(self, dataset, name, epochs):
        parent=self.run/'policies'
        for folder in sorted(parent.glob(name+'_*')):
            history=folder/'training_history.json'; config=folder/'training_config.json'
            if not(history.exists() and config.exists() and (folder/'checkpoint_last.pth').exists()):
                continue
            j=read(config); h=read(history)
            if (len(h)==epochs and h[-1]['epoch']==epochs and j['epochs']==epochs
                and j['teacher_dataset']['sha256']==digest(dataset)
                and j['kind']==self.a.kind and j['width']==self.a.width and j['seed']==self.a.seed):
                self.say(f'Reuse fully completed training: {folder}')
                return folder/'checkpoint_last.pth'
        folder=new_attempt(parent,name)
        self.cli('Train prompt policy only (new attempt; incomplete training is preserved)',
                 'train','--dataset',dataset,'--epochs',epochs,'--width',self.a.width,
                 '--batch-size','1','--workers','0','--threads',self.a.threads,
                 '--lr',self.a.lr,'--seed',self.a.seed,'--device','cuda:0','--output',folder)
        return folder/'checkpoint_last.pth'

    def predict_score(self, split, manifest, deploy, checkpoint, limit=None):
        prediction=self.run/'predictions'/split
        args=['predict','--manifest',deploy,'--checkpoint',checkpoint,'--protocol',PROTOCOL,
              '--kind',self.a.kind,'--score-threshold',self.a.score_threshold,
              '--stop-threshold',self.a.stop_threshold,'--nms-mm',self.a.nms_mm,
              '--device','cuda:0','--threads',self.a.threads,'--output',prediction,'--resume']
        if limit:
            args += ['--limit-cases',limit]
        self.cli(f'GT-free prediction: {split}',*args)
        parent=self.run/'scores'
        score=None
        if not self.a.dry_run:
            for candidate in sorted(parent.glob(split+'_*')):
                f=candidate/'summary.json'
                if f.exists():
                    j=read(f)
                    if (j.get('prediction_contract',{}).get('sha256')==digest(prediction/'run_contract.json')
                        and j.get('scoring_manifest',{}).get('sha256')==digest(manifest)):
                        score=candidate; break
        if score is None:
            score=new_attempt(parent,split)
            self.cli(f'Post-hoc GT scoring: {split}','score','--manifest',manifest,
                     '--predictions',prediction,'--output',score)
        if not self.a.dry_run:
            j=read(score/'summary.json')
            expected=limit or (100 if split=='test100' else 80)
            assert j['n_cases']==expected
            if not limit:
                assert j['full_cohort']
            groups=j['groups']
            with (self.run/f'{split}_summary.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,list(groups[0]));writer.writeheader();writer.writerows(groups)
        return {'predictions':str(prediction),'scores':str(score)}

    def execute(self):
        a=self.a
        self.preflight()
        if a.check_only:
            return
        signature={'profile':'full' if a.full else 'quick','kind':a.kind,'epochs':a.epochs,
                   'teacher_rounds':a.teacher_rounds,'grid':[96,96,64],'width':a.width,
                   'batch_size':1,'workers':0,'lr':a.lr,'seed':a.seed,
                   'score_threshold':a.score_threshold,'stop_threshold':a.stop_threshold,'nms_mm':a.nms_mm,
                   'initial_checkpoint_sha256':digest(CHECKPOINT),'protocol_sha256':digest(PROTOCOL),
                   'runtime_source_sha256':{str(p.relative_to(RUNTIME)):digest(p) for p in sorted(RUNTIME.rglob('*.py'))},
                   'fixed_thresholds_not_automatically_tuned':True}
        code=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:10]
        name=a.run_name or f'{signature["profile"]}_{a.kind}_e{a.epochs}_r{a.teacher_rounds}_{code}'
        self.run=HERE/'runs'/name
        if not a.dry_run:
            self.run.mkdir(parents=True,exist_ok=True)
            self.lock=(self.run/'.pipeline.lock').open('a+')
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            previous=self.run/'pipeline_config.json'
            if previous.exists() and read(previous)!=signature:
                raise ValueError('Run name already belongs to different parameters/source; choose a new --run-name')
            write(previous,signature)
            self.log=(self.run/'pipeline.log').open('a',buffering=1)
        self.say(f'RUN DIRECTORY: {self.run}; physical GPU={a.gpu}; destination={"test100" if a.until=="test" else "val80"}')
        # Prove test preparation before spending time on train export/teacher/training.
        test_manifest,test_deploy=self.prepare('test')
        if not a.dry_run:
            shared_lock=(HERE/'.initial_export.lock').open('a+')
            self.say('Acquire shared initial-mask export lock')
            fcntl.flock(shared_lock,fcntl.LOCK_EX)
        initial=self.initial_predictions()
        train_manifest,_=self.prepare('train',initial)
        if not a.dry_run:
            fcntl.flock(shared_lock,fcntl.LOCK_UN);shared_lock.close()
        if a.full:
            pilot=self.run/'teacher/pilot8'
            self.cli('Pilot8 teacher format check','export-teacher','--manifest',train_manifest,
                     '--protocol',PROTOCOL,'--kind',a.kind,'--initial-only','--limit-cases','8',
                     '--grid','96','96','64','--device','cpu','--threads',a.threads,'--output',pilot,'--resume')
            self.train(pilot/'dataset.json','pilot8',2)
        teacher=self.run/'teacher/train320'
        self.cli('Export train320 teacher trajectories (frozen nnInteractive)',
                 'export-teacher','--manifest',train_manifest,'--protocol',PROTOCOL,'--kind',a.kind,
                 '--rounds',a.teacher_rounds,'--grid','96','96','64','--device','cuda:0',
                 '--threads',a.threads,'--output',teacher,'--resume')
        if not a.dry_run:
            d=read(teacher/'dataset.json');assert d['patients']==320 and d['full_cohort']
        checkpoint=self.train(teacher/'dataset.json','policy',a.epochs)
        if a.full:
            self.predict_score('pilot2',VAL_MANIFEST,VAL_DEPLOY,checkpoint,limit=2)
        outcomes={'val80':self.predict_score('val80',VAL_MANIFEST,VAL_DEPLOY,checkpoint)}
        if a.until=='test':
            frozen={'kind':a.kind,'policy':str(checkpoint),'score_threshold':a.score_threshold,
                    'stop_threshold':a.stop_threshold,'nms_mm':a.nms_mm,
                    'rule':'Preset fixed before test; no GT per-case selection, no test tuning',
                    'validation_result':outcomes['val80']}
            if not a.dry_run:
                frozen['policy_sha256']=digest(checkpoint)
                write(self.run/'frozen_test_protocol.json',frozen)
            outcomes['test100']=self.predict_score('test100',test_manifest,test_deploy,checkpoint)
        if not a.dry_run:
            write(self.run/'RESULTS.json',{'status':'complete','completed_at':stamp(),
                  'policy_checkpoint':str(checkpoint),'results':outcomes})
            write(HERE/'latest_run.json',{'run_directory':str(self.run),'results':outcomes})
        self.say('DRY RUN COMPLETE: no training/predictions were executed.' if a.dry_run else
                 'COMPLETE. See RESULTS.json, val80_summary.csv and test100_summary.csv in the run directory.')


def main():
    a=parser().parse_args()
    a.epochs=a.epochs if a.epochs is not None else (100 if a.full else 10)
    a.teacher_rounds=a.teacher_rounds if a.teacher_rounds is not None else (5 if a.full else 1)
    if a.epochs<1 or not 1<=a.teacher_rounds<=5 or a.width<1 or a.threads<1 or not a.lr>0:
        raise ValueError('epochs/width/threads/lr positive; teacher-rounds in 1..5')
    if not 0<=a.score_threshold<=1 or not 0<=a.stop_threshold<=1 or not a.nms_mm>=0:
        raise ValueError('Thresholds must be in [0,1]; nms-mm nonnegative')
    if a.run_name and not re.fullmatch(r'[A-Za-z0-9_.-]+',a.run_name):
        raise ValueError('run-name only supports letters, digits, _, ., -')
    if a.run_name in ('.','..'):
        raise ValueError('Unsafe run-name')
    try:
        Pipeline(a).execute()
    except (KeyboardInterrupt,Exception) as exc:
        print(f'\nSTOPPED: {type(exc).__name__}: {exc}\nCompleted data remain intact. '
              'Rerun the same command; teacher/prediction resume by case; interrupted training restarts in a new attempt.',file=sys.stderr)
        return 130 if isinstance(exc,KeyboardInterrupt) else 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
