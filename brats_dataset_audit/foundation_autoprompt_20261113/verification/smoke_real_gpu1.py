"""Single fixed validation case; no GT enters proposals or refinement.

Run only with CUDA_VISIBLE_DEVICES=1 in the isolated foundation venv.
This checks real weights/API execution, not trained router performance.
"""
import gc
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
    raise RuntimeError('This smoke test is restricted to physical GPU 1')
OUT = Path(__file__).resolve().parent / 'real_gpu1_val00020'
OUT.mkdir(exist_ok=True)
REPO = Path('/data02/chujingyi/nnUNet')
sys.path[:] = [x for x in sys.path if Path(x or '.').resolve() != REPO]
folder = REPO / 'nnunetv2/utilities/brats2021_audit_v2/interactive'
name = 'brats_foundation_smoke_runtime'
spec = importlib.util.spec_from_file_location(name, folder / '__init__.py', submodule_search_locations=[str(folder)])
module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
common = importlib.import_module(name + '.foundation_prompt_v2.common')
sam = importlib.import_module(name + '.foundation_prompt_v2.sam3_candidates')
executor = importlib.import_module(name + '.foundation_prompt_v2.executor')

import nibabel as nib
import numpy as np
import torch

torch.set_num_threads(4)
if not torch.cuda.is_available():
    raise RuntimeError('GPU 1 is not visible; require unsandboxed GPU access')
if torch.cuda.device_count() != 1:
    raise RuntimeError('Expected only physical GPU 1 to be visible')
report = {'gpu_visibility': os.environ['CUDA_VISIBLE_DEVICES'], 'gpu_name': torch.cuda.get_device_name(0),
          'torch': torch.__version__, 'python': sys.version, 'formal_training': False,
          'test100_used': False, 'gt_in_prediction': False, 'router_trained': False,
          'selection': 'first validation patient, first available ET candidate; not GT selected'}
(OUT / 'started.json').write_text(json.dumps(report, indent=2))
manifest = common.manifest('/data02/chujingyi/brats_dataset_audit/autoprompt_review_20261111/manifests/val80.deployment.json', deployment=True)
row = manifest['cases'][0]
assert row['case_id'] == 'BraTS2021_00020'
images, current, reference = common.load_case(row)
report['case_id'] = row['case_id']; report['shape'] = list(current.shape)
started = time.monotonic()
print('Loading local SAM3 weights on GPU1', flush=True)
provider = sam.Sam3PromptCandidates('/data02/chujingyi/sam3-main',
    '/data02/chujingyi/model/sam3/master/sam3.pt', device='cuda:0',
    targets=('ET',), slices_per_head=1, kind='point')
report['sam3_load_seconds'] = time.monotonic() - started
started = time.monotonic()
print('Running one ET slice per modality with frozen SAM3', flush=True)
proposals = provider.generate(images, current, row['availability'], affine=reference.affine)
report['sam3_generate_seconds'] = time.monotonic() - started
report['sam3_trainable_parameters'] = sum(p.numel() for p in provider.model.parameters() if p.requires_grad)
report['proposal_metadata'] = proposals['metadata']
report['actions'] = proposals['actions']
report['context_shape'] = list(proposals['context'].shape)
report['sam3_peak_gpu_bytes'] = torch.cuda.max_memory_allocated()
np.savez_compressed(OUT / 'sam3_context.npz', context=proposals['context'])
(OUT / 'sam3_result.json').write_text(json.dumps(report, indent=2))
action = next((item for item in proposals['actions'] if item is not None), None)
del provider
gc.collect(); torch.cuda.empty_cache()
if action is None:
    report['nninteractive_status'] = 'not run: no automatic candidate; do not fabricate an error point'
else:
    config = json.loads(Path('/data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/protocol_local_correction_v2.json').read_text())
    print('Loading and running frozen nnInteractive with automatically generated point', flush=True)
    started = time.monotonic()
    corrector = executor.FrozenCorrector(images, row['availability'], reference.affine, config, device='cuda:0')
    updated, record = corrector(current, action, [])
    report['nninteractive_seconds'] = time.monotonic() - started
    report['nninteractive_record'] = record
    report['nninteractive_status'] = 'completed'
    report['changed_voxels'] = int(np.count_nonzero(updated != current))
    network = corrector.backend.engine.network
    report['nninteractive_trainable_parameters'] = sum(p.numel() for p in network.parameters() if p.requires_grad)
    nib.save(nib.Nifti1Image(updated.astype(np.uint8), reference.affine, reference.header), OUT / 'after_automatic_point.nii.gz')
    # GT is opened ONLY after all proposals and segmentation are frozen/saved.
    full = json.loads(Path('/data02/chujingyi/brats_dataset_audit/autoprompt_review_20261111/manifests/val80.json').read_text())
    truth_row = next(item for item in full['cases'] if item['case_id'] == row['case_id'])
    gt = common.read_labels(nib.load(truth_row['gt']['path']))
    mean_gain, region_gain = common.reward(current, updated, gt)
    report['offline_score_only'] = {
        'mean_gain_pp': mean_gain, 'region_gain_pp': dict(zip(common.REGIONS, region_gain.tolist())),
        'before': common.region_metrics(current, gt), 'after': common.region_metrics(updated, gt)}
    del corrector
    gc.collect(); torch.cuda.empty_cache()
(OUT / 'result.json').write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=2, default=str), flush=True)
