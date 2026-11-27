"""Numeric alignment with official SAM3 on one identical native train image.

No GT is read. Source/production code is unchanged. Runtime morphology is
disabled for differentiable logit parity and reported separately.
"""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import time

if os.environ.get('CUDA_VISIBLE_DEVICES')!='3':raise RuntimeError('Use physical GPU 3 for this audit')
sys.path.insert(0,'/data02/chujingyi/nnUNet')
import numpy as np
import torch
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.common import load_case,manifest
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_domain_model import FrozenSamDomainEncoder,build_domain_decoder
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_domain_data import slice_rgb,modality_ranges

torch.set_num_threads(4)
torch.cuda.set_device(0)
free,_=torch.cuda.mem_get_info()
if free<8*2**30:raise RuntimeError('Require 8GiB free, do not reduce input size')
root=Path('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113')
row=manifest(root/'manifests/train320.json',allowed=('train',))['cases'][0]
mri,baseline,ref=load_case({k:v for k,v in row.items()if k!='gt'})
binary=baseline>0;z=int(binary.sum((0,1)).argmax());native=binary[:,:,z]
rgb=slice_rgb(mri,3,z,modality_ranges(mri))
start=time.monotonic();torch.cuda.reset_peak_memory_stats()
encoder=FrozenSamDomainEncoder(device='cuda:0')
capture={};original=encoder.processor.set_image
def remember(image,*args,**kwargs):
    state=original(image,*args,**kwargs);capture['state']=state;return state
encoder.processor.set_image=remember
cached=encoder.encode(rgb)
tracker=encoder.model.inst_interactive_predictor.model
predictor=encoder.model.inst_interactive_predictor
tracker.sam_mask_decoder.dynamic_multimask_via_stability=False
decoder=build_domain_decoder(device='cuda:0').eval().requires_grad_(False)
prompts=decoder.prompts_from_mask(native)
fpn=capture['state']['backbone_out']['sam2_backbone_out']['backbone_fpn']
raw={'image_embed':fpn[2]+tracker.no_mem_embed.reshape(1,-1,1,1),
     'high_res_0':fpn[0],'high_res_1':fpn[1]}

def official(amp=False,holes=0.):
    predictor._transforms.max_hole_area=holes
    predictor._transforms.max_sprinkle_area=0.
    autocast=torch.autocast('cuda',dtype=torch.float16)if amp else nullcontext()
    with torch.no_grad(),autocast:
        result=encoder.model.predict_inst(capture['state'],
            point_coords=prompts['points'][0].numpy(),point_labels=prompts['point_labels'][0].numpy(),
            box=prompts['box'][0].numpy(),mask_input=prompts['mask_input'][0].numpy(),
            multimask_output=False,return_logits=True,normalize_coords=True)
    return np.asarray(result[0],np.float32)[0]

def direct(features,amp=False):
    autocast=torch.autocast('cuda',dtype=torch.float16)if amp else nullcontext()
    with torch.no_grad(),autocast:
        result=decoder.forward_cached(features,prompts,native.shape)
    return result[0,0].cpu().numpy()

def compare(a,b):
    delta=np.abs(a-b)
    return {'logit_mae':float(delta.mean()),'logit_max_abs':float(delta.max()),
            'binary_agreement':float(((a>0)==(b>0)).mean()),
            'binary_disagreement_voxels':int(((a>0)!=(b>0)).sum()),
            'image_voxels':int(a.size)}

reference32=official(False)
raw32=direct(raw,False)
cached32=direct(cached,False)
reference16=official(True)
cached16=direct(cached,True)
postprocessed16=official(True,256.)
state=tracker.state_dict()
weight_errors={}
for key,value in decoder.state_dict().items():
    weight_errors[key]=float((value.cpu()-state[key].cpu()).abs().max())
report={'case_id':row['case_id'],'slice':z,'native_shape':list(native.shape),
        'encoder_resolution':1008,'gt_read':False,'test100_used':False,
        'original_weights_max_abs':max(weight_errors.values()),
        'fp32_raw_features_vs_official':compare(raw32,reference32),
        'fp32_cached_features_vs_official':compare(cached32,reference32),
        'amp_cached_features_vs_official':compare(cached16,reference16),
        'official_default_hole_postprocess_vs_plain':compare(postprocessed16,reference16),
        'interpretation':'Raw FP32 parity isolates coordinate/module alignment. Cache FP16 and AMP add documented rounding; morphology is separate.',
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'elapsed_seconds':time.monotonic()-start}
report['passed_raw_alignment']=report['fp32_raw_features_vs_official']['logit_max_abs']<1e-4
report['passed_cached_alignment']=report['amp_cached_features_vs_official']['binary_agreement']>=.995
path=Path(__file__).with_name('sam_decoder_official_parity.json')
path.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
if not report['passed_raw_alignment'] or not report['passed_cached_alignment']:
    raise AssertionError('Numerical parity audit failed; inspect report before proceeding')
