"""One fixed TRAIN slice: full pretrained encoder, differentiable original decoder."""
import gc
import json
import os
from pathlib import Path
import sys
import time

if os.environ.get('CUDA_VISIBLE_DEVICES') != '5':
    raise RuntimeError('This bounded verification is reserved for physical GPU 5')
sys.path.insert(0,'/data02/chujingyi/nnUNet')
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.common import load_case, manifest, read_labels
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_domain_model import FrozenSamDomainEncoder, build_domain_decoder, sam_supervised_loss
import nibabel as nib
import numpy as np
import torch

torch.set_num_threads(4)
folder=Path(__file__).parent
rows=manifest('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113/manifests/train320.json',allowed=('train',))
row=rows['cases'][0]
images,baseline,reference=load_case({k:v for k,v in row.items() if k!='gt'})
binary=baseline>0
z=int(np.argmax(binary.sum((0,1))))
volume=images[3]
v=volume[volume!=0]
lo,hi=np.percentile(v,(1,99))
gray=(np.clip((volume[:,:,z]-lo)/max(float(hi-lo),1e-6),0,1)*255).astype(np.uint8)
rgb=np.repeat(gray[...,None],3,axis=2)
start=time.monotonic()
torch.cuda.reset_peak_memory_stats()
encoder=FrozenSamDomainEncoder(device='cuda:0')
features=encoder.encode(rgb)
report={'case_id':row['case_id'],'split':'train','slice':z,'native_input_shape':list(rgb.shape),
        'encoder_resolution':1008,'gt_in_prompts':False,
        'feature_shapes':{k:list(v.shape) for k,v in features.items()},
        'feature_inference_tensors':{k:torch.is_inference(v) for k,v in features.items()},
        'encoder_trainable_parameters':sum(p.numel() for p in encoder.model.parameters() if p.requires_grad),
        'encoder_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'encoder_seconds':time.monotonic()-start,'gpu':torch.cuda.get_device_name(0)}
del encoder
gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
model=build_domain_decoder(device='cuda:0')
model.train()
optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5)
scaler=torch.amp.GradScaler('cuda',init_scale=256.)
prompt=model.prompts_from_mask(binary[:,:,z])
# GT is first loaded here; it is used only in the training loss.
gt=read_labels(nib.load(row['gt']['path']))
truth=torch.from_numpy((gt[:,:,z]>0).astype(np.float32))[None,None].to('cuda:0')
with torch.autocast('cuda',dtype=torch.float16):
    logits=model.forward_cached(features,prompt,binary.shape[:2])
loss,parts=sam_supervised_loss(logits,truth)
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
report.update({'output_shape':list(logits.shape),'loss':float(loss.detach()),
               'loss_parts':{k:float(v) for k,v in parts.items()},
               'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
               'gradient_tensors':len(grads),'finite_gradients':all(bool(torch.isfinite(g).all())for g in grads),
               'nonzero_gradient_tensors':sum(bool(torch.any(g!=0))for g in grads),
               'decoder_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
               'total_seconds':time.monotonic()-start,'output_finite':bool(torch.isfinite(logits).all()),
               'formal_training':False,'test100_used':False})
if not report['finite_gradients'] or not report['output_finite']:
    raise FloatingPointError(report)
scaler.step(optimizer);scaler.update()
torch.cuda.synchronize()
(folder/'real_sam_decoder_gpu5.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
