"""Safe CPU parity audit: same real cached features, prompts, official weights.

The GPU3 execution was declined because that GPU is busy. This independent CPU
audit does not run the image encoder or interfere with GPU training.
"""
import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,'/data02/chujingyi/nnUNet')
import numpy as np
import torch
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_domain_model import build_domain_decoder,SAM_SOURCE,SAM_CHECKPOINT,_source_imports
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_domain_data import CachedSliceDataset

torch.set_num_threads(4)
start=time.monotonic()
root=Path('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113/sam_domain_20261117/verification')
dataset=CachedSliceDataset(root/'pilot4_train_cache_snapshot.json',with_gt=False,allowed_splits=('train',))
item=dataset[0]
features={k:v.float()for k,v in item['features'].items()}
baseline=np.asarray(item['baseline'])
_source_imports(SAM_SOURCE)
from sam3.model.sam3_tracker_base import Sam3TrackerBase
from sam3.model.sam1_task_predictor import SAM3InteractiveImagePredictor
# Official full-image builder allocates a CUDA position-encoding cache even
# with device='cpu'. Build only reference heads with the ORIGINAL official
# method; no replacement decoder implementation or GPU is involved.
tracker=torch.nn.Module()
tracker.hidden_dim=256;tracker.image_size=1008;tracker.backbone_stride=14
tracker.mem_dim=64;tracker.sam_mask_decoder_extra_args={'dynamic_multimask_via_stability':False}
tracker.device=torch.device('cpu')
Sam3TrackerBase._build_sam_heads(tracker)
weights=torch.load(SAM_CHECKPOINT,map_location='cpu',weights_only=True,mmap=True)
for name in ('sam_prompt_encoder','sam_mask_decoder'):
    prefix='tracker.'+name+'.'
    getattr(tracker,name).load_state_dict({k[len(prefix):]:v for k,v in weights.items()if k.startswith(prefix)},strict=True)
del weights
tracker.eval().requires_grad_(False)
predictor=SAM3InteractiveImagePredictor(tracker,max_hole_area=0.,max_sprinkle_area=0.)
decoder=build_domain_decoder(device='cpu').eval().requires_grad_(False)
prompts=decoder.prompts_from_mask(baseline)

predictor._features={'image_embed':features['image_embed'],
                     'high_res_feats':[features['high_res_0'],features['high_res_1']]}
predictor._is_image_set=True
predictor._orig_hw=[baseline.shape]
with torch.no_grad():
    reference=predictor.predict(
        point_coords=prompts['points'][0].numpy(),point_labels=prompts['point_labels'][0].numpy(),
        box=prompts['box'][0].numpy(),mask_input=prompts['mask_input'][0].numpy(),
        multimask_output=False,return_logits=True,normalize_coords=True)[0][0]
    measured=decoder.forward_cached(features,prompts,baseline.shape)[0,0].numpy()
delta=np.abs(reference-measured)
weight_error=max(float((value-tracker.state_dict()[key]).abs().max())
                 for key,value in decoder.state_dict().items())
report={'schema':'sam3_decoder_official_cpu_parity_v1','case_id':item['case_id'],'slice':item['z'],
        'device':'cpu','gpu_used':False,'gt_read':False,'test100_used':False,
        'source_feature_cache':str(root/'pilot4_train_cache_snapshot.json'),
        'same_native_prompt':True,'native_shape':list(baseline.shape),'encoder_resolution':1008,
        'official_dynamic_multimask_disabled':True,'official_morphology_disabled_for_logit_parity':True,
        'initial_weights_max_abs':weight_error,
        'logit_mae':float(delta.mean()),'logit_max_abs':float(delta.max()),
        'binary_agreement':float(((reference>0)==(measured>0)).mean()),
        'binary_disagreement_voxels':int(((reference>0)!=(measured>0)).sum()),
        'passed':bool(delta.max()<1e-4 and weight_error==0),
        'seconds':time.monotonic()-start,
        'reference_class':'official SAM3InteractiveImagePredictor.predict + heads built by official Sam3TrackerBase._build_sam_heads',
        'scope':'Checks direct decoder/coordinates versus official API on identical real SAM feature tensors. Does not independently re-encode image or measure AMP parity; full-image CPU builder has a hardcoded CUDA position cache.',
        'gpu3_review':'GPU3 launch rejected due to existing heavy GPU3 use; this CPU audit leaves all GPU jobs untouched.'}
(root/'sam_decoder_official_parity_cpu.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
if not report['passed']:raise AssertionError('Official/direct decoder alignment failed')
