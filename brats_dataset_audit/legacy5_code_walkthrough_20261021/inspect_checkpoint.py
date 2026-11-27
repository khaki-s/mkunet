"""Read the selected local checkpoint on CPU and save relevant scalar/shape evidence."""
from pathlib import Path
import hashlib
import json
import torch

HERE=Path(__file__).resolve().parent
FOLD=Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0')
checkpoint=FOLD/'checkpoint_best.pth'
d=torch.load(checkpoint,map_location='cpu',weights_only=False)
w=d['network_weights']
names=['stage_epoch','architecture_version','communication_active','semantic.fusion_active',
       'semantic.beta_logit','communication.rho']
shape_names=['communication.project.0.weight','communication.query.weight','communication.key.weight',
             'communication.value.weight','communication.correct.0.0.weight',
             'communication.correct.0.2.weight','semantic.router.head.weight','communication.gate.weight']
manifest=json.loads((FOLD/'test100_15_modalities/manifest.json').read_text())
digest=hashlib.sha256()
with checkpoint.open('rb') as f:
    for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
data={'checkpoint':str(checkpoint),'sha256':digest.hexdigest(),'trainer_name':d.get('trainer_name'),
      'current_epoch_counter':d.get('current_epoch'),
      'state_values':{k:w[k].tolist() for k in names},
      'beta_WT_TC_ET':w['semantic.beta_logit'].sigmoid().tolist(),
      'residual_scale':w['communication.rho'].tanh().tolist(),
      'parameter_shapes':{k:list(w[k].shape) for k in shape_names},
      'matches_test_manifest_checkpoint':digest.hexdigest()==manifest['contract']['provenance']['checkpoint_sha256'],
      'read_mode':'CPU only; no inference or training'}
(HERE/'checkpoint_verification.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
assert data['matches_test_manifest_checkpoint']
print(json.dumps(data,ensure_ascii=False))
