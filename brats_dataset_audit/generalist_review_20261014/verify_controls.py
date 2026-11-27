"""Check the new strict 2x2 controls against the original equations."""
import ast
import copy
import json
from pathlib import Path

import numpy as np
import torch
from nnunetv2.utilities.brats2021_audit_v2.agent_v1.blocks import ModalityCommunication3D
from nnunetv2.utilities.brats2021_audit_v2.agent_v2.blocks import ModalityCommunicationV2
from nnunetv2.utilities.brats2021_audit_v2.agent_v2.generalist.blocks import GeneralistCommunication3D
from nnunetv2.utilities.brats2021_audit_v2.agent_evaluate import aggregate_case_routes
from nnunetv2.utilities.brats2021_audit_v2.missing_modality import mask_from_code, MODALITIES

root=Path(__file__).resolve().parent
torch.set_num_threads(2);torch.manual_seed(91)
states=[torch.randn(2,8,3,4,3) for _ in range(5)]
logits=[torch.randn(2,3,6,8,6) for _ in range(5)]
mask=torch.tensor([[1,1,0,0],[0,0,1,0]],dtype=torch.bool)
result={}
for local_only in (False,True):
 old=ModalityCommunicationV2(ModalityCommunication3D(8,4,local_only=local_only))
 # Nonzero correction heads are essential: equality of zero residuals alone
 # would fail to test message equivalence.
 with torch.no_grad():
  for head in old.correct:
   head[-1].weight.normal_(std=.1);head[-1].bias.normal_(std=.1)
 new=GeneralistCommunication3D(copy.deepcopy(old),8,local_only=local_only,output_gate=False,include_self=False)
 four,att4=old(logits[:4],states[:4],mask)
 five,att5=new(logits,states,torch.cat((mask,torch.zeros(2,1,dtype=torch.bool)),1))
 for a,b in zip(four,five[:4]):torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
 torch.testing.assert_close(att4,att5[:,:4,:,:4],atol=1e-6,rtol=1e-6)
 result['legacy_local' if local_only else 'legacy_comm']={'matches_old_nonzero_residual':True,'mixed_patient_masks':True}

source=root/'source_before/nnunetv2/utilities/brats2021_audit_v2/agent_evaluate.py'
node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='aggregate_case_routes')
namespace=dict(np=np,mask_from_code=mask_from_code,MODALITIES=MODALITIES)
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
for code in range(1,16):
 m=mask_from_code(code).float();w=(m/m.sum())[None].expand(3,-1)
 row={'weights':w[None].tolist(),'beta':[[.2,.3,.4]],'local_logit_rms':np.ones((4,1,3)).tolist(),'refined_logit_rms':np.ones((4,1,3)).tolist()}
 assert namespace['aggregate_case_routes']([row],'case',code)==aggregate_case_routes([row],'case',code)
result['old_four_expert_csv_exactly_unchanged_all15']=True
(root/'verification/legacy_control_equivalence.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
