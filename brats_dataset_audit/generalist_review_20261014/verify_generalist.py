"""Bounded CPU regression checks; no patient training and no production writes."""
import copy
import gc
import json
import os
from pathlib import Path
import tempfile
import traceback

WORK = Path(tempfile.mkdtemp(prefix='brats_generalist_check_'))
os.environ['nnUNet_results'] = str(WORK / 'results')
os.environ['BRATS_DIAG_EVERY'] = '1'
os.environ['BRATS_ABLATE_EVERY'] = '0'
import torch
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.brats2021_audit_v2.agent_v2.generalist.network import build_generalist_network
from nnunetv2.utilities.brats2021_audit_v2.agent_v2.generalist.blocks import GeneralistCommunication3D
from nnunetv2.utilities.brats2021_audit_v2.agent_v2.generalist.losses import observed_expert_loss
from nnunetv2.utilities.brats2021_audit_v2.agent_v2.generalist.diagnostics import GeneralistRoutingAccumulator
from nnunetv2.utilities.brats2021_audit_v2.agent_v2.network import build_agent_v2_network
from nnunetv2.utilities.brats2021_audit_v2.agent_v2.blocks import ModalityCommunicationV2
from nnunetv2.utilities.brats2021_audit_v2.agent_v1.blocks import ModalityCommunication3D
from nnunetv2.utilities.brats2021_audit_v2.agent_v1.losses import positive_region_loss
from nnunetv2.utilities.brats2021_audit_v2.agent_v1.diagnostics import output_summary
from nnunetv2.utilities.brats2021_audit_v2.agent_evaluate import aggregate_case_routes
from nnunetv2.utilities.brats2021_audit_v2.agent_integration_check import batch_for
from nnunetv2.utilities.brats2021_audit_v2.reproducibility import seed_experiment, state_digest
from nnunetv2.utilities.brats2021_audit_v2.missing_modality import mask_from_code
from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name
from nnunetv2.training.nnUNetTrainer.variants.brats2021_audit import nnUNetTrainer_BraTSAgentGeneralistV2Loss300 as registry

OUT = Path(__file__).parent / 'verification/generalist_checks.json'
report = {'status': 'running', 'device': 'cpu', 'synthetic_patch': [64,64,32], 'formal_training_started': False}
def save():
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')

def block_checks():
    seed_experiment(10)
    states = [torch.randn(1,8,3,4,3) for _ in range(5)]
    logits = [torch.randn(1,3,6,8,6) for _ in range(5)]
    mask = torch.tensor([[1,0,0,0,1]],dtype=torch.bool)
    module = GeneralistCommunication3D(ModalityCommunicationV2(ModalityCommunication3D(8,4)), 8)
    out, attention = module(logits, states, mask)
    assert all(torch.equal(a,b) for a,b in zip(out,logits))
    assert torch.equal(attention[:,[1,2,3]],torch.zeros_like(attention[:,[1,2,3]]))
    assert attention[0,0,:,0].min()>0 and attention[0,0,:,4].min()>0
    target=torch.rand_like(logits[0]); optimizer=torch.optim.SGD(module.parameters(),lr=.1)
    grad_rows=[]
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        out,_=module(logits,states,mask)
        loss,_=observed_expert_loss(out,target,mask,positive_region_loss);loss.backward()
        grad_rows.append({n:sum(float(p.grad.abs().sum()) for p in getattr(module,n).parameters() if p.grad is not None)
                          for n in ('query','key','value','gate','correct')})
        optimizer.step()
    assert all(grad_rows[-1][n]>0 for n in grad_rows[-1]),grad_rows
    out,a=module(logits,states,mask,sender_mask=torch.zeros_like(mask))
    assert torch.isfinite(torch.stack(out)).all() and torch.count_nonzero(a)==0
    # Match local parameters; changing a peer cannot change another receiver.
    module.local_only=True
    first,_=module(logits,states,mask)
    changed=list(states);changed[4]=changed[4]+20
    second,a=module(logits,changed,mask)
    torch.testing.assert_close(first[0],second[0],rtol=0,atol=0)
    assert torch.count_nonzero(a[0,0,:,4])==0
    module.include_self=False
    _,a=module(logits,states,mask)
    assert torch.count_nonzero(a)==0
    return {'identity_at_initialization':True,'zero_source_finite':True,'local_isolation':True,
            'q_k_gate_gradients_with_one_physical_modality':grad_rows}

def network_checks(config):
    seed_experiment(0); old=build_agent_v2_network(config,communication=True)
    old_state={n:p.clone() for n,p in old.state_dict().items() if n.startswith(('encoder.','decoder.','semantic.experts.'))}
    del old;gc.collect()
    seed_experiment(0); net=build_generalist_network(config,communication=True).eval();net.set_epoch(119)
    assert all(torch.equal(net.state_dict()[n],p) for n,p in old_state.items())
    del old_state
    x=torch.randn(1,4,*config.patch_size);acc=GeneralistRoutingAccumulator();calls=[0]*5
    hooks=[e.register_forward_hook(lambda m,a,o,i=i:calls.__setitem__(i,calls[i]+1)) for i,e in enumerate(net.semantic.experts)]
    with torch.no_grad():
        for code in range(1,16):
            mask=mask_from_code(code)[None];before=list(calls)
            parts=net(x,True,modality_mask=mask);acc.add(parts)
            assert parts['weights'].shape==(1,3,5)
            assert torch.allclose(parts['weights'].sum(-1),torch.ones(1,3))
            assert torch.count_nonzero(parts['weights'].masked_select(~parts['expert_mask'][:,None]))==0
            assert [a-b for a,b in zip(calls,before)]==mask[0].int().tolist()+[1]
            noisy=x.clone();noisy[:,~mask[0]]=torch.randn_like(noisy[:,~mask[0]])*100
            again=net(noisy,True,modality_mask=mask)
            torch.testing.assert_close(parts['final'],again['final'],rtol=0,atol=0)
            rows=aggregate_case_routes([output_summary(parts)],'synthetic',code)
            assert len(rows)==15 and sum(r['modality']=='Generalist' for r in rows)==3
            assert torch.isfinite(parts['final']).all()
        try:net(x,modality_mask=torch.zeros(1,4,dtype=torch.bool))
        except ValueError:pass
        else:raise AssertionError('all-missing input accepted')
    for h in hooks:h.remove()
    assert len(acc.finish())==15
    count=sum(p.numel() for p in net.parameters());del net;gc.collect()
    return {'all15_sparse_execution_hidden_input_invariance':True,'five_expert_route_export':True,
            'original_joint_and_four_experts_initialization_preserved':True,'all_missing_rejected':True,
            'small_network_parameters':count}

def trainer_checks(plans,dataset):
    results={}
    classes=[getattr(registry,n) for n in dir(registry) if n.startswith('nnUNetTrainer_')]
    def make(cls):
        t=cls(copy.deepcopy(plans),'3d_fullres',0,dataset,device=torch.device('cpu'))
        t.num_iterations_per_epoch=1;t.initialize()
        assert str(t.output_folder).startswith(str(WORK/'results'))
        return t
    for cls in classes:
        assert recursive_find_trainer_class_by_name(cls.__name__) is cls
        t=make(cls);batch=batch_for(t,batch_size=1)
        params=[id(p) for g in t.optimizer.param_groups for p in g['params']]
        assert len(params)==len(set(params))==len(list(t.network.parameters()))
        t.current_epoch=119;t._agent_steps=119;t.on_train_epoch_start()
        r=t.train_step(batch);assert torch.isfinite(torch.as_tensor(r['loss']))
        # Exercise the inherited nnU-Net collator, not only forward/backward.
        t.on_train_epoch_end([r])
        assert t.network.semantic.experts[4].encoder_stages[0][0].weight.grad is not None
        results[cls.__name__]={'finite_optimizer_step':True,'contract':t.training_contract(),
                              'loss':float(r['loss']),'generalist_gradient_present':True}
        if cls is registry.nnUNetTrainer_BraTSAgentGeneralistV2Loss300:
            phases=[]
            for epoch in (49,99,119):
                t.current_epoch=epoch;t._agent_steps=epoch;t.on_train_epoch_start();t.train_step(batch)
                path=WORK/f'checkpoint_{epoch}.pth';t.save_checkpoint(path)
                restored=make(cls);restored.load_checkpoint(path)
                assert state_digest(t.network)==state_digest(restored.network)
                t.current_epoch=epoch+1
                for model in (t,restored):model.on_train_epoch_start();model.train_step(batch)
                assert state_digest(t.network)==state_digest(restored.network)
                phases.append({'epoch':epoch,'resumed_next_step_bitwise_equal':True})
                del restored;gc.collect()
            results[cls.__name__]['resume_phases']=phases
            from nnunetv2.utilities.brats2021_audit_v2.agent_v2.generalist.diagnostics import generalist_summary, generalist_interventions
            t.network.eval()
            with torch.no_grad():
                p=t.network(batch['data'],True,modality_mask=torch.tensor([[1,0,0,1]],dtype=torch.bool))
                diag=generalist_summary(t.network,p,include_gradients=False)
                assert 'gradients' not in diag
                probe=generalist_interventions(t.network,p,batch['target'][0])
                assert 'remove_output_Generalist' in probe['interventions']
                assert 'remove_messages_from_Generalist' in probe['interventions']
            results[cls.__name__]['validation_interventions_and_no_stale_gradients']=True
        del t,batch;gc.collect()
    return results

if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path('/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021')
    plans=json.loads((root/'nnUNetPlans.json').read_text());plans['continue_training']=False
    dataset=json.loads((root/'dataset.json').read_text())
    config=plans['configurations']['3d_fullres'];config['patch_size']=[64,64,32];config['batch_size']=2
    config['architecture']['arch_kwargs']['features_per_stage']=[8,16,32,64,80,80]
    save()
    try:
        report['blocks']=block_checks();save();print('block checks passed',flush=True)
        report['network']=network_checks(PlansManager(plans).get_configuration('3d_fullres'));save();print('network checks passed',flush=True)
        report['trainers']=trainer_checks(plans,dataset);report['status']='passed'
    except BaseException:
        report['status']='failed';report['error']=traceback.format_exc();raise
    finally:save()
