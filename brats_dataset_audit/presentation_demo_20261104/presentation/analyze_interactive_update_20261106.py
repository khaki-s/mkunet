"""Audit completed pilot records and draw figures from saved NIfTI predictions.

CPU only. Does not run a model, change an experiment, or select results by Dice.
"""
from pathlib import Path
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/brats_ppt_mpl_20261106')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import nibabel as nib
import numpy as np
from scipy.ndimage import label, generate_binary_structure, distance_transform_edt

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / 'interactive_val80_protocol_20261105'
OUT = HERE / 'interactive_update_20261106'
ASSETS = OUT / 'assets'
ASSETS.mkdir(parents=True, exist_ok=True)
KINDS = {'point': 'pilot2_points', 'box': 'pilot2_boxes', 'point_box': 'pilot2_point_box'}
REGIONS = ['WT', 'TC', 'ET', 'ED', 'NCR']
COLORS = {'point': '#007D85', 'box': '#BD6234', 'point_box': '#7755A0'}
LABELS = {'point': 'Point', 'box': 'Box', 'point_box': 'Point + box'}
plt.rcParams.update({'font.size': 14, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})


def read(path):
    return json.loads(path.read_text())


def save_fig(fig, name):
    fig.savefig(ASSETS / (name + '.png'), dpi=190, bbox_inches='tight', facecolor='white')
    fig.savefig(ASSETS / (name + '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


manifest = read(EXP / 'manifests/val80.json')
initial = read(EXP / 'legacy_best_val80_mask15/manifest.json')
records, runs, summaries = {}, {}, {}
rows = []
for kind, folder in KINDS.items():
    runroot = EXP / 'runs/local_v2_pointbox' / folder
    run, summary = read(runroot / 'run.json'), read(runroot / 'summary.json')
    assert run['status'] == 'complete' and summary['run_status'] == 'complete'
    assert run['pilot'] and summary['pilot'] and not summary['valid_for_full_cohort_reporting']
    assert summary['coverage']['complete_pairs'] == 8
    assert summary['coverage']['failed_pairs'] == summary['coverage']['missing_pairs'] == 0
    runs[kind], summaries[kind] = run, summary
    records[kind] = {}
    for path in sorted((runroot / 'records').glob('*/*.json')):
        r = read(path)
        assert r['status'] == 'complete'
        records[kind][(r['case_id'], r['target'])] = r
        for budget, b in r['budgets'].items():
            for region in REGIONS:
                rows.append(dict(kind=kind, case_id=r['case_id'], target=r['target'],
                    budget=int(budget), region=region, dice=b['metrics'][region]['dice'],
                    baseline=r['baseline'][region]['dice'],
                    delta_pp=100*(b['metrics'][region]['dice']-r['baseline'][region]['dice']),
                    actual_annotations=b['actual_prompts'], actual_rounds=b['actual_rounds'],
                    actual_points=b['actual_points'], actual_boxes=b['actual_boxes']))
    for g in summary['groups']:
        subset=[r for r in rows if r['kind']==kind and r['target']==g['target']
                and r['budget']==g['budget'] and r['region']==g['region']]
        assert len(subset) == 2
        assert abs(np.mean([r['dice'] for r in subset])-g['dice_mean']) < 1e-12
        assert abs(np.mean([r['delta_pp'] for r in subset])-g['mean_delta_pp']) < 1e-10

cases = runs['point']['case_ids']
assert all(run['case_ids'] == cases for run in runs.values())
science = [{k:v for k,v in run['science'].items() if k!='prompt_kind'} for run in runs.values()]
assert science[0] == science[1] == science[2]
with (OUT/'all_pilot_metrics.csv').open('w', newline='') as f:
    writer=csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def group(kind, target, budget, region):
    return next(x for x in summaries[kind]['groups']
                if (x['target'],x['budget'],x['region'])==(target,budget,region))


def value(kind, region, budget=5, target='joint'):
    return group(kind, target, budget, region)['dice_mean']*100


fig, axes=plt.subplots(1,3, figsize=(12.7,4.1))
for ax, region in zip(axes, ['ED','ET','NCR']):
    for kind in KINDS:
        budgets=[0,1,3,5]
        ax.plot(budgets,[value(kind,region,b) for b in budgets],'-o',lw=2,
                color=COLORS[kind],label=LABELS[kind])
    ax.set_title(region,weight='bold'); ax.set_xticks([0,1,3,5]); ax.grid(alpha=.18)
    ax.set_xlabel('Interaction rounds'); ax.set_ylabel('Mean Dice (%)')
axes[0].legend(fontsize=12, loc='best')
fig.tight_layout(); save_fig(fig,'joint_round_curves')

fig, axes=plt.subplots(1,3,figsize=(12.7,4.2))
heatmaps=[]
for ax,kind in zip(axes,KINDS):
    targets=['ED','ET','NCR','joint']
    matrix=np.array([[group(kind,t,5,r)['mean_delta_pp'] for r in REGIONS] for t in targets])
    im=ax.imshow(matrix,cmap='RdBu',vmin=-2.0,vmax=2.0,aspect='auto')
    for i in range(4):
        for j in range(5):
            ax.text(j,i,f'{matrix[i,j]:+.2f}',ha='center',va='center',fontsize=11.5,
                    color='white' if abs(matrix[i,j])>1.25 else '#23384B')
    ax.set_xticks(range(5),REGIONS);ax.set_yticks(range(4),targets);ax.set_title(LABELS[kind],weight='bold')
    ax.set_xticks(np.arange(-.5,5,1),minor=True)
    ax.set_yticks(np.arange(-.5,4,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1.5)
    ax.tick_params(which='minor',bottom=False,left=False)
    heatmaps.append({'kind':kind,'targets':targets,'regions':REGIONS,'delta_pp':matrix.tolist()})
fig.subplots_adjust(wspace=.3,right=.92,top=.88,bottom=.12)
cb=fig.colorbar(im,ax=axes,location='right',fraction=.025,pad=.02);cb.set_label('Change vs initial (pp)')
save_fig(fig,'all_target_delta_heatmap')

equal_budget=[]
for kind in KINDS:
    index=1 if kind=='point_box' else 3
    equal_budget.append({'kind':kind,'rounds':index+1,'annotations':4,
        'dice':{r:float(np.mean([records[kind][(c,'joint')]['steps'][index]['metrics'][r]['dice'] for c in cases]))*100 for r in REGIONS}})
fig,axes=plt.subplots(1,3,figsize=(12.7,4.1))
for ax,region in zip(axes,['ED','ET','NCR']):
    for kind in KINDS:
        n=2 if kind=='point_box' else 1
        ys=[np.mean([records[kind][(c,'joint')]['baseline'][region]['dice'] for c in cases])*100]
        ys += [np.mean([records[kind][(c,'joint')]['steps'][s]['metrics'][region]['dice'] for c in cases])*100 for s in range(5)]
        ax.plot(np.arange(6)*n,ys,'-o',color=COLORS[kind],label=LABELS[kind],lw=2)
    ax.axvline(4,color='#8897A5',ls='--',lw=1);ax.set_title(region,weight='bold')
    ax.set_xlabel('New annotations (point / box = one each)');ax.set_ylabel('Mean Dice (%)');ax.grid(alpha=.18)
axes[0].legend(fontsize=12);fig.tight_layout();save_fig(fig,'joint_annotation_curves')

loaded={}
qualitative=[]
for case in cases:
    row=next(r for r in manifest['cases'] if r['case_id']==case)
    reference=nib.load(row['prediction']['path'])
    pred=np.asarray(reference.dataobj,dtype=np.uint8)
    gtimg=nib.load(row['gt']['path']);gt=np.asarray(gtimg.dataobj,dtype=np.uint8)
    assert pred.shape==gt.shape and np.allclose(reference.affine,gtimg.affine)
    flair=nib.load(row['modalities']['FLAIR']['path']).get_fdata(dtype=np.float32)
    t1ce=nib.load(row['modalities']['T1ce']['path']).get_fdata(dtype=np.float32)
    final={}
    for kind,folder in KINDS.items():
        path=EXP/'runs/local_v2_pointbox'/folder/'predictions/joint/budget_5'/f'{case}.nii.gz'
        image=nib.load(path);a=np.asarray(image.dataobj,dtype=np.uint8)
        assert a.shape==pred.shape and np.allclose(image.affine,reference.affine)
        for region,values in {'WT':(1,2,3),'TC':(2,3),'ET':(3,),'ED':(1,),'NCR':(2,)}.items():
            p=np.isin(a,values);g=np.isin(gt,values)
            dice=2*np.count_nonzero(p&g)/(np.count_nonzero(p)+np.count_nonzero(g))
            assert abs(dice-records[kind][(case,'joint')]['budgets']['5']['metrics'][region]['dice'])<1e-12
        final[kind]=a
        qualitative.append({'case_id':case,'kind':kind,
            'ncr_to_et_voxels':int(np.count_nonzero((pred==2)&(a==3))),
            'gt_ncr_lost_to_et':int(np.count_nonzero((pred==2)&(gt==2)&(a==3)))})
    loaded[case]={'pred':pred,'gt':gt,'flair':flair,'t1ce':t1ce,'final':final,'reference':reference}

palette=np.array([[0,0,0,0],[0,.75,.85,.55],[.95,.62,.15,.7],[.85,.23,.55,.7]])
def base(ax, volume, z, bounds=None):
    a=volume[:,:,z].T
    nonzero=volume[volume>0]
    lo,hi=np.percentile(nonzero,[1,99])
    ax.imshow(a,cmap='gray',vmin=lo,vmax=hi,origin='lower',interpolation='nearest')
    if bounds:
        ax.set_xlim(bounds[:2]);ax.set_ylim(bounds[2:])
    ax.set_xticks([]);ax.set_yticks([])

def overlay(ax,labels,z):
    ax.imshow(palette[labels[:,:,z]].transpose(1,0,2),origin='lower',interpolation='nearest')

prompt_examples=[]
for case in cases:
    d=loaded[case];pred,gt=d['pred'],d['gt']
    p=records['point_box'][(case,'joint')]['steps'][0]['prompt']
    x,y,z=p['anchor'];v={'ED':1,'NCR':2,'ET':3}[p['source_target']]
    errors=(gt==v)&(pred!=v) if p['error_kind']=='FN' else (pred==v)&(gt!=v)
    comps,_=label(errors,generate_binary_structure(3,1));component=comps==comps[x,y,z]
    assert int(component.sum())==p['error_component_voxels']
    edt=distance_transform_edt(np.pad(component,1),sampling=np.linalg.norm(d['reference'].affine[:3,:3],axis=0))[1:-1,1:-1,1:-1]
    assert edt[x,y,z]==edt.max()
    transition=component[:,:,z]&(pred[:,:,z]==p['pred_class'])&(gt[:,:,z]==p['gt_class'])
    objects,_=label(transition,generate_binary_structure(2,1));local=objects==objects[x,y]
    coords=np.argwhere(local)
    raw_start=[max(0,int(coords[:,i].min())-2) for i in range(2)]
    raw_stop=[min(pred.shape[i],int(coords[:,i].max())+3) for i in range(2)]
    bounds=(x-33,x+33,y-33,y+33)
    raw=d['flair'] if p['head']=='WT' else d['t1ce']
    fig,axes=plt.subplots(1,4,figsize=(12.8,3.8))
    for ax in axes:base(ax,raw,z,bounds)
    overlay(axes[0],pred,z);axes[0].set_title('Initial prediction')
    overlay(axes[1],gt,z);axes[1].set_title('GT (simulator only)')
    err=np.zeros((*component.shape[:2],4));err[component[:,:,z]]=[1,.2,.45,.8]
    axes[2].imshow(err.transpose(1,0,2),origin='lower');axes[2].set_title('Largest 3D error, slice')
    plane_edt=np.ma.masked_where(~component[:,:,z],edt[:,:,z])
    axes[3].imshow(plane_edt.T,origin='lower',cmap='magma',alpha=.8);axes[3].set_title('Interior point + 2D box')
    ax=axes[3]
    ax.add_patch(Rectangle((raw_start[0]-.5,raw_start[1]-.5),raw_stop[0]-raw_start[0],raw_stop[1]-raw_start[1],fill=False,ls='--',lw=1.5,edgecolor='#FFC758'))
    a,b=p['box_start'],p['box_stop']
    ax.add_patch(Rectangle((a[0]-.5,a[1]-.5),b[0]-a[0],b[1]-a[1],fill=False,lw=2,edgecolor='#00FFFF'))
    ax.plot(x,y,'+',color='white',ms=12,mew=2)
    fig.suptitle(f"{case} / round 1 / {p['transition']} / {p['head']} {'+' if p['positive'] else '-'} / k={z}",fontsize=12)
    fig.tight_layout();save_fig(fig,'prompt_'+case[-5:])
    prompt_examples.append({'case_id':case,'prompt':p,'initial_padded_start':raw_start,
        'initial_padded_stop':raw_stop,'distance_at_anchor_mm':float(edt[x,y,z]),
        'voxel_shape':list(pred.shape),'spacing_mm':nib.affines.voxel_sizes(d['reference'].affine).tolist()})

d=loaded[cases[0]];z=85
fig,axes=plt.subplots(1,4,figsize=(12.7,4.0))
for ax in axes:base(ax,d['flair'],z,(50,170,95,215))
overlay(axes[0],d['pred'],z);axes[0].set_title('M0: BG / ED / NCR / ET')
for ax,name,mask in zip(axes[1:],['WT = {1,2,3}','TC = {2,3}','ET = {3}'],[d['pred']>0,d['pred']>1,d['pred']>2]):
    color=np.zeros((*mask.shape[:2],4));color[mask[:,:,z]]=[0,.8,.83,.62]
    ax.imshow(color.transpose(1,0,2),origin='lower');ax.set_title(name)
fig.tight_layout();save_fig(fig,'mask_to_nested_heads')

d=loaded[cases[1]]
bad=(d['pred']==2)&(d['gt']==2)&(d['final']['point_box']==3)
z=int(np.argmax(bad.sum(axis=(0,1))))
coords=np.argwhere(bad[:,:,z]);x,y=coords.mean(axis=0)
bounds=(x-30,x+30,y-30,y+30)
fig,axes=plt.subplots(1,5,figsize=(12.8,3.7))
arrays=[d['gt'],d['pred'],d['final']['point'],d['final']['box'],d['final']['point_box']]
for ax,title,arr in zip(axes,['GT','Initial','5 points','5 boxes','5 point+box rounds'],arrays):
    base(ax,d['t1ce'],z,bounds);overlay(ax,arr,z);ax.set_title(title,fontsize=12)
    if arr is d['final']['point_box']:
        ax.contour(bad[:,:,z].T,levels=[.5],colors='white',linewidths=.8,origin='lower')
fig.suptitle(f'BraTS2021_00022 / slice k={z} / orange=NCR; pink=ET; cyan=ED',fontsize=12)
fig.tight_layout();save_fig(fig,'case_00022_ncr_tradeoff')

joint_rows=[]
for region in REGIONS:
    joint_rows.append({'region':region,'baseline':group('point','joint',0,region)['dice_mean']*100,
        **{kind:{'dice':value(kind,region),'delta_pp':group(kind,'joint',5,region)['mean_delta_pp'],
        'improved_n':group(kind,'joint',5,region)['improved_n'],
        'degraded_n':group(kind,'joint',5,region)['degraded_n']} for kind in KINDS}})
timings=[]
for kind in KINDS:
    g=next(x for x in summaries[kind]['timing_groups'] if x['target']=='joint' and x['budget']==5)
    timings.append({'kind':kind,**g})
report={'date':'2026-11-06','cohort':'two-case development pilot, not full val80 or test100',
    'case_ids':cases,'targets':['ED','ET','NCR','joint'],'runs':{
        k:{'folder':str(EXP/'runs/local_v2_pointbox'/KINDS[k]),'identity':r['identity'],
           'complete_pairs':summaries[k]['coverage']['complete_pairs'],'pilot':True,
           'valid_for_full_cohort_reporting':False} for k,r in runs.items()},
    'protocol':read(EXP/'protocol_local_correction_v2.json'),
    'initial_provenance':initial['contract']['provenance'],
    'joint_five_rounds':joint_rows,'equal_four_annotations':equal_budget,
    'all_targets':heatmaps,'timings':timings,'prompt_examples':prompt_examples,
    'ncr_tradeoff':qualitative,'ncr_display_slice':z,
    'verification':{'all_240_group_means_recomputed_from_records':True,
        'same_scientific_configuration_except_prompt_kind':True,
        'saved_joint_budget5_nifti_dice_recomputed':True,
        'prompt_component_and_distance_max_verified':True,
        'new_gpu_inference':False},
    'sources':[str(EXP/'manifests/val80.json'),str(EXP/'legacy_best_val80_mask15/manifest.json'),
        'https://github.com/MIC-DKFZ/nnInteractive',
        'https://github.com/MIC-DKFZ/nnInteractive/blob/master/nnInteractive/inference/inference_session.py',
        'https://arxiv.org/abs/2503.08373',
        'https://arxiv.org/abs/2610.31080','https://github.com/MIC-DKFZ/nninteractive-agent']}
(OUT/'measured_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({'status':'audited','cases':cases,'trajectories':24,'metric_rows':len(rows),
                  'assets':len(list(ASSETS.glob('*.png'))),'ncr_tradeoff':qualitative},ensure_ascii=False,indent=2))
