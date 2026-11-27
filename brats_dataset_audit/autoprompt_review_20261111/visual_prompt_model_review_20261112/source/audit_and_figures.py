"""Read saved validation artifacts; never run inference or modify experiments."""
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import nibabel as nib
import numpy as np

OUT = Path(__file__).resolve().parents[1]
REVIEW = OUT.parent
BASE = REVIEW.parent/'interactive_val80_protocol_20261105'
RUNS = BASE/'runs/local_v2_pointbox'
KINDS = {'point':'val80_points','box':'val80_boxes','point_box':'val80_point_box'}
NAMES = {'point':'点','box':'框','point_box':'点＋框'}
REGIONS = ('WT','TC','ET')
TARGETS = ('ED','ET','NCR','joint')
COLORS = ['#00000000','#f6bc4c','#4aaff5','#ef668c']
SOURCES = {}
plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'axes.unicode_minus':False,
                     'font.size':11,'savefig.facecolor':'white'})


def read(path):
    path=Path(path);blob=path.read_bytes()
    SOURCES[str(path)]=hashlib.sha256(blob).hexdigest()
    return json.loads(blob)


def csv_read(path):
    path=Path(path);blob=path.read_bytes()
    SOURCES[str(path)]=hashlib.sha256(blob).hexdigest()
    return list(csv.DictReader(blob.decode('utf-8-sig').splitlines()))


def save_csv(name,rows):
    if not rows:return
    with (OUT/'tables'/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def array(path,reference=None):
    path=Path(path);SOURCES[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    im=nib.load(path)
    if reference is not None:
        assert im.shape==reference.shape and np.allclose(im.affine,reference.affine,rtol=0,atol=1e-5)
    values=np.asanyarray(im.dataobj)
    assert np.isfinite(values).all()
    return values,im


def dice(pred,gt):
    den=int(pred.sum())+int(gt.sum())
    return float(2*np.count_nonzero(pred & gt)/den) if den else None


def crop_for(mask,margin=15):
    xy=np.argwhere(mask.any(2))
    lo=np.maximum(xy.min(0)-margin,0)
    hi=np.minimum(xy.max(0)+margin+1,mask.shape[:2])
    return tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))


def gray_scale(mri):
    nz=mri[mri!=0]
    lo,hi=np.percentile(nz,[1,99])
    return np.clip((mri-lo)/max(float(hi-lo),1e-6),0,1)


def panel(ax,mri,labels,z,crop,*,gt=None,binary=False):
    ax.imshow(mri[(*crop,z)].T,origin='lower',cmap='gray',vmin=0,vmax=1)
    if labels is not None:
        if binary:
            view=labels[(*crop,z)].T
            err=np.zeros((*view.shape,4))
            g=gt[(*crop,z)].T
            err[view&g]=[.30,.85,.65,.60]
            err[view&~g]=[.94,.28,.55,.88]
            err[~view&g]=[.15,.70,1,.88]
            ax.imshow(err,origin='lower')
        else:
            ax.imshow(labels[(*crop,z)].T,origin='lower',cmap=ListedColormap(COLORS),vmin=0,vmax=3,alpha=.72,interpolation='nearest')
    ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)


def main():
    selected=csv_read(REVIEW/'val_results/selected_cases.csv')
    ids=[r['case_id'] for r in selected]
    assert ids==['BraTS2021_00043','BraTS2021_00054','BraTS2021_00061','BraTS2021_00340','BraTS2021_00432']
    manifest=read(BASE/'manifests/val80.json')
    cases={r['case_id']:r for r in manifest['cases']}
    records={};steps=[];scores=[];zeros=[];all80_counts={}
    for kind,directory in KINDS.items():
        rows=csv_read(RUNS/directory/'per_case_metrics.csv')
        assert len(rows)==6400
        counts=Counter()
        for r in rows:
            if r['dice'] and float(r['dice'])==0:
                counts['all_regions_zero_rows']+=1
                counts['WT_TC_ET_zero_rows']+=r['region'] in REGIONS
                zeros.append(dict(r))
        all80_counts[kind]=dict(counts)
        for c in ids:
            for target in TARGETS:
                record=read(RUNS/directory/'records'/target/f'{c}.json')
                assert record['status']=='complete'
                records[kind,target,c]=record
                for b,state in record['budgets'].items():
                    for region in REGIONS:
                        v=state['metrics'][region]['dice'];before=record['baseline'][region]['dice']
                        assert v is not None and v>0
                        scores.append(dict(case_id=c,kind=kind,target=target,budget=int(b),region=region,
                                           dice=v,dice_percent=v*100,delta_pp=(v-before)*100,
                                           actual_rounds=state['actual_rounds'],carried_forward=state['carried_forward']))
                before=record['baseline']
                for s in record['steps']:
                    p=s['prompt'];a=s['action_result'];bc=s.get('backend_constraints') or {}
                    row=dict(case_id=c,kind=kind,target=target,round=s['round_number'],
                        source_target=p['source_target'],error_kind=p['error_kind'],
                        component_voxels=p['error_component_voxels'],transition=p['transition'],
                        head=p['head'],positive=p['positive'],anchor=json.dumps(p['anchor']),
                        box_start=json.dumps(p.get('box_start')),box_stop=json.dumps(p.get('box_stop')),
                        changed_logit_voxels=a['changed_voxels'],
                        allowed_voxels=bc.get('allowed_voxels'),proposed_nonzero_voxels=bc.get('proposed_nonzero_voxels'),
                        accepted_nonzero_voxels=bc.get('accepted_nonzero_voxels'),
                        hard_click_constraints=a['hard_click_constraints'])
                    for region in REGIONS:
                        row[region+'_before_percent']=before[region]['dice']*100
                        row[region+'_after_percent']=s['metrics'][region]['dice']*100
                        row[region+'_step_delta_pp']=(s['metrics'][region]['dice']-before[region]['dice'])*100
                    steps.append(row);before=s['metrics']
    save_csv('all_targets_selected_scores.csv',scores)
    save_csv('all_targets_round_actions.csv',steps)
    save_csv('whole_val80_actual_zero_dice_rows.csv',zeros)
    mask_checks=[];selections=[];figure_paths=[]
    for c in ids:
        row=cases[c];gt,reference=array(row['gt']['path']);baseline,_=array(row['prediction']['path'],reference)
        assert np.isin(gt,[0,1,2,3]).all() and np.isin(baseline,[0,1,2,3]).all()
        mris={name:gray_scale(array(row['modalities'][name]['path'],reference)[0]) for name in ['FLAIR','T1ce']}
        predictions={}
        for kind,directory in KINDS.items():
            for b in [0,1,3,5]:
                pred,_=array(RUNS/directory/'predictions/joint'/f'budget_{b}'/f'{c}.nii.gz',reference)
                assert np.isin(pred,[0,1,2,3]).all()
                if b==0:assert np.array_equal(pred,baseline)
                if b==5:predictions[kind]=pred
                for i,r in enumerate(REGIONS):
                    v=dice(pred>i,gt>i)
                    expected=records[kind,'joint',c]['budgets'][str(b)]['metrics'][r]['dice']
                    assert abs(v-expected)<1e-12
                    mask_checks.append(dict(case_id=c,kind=kind,budget=b,region=r,dice=v,
                        baseline_region_changed_voxels=int(np.count_nonzero((pred>i)!=(baseline>i))),
                        whole_label_changed_voxels=int(np.count_nonzero(pred!=baseline))))
        crop=crop_for((gt>0)|(baseline>0))
        zs=[]
        for i,r in enumerate(REGIONS):
            errors=(baseline>i)!=(gt>i)
            n=errors.sum((0,1))
            z=int(n.argmax()) if n.max() else int((gt>i).sum((0,1)).argmax())
            zs.append(z)
            selections.append(dict(case_id=c,focus_region=r,native_axis2_slice=z,
                slice_selection='maximum baseline symmetric-difference area; fixed across methods',
                baseline_error_voxels_in_slice=int(n[z]),crop_x_start=crop[0].start,crop_x_stop=crop[0].stop,
                crop_y_start=crop[1].start,crop_y_stop=crop[1].stop,
                orientation_codes=''.join(nib.aff2axcodes(reference.affine))))
        fig,axes=plt.subplots(3,6,figsize=(18,10))
        titles=['MRI','GT','初始 mask','5点后 · joint','5框后 · joint','5轮点＋框后 · joint']
        for i,r in enumerate(REGIONS):
            mri=mris['FLAIR' if r=='WT' else 'T1ce'];z=zs[i]
            masks=[None,gt,baseline,*[predictions[k] for k in KINDS]]
            for j,mask in enumerate(masks):
                ax=axes[i,j];panel(ax,mri,mask,z,crop)
                if i==0:ax.set_title(titles[j],fontsize=12,pad=8)
                if j==0:ax.set_ylabel(f'{r} 错误最多层\nk={z}\n'+('FLAIR' if i==0 else 'T1ce'),fontsize=11)
                if j>=2:
                    d=dice(mask>i,gt>i)*100
                    ax.set_xlabel(f'{r} 3D Dice = {d:.3f}%',fontsize=11,labelpad=5)
        fig.suptitle(c+'  |  同一层面、同一裁剪，三种提示从同一初始mask独立开始',fontsize=16,y=.988)
        handles=[Patch(color=COLORS[i],label=name) for i,name in [(1,'ED 水肿'),(2,'NCR/NET 非增强核心'),(3,'ET 增强肿瘤')]]
        fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.5,.015),frameon=False,fontsize=12)
        fig.text(.5,.002,'行按WT/TC/ET初始错误面积选层；列中分数为全3D指标，不是该切片Dice。原生数组轴2，未重采样。',ha='center',fontsize=10)
        fig.subplots_adjust(left=.04,right=.995,top=.94,bottom=.08,hspace=.26,wspace=.035)
        path=OUT/'figures/cases'/f'{c}_overview.png';fig.savefig(path,dpi=170);plt.close(fig);figure_paths.append(str(path.relative_to(OUT)))
        fig,axes=plt.subplots(3,4,figsize=(13,9))
        for i,r in enumerate(REGIONS):
            mri=mris['FLAIR' if r=='WT' else 'T1ce'];z=zs[i]
            region_union=(gt>i)|(baseline>i)
            for value in predictions.values():region_union|=value>i
            region_crop=crop_for(region_union,margin=12)
            for j,mask in enumerate([baseline,*predictions.values()]):
                ax=axes[i,j];panel(ax,mri,mask>i,z,region_crop,gt=gt>i,binary=True)
                if i==0:ax.set_title(['初始','5点','5框','5轮点＋框'][j])
                if j==0:ax.set_ylabel(f'{r} | k={z}')
                ax.set_xlabel(f'{dice(mask>i,gt>i)*100:.3f}%')
        fig.suptitle(c+' | joint区域误差图',fontsize=16)
        fig.legend(handles=[Patch(color=color,label=name) for color,name in [('#4dddac','TP 正确前景'),('#f0478c','FP 多分'),('#26b3ff','FN 漏分')]],ncol=3,loc='lower center',frameon=False)
        fig.subplots_adjust(top=.905,bottom=.07,hspace=.2,wspace=.04)
        path=OUT/'figures/cases'/f'{c}_errors.png';fig.savefig(path,dpi=170);plt.close(fig);figure_paths.append(str(path.relative_to(OUT)))
        fig,axes=plt.subplots(1,3,figsize=(14,3.8))
        for ax,r in zip(axes,REGIONS):
            for kind,color,marker in [('point','#147b82','o'),('box','#e6a133','s'),('point_box','#b64b75','^')]:
                record=records[kind,'joint',c]
                values=[record['baseline'][r]['dice']*100,*[s['metrics'][r]['dice']*100 for s in record['steps']]]
                ax.plot(range(len(values)),values,label=NAMES[kind],color=color,marker=marker,lw=2,ms=4)
            ax.set_title(r);ax.set_xlabel('交互轮数（点＋框每轮含2个标注）');ax.set_ylabel('全3D Dice (%)')
            ax.grid(alpha=.2);ax.set_xticks(range(6));ax.spines[['top','right']].set_visible(False)
        axes[-1].legend();fig.suptitle(c+' | joint逐轮曲线：保留实际更新，包括退步',fontsize=14)
        fig.tight_layout();path=OUT/'figures/cases'/f'{c}_curves.png';fig.savefig(path,dpi=170);plt.close(fig);figure_paths.append(str(path.relative_to(OUT)))
        fig,axes=plt.subplots(3,5,figsize=(17,10))
        for i,kind in enumerate(KINDS):
            for j,s in enumerate(records[kind,'joint',c]['steps']):
                p=s['prompt'];x,y,z=p['anchor'];mri=mris['FLAIR' if p['head']=='WT' else 'T1ce']
                local=(slice(max(0,x-43),min(gt.shape[0],x+44)),slice(max(0,y-43),min(gt.shape[1],y+44)))
                ax=axes[i,j];panel(ax,mri,None,z,local)
                for label,color in [(1,COLORS[1]),(2,COLORS[2]),(3,COLORS[3])]:
                    binary=(gt[(*local,z)]==label).T
                    if binary.any() and not binary.all():ax.contour(binary,levels=[.5],colors=[color],linewidths=.65)
                color='#52f4bf' if p['positive'] else '#ff6a91'
                if kind!='box':ax.scatter([x-local[0].start],[y-local[1].start],marker='+' if p['positive'] else 'x',s=100,c=color,linewidths=2)
                if 'box_start' in p:
                    lo,hi=p['box_start'],p['box_stop']
                    ax.add_patch(Rectangle((lo[0]-local[0].start-.5,lo[1]-local[1].start-.5),hi[0]-lo[0],hi[1]-lo[1],fill=False,ec=color,lw=1.6))
                ax.set_title(f'第{j+1}轮 · {p["source_target"]} · {p["head"]}{"+" if p["positive"] else "−"}',fontsize=11)
                ax.set_xlabel(f'{p["transition"]} | k={z}\n错误块 {p["error_component_voxels"]} 体素',fontsize=10)
                if j==0:ax.set_ylabel(NAMES[kind],fontsize=13)
        fig.suptitle(c+' | 五轮实际提示位置（各格为该轮提示所在层面）',fontsize=16,y=.99)
        fig.text(.5,.014,'底图为所操作头使用的MRI；轮廓仅用于展示GT。绿色=正提示，粉色=负提示；没有显示未保存的逐轮mask。',ha='center',fontsize=11)
        fig.subplots_adjust(left=.04,right=.995,top=.94,bottom=.08,wspace=.08,hspace=.32)
        path=OUT/'figures/prompts'/f'{c}_five_rounds.png';fig.savefig(path,dpi=170);plt.close(fig);figure_paths.append(str(path.relative_to(OUT)))
        print('Saved figures and verified 12 snapshots:',c,flush=True)
    save_csv('joint_snapshot_mask_changes.csv',mask_checks)
    save_csv('visualization_slice_selection.csv',selections)
    # Compare dedicated ET trajectories with joint, including negative outcomes.
    comparisons=[]
    for c in ids:
        for kind in KINDS:
            j,e=records[kind,'joint',c],records[kind,'ET',c]
            comparisons.append(dict(case_id=c,kind=kind,baseline_ET_percent=j['baseline']['ET']['dice']*100,
                joint_ET_5_percent=j['budgets']['5']['metrics']['ET']['dice']*100,
                ET_only_5_percent=e['budgets']['5']['metrics']['ET']['dice']*100,
                joint_selected_sources='/'.join(s['prompt']['source_target'] for s in j['steps']),
                joint_selected_heads='/'.join(s['prompt']['head'] for s in j['steps'])))
    save_csv('joint_vs_ET_only.csv',comparisons)
    # Explicitly enumerate class transitions using the implementation's rule.
    transitions=[]
    classes=['BG','ED','NCR','ET']
    for a in range(4):
        for b in range(4):
            if a==b:continue
            pos=b>a;head=REGIONS[b-1 if pos else b]
            transitions.append(dict(transition=classes[a]+'->'+classes[b],head=head,polarity='+' if pos else '-'))
    save_csv('atomic_transition_to_head.csv',transitions)
    report={'selected_cases':ids,'selected_WT_TC_ET_actual_zero_rows':0,
        'whole_val80_zero_counts':all80_counts,'joint_NIfTI_snapshots_recomputed':60,
        'selected_target_trajectories':len(records),'round_actions':len(steps),
        'whole_val80_zero_rows':len(zeros),'figure_paths':figure_paths,
        'no_training_or_model_inference':True,
        'changed_voxels_in_action_log_means_logit_changes':True,
        'mask_audit_is_exact_binary_region_difference_not_rounded_Dice':True,
        'source_sha256':SOURCES}
    (OUT/'audit_verification.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['source_sha256','figure_paths']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
