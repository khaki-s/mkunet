"""Render region masks and independently recompute full-cohort saved Dice.

Read-only on the original validation run: no model loading or inference.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import hashlib
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np

OUT=Path(__file__).resolve().parents[1]
PARENT=OUT.parent
REVIEW=PARENT.parent
BASE=REVIEW.parent/'interactive_val80_protocol_20261105'
RUNS=BASE/'runs/local_v2_pointbox'
KINDS={'point':'val80_points','box':'val80_boxes','point_box':'val80_point_box'}
NAMES={'point':'点','box':'框','point_box':'点＋框'}
REGIONS=('WT','TC','ET')
TARGETS=('ED','ET','NCR','joint')
BUDGETS=(0,1,3,5)
COLORS={'WT':'#3ab58f','TC':'#439bdf','ET':'#e75c8a'}
LABELS={'WT':'全肿瘤','TC':'肿瘤核心','ET':'增强肿瘤'}
EPS=1e-6
SOURCES={}
plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],
    'axes.unicode_minus':False,'font.size':11,'pdf.fonttype':42,'savefig.facecolor':'white'})


def read(path):
    path=Path(path);blob=path.read_bytes();SOURCES[str(path)]=hashlib.sha256(blob).hexdigest()
    return json.loads(blob)


def csv_read(path):
    path=Path(path);blob=path.read_bytes();SOURCES[str(path)]=hashlib.sha256(blob).hexdigest()
    return list(csv.DictReader(blob.decode('utf-8-sig').splitlines()))


def write_csv(name,rows):
    with (OUT/'tables'/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',
        *['| '+' | '.join(map(str,r))+' |' for r in rows]])


def number(s):return float(s) if s is not None and s!='' else None
def close(a,b):
    a,b=number(a),number(b)
    assert (a is None and b is None) or (a is not None and b is not None and abs(a-b)<1e-11),(a,b)


def image_array(path,reference=None,*,is_label=True):
    path=Path(path);SOURCES[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    im=nib.load(path)
    if reference is not None:
        assert im.shape==reference.shape and np.allclose(im.affine,reference.affine,rtol=0,atol=1e-5),str(path)
    if is_label:
        a=np.asanyarray(im.dataobj)
        assert a.ndim==3 and np.isin(a,(0,1,2,3)).all(),str(path)
        a=a.astype(np.uint8,copy=False)
    else:
        a=im.get_fdata(dtype=np.float32)
        assert np.isfinite(a).all()
    return a,im


def region_metrics(pred,gt):
    # One exact 4x4 confusion matrix gives all three nested-region metrics.
    matrix=np.bincount((gt.astype(np.int16)*4+pred).ravel(),minlength=16).reshape(4,4)
    result={}
    for i,r in enumerate(REGIONS,1):
        ref=int(matrix[i:,:].sum());n_pred=int(matrix[:,i:].sum());tp=int(matrix[i:,i:].sum())
        result[r]=dict(dice=2*tp/(ref+n_pred) if ref+n_pred else None,n_ref=ref,n_pred=n_pred,tp=tp)
    return result


def prepare_metrics(manifest):
    expected={r['case_id'] for r in manifest['cases']};assert len(expected)==80
    init={(r['case_id'],r['region']):number(r['dice']) for r in csv_read(BASE/'legacy_best_val80_mask15/per_case_metrics.csv')}
    idx={};records={};coverage={}
    for kind,directory in KINDS.items():
        folder=RUNS/directory;run=read(folder/'run.json');summary=read(folder/'summary.json')
        assert run['status']=='complete' and summary['valid_for_full_cohort_reporting']
        assert set(run['case_ids'])==expected and len(run['case_ids'])==80
        assert run['science']['prompt_kind']==kind
        assert run['science']['protocol']['budgets']==list(BUDGETS)
        assert run['science']['initial_checkpoint_sha256']==manifest['initialization']['checkpoint_sha256']
        raw=csv_read(folder/'per_case_metrics.csv');assert len(raw)==6400
        for row in raw:
            key=(kind,row['target'],row['case_id'],row['region'],int(row['budget']))
            assert key not in idx;idx[key]=row
            close(row['baseline_dice'],init[row['case_id'],row['region']])
            if row['budget']=='0':close(row['dice'],row['baseline_dice'])
        for target in TARGETS:
            for b in BUDGETS:
                for r in REGIONS:
                    group=[idx[kind,target,c,r,b] for c in sorted(expected)]
                    assert all(number(x['dice']) is not None and 0<=float(x['dice'])<=1 for x in group)
        # Raw joint JSON is an independent serialization from the flat table.
        for c in sorted(expected):
            record=read(folder/'records/joint'/f'{c}.json')
            assert record['status']=='complete' and record['target']=='joint'
            for b in BUDGETS:
                for r in REGIONS:close(record['budgets'][str(b)]['metrics'][r]['dice'],idx[kind,'joint',c,r,b]['dice'])
            records[kind,c]=record
        # Cross-check every WT/TC/ET summary group, including separate targets.
        for group in csv_read(folder/'region_summary.csv'):
            if group['region'] not in REGIONS:continue
            values=[float(idx[kind,group['target'],c,group['region'],int(group['budget'])]['dice']) for c in sorted(expected)]
            close(np.mean(values),group['dice_mean'])
        coverage[kind]={'complete_patients':80,'raw_metric_rows':len(raw),'joint_records':80}
    return idx,records,coverage


def summarize(idx,cases):
    rng=np.random.default_rng(20261113)
    bootstrap=rng.integers(0,80,size=(5000,80))
    summary=[];paired=[]
    for kind in KINDS:
        for target in TARGETS:
            baseline=np.array([[float(idx[kind,target,c,r,0]['dice']) for r in REGIONS] for c in cases])
            for b in BUDGETS:
                after=np.array([[float(idx[kind,target,c,r,b]['dice']) for r in REGIONS] for c in cases])
                for column,r in enumerate((*REGIONS,'Macro')):
                    before=baseline[:,column] if column<3 else baseline.mean(1)
                    current=after[:,column] if column<3 else after.mean(1)
                    delta=current-before
                    ci=np.percentile(delta[bootstrap].mean(1)*100,[2.5,97.5])
                    summary.append(dict(kind=kind,prompt=NAMES[kind],target=target,budget=b,region=r,n=80,
                        baseline_percent=float(before.mean()*100),dice_percent=float(current.mean()*100),
                        delta_pp=float(delta.mean()*100),median_delta_pp=float(np.median(delta)*100),
                        bootstrap_95ci_low_pp=float(ci[0]),bootstrap_95ci_high_pp=float(ci[1]),
                        improved=int((delta>EPS).sum()),degraded=int((delta<-EPS).sum()),
                        unchanged=int((np.abs(delta)<=EPS).sum()),
                        exact_zero_delta_n=int((delta==0).sum()),
                        actual_points_mean=float(np.mean([float(idx[kind,target,c,'WT',b]['actual_points']) for c in cases])),
                        actual_boxes_mean=float(np.mean([float(idx[kind,target,c,'WT',b]['actual_boxes']) for c in cases]))))
                    for i,c in enumerate(cases):
                        paired.append(dict(case_id=c,kind=kind,target=target,budget=b,region=r,
                            baseline_dice=float(before[i]),dice=float(current[i]),delta_pp=float(delta[i]*100)))
    write_csv('val80_all_targets_summary.csv',summary)
    write_csv('val80_all_targets_per_case_paired.csv',paired)
    joint=[r for r in summary if r['target']=='joint']
    write_csv('val80_joint_summary_0_1_3_5.csv',joint)
    write_csv('val80_joint_before_after5.csv',[r for r in joint if r['budget']==5])
    patients=[]
    for kind in KINDS:
        for b in BUDGETS:
            for c in cases:
                delta=np.array([float(idx[kind,'joint',c,r,b]['dice'])-float(idx[kind,'joint',c,r,0]['dice']) for r in REGIONS])
                patients.append(dict(case_id=c,kind=kind,budget=b,macro_delta_pp=float(delta.mean()*100),
                    any_region_degraded=bool((delta<-EPS).any()),any_region_improved=bool((delta>EPS).any())))
    write_csv('val80_joint_patient_changes.csv',patients)
    return summary,patients


def normalized(a):
    nz=a[a!=0];lo,hi=np.percentile(nz,[1,99])
    return np.clip((a-lo)/max(float(hi-lo),1e-6),0,1)


def panel(ax,mri,binary,z,crop,color,aspect):
    ax.imshow(mri[(*crop,z)].T,origin='lower',cmap='gray',vmin=0,vmax=1,aspect=aspect)
    if binary is not None:
        view=binary[(*crop,z)].T
        masked=np.ma.masked_where(~view,view)
        ax.imshow(masked,origin='lower',cmap=ListedColormap([color]),vmin=0,vmax=1,alpha=.52,interpolation='nearest',aspect=aspect)
        if view.any() and not view.all():ax.contour(view,levels=[.5],colors=[color],linewidths=.8)
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)


def render_cases(case,row,gt,reference,predictions,idx,pdf,selection,artifacts):
    mri={name:normalized(image_array(row['modalities'][name]['path'],reference,is_label=False)[0]) for name in ['FLAIR','T1ce']}
    baseline=predictions['point',0];geometry={}
    spacing=np.linalg.norm(reference.affine[:3,:3],axis=0)
    aspect=float(spacing[1]/spacing[0])
    for i,r in enumerate(REGIONS):
        errors=(baseline>i)!=(gt>i);area=errors.sum((0,1))
        z=int(area.argmax()) if area.max() else int((gt>i).sum((0,1)).argmax())
        union=gt>i
        for pred in predictions.values():union|=pred>i
        xy=np.argwhere(union.any(2));lo=np.maximum(0,xy.min(0)-12);hi=np.minimum(gt.shape[:2],xy.max(0)+13)
        crop=tuple(slice(int(a),int(b)) for a,b in zip(lo,hi));geometry[r]=(z,crop)
        selection.append(dict(case_id=case,region=r,native_axis2_slice=z,
            selection_rule='max initial symmetric-difference slice; fixed before comparing budgets',
            crop_rule='region union of GT and ALL kinds/budgets + 12 voxels; shared across comparisons',
            crop_x_start=crop[0].start,crop_x_stop=crop[0].stop,crop_y_start=crop[1].start,crop_y_stop=crop[1].stop,
            native_orientation=''.join(nib.aff2axcodes(reference.affine)),voxel_size_mm=json.dumps(spacing.tolist())))
    for kind in KINDS:
        kind_title=NAMES[kind]
        unit='轮（每轮1点＋1框）' if kind=='point_box' else '个'+('点' if kind=='point' else '框')
        # The same helper draws both the combined 3-region sheet and each strip.
        def fill_row(axes,r,show_columns=True):
            i=REGIONS.index(r);z,crop=geometry[r];background=mri['FLAIR' if r=='WT' else 'T1ce']
            masks=[None,gt>i,*[predictions[kind,b]>i for b in BUDGETS]]
            for j,binary in enumerate(masks):
                ax=axes[j];panel(ax,background,binary,z,crop,COLORS[r],aspect)
                if show_columns:ax.set_title(['MRI','GT','0：未提示','1','3','5'][j],fontsize=13,pad=10)
                if j==0:ax.set_ylabel(f'{r} · {LABELS[r]}\n'+('FLAIR' if r=='WT' else 'T1ce')+f' | k={z}',fontsize=12,color=COLORS[r],labelpad=10)
                if j>=2:
                    b=BUDGETS[j-2];v=float(idx[kind,'joint',case,r,b]['dice'])*100
                    d=float(idx[kind,'joint',case,r,b]['delta_pp'])
                    ax.set_xlabel(f'3D Dice {v:.3f}%\n'+('初始值' if b==0 else f'Δ {d:+.3f} pp'),fontsize=11,labelpad=6)
        fig,axes=plt.subplots(3,6,figsize=(18,11.2))
        for i,r in enumerate(REGIONS):fill_row(axes[i],r,show_columns=i==0)
        fig.suptitle(f'{case} | {kind_title} | joint | 预算0 / 1 / 3 / 5',fontsize=17,y=.989)
        fig.text(.5,.946,f'每行只显示对应WT/TC/ET二值分割；列预算单位：{unit}',ha='center',fontsize=12)
        fig.legend(handles=[Patch(color=COLORS[r],label=r+' '+LABELS[r]) for r in REGIONS],loc='lower center',bbox_to_anchor=(.5,.025),ncol=3,frameon=False,fontsize=12)
        fig.text(.5,.005,'分数为全3D Dice；各行层面可不同，同一区域所有提示类型和预算共用层面、裁剪、MRI窗宽。原生axis2，未重采样。',ha='center',fontsize=10)
        fig.subplots_adjust(left=.065,right=.995,top=.895,bottom=.11,hspace=.30,wspace=.04)
        filename=f'{case}_{kind}_WT_TC_ET_0_1_3_5.png'
        path=OUT/'figures/by_prompt'/kind/filename
        fig.savefig(path,dpi=160);pdf.savefig(fig);plt.close(fig);artifacts.append(str(path.relative_to(OUT)))
        for r in REGIONS:
            fig,axes=plt.subplots(1,6,figsize=(18,3.8));fill_row(axes,r)
            fig.suptitle(f'{case} | {kind_title} | {r}二值分割 | joint | 预算单位：{unit}',fontsize=15,y=.99)
            fig.text(.5,.015,'同一区域固定层面与裁剪；仅着色分割前景。Dice为全3D值，非当前切片值。',ha='center',fontsize=10)
            fig.subplots_adjust(left=.065,right=.995,top=.79,bottom=.22,wspace=.04)
            path=OUT/'figures/by_region'/r/f'{case}_{kind}_{r}_0_1_3_5.png'
            fig.savefig(path,dpi=160);plt.close(fig);artifacts.append(str(path.relative_to(OUT)))
    print('Rendered all three prompts / WT,TC,ET:',case,flush=True)


def audit_nifti_and_render(manifest,idx,selected):
    nii_rows=[];selection=[];artifacts=[]
    with PdfPages(OUT/'五例_三种提示_WT_TC_ET_0_1_3_5.pdf') as pdf:
        for n,row in enumerate(manifest['cases'],1):
            c=row['case_id'];gt,reference=image_array(row['gt']['path'])
            baseline,_=image_array(row['prediction']['path'],reference)
            cache={}
            for kind,directory in KINDS.items():
                for b in BUDGETS:
                    pred,_=image_array(RUNS/directory/'predictions/joint'/f'budget_{b}'/f'{c}.nii.gz',reference)
                    if b==0:assert np.array_equal(pred,baseline)
                    scores=region_metrics(pred,gt)
                    for r,value in scores.items():
                        close(value['dice'],idx[kind,'joint',c,r,b]['dice'])
                        nii_rows.append(dict(case_id=c,kind=kind,target='joint',budget=b,region=r,**value))
                    if c in selected:cache[kind,b]=pred
            if c in selected:render_cases(c,row,gt,reference,cache,idx,pdf,selection,artifacts)
            if n%10==0 or n==len(manifest['cases']):
                print(f'Full joint NIfTI recheck: {n}/80 cases, {n*12}/960 snapshots',flush=True)
    write_csv('val80_joint_nifti_dice_recheck.csv',nii_rows)
    write_csv('five_cases_slice_and_crop.csv',selection)
    return artifacts,len(nii_rows)


def summary_figure(summary):
    fig,axes=plt.subplots(1,4,figsize=(16,4.4))
    for ax,r in zip(axes,(*REGIONS,'Macro')):
        for kind,color,marker in [('point','#147d85','o'),('box','#d59b36','s'),('point_box','#b75073','^')]:
            group=sorted([x for x in summary if x['target']=='joint' and x['kind']==kind and x['region']==r],key=lambda x:x['budget'])
            ax.plot([x['budget'] for x in group],[x['dice_percent'] for x in group],color=color,marker=marker,lw=2,label=NAMES[kind])
        ax.set_title(r if r!='Macro' else 'WT/TC/ET等权平均',fontsize=13)
        ax.set_xlabel('提示预算');ax.set_ylabel('80例平均 Dice (%)');ax.set_xticks(BUDGETS);ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[-1].legend(frameon=False)
    fig.suptitle('完整val80 · joint · 加提示前后平均Dice',fontsize=17,y=.99)
    fig.text(.5,.02,'点/框预算按标注数；点＋框按轮数，每轮两个标注。全部为GT模拟人工提示；结果不保证每例均改善。',ha='center',fontsize=11)
    fig.tight_layout(rect=[0,.08,1,.94]);fig.savefig(OUT/'figures/val80_joint_mean_Dice.png',dpi=180)
    fig.savefig(OUT/'figures/val80_joint_mean_Dice.pdf');plt.close(fig)


def reports(summary,patients,selected,artifacts):
    joint=[r for r in summary if r['target']=='joint']
    def main_rows(region_list):
        return [[r['prompt'],r['region'],f'{r["baseline_percent"]:.3f}',f'{r["dice_percent"]:.3f}',f'{r["delta_pp"]:+.3f}',
            f'{r["improved"]}/{r["degraded"]}/{r["unchanged"]}'] for r in joint if r['budget']==5 and r['region'] in region_list]
    lines=['# 完整val80：加提示前后WT/TC/ET Dice','',
        '**主结论：joint条件下，点、框、点＋框在完整80例的WT、TC、ET平均Dice均有提升。**这是全80例，不是只统计五例低分患者。提升是患者等权均值的变化，并不代表每例或每轮都改善。',
        '', '当前分析的是已完成 `runs/local_v2_pointbox/val80_points`、`val80_boxes`、`val80_point_box` 三组GT模拟人工提示结果。三个条件从相同原始mask开始；不混用后续自动提示网络结果，不使用GT挑选最佳中间mask。主表沿用五例文档的 **target=joint**；ED/ET/NCR各自独立轨迹另列附表，不能逐区域挑最好target后拼接成一个方法。',
        '', '## 第5次／轮与未提示的配对比较','', 'Dice单位为%，Δ单位为百分点pp；每行80例，改善/退步/不变按原始ΔDice与±1e−6比较。',
        '', table(['提示','区域','未提示','5次/轮后','Δ (pp)','改善/退步/不变'],main_rows(REGIONS)),
        '', '## 三个区域等权的整体指标','',
        '先对每位患者计算(WT+TC+ET)/3，再对80位患者取平均；不是按肿瘤体素数汇总的global Dice。改善计数按患者三项均值的配对差计算。',
        '', table(['提示','指标','未提示','5次/轮后','Δ (pp)','患者改善/退步/不变'],main_rows(['Macro'])),
        '', '五次/轮后，至少一个区域退步的患者数（即使患者均值可能上升）：','']
    pcounts=[]
    for kind in KINDS:
        group=[r for r in patients if r['kind']==kind and r['budget']==5]
        pcounts.append([NAMES[kind],sum(r['any_region_degraded'] for r in group),80])
    lines += [table(['提示','任一区域退步患者数','总患者数'],pcounts),'','## 0、1、3、5完整预算表','']
    for kind in KINDS:
        lines += ['### '+NAMES[kind],'',table(['区域','0','1','3','5','Δ5−0 (pp)'],[
            [r,*[f'{next(x for x in joint if x["kind"]==kind and x["region"]==r and x["budget"]==b)["dice_percent"]:.3f}' for b in BUDGETS],
             f'{next(x for x in joint if x["kind"]==kind and x["region"]==r and x["budget"]==5)["delta_pp"]:+.3f}'] for r in (*REGIONS,'Macro')]),'']
    lines += ['![80例整体曲线](figures/val80_joint_mean_Dice.png)','',
        '## 个体差异与不确定性','',
        '均值上升可以与大量患者不变、部分患者退步同时发生。下表报告配对Δ的中位数及均值变化的患者bootstrap 95%区间（固定种子20261113、5000次、以患者为单位、非多重比较校正；不据此声称所有条件均显著优于其他条件）。','',
        table(['提示','区域','平均Δ (pp)','中位Δ (pp)','均值Δ的95%区间 (pp)'],[
            [r['prompt'],r['region'],f'{r["delta_pp"]:+.3f}',f'{r["median_delta_pp"]:+.3f}',f'[{r["bootstrap_95ci_low_pp"]:+.3f}, {r["bootstrap_95ci_high_pp"]:+.3f}]']
            for r in joint if r['budget']==5]),'',
        '## 独立target附表','',
        '下面分别报告ED/ET/NCR来源提示，均是80例独立轨迹。它们改变的是选提示的候选池；实际操作头仍为WT/TC/ET。每格为第5次/轮后的Dice，括号是相对同一初始mask的变化pp。','',
        table(['target','提示','WT','TC','ET'],[
            [target,NAMES[kind],*[f'{next(x for x in summary if x["target"]==target and x["kind"]==kind and x["region"]==r and x["budget"]==5)["dice_percent"]:.3f} '
                +f'({next(x for x in summary if x["target"]==target and x["kind"]==kind and x["region"]==r and x["budget"]==5)["delta_pp"]:+.3f})' for r in REGIONS]]
            for target in ('ED','ET','NCR') for kind in KINDS]),'',
        '## 核验和使用范围','',
        '- 三种条件均覆盖固定相同80例，3组原始逐例指标共19,200行，基线与原初始导出指标一致。',
        '- **实际重新读取全部80例、三种提示、0/1/3/5预算的960张joint预测NIfTI**，在各自GT网格独立重算WT/TC/ET，共2880个Dice，均与逐例CSV及joint原始记录一致；预算0的mask也与原初始mask逐体素一致。',
        '- WT/TC/ET在本80例均有有效Dice，各主表分母都是80，没有删去退步病例或把缺失Dice填0。',
        '- 点、框的5分别代表5个标注；点＋框的5代表5轮/10个标注，不能视为相同标注成本。',
        '- GT用于模拟提示选择和评分，模型预测只接收有限提示；这不是GT-free自动提示模型的验证分数。',
        '- 所有统计只读保存文件，没有重新训练、重新预测、修改原结果或按收益挑选中间状态。','',
        '完整表格：[主表0/1/3/5 CSV](tables/val80_joint_summary_0_1_3_5.csv)、[第5次/轮前后比较CSV](tables/val80_joint_before_after5.csv)、[全target汇总CSV](tables/val80_all_targets_summary.csv)、[全target逐例配对CSV](tables/val80_all_targets_per_case_paired.csv)、[960张NIfTI重算结果](tables/val80_joint_nifti_dice_recheck.csv)。']
    (OUT/'02_val80整体Dice结果.md').write_text('\n'.join(lines)+'\n')
    lines=['# 五例：点、框、点＋框的WT/TC/ET分割与0/1/3/5预算','',
        '按原五例低Dice患者列表，主条件为joint。每张总图有三行WT、TC、ET，每行只画该嵌套区域的二值分割前景；列为MRI、GT、0、1、3、5。这里的颜色代表区域，不表示FN/FP。分数是整例3D Dice，而非当前切片Dice。',
        '', '区域定义：WT=label>0，TC=label>1，ET=label>2；因此TC包含NCR和ET，WT包含全部肿瘤。WT绿色、TC蓝色、ET粉色。',
        '', '每个区域按初始预测错误面积最大层选片；同一病例/区域的所有提示类型和预算固定同一层、同一裁剪、相同MRI显示。各行层面可能不同，层号k在图中标注。裁剪覆盖GT与所有比较结果的区域并集，避免裁掉新分割。此选择只决定展示层面，不决定交互或评分。',
        '', '[15页合并PDF](五例_三种提示_WT_TC_ET_0_1_3_5.pdf) · [全部80例整体结果](02_val80整体Dice结果.md)','']
    for c in selected:
        lines += ['## '+c,'']
        for kind in KINDS:
            rel=f'figures/by_prompt/{kind}/{c}_{kind}_WT_TC_ET_0_1_3_5.png'
            lines += ['### '+NAMES[kind],'',f'![{c} {NAMES[kind]} 0/1/3/5]({rel})','',
                '单区域大图：'+' · '.join(f'[{r}](figures/by_region/{r}/{c}_{kind}_{r}_0_1_3_5.png)' for r in REGIONS),'']
    (OUT/'01_五例分割可视化索引.md').write_text('\n'.join(lines)+'\n')
    # Self-contained browser gallery, using only local relative files.
    html=['<!doctype html><meta charset="utf-8"><title>WT/TC/ET：0/1/3/5</title>',
        '<style>body{font:16px system-ui;margin:30px auto;max-width:1550px;color:#182c46}img{width:100%;border:1px solid #ddd}section{margin:35px 0}a{color:#147d85}select{font-size:17px;padding:6px} .note{background:#edf4f5;padding:15px}</style>',
        '<h1>五例WT/TC/ET分割：0、1、3、5</h1><p class="note">三行对应WT/TC/ET，列为MRI、GT、0、1、3、5。图中仅着色二值分割，不使用FN/FP配色；Dice为全3D指标。主条件joint，GT模拟人工提示。</p>',
        '<label>病例 <select id="case"><option value="all">全部</option>'+''.join(f'<option value="{c}">{c}</option>' for c in selected)+'</select></label> ',
        '<label>提示 <select id="kind"><option value="all">全部</option>'+''.join(f'<option value="{k}">{NAMES[k]}</option>' for k in KINDS)+'</select></label>',
        '<p><a href="五例_三种提示_WT_TC_ET_0_1_3_5.pdf">合并PDF</a> · <a href="02_val80整体Dice结果.md">80例整体Dice报告</a></p>']
    for c in selected:
        for kind in KINDS:
            rel=f'figures/by_prompt/{kind}/{c}_{kind}_WT_TC_ET_0_1_3_5.png'
            html += [f'<section data-case="{c}" data-kind="{kind}"><h2>{c} · {NAMES[kind]}</h2><a href="{rel}"><img loading="lazy" src="{rel}"></a><p>'+ ' · '.join(f'<a href="figures/by_region/{r}/{c}_{kind}_{r}_0_1_3_5.png">{r}单区域大图</a>' for r in REGIONS)+'</p></section>']
    html += ['<script>function filter(){let c=document.getElementById("case").value,k=document.getElementById("kind").value;document.querySelectorAll("section").forEach(s=>s.hidden=!((c==="all"||s.dataset.case===c)&&(k==="all"||s.dataset.kind===k)));}document.querySelectorAll("select").forEach(s=>s.onchange=filter);</script>']
    (OUT/'图片浏览.html').write_text('\n'.join(html))
    (OUT/'README.md').write_text('''# WT/TC/ET分割预算对照与完整val80统计

- [五例可视化索引](01_五例分割可视化索引.md)：15张三行总图＋45张单区域图，均含GT与0/1/3/5。
- [浏览器图片筛选页](图片浏览.html)：按病例及提示类型筛选。
- [15页合并PDF](五例_三种提示_WT_TC_ET_0_1_3_5.pdf)。
- [完整80例Dice结果](02_val80整体Dice结果.md)：主表joint，附ED/ET/NCR独立轨迹，含配对变化和病例计数。
- [整体均值曲线](figures/val80_joint_mean_Dice.png)。

科学图展示分割前景（WT/TC/ET），颜色不代表FN/FP。主条件沿用原五例表的joint；点/框5个标注，点＋框5轮/10标注。当前是GT模拟人工提示，未混用自动提示网络结果。

完整80例、三种提示、四预算共960张joint NIfTI已重新读取、独立重算；原实验不修改、不重推理。所有原始输入、结果来源哈希与核验见 `verification.json`，详细表在 `tables/`。

复现：

```bash
env MPLCONFIGDIR=/tmp/brats_region_budget_mpl /database2/chujingyi_env/nninteractive/bin/python source/generate_regions_and_val80.py
```
''')


def main():
    selected=[r['case_id'] for r in csv_read(REVIEW/'val_results/selected_cases.csv')]
    assert len(selected)==5
    manifest=read(BASE/'manifests/val80.json');cases=sorted(r['case_id'] for r in manifest['cases'])
    idx,records,coverage=prepare_metrics(manifest)
    summary,patients=summarize(idx,cases)
    print('Aggregated complete80; starting independent NIfTI reread and figures.',flush=True)
    artifacts,recomputed=audit_nifti_and_render(manifest,idx,set(selected))
    assert len(artifacts)==60 and recomputed==2880
    summary_figure(summary);reports(summary,patients,selected,artifacts)
    checks=dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        cohort_size=80,coverage=coverage,targets=list(TARGETS),main_target='joint',budgets=list(BUDGETS),
        selected_cases=selected,combined_figures=15,single_region_figures=45,
        binary_region_definitions={'WT':'label>0','TC':'label>1','ET':'label>2'},
        all_joint_prediction_NIfTI_reread=960,independently_recomputed_WT_TC_ET_Dice=2880,
        all_recomputed_Dice_match_CSV_and_joint_records=True,all_budget0_masks_equal_original=True,
        counts_tolerance_in_raw_Dice=EPS,bootstrap=dict(seed=20261113,resamples=5000,unit='patient',type='paired mean delta percentile'),
        no_training_no_model_inference=True,original_experiment_files_not_modified=True,
        source_sha256=SOURCES,figure_paths=artifacts)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False)+'\n')
    artifact_hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ['artifact_checksums.json','generation.log']}
    (OUT/'artifact_checksums.json').write_text(json.dumps(artifact_hashes,indent=2,ensure_ascii=False)+'\n')
    print('COMPLETE:',OUT,flush=True)
    for x in summary:
        if x['target']=='joint' and x['budget']==5:
            print(x['prompt'],x['region'],f'{x["baseline_percent"]:.3f} -> {x["dice_percent"]:.3f}, Δ{x["delta_pp"]:+.3f}pp',flush=True)


if __name__=='__main__':main()
