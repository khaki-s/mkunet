"""Analyze saved test predictions and render GT/prediction/TP-FP-FN panels.

Only reads existing volumes. Does not train, infer, alter labels, or tune thresholds.
"""
from pathlib import Path
import hashlib
import json
import csv
import collections
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import binary_erosion, distance_transform_edt, label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch

HERE=Path(__file__).resolve().parent;OUT=HERE/'analysis';FIG=HERE/'figures'
ROOT=Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021')
RAW=Path('/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021')
NAME5='nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres'
NAME4='nnUNetTrainer_BraTSAgentCommV2Loss300__nnUNetPlans__3d_fullres'
P5=ROOT/NAME5/'fold_0/test100_15_modalities';P4=ROOT/NAME4/'fold_0/test100_15_modalities'
MODS=['T1','T1ce','T2','FLAIR'];REGIONS={'WT':[1,2,3],'TC':[2,3],'ET':[3],'ED':[1],'NCR':[2]}
FONT=FontProperties(family=['DejaVu Sans','Droid Sans Fallback'])
plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'svg.fonttype':'path','axes.unicode_minus':False})
COLORS=np.array([[0,0,0,0],[.05,.84,.91,.52],[.69,.29,.88,.58],[1,.55,.06,.62]])
TP=np.array([.10,.85,.28,.8]);FP=np.array([1,.13,.12,.86]);FN=np.array([.15,.39,1,.84])
CASES=[
 ('00493',15,'WT','全模态大范围水肿定位错误','FLAIR'),
 ('00242',15,'ED','全模态水肿明显欠分割','FLAIR'),
 ('00102',15,'ET','ET漏分实为内部类别判错','T1ce'),
 ('00111',15,'ET','NCR大量误分为ET','T1ce'),
 ('00243',1,'WT','T1-only完整病灶漏检','T1'),
 ('00588',6,'TC','缺失模态下的远处NCR假阳性','T2'),
 ('00171',15,'NCR','GT无NCR时的类别假阳性','T1ce'),
]


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()


def finite(v):
 if isinstance(v,dict):return {str(k):finite(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [finite(x) for x in v]
 if isinstance(v,(np.integer,)):return int(v)
 if isinstance(v,(np.floating,float)):return float(v) if np.isfinite(v) else None
 if isinstance(v,np.bool_):return bool(v)
 return v


def mask_name(mask):return '+'.join(m for j,m in enumerate(MODS) if mask&(1<<j))


def cohort():
 d=pd.read_csv(P5/'per_case_metrics.csv');d4=pd.read_csv(P4/'per_case_metrics.csv')
 assert len(d)==7500 and not d.duplicated(['case_id','mask_code','region']).any()
 assert d.case_id.nunique()==100 and d.mask_code.nunique()==15
 full=d[d.mask_code==15].set_index(['case_id','region'])
 d['tp_mm3']=d.ref_mm3-d.fn_mm3
 assert np.allclose(d.tp_mm3,d.pred_mm3-d.fp_mm3)
 d['precision']=d.tp_mm3/d.pred_mm3.replace(0,np.nan)
 d['recall']=d.tp_mm3/d.ref_mm3.replace(0,np.nan)
 d['full_dice']=[full.loc[(c,r),'dice'] for c,r in zip(d.case_id,d.region)]
 d['dice_drop_from_full']=d.full_dice-d.dice
 d['modalities']=d.mask_code.map(mask_name)
 d.to_csv(OUT/'all_case_mask_metrics_enriched.csv',index=False)
 stats={}
 for group,sel in [('full',d.mask_code==15),('missing14',d.mask_code!=15)]:
  stats[group]={}
  for r in REGIONS:
   x=d[sel&(d.region==r)];non=x[x.ref_mm3>0];bad=non[non.dice<.5]
   empty=x[x.ref_mm3==0]
   stats[group][r]={
    'dice_mean':float(x.groupby('mask_code').dice.mean().mean()),'n_case_masks':len(x),'n_nonempty_gt':len(non),
    'nonempty_gt_dice_mean':float(non.dice.mean()),'low_dice_lt_0_5_nonempty':len(bad),
    'patients_with_low_dice':int(bad.case_id.nunique()),
    'low_dice_and_recall_lt_0_5':int((bad.recall<.5).sum()),
    'low_dice_and_precision_lt_0_5':int((bad.precision<.5).sum()),
    'n_empty_gt_case_masks':len(empty),'empty_gt_fp_case_masks':int((empty.pred_mm3>0).sum()),
    'empty_gt_both_empty_case_masks':int((empty.pred_mm3==0).sum()),
    'empty_gt_fp_ml_mean':float(empty.fp_mm3.mean()/1000) if len(empty) else None,
   }
 # Match both evaluation contracts before comparing their independently trained models.
 m5=json.loads((P5/'manifest.json').read_text());m4=json.loads((P4/'manifest.json').read_text())
 c5,c4=m5['contract'],m4['contract']
 keys=['protocol','case_ids','mask_codes','tile_step','mirroring','mirror_axes','gt_sha256','empty_both_dice','hd95_empty_policy']
 checks={k:c5[k]==c4[k] for k in keys}
 checks['input_fingerprints']=c5['provenance']['inputs']==c4['provenance']['inputs']
 assert m5['status']==m4['status']=='complete' and all(checks.values())
 pair=d.merge(d4,on=['case_id','mask_code','region'],suffixes=('_5','_4'))
 pair['delta_dice']=pair.dice_5-pair.dice_4
 pair.to_csv(OUT/'Comm5_minus_Comm4_per_case.csv',index=False)
 comparison={}
 rng=np.random.default_rng(20261021)
 for group in ['full','missing14']:
  a=d[(d.region.isin(['WT','TC','ET']))&((d.mask_code==15) if group=='full' else (d.mask_code!=15))]
  b=d4[(d4.region.isin(['WT','TC','ET']))&((d4.mask_code==15) if group=='full' else (d4.mask_code!=15))]
  av=a.groupby('case_id').dice.mean();bv=b.groupby('case_id').dice.mean().reindex(av.index)
  delta=(av-bv).to_numpy();boot=delta[rng.integers(0,len(delta),size=(5000,len(delta)))].mean(1)
  comparison[group]={'Comm5':float(av.mean()),'Comm4':float(bv.mean()),'delta_pp':float(delta.mean()*100),
                     'paired_patient_bootstrap95_pp':(np.quantile(boot,[.025,.975])*100).tolist(),
                     'patients_improved':int((delta>0).sum()),'patients_worsened':int((delta<0).sum()),
                     'scope':'fixed seed0 models; patient resampling only, not training-seed uncertainty'}
 bymask=d.groupby(['mask_code','region']).agg(mean_dice=('dice','mean'),low05=('dice',lambda s:int((s<.5).sum()))).reset_index()
 bymask.to_csv(OUT/'by_mask_region_summary.csv',index=False)
 sfull=d[(d.region=='ET')&(d.mask_code==15)]
 ncrfull=d[(d.region=='NCR')&(d.mask_code==15)]
 extra={'ET_min_gt_ml':float(sfull.ref_mm3.min()/1000),'ET_gt_le_1ml_patients':int((sfull.ref_mm3<=1000).sum()),
        'ET_gt_le_2ml_patients':int((sfull.ref_mm3<=2000).sum()),
        'NCR_empty_gt_patients':ncrfull[ncrfull.ref_mm3==0].case_id.tolist(),
        'NCR_gt_le_0_1ml_nonempty_patients':ncrfull[(ncrfull.ref_mm3>0)&(ncrfull.ref_mm3<=100)].case_id.tolist(),
        'n_predictions_on_disk':len(list((P5/'predictions').glob('mask_*/*.nii.gz')))}
 result={'dataset':'test100, not val80','status':m5['status'],'n_patients':100,'n_masks':15,
         'summary':stats,'comparison':comparison,'comparison_protocol_checks':checks,'strata':extra}
 (OUT/'cohort_summary.json').write_text(json.dumps(finite(result),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 d.sort_values('dice').groupby(['mask_code','region']).head(8).to_csv(OUT/'ranked_low_dice.csv',index=False)
 return d,d4,result,c5


def load_seg(path,reference):
 im=nib.load(path)
 assert im.shape==reference.shape and np.allclose(im.affine,reference.affine,atol=1e-4,rtol=0)
 arr=np.asanyarray(im.dataobj).astype(np.uint8)
 assert np.isin(arr,[0,1,2,3]).all()
 return np.asanyarray(nib.as_closest_canonical(im).dataobj).astype(np.uint8)


def reg_metrics(gt,pred,vals,voxel):
 r=np.isin(gt,vals);p=np.isin(pred,vals);tp=r&p;fp=p&~r;fn=r&~p
 return {'ref_mm3':float(r.sum()*voxel),'pred_mm3':float(p.sum()*voxel),
         'tp_mm3':float(tp.sum()*voxel),'fp_mm3':float(fp.sum()*voxel),'fn_mm3':float(fn.sum()*voxel),
         'dice':float(2*tp.sum()/(r.sum()+p.sum())) if (r.sum()+p.sum()) else None,
         'precision':float(tp.sum()/p.sum()) if p.sum() else None,
         'recall':float(tp.sum()/r.sum()) if r.sum() else None,
         'fn_to_background_mm3':float((fn&(pred==0)).sum()*voxel),
         'fn_to_other_foreground_mm3':float((fn&(pred>0)).sum()*voxel),
         'fp_from_background_mm3':float((fp&(gt==0)).sum()*voxel),
         'fp_from_other_foreground_mm3':float((fp&(gt>0)).sum()*voxel)},(r,p,tp,fp,fn)


def slice2(arr,view,index,crop):
 if view=='axial':return arr[crop[0],crop[1],index].T
 return arr[crop[0],index,crop[2]].T


def planes(r,p):
 err=r^p
 kg=int(r.sum((0,1)).argmax()) if r.any() else int(p.sum((0,1)).argmax())
 ke=int(err.sum((0,1)).argmax()) if err.any() else kg
 if abs(kg-ke)>=4:return [('axial',kg,'GT最大层'),('axial',ke,'错误最大层')]
 je=int(err.sum((0,2)).argmax()) if err.any() else int(r.sum((0,2)).argmax())
 return [('axial',ke,'轴向错误最大层'),('coronal',je,'冠状错误最大层')]


def draw(ax,bg,seg,gt,region,view,ind,crop,lo,hi,mode):
 base=slice2(bg,view,ind,crop)
 ax.imshow(base,cmap='gray',vmin=lo,vmax=hi,origin='lower',interpolation='nearest')
 if mode=='classes':
  rgba=COLORS[slice2(seg,view,ind,crop)]
  ax.imshow(rgba,origin='lower',interpolation='nearest')
 elif mode=='errors':
  r=np.isin(slice2(gt,view,ind,crop),REGIONS[region]);p=np.isin(slice2(seg,view,ind,crop),REGIONS[region])
  rgba=np.zeros((*r.shape,4),dtype=np.float32)
  rgba[r&p]=TP;rgba[p&~r]=FP;rgba[r&~p]=FN
  ax.imshow(rgba,origin='lower',interpolation='nearest')
 ax.axis('off')
 ax.text(.01,.02,'L',transform=ax.transAxes,fontsize=10,color='white',ha='left',va='bottom',bbox={'facecolor':'black','alpha':.4,'pad':1})
 ax.text(.99,.02,'R',transform=ax.transAxes,fontsize=10,color='white',ha='right',va='bottom',bbox={'facecolor':'black','alpha':.4,'pad':1})
 ax.text(.5,.99,'A' if view=='axial' else 'S',transform=ax.transAxes,fontsize=10,color='white',ha='center',va='top')


def legends(fig,y=.04):
 handles=[Patch(color=c,label=l) for c,l in [('#0dd6e8','ED 水肿'),('#b04ae0','NCR 非增强核心'),('#ff8c0f','ET 增强肿瘤'),('#19d947','TP 正确分割'),('#ff211f','FP 多分'),('#2663ff','FN 漏分')]]
 fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,y),ncol=6,frameon=False,fontsize=11,prop=FONT)


def analyze_case(config,d,d4,contract):
 suffix,mask,region,description,modality=config;case='BraTS2021_'+suffix
 gtpath=RAW/'labelsTs'/(case+'.nii.gz');gi=nib.load(gtpath)
 gt=np.asanyarray(nib.as_closest_canonical(gi).dataobj).astype(np.uint8)
 canonical=nib.as_closest_canonical(gi)
 voxel=abs(float(np.linalg.det(gi.affine[:3,:3])));spacing=canonical.header.get_zooms()[:3]
 predpath=P5/'predictions'/f'mask_{mask:02d}'/(case+'.nii.gz')
 pred=load_seg(predpath,gi)
 full=load_seg(P5/'predictions/mask_15'/(case+'.nii.gz'),gi)
 four=load_seg(P4/'predictions'/f'mask_{mask:02d}'/(case+'.nii.gz'),gi)
 ch=MODS.index(modality);assert mask&(1<<ch)
 image_path=Path(contract['provenance']['inputs'][case][modality]['path'])
 image=nib.load(image_path)
 assert image.shape==gi.shape and np.allclose(image.affine,gi.affine,atol=1e-4,rtol=0)
 bg=nib.as_closest_canonical(image).get_fdata(dtype=np.float32);assert np.isfinite(bg).all()
 assert sha(gtpath)==contract['gt_sha256'][case]
 assert sha(image_path)==contract['provenance']['inputs'][case][modality]['sha256']
 completed=json.loads((P5/'completed'/f'mask_{mask:02d}'/(case+'.json')).read_text())
 assert sha(predpath)==completed['prediction_sha256']
 checks={}
 for reg,vals in REGIONS.items():
  met,_=reg_metrics(gt,pred,vals,voxel)
  saved=d[(d.case_id==case)&(d.mask_code==mask)&(d.region==reg)].iloc[0]
  for k in ['ref_mm3','pred_mm3','fp_mm3','fn_mm3']:
   assert abs(met[k]-saved[k])<1e-5,(case,reg,k)
  assert (pd.isna(saved.dice) and met['dice'] is None) or abs(met['dice']-saved.dice)<1e-8
  checks[reg]=met
 met,masks=reg_metrics(gt,pred,REGIONS[region],voxel);r,p,tp,fp,fn=masks
 cm=np.bincount((gt.astype(np.int16)*4+pred).ravel(),minlength=16).reshape(4,4)*voxel
 dist_fraction=None
 if r.any():
  boundary=r^binary_erosion(r)
  dist=distance_transform_edt(~boundary,sampling=spacing)
  dist_fraction={str(mm):float(((fp|fn)&(dist>mm)).sum()/max(1,(fp|fn).sum())) for mm in [2,5]}
 components,n=label(p,structure=np.ones((3,3,3),dtype=bool))
 sizes=np.bincount(components.ravel())[1:]*voxel
 touching=set(np.unique(components[r]))-{0}
 no_gt_ids=[i for i in range(1,n+1) if i not in touching]
 no_gt_volume=sum(float(sizes[i-1]) for i in no_gt_ids)
 union=(gt>0)|(pred>0)|(full>0)|(four>0)
 points=np.where(union)
 crop=tuple(slice(max(0,int(v.min())-10),min(gt.shape[i],int(v.max())+11)) for i,v in enumerate(points))
 lo,hi=np.percentile(bg[bg!=0],[1,99]);views=planes(r,p)
 fig,axes=plt.subplots(2,4,figsize=(16,6.2),facecolor='white')
 columns=[('MRI · '+modality,None,'none'),('GT 标签',gt,'classes'),('Comm5 预测',pred,'classes'),(region+'：TP / FP / FN',pred,'errors')]
 view_info=[]
 for row,(view,ind,criterion) in enumerate(views):
  axis=2 if view=='axial' else 1
  center=np.array([(gt.shape[i]-1)/2 for i in range(3)]+[1.]);center[axis]=ind
  mm=float((canonical.affine@center)[axis]);vname='轴向' if view=='axial' else '冠状'
  view_info.append({'view':view,'canonical_RAS_index':ind,'world_coordinate_mm':mm,'selection':criterion})
  for col,(title,seg,mode) in enumerate(columns):
   draw(axes[row,col],bg,seg,gt,region,view,ind,crop,lo,hi,mode)
   axes[row,col].set_title(title,fontsize=14,fontproperties=FONT,pad=8)
  axes[row,0].text(0,-.07,f'{criterion} · {vname} index={ind} / {mm:.0f} mm',transform=axes[row,0].transAxes,fontsize=10,fontproperties=FONT)
 fig.suptitle(f'{case} | {mask_name(mask)} | {description}',fontsize=19,fontproperties=FONT,y=.995)
 legends(fig,.038)
 fig.text(.03,.012,'同一行使用相同坐标与裁剪。图像为标准RAS方向；切片用于展示，体积和Dice按完整3D计算。GT选层仅用于事后评估。',fontsize=10,fontproperties=FONT)
 fig.subplots_adjust(left=.025,right=.99,top=.89,bottom=.15,hspace=.18,wspace=.04)
 filename=f'case_{suffix}_mask{mask:02d}_{region}.png';fig.savefig(FIG/filename,dpi=180);plt.close(fig)
 if suffix=='00102':
  xyz=np.where(r);zoomcrop=tuple(slice(max(0,int(v.min())-12),min(gt.shape[i],int(v.max())+13)) for i,v in enumerate(xyz))
  zi=int(r.sum((0,1)).argmax())
  fig,axs=plt.subplots(1,4,figsize=(13.5,4.3),facecolor='white')
  for ax,(title,seg,mode) in zip(axs,[('T1ce MRI',None,'none'),('GT：橙色为ET',gt,'classes'),('Comm5：同一位置',pred,'classes'),('ET：蓝色为FN',pred,'errors')]):
   draw(ax,bg,seg,gt,region,'axial',zi,zoomcrop,lo,hi,mode);ax.set_title(title,fontsize=14,fontproperties=FONT)
  legends(fig,.025)
  fig.suptitle('00102 · GT范围局部放大：ET主要被改判为NCR/ED，而非背景',fontproperties=FONT,fontsize=17,y=.99)
  fig.text(.03,.008,'此图仅展示GT附近局部，完整FP/FN仍以3D体积统计；使用GT选层与裁剪仅供事后分析。',fontproperties=FONT,fontsize=10)
  fig.subplots_adjust(left=.02,right=.99,top=.86,bottom=.17,wspace=.04)
  fig.savefig(FIG/f'case_{suffix}_zoom.png',dpi=190);plt.close(fig)
 # A separate paired display uses identical input and coordinates for the two models,
 # or compares missing-input and full-input predictions for the same model.
 alt=full if mask!=15 and suffix=='00243' else four
 altlabel='Comm5 全模态' if mask!=15 and suffix=='00243' else 'Comm4 同输入'
 altmask=15 if altlabel=='Comm5 全模态' else mask
 altmet,_=reg_metrics(gt,alt,REGIONS[region],voxel)
 view,ind,_=views[0]
 fig,axes=plt.subplots(1,5,figsize=(16,4.0),facecolor='white')
 specs=[('GT',gt,'classes'),(altlabel,alt,'classes'),('Comm5 '+mask_name(mask),pred,'classes'),(altlabel+' 错误',alt,'errors'),('Comm5 当前输入错误',pred,'errors')]
 for ax,(title,seg,mode) in zip(axes,specs):
  draw(ax,bg,seg,gt,region,view,ind,crop,lo,hi,mode);ax.set_title(title,fontsize=12,fontproperties=FONT)
 legends(fig,.012)
 fig.suptitle(f'{case} · {region} | {altlabel} Dice={altmet["dice"] if altmet["dice"] is not None else float("nan"):.3f} → Comm5当前输入={met["dice"] if met["dice"] is not None else float("nan"):.3f}',fontsize=16,fontproperties=FONT,y=.99)
 fig.subplots_adjust(left=.015,right=.99,top=.86,bottom=.16,wspace=.04)
 pairname=f'case_{suffix}_paired_comparison.png';fig.savefig(FIG/pairname,dpi=180);plt.close(fig)
 result={'case_id':case,'mask_code':mask,'modalities':mask_name(mask),'region':region,'description':description,
         'primary_metrics':met,'all_region_metrics':checks,'confusion_order':['BG','ED','NCR','ET'],
         'confusion_GT_rows_prediction_columns_mm3':cm.tolist(),
         'full_input_metrics':reg_metrics(gt,full,REGIONS[region],voxel)[0],
         'Comm4_same_input_metrics':reg_metrics(gt,four,REGIONS[region],voxel)[0],
         'fraction_of_errors_beyond_GT_boundary_mm':dist_fraction,
         'prediction_components_26conn':n,'components_without_GT_overlap':len(no_gt_ids),
         'volume_of_components_without_GT_overlap_mm3':no_gt_volume,
         'largest_prediction_component_sizes_mm3':sorted(sizes.tolist(),reverse=True)[:10],
         'figure':filename,'paired_figure':pairname,'display_background_modality':modality,
         'display_planes':view_info,'crop_RAS_voxel':[[s.start,s.stop] for s in crop],
         'geometry':{'original_shape':list(gi.shape),'original_orientation':list(nib.aff2axcodes(gi.affine)),
                     'canonical_orientation':list(nib.aff2axcodes(canonical.affine)),'voxel_mm3':voxel,
                     'canonical_affine':canonical.affine.tolist(),'spacing':list(spacing),
                     'GT_prediction_MRI_affines_match':True,'prediction_labels_valid':True,
                     'metrics_recomputed_equal_saved_all_5_regions':True},
         'file_verification':{'GT_sha256_matches_manifest':True,'display_MRI_sha256_matches_manifest':True,
                              'prediction_sha256_matches_completed_record':True,'prediction_path':str(predpath),
                              'GT_path':str(gtpath),'display_image_path':str(image_path)}}
 print(json.dumps(finite({'case':case,'region':region,'metrics':met,'error_distance':dist_fraction,'figure':filename}),ensure_ascii=False),flush=True)
 return result


def overview_figures(d,summary):
 regs=['WT','TC','ET','ED','NCR']
 fig,axes=plt.subplots(1,2,figsize=(14,4.7))
 x=np.arange(5);barw=.35
 for group,shift,color,labelname in [('full',-barw/2,'#2463a5','全模态'),('missing14',barw/2,'#c97b36','14种缺失组合')]:
  vals=[summary['summary'][group][r]['dice_mean']*100 for r in regs]
  bars=axes[0].bar(x+shift,vals,barw,label=labelname,color=color)
  for b,v in zip(bars,vals):axes[0].text(b.get_x()+b.get_width()/2,v+.6,f'{v:.1f}',ha='center',fontsize=10)
 axes[0].set_xticks(x,regs);axes[0].set_ylim(0,103);axes[0].set_ylabel('Dice %');axes[0].legend(prop=FONT,frameon=False)
 axes[0].set_title('总体均值：独立100病例，15种输入组合',fontproperties=FONT,fontsize=14)
 counts=[summary['summary']['missing14'][r]['low_dice_lt_0_5_nonempty'] for r in regs]
 bars=axes[1].bar(x,counts,color=['#2463a5','#397cc1','#bb641e','#4e9992','#8055a1'])
 for b,v in zip(bars,counts):axes[1].text(b.get_x()+b.get_width()/2,v+2,str(v),ha='center')
 axes[1].set_xticks(x,regs);axes[1].set_ylabel('case-mask 数（非空GT）',fontproperties=FONT)
 axes[1].set_title('缺失组合中 Dice<0.5 的次数',fontproperties=FONT,fontsize=14)
 fig.text(.05,.02,'一个患者可在多个mask下重复出现；这些次数不是独立患者数。NCR空GT另行报告。',fontproperties=FONT,fontsize=11)
 fig.tight_layout(rect=(0,.06,1,1));fig.savefig(FIG/'08_cohort_overview.png',dpi=180);plt.close(fig)
 order=[8,1,2,4,9,10,12,3,5,6,11,13,14,7,15]
 mat=np.array([[d[(d.mask_code==m)&(d.region==r)].dice.mean()*100 for r in ['WT','TC','ET']] for m in order])
 fig,ax=plt.subplots(figsize=(10.2,7.5));im=ax.imshow(mat,cmap='YlGn',vmin=40,vmax=100,aspect='auto')
 ax.set_xticks(range(3),['WT','TC','ET'],fontsize=14);ax.xaxis.tick_top()
 ax.set_yticks(range(15),[mask_name(m) for m in order],fontsize=11)
 for i in range(15):
  for j in range(3):ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=13,color='white' if mat[i,j]>80 else '#1c2d34')
 fig.colorbar(im,ax=ax,label='Dice %');ax.set_title('test100：不同输入组合下的平均Dice',fontproperties=FONT,pad=22,fontsize=17)
 fig.tight_layout();fig.savefig(FIG/'09_dice_by_mask.png',dpi=170);plt.close(fig)


if __name__=='__main__':
 d,d4,s,c=cohort();overview_figures(d,s)
 results=[]
 for config in CASES:
  results.append(analyze_case(config,d,d4,c))
 (OUT/'selected_case_volume_evidence.json').write_text(json.dumps(finite(results),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 selected=[]
 for r in results:
  m=r['primary_metrics'];selected.append({'case_id':r['case_id'],'mask_code':r['mask_code'],'modalities':r['modalities'],'region':r['region'],'description':r['description'],**m,
    'Comm4_dice':r['Comm4_same_input_metrics']['dice'],'full_input_dice':r['full_input_metrics']['dice']})
 pd.DataFrame(selected).to_csv(OUT/'selected_cases.csv',index=False)
 print(json.dumps({'done':True,'cases':len(results),'summary':s},ensure_ascii=False),flush=True)
