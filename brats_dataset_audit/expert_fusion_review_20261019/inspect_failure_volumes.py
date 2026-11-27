"""Inspect selected validation NIfTIs and export reproducible error figures."""
import csv
import json
import os
from pathlib import Path
import tempfile
os.environ['MPLCONFIGDIR']=tempfile.mkdtemp(prefix='brats_fig_cache_')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
from scipy.ndimage import label, binary_erosion, distance_transform_edt

ROOT=Path('/data02/chujingyi/data')
OUT=Path(__file__).resolve().parent/'analysis'
CONFIG=[('00367',4,'ET',3),('00668',8,'ET',3),('00350',13,'NCR',2),
        ('00134',15,'NCR',2),('00626',6,'ED',1)]
BASE=ROOT/'nnUNet_results/Dataset137_BraTS2021'
FOLD={n:BASE/('nnUNetTrainer_BraTS'+tr+'__nnUNetPlans__3d_fullres')/'fold_0/validation_15m'
      for n,tr in [('Comm4','AgentCommV2Loss300'),('Comm5','AgentGeneralistLegacyV2Loss300')]}


def main():
    manifest=json.loads((FOLD['Comm5']/'manifest.json').read_text())['contract']
    gtroot=Path(manifest['gt_folder'])
    result=[]
    fig,axes=plt.subplots(len(CONFIG),5,figsize=(18,19),facecolor='white')
    colors=ListedColormap([(0,0,0,0),(.12,.8,.9,.55),(.65,.3,.9,.65),(1,.55,.08,.65)])
    for row,(suffix,code,region,value) in enumerate(CONFIG):
        case='BraTS2021_'+suffix
        gi=nib.load(gtroot/(case+'.nii.gz'));gt=np.asanyarray(gi.dataobj).astype(np.uint8)
        raw_gt=nib.load(ROOT/'nnUNet_raw/Dataset137_BraTS2021/labelsTr'/(case+'.nii.gz'))
        assert np.array_equal(gt,np.asanyarray(raw_gt.dataobj)) and np.allclose(gi.affine,raw_gt.affine)
        predictions=[]
        for model,mask in [('Comm4',code),('Comm5',code),('Comm5',15)]:
            pi=nib.load(FOLD[model]/'predictions'/('mask_%02d'%mask)/(case+'.nii.gz'))
            assert pi.shape==gi.shape and np.allclose(pi.affine,gi.affine,atol=1e-4,rtol=0)
            pred=np.asanyarray(pi.dataobj).astype(np.uint8);assert np.isin(pred,[0,1,2,3]).all()
            predictions.append(pred)
        pred=predictions[1];r=gt==value;p=pred==value
        voxel=float(abs(np.linalg.det(gi.affine[:3,:3])));spacing=np.sqrt((gi.affine[:3,:3]**2).sum(0))
        fp=p & ~r; fn=r & ~p
        confusion=np.bincount((gt.astype(np.int16)*4+pred).ravel(),minlength=16).reshape(4,4)
        boundary=r ^ binary_erosion(r);distance=distance_transform_edt(~boundary,sampling=spacing)
        cc,n=label(p,structure=np.ones((3,3,3)));sizes=np.bincount(cc.ravel())[1:]
        overlap=set(np.unique(cc[r]))-{0};no_overlap=[i for i in range(1,n+1) if i not in overlap]
        z=int((fp|fn).sum((0,1)).argmax())
        if not (fp|fn).any():z=int(r.sum((0,1)).argmax())
        channel=max(i for i in range(4) if (code>>i)&1)
        image=nib.load(ROOT/'nnUNet_raw/Dataset137_BraTS2021/imagesTr'/(case+'_%04d.nii.gz'%channel))
        assert image.shape==gi.shape and np.allclose(image.affine,gi.affine,atol=1e-4,rtol=0)
        data=image.get_fdata(dtype=np.float32);assert np.isfinite(data).all()
        coords=np.where((gt>0)|(pred>0));crop=tuple(slice(max(0,int(v.min())-8),min(gt.shape[i],int(v.max())+9)) for i,v in enumerate(coords[:2]))
        sl=(crop[0],crop[1],z);base=np.rot90(data[sl]);positive=data[data>0]
        lo,hi=np.percentile(positive,[1,99])
        panels=[gt,predictions[0],predictions[1],None,predictions[2]]
        titles=['GT','Comm4 mask %02d'%code,'Comm5 mask %02d'%code,'Comm5 '+region+' errors','Comm5 full input']
        for ax,seg,title in zip(axes[row],panels,titles):
            ax.imshow(base,cmap='gray',vmin=lo,vmax=hi)
            if seg is not None:ax.imshow(np.rot90(seg[sl]),cmap=colors,vmin=0,vmax=3,interpolation='nearest')
            else:
                error=np.zeros((*base.shape,4),dtype=np.float32)
                error[np.rot90((r&p)[sl])]=[.1,.9,.2,.7]
                error[np.rot90(fp[sl])]=[1,.1,.1,.8]
                error[np.rot90(fn[sl])]=[.15,.4,1,.8]
                ax.imshow(error)
            ax.set_title(title,fontsize=11);ax.axis('off')
        axes[row,0].text(0,1.12,f'{case}: {region}, native z={z}',transform=axes[row,0].transAxes,fontsize=11)
        result.append({'case_id':case,'mask_code':code,'region':region,
            'geometry_and_internal_labels_checked':True,'raw_and_preprocessed_gt_identical':True,
            'background_channel':['T1','T1ce','T2','FLAIR'][channel],
            'background_image_finite':True,'native_array_axis2_index':z,
            'confusion_gt_rows_pred_columns_mm3':(confusion*voxel).tolist(),
            'reference_mm3':float(r.sum()*voxel),'prediction_mm3':float(p.sum()*voxel),
            'false_positive_mm3':float(fp.sum()*voxel),'false_negative_mm3':float(fn.sum()*voxel),
            'error_beyond_2mm_of_gt_boundary_fraction':float(((fp|fn)&(distance>2)).sum()/max(1,(fp|fn).sum())),
            'predicted_components_26_connectivity':n,'components_without_gt_overlap':len(no_overlap),
            'component_sizes_mm3_desc':sorted((sizes*voxel).tolist(),reverse=True)[:10]})
    fig.legend(handles=[Patch(color=c,label=l) for c,l in [('#1fcce6','ED'),('#a64de6','NCR'),('#ff8c14','ET'),('red','FP'),('royalblue','FN'),('limegreen','TP')]],
               loc='lower center',ncol=6,fontsize=11)
    fig.suptitle('Validation failures: identical slices and geometry; errors selected by maximal FP+FN area',fontsize=15)
    fig.tight_layout(rect=(0,.025,1,.975));fig.savefig(OUT/'validation_failure_panels.png',dpi=140);plt.close(fig)
    (OUT/'selected_volume_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Inspected 5 validation volumes; figure and confusion matrices saved.',flush=True)


if __name__=='__main__':main()
