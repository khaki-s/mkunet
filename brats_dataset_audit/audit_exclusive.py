import json
from pathlib import Path
import nibabel as nib
import numpy as np
root=Path('/root/autodl-tmp/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_200epochs__nnUNetPlans__3d_fullres/fold_0/validation')
gt_root=Path('/root/autodl-tmp/data/nnUNet_preprocessed/Dataset137_BraTS2021/gt_segmentations')
out=Path('/data02/chujingyi/data/SAM_unet')
rows=[]
conf=np.zeros((4,4),dtype=np.int64)
for p in sorted(root.glob('*.nii.gz')):
    gt=np.asarray(nib.load(str(gt_root/p.name)).dataobj,dtype=np.uint8)
    pred=np.asarray(nib.load(str(p)).dataobj,dtype=np.uint8)
    m=np.bincount((gt*4+pred).ravel(),minlength=16).reshape(4,4)
    conf+=m
    r={'case':p.name.removesuffix('.nii.gz')}
    for name,k in [('ED',1),('NCR',2),('ET',3)]:
        nr,npred,tp=int(m[k].sum()),int(m[:,k].sum()),int(m[k,k])
        r[name+'_n_ref']=nr
        r[name+'_Dice']=2*tp/(nr+npred) if nr+npred else None
    rows.append(r)
summary={}
for name in ('ED','NCR','ET'):
    a=np.array([r[name+'_Dice'] for r in rows if r[name+'_Dice'] is not None])
    summary[name]={'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),'q25':float(np.quantile(a,.25)),'q75':float(np.quantile(a,.75)),'min':float(a.min()),'n_empty':sum(r[name+'_n_ref']==0 for r in rows)}
obj={'n_cases':len(rows),'confusion_rows_true_cols_pred_internal_0_ED_NCR_ET':conf.tolist(),'summary':summary,'cases':rows}
(out/'exclusive_summary.json').write_text(json.dumps(obj,indent=2))
print(json.dumps(summary,indent=2))
print(conf)
