import json
from pathlib import Path
import nibabel as nib
import numpy as np
root=Path('/root/autodl-tmp/data/BraTS2021_Training_Data-500')
out=Path('/data02/chujingyi/data/SAM_unet')
rows=[]; bad=[]
for c in sorted(root.iterdir()):
    if not c.is_dir(): continue
    try:
        image=nib.load(str(c/f'{c.name}_seg.nii.gz'))
        seg=np.asarray(image.dataobj,dtype=np.uint8)
        n={int(k):int(np.count_nonzero(seg==k)) for k in (0,1,2,4)}
        wt=n[1]+n[2]+n[4]
        rows.append({'case':c.name,'shape':list(seg.shape),'spacing':[float(v) for v in image.header.get_zooms()[:3]],'counts':n,'WT':wt,'NCR_WT_fraction':n[1]/wt,'ED_WT_fraction':n[2]/wt,'ET_WT_fraction':n[4]/wt})
    except Exception as e: bad.append({'case':c.name,'error':str(e)})
summary={'n_scanned':len(rows)+len(bad),'n_valid_seg':len(rows),'failed':bad,'labels':{}}
for k in (0,1,2,4):
    a=np.array([r['counts'][k] for r in rows]); summary['labels'][str(k)]={'total_voxels':int(a.sum()),'n_empty':int(np.sum(a==0)),'median':float(np.median(a)),'q25':float(np.quantile(a,.25)),'q75':float(np.quantile(a,.75))}
for key in ('WT','NCR_WT_fraction','ED_WT_fraction','ET_WT_fraction'):
    a=np.array([r[key] for r in rows]); summary[key]={'median':float(np.median(a)),'q25':float(np.quantile(a,.25)),'q75':float(np.quantile(a,.75))}
summary['n_all_voxels']=sum(sum(r['counts'].values()) for r in rows)
summary['spacing_counts']={str(x):sum(tuple(r['spacing'])==x for r in rows) for x in {tuple(r['spacing']) for r in rows}}
(out/'label_summary_500.json').write_text(json.dumps({'summary':summary,'cases':rows},indent=2))
print(json.dumps(summary,indent=2))
