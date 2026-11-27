"""Audit actual zero NCR Dice outside the five baseline-selected patients."""
from audit_and_figures import *


def main():
    manifest=read(BASE/'manifests/val80.json')
    lookup={r['case_id']:r for r in manifest['cases']}
    rows=[];transitions=[]
    c='BraTS2021_00348';row=lookup[c]
    gt,ref=array(row['gt']['path']);base,_=array(row['prediction']['path'],ref)
    mri=gray_scale(array(row['modalities']['T1ce']['path'],ref)[0])
    selected=(gt==2)|(base==2);crop=crop_for(selected,margin=11)
    z=int(selected.sum((0,1)).argmax())
    fig,axes=plt.subplots(3,4,figsize=(13,9))
    for i,(kind,directory) in enumerate(KINDS.items()):
        record=read(RUNS/directory/'records/NCR'/f'{c}.json')
        preds={}
        for b in [0,1,3,5]:
            pred,_=array(RUNS/directory/'predictions/NCR'/f'budget_{b}'/f'{c}.nii.gz',ref)
            preds[b]=pred
            m=record['budgets'][str(b)]['metrics']['NCR']
            assert dice(pred==2,gt==2)==m['dice']
            for a in range(4):
                for d in range(4):
                    n=int(np.count_nonzero((base==a)&(pred==d)))
                    if n and a!=d:transitions.append(dict(case_id=c,kind=kind,budget=b,old_class=a,new_class=d,voxels=n))
            rows.append(dict(case_id=c,kind=kind,target='NCR',budget=b,**m))
        for j,(label,pred) in enumerate([('GT',gt),('初始',base),('第1轮',preds[1]),('第5轮',preds[5])]):
            ax=axes[i,j];panel(ax,mri,pred,z,crop)
            if i==0:ax.set_title(label,fontsize=12)
            if j==0:ax.set_ylabel(NAMES[kind],fontsize=12)
            if j>0:ax.set_xlabel(f'NCR {dice(pred==2,gt==2)*100:.3f}%\n预测NCR {int((pred==2).sum())}体素',fontsize=10)
        p=record['steps'][0]['prompt']
        coords=np.argwhere(base==2)-np.asarray(p['anchor'])
        distance=np.linalg.norm(coords@ref.affine[:3,:3].T,axis=1)
        rows[-4]['first_prompt']=json.dumps(p,ensure_ascii=False)
        # Keep rows rectangular for CSV; put detailed mechanism in JSON below.
        assert np.count_nonzero(preds[1]==2)==0
        assert np.count_nonzero((base==2)&(preds[1]==3))==179
        print(kind,'all179 NCR->ET; max point distance',float(distance.max()),flush=True)
    fig.suptitle('真实Dice=0的额外失败例：BraTS2021_00348 / target=NCR / k='+str(z),fontsize=15)
    fig.text(.5,.017,'蓝=NCR，粉=ET，黄=ED。初始179个NCR体素在第1轮均变为ET；GT有160个NCR体素。此例不属于主表筛选的五例。',ha='center',fontsize=10)
    fig.subplots_adjust(left=.04,right=.995,top=.905,bottom=.09,wspace=.07,hspace=.25)
    fig.savefig(OUT/'figures/actual_zero_NCR_00348.png',dpi=180);plt.close(fig)
    for r in rows:r.setdefault('first_prompt','')
    save_csv('actual_zero_NCR_00348_metrics.csv',rows)
    save_csv('actual_zero_NCR_00348_label_transitions.csv',transitions)
    empty=[]
    for c in ['BraTS2021_00380','BraTS2021_00668']:
        for kind,directory in KINDS.items():
            record=read(RUNS/directory/'records/NCR'/f'{c}.json')
            for b in [0,1,3,5]:
                empty.append(dict(case_id=c,kind=kind,target='NCR',budget=b,**record['budgets'][str(b)]['metrics']['NCR']))
    save_csv('empty_GT_NCR_metrics.csv',empty)
    report={'extra_case':'BraTS2021_00348','GT_NCR_voxels':160,'initial_NCR_voxels':179,
            'budget1_NCR_voxels_each_kind':0,'initial_NCR_to_ET_voxels_each_kind':179,
            'first_transition_each_kind':'NCR->ET','first_head_each_kind':'ET+',
            'all_saved_NCR_snapshots_recomputed':12,'source_sha256':SOURCES,
            'empty_GT_NCR_cases':['BraTS2021_00380','BraTS2021_00668'],
            'empty_both_handling':'None (undefined), never converted to zero',
            'no_inference_or_training':True}
    (OUT/'actual_zero_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
