"""Visualize saved pilot predictions and every recorded annotation, CPU only."""
from pathlib import Path
import csv
import hashlib
import json
import os

os.environ.setdefault('MPLCONFIGDIR','/tmp/brats_example_mpl_20261106')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle
import nibabel as nib
import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]/'interactive_val80_protocol_20261105'
OUT=HERE/'interactive_update_20261106/example_visualization_20261106'
OUT.mkdir(parents=True,exist_ok=True)
FONT_PATH='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
font_manager.fontManager.addfont(FONT_PATH)
FONT=FontProperties(family=['DejaVu Sans',FontProperties(fname=FONT_PATH).get_name()])
plt.rcParams.update({'font.size':13,'figure.facecolor':'white','savefig.facecolor':'white',
                     'font.family':['DejaVu Sans',FontProperties(fname=FONT_PATH).get_name()]})
KINDS={'point':'pilot2_points','box':'pilot2_boxes','point_box':'pilot2_point_box'}
LABELS={'point':'5点后（5轮）','box':'5框后（5轮）','point_box':'5点+5框后（5轮）'}
PALETTE=np.array([[0,0,0,0],[0,.75,.85,.57],[.96,.65,.16,.73],[.89,.22,.56,.70]])
POS,NEG='#22E57B','#F45353'
manifest=json.loads((EXP/'manifests/val80.json').read_text())
audit={'new_inference':False,'scope':'joint; saved two-case pilot; not full val80',
       'colours':{'ED':'cyan','NCR':'gold','ET':'pink','positive_prompt':POS,'negative_prompt':NEG},'cases':{}}


def read(path):return json.loads(path.read_text())


def figure_save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)


def title(ax,text,size=16):ax.set_title(text,fontproperties=FONT,fontsize=size,pad=12)


def show(ax,mri,seg,z,bounds,scale):
    ax.imshow(mri[:,:,z].T,origin='lower',cmap='gray',vmin=scale[0],vmax=scale[1],interpolation='nearest')
    if seg is not None:ax.imshow(PALETTE[seg[:,:,z]].transpose(1,0,2),origin='lower',interpolation='nearest')
    ax.set_xlim(bounds[:2]);ax.set_ylim(bounds[2:]);ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)


def legend(fig,y=.075):
    fig.legend(handles=[Patch(facecolor=PALETTE[i,:3],label=n) for i,n in [(1,'ED'),(2,'NCR'),(3,'ET')]],
               loc='lower center',bbox_to_anchor=(.5,y),ncol=3,frameon=False,fontsize=16)


def metrics(seg,gt):
    result={}
    for region,values in {'WT':(1,2,3),'TC':(2,3),'ET':(3,),'ED':(1,),'NCR':(2,)}.items():
        p,g=np.isin(seg,values),np.isin(gt,values)
        result[region]=2*np.count_nonzero(p&g)/(np.count_nonzero(p)+np.count_nonzero(g))
    return result


def add_prompt(ax,p,number):
    colour=POS if p['positive'] else NEG
    if p['kind'] in ('point','point_box'):
        x,y,z=p['voxel']
        ax.scatter([x],[y],s=100,marker='+',c='white',linewidths=3,zorder=5)
        ax.scatter([x],[y],s=95,marker='+',c=colour,linewidths=1.7,zorder=6)
    if p['kind'] in ('box','point_box'):
        a,b=p['box_start'],p['box_stop']
        ax.add_patch(Rectangle((a[0]-.5,a[1]-.5),b[0]-a[0],b[1]-a[1],fill=False,edgecolor='black',lw=3.8))
        ax.add_patch(Rectangle((a[0]-.5,a[1]-.5),b[0]-a[0],b[1]-a[1],fill=False,edgecolor=colour,lw=2.1))
    x,y,z=p['anchor']
    ax.text(x+2,y+3,str(number),color=colour,fontsize=14,weight='bold',
            bbox=dict(facecolor='black',alpha=.65,edgecolor='none',pad=1))


for case,slices in [('BraTS2021_00022',[74,92]),('BraTS2021_00020',[65,74])]:
    row=next(x for x in manifest['cases'] if x['case_id']==case)
    ref=nib.load(row['prediction']['path']);initial=np.asarray(ref.dataobj,dtype=np.uint8)
    gtimage=nib.load(row['gt']['path']);gt=np.asarray(gtimage.dataobj,dtype=np.uint8)
    image=nib.load(row['modalities']['T1ce']['path']);mri=image.get_fdata(dtype=np.float32)
    assert initial.shape==gt.shape==mri.shape
    assert np.allclose(ref.affine,gtimage.affine) and np.allclose(ref.affine,image.affine)
    predictions={};records={};paths={}
    for kind,folder in KINDS.items():
        root=EXP/'runs/local_v2_pointbox'/folder
        records[kind]=read(root/'records/joint'/f'{case}.json')
        path=root/'predictions/joint/budget_5'/f'{case}.nii.gz'
        final_image=nib.load(path);predictions[kind]=np.asarray(final_image.dataobj,dtype=np.uint8)
        assert np.allclose(ref.affine,final_image.affine)
        m=metrics(predictions[kind],gt)
        for r in m:assert abs(m[r]-records[kind]['budgets']['5']['metrics'][r]['dice'])<1e-12
        paths[kind]=str(path)
    base=metrics(initial,gt)
    for r in base:assert abs(base[r]-records['point']['baseline'][r]['dice'])<1e-12
    # One crop for every condition and slice, including all GT and prompt positions.
    foreground=np.any(gt[:,:,slices]>0,axis=2)
    xy=np.argwhere(foreground)
    prompts=np.array([s['prompt']['anchor'][:2] for r in records.values() for s in r['steps']])
    xy=np.concatenate((xy,prompts),axis=0)
    lo=np.maximum(xy.min(axis=0)-15,0);hi=np.minimum(xy.max(axis=0)+16,initial.shape[:2])
    # Square crop preserves voxel aspect while making the same anatomy easy to compare.
    size=int(max(hi-lo));centre=(lo+hi)/2
    lo=np.maximum(0,np.minimum(np.floor(centre-size/2),np.array(initial.shape[:2])-size)).astype(int)
    hi=lo+size;bounds=(lo[0],hi[0],lo[1],hi[1])
    scale=np.percentile(mri[mri>0],[1,99])
    fig,axes=plt.subplots(2,5,figsize=(17,8.9))
    columns=[('GT',gt),('初始预测 M0',initial),*[(LABELS[k],predictions[k]) for k in KINDS]]
    for rr,z in enumerate(slices):
        for cc,(name,seg) in enumerate(columns):
            ax=axes[rr,cc];show(ax,mri,seg,z,bounds,scale)
            if rr==0:title(ax,name)
            if cc==0:ax.set_ylabel(f'k = {z}',fontsize=16);ax.yaxis.set_label_coords(-.06,.5)
    for cc,(_,seg) in enumerate(columns):
        m=metrics(seg,gt)
        if cc==0:
            axes[-1,cc].set_xlabel('参考标签',fontproperties=FONT,fontsize=14,labelpad=10)
        else:
            axes[-1,cc].set_xlabel('ED {:.2f} | NCR {:.2f}\nET {:.2f}'.format(*(100*m[k] for k in ('ED','NCR','ET'))),fontsize=13,labelpad=10)
    fig.suptitle(case+'：GT、初始预测与三种独立纠错结果',fontproperties=FONT,fontsize=22,y=.99)
    legend(fig,.035)
    fig.text(.5,.016,'同一 T1ce、同一切片、同一裁剪；底部为全三维 Dice %，不是单张切片分数。',fontproperties=FONT,fontsize=13,ha='center')
    fig.subplots_adjust(left=.025,right=.995,top=.90,bottom=.16,wspace=.035,hspace=.05)
    figure_save(fig,case[-5:]+'_GT_M0_5point_5box_5paired_comparison')
    audit['cases'][case]={'slices':slices,'display_modality':'T1ce for all comparisons',
        'crop_native_ij':[lo.tolist(),hi.tolist()],'paths':{'gt':row['gt']['path'],'initial':row['prediction']['path'],**paths},
        'initial_dice':base,'final_dice':{k:metrics(a,gt) for k,a in predictions.items()}}

    # Every annotation is shown on its own actual slice. No 3D points are projected
    # onto unrelated 2D slices, and pure-box mode does not acquire a fake click.
    fig,axes=plt.subplots(3,5,figsize=(17,11.4))
    csv_rows=[]
    for rr,(kind,r) in enumerate(records.items()):
        for cc,step in enumerate(r['steps']):
            p=step['prompt'];z=p['anchor'][2];ax=axes[rr,cc]
            show(ax,mri,None,z,bounds,scale);add_prompt(ax,p,cc+1)
            title(ax,f"第{cc+1}轮 / {p['head']} {'+' if p['positive'] else '−'} / k={z}",14)
            ax.set_xlabel(p['transition']+'\n'+('p='+str(tuple(p['voxel'])) if kind!='box' else '2D box only'),fontsize=12,labelpad=8)
            if cc==0:
                ax.set_ylabel({'point':'点模式','box':'框模式','point_box':'点框联合'}[kind],fontproperties=FONT,fontsize=18)
                ax.yaxis.set_label_coords(-.08,.5)
            csv_rows.append({'case_id':case,'kind':kind,'round':step['round_number'],
                **{k:p.get(k) for k in ('transition','head','positive','voxel','box_start','box_stop')}})
    fig.suptitle(case+'：三种模式各五轮的真实新增提示',fontproperties=FONT,fontsize=22,y=.995)
    fig.text(.5,.015,'绿 = 包含当前 head；红 = 排除当前 head。每格使用该轮实际 k 切片；框模式没有附加点。\n图示统一用 T1ce 定位；实际后端 WT 使用 FLAIR，TC/ET 使用 T1ce。',fontproperties=FONT,fontsize=12,ha='center')
    fig.subplots_adjust(left=.055,right=.995,top=.925,bottom=.12,wspace=.04,hspace=.40)
    figure_save(fig,case[-5:]+'_all_15_round_prompts')
    with (OUT/(case[-5:]+'_round_annotations.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)

    if case.endswith('00022'):
        # Only the saved 0/1/3/5 snapshots are used; round-2/4 masks are not invented.
        snapshots={}
        runroot=EXP/'runs/local_v2_pointbox/pilot2_point_box'
        for b in (0,1,3,5):snapshots[b]=np.asarray(nib.load(runroot/'predictions/joint'/f'budget_{b}'/(case+'.nii.gz')).dataobj,dtype=np.uint8)
        fig,axes=plt.subplots(2,5,figsize=(17,8.9))
        cols=[('GT',gt),('M0：无提示',snapshots[0]),('M1：1点+1框',snapshots[1]),
              ('M3：3点+3框',snapshots[3]),('M5：5点+5框',snapshots[5])]
        for rr,z in enumerate(slices):
            for cc,(name,seg) in enumerate(cols):
                ax=axes[rr,cc];show(ax,mri,seg,z,bounds,scale)
                if rr==0:title(ax,name)
                if cc==0:ax.set_ylabel(f'k = {z}',fontsize=16)
        fig.suptitle(case+'：点框联合逐轮更新后的已保存快照',fontproperties=FONT,fontsize=22,y=.99)
        legend(fig,.055)
        fig.text(.5,.025,'M0 → 第1轮一框一点 → M1 → … → 第5轮一框一点 → M5；M2、M4 未保存图像快照。',fontproperties=FONT,fontsize=14,ha='center')
        fig.subplots_adjust(left=.025,right=.995,top=.90,bottom=.13,wspace=.035,hspace=.05)
        figure_save(fig,'00022_paired_saved_snapshots')

transitions={}
names=['BG','ED','NCR','ET'];heads=['WT','TC','ET']
for old in range(4):
    for new in range(4):
        if old==new:continue
        positive=new>old;head=heads[new-1 if positive else new]
        transitions[names[old]+'→'+names[new]]={'head':head,'positive':positive}
assert len(transitions)==12
audit['all_12_transitions']=transitions
(OUT/'visualization_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
print(json.dumps({'output':str(OUT),'png_files':[x.name for x in OUT.glob('*.png')],
                  'saved_nifti_metrics_verified':True,'transitions':transitions},ensure_ascii=False,indent=2))
