from pathlib import Path
import csv
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent/'assets'
OUT.mkdir(exist_ok=True)
data=json.loads((ROOT/'analysis/four_model_analysis.json').read_text())
names=list(data['models'])
labels=['ModDrop','Small Generalist','Full-size Generalist','Shared Joint']
colors=['#8493A3','#007D85','#386CB0','#BD6234']
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})

fig,axes=plt.subplots(1,3,figsize=(13,4.4))
for j,(ax,reg) in enumerate(zip(axes,['WT','TC','ET'])):
    vals=[100*data['models'][m]['groups']['all15'][reg] for m in names]
    ax.bar(np.arange(4),vals,color=colors,width=.66)
    for x,v in enumerate(vals):ax.text(x,v+.025,f'{v:.2f}',ha='center',fontsize=12,fontweight='bold')
    ax.set_ylim(min(vals)-.45,max(vals)+.3)
    ax.set_xticks(range(4),['Base','Small-G','Full-G','Shared-J'],rotation=15)
    ax.set_title(reg,fontweight='bold')
    if j==0:ax.set_ylabel('Mean Dice (%)')
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('test100 × 15 masks: patient- and mask-equal means',y=1.015,fontsize=15)
fig.tight_layout()
fig.savefig(OUT/'all15_regions.png',dpi=180,bbox_inches='tight')
fig.savefig(OUT/'all15_regions.pdf',bbox_inches='tight');plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(13,4.7),gridspec_kw={'width_ratios':[1,1.2]})
for i,m in enumerate(names):
    vals=[100*data['models'][m]['groups'][f'{k}mod']['region_macro'] for k in range(1,5)]
    axes[0].plot(range(1,5),vals,'o-',label=labels[i],color=colors[i],lw=2)
axes[0].set_xticks(range(1,5));axes[0].set_xlabel('Number of available modalities')
axes[0].set_ylabel('WT/TC/ET macro Dice (%)');axes[0].grid(alpha=.15)
axes[0].legend(fontsize=10,loc='lower right');axes[0].set_title('Performance by modality count')
rows=list(csv.DictReader((ROOT/'analysis/paired_differences.csv').open()))
selected=[]
for m,c in [('SmallGeneralist','ModDrop'),('FullSizeGeneralist','ModDrop'),('SharedJoint','ModDrop'),('SharedJoint','SmallGeneralist'),('FullSizeGeneralist','SmallGeneralist')]:
    selected.append(next(r for r in rows if r['model']==m and r['comparator']==c and r['group']=='all15' and r['region']=='region_macro'))
plotlabels=['Small-G − Base','Full-G − Base','Shared-J − Base','Shared-J − Small-G','Full-G − Small-G']
for i,r in enumerate(selected):
    v=float(r['mean_delta_pp']);lo=float(r['ci95_low_pp']);hi=float(r['ci95_high_pp'])
    axes[1].errorbar(v,4-i,xerr=[[v-lo],[hi-v]],fmt='o',color=colors[1] if i<3 else colors[3],capsize=4)
    axes[1].text(hi+.035,4-i,f'{v:+.3f}',va='center',fontsize=11)
axes[1].set_yticks(range(5),plotlabels[::-1]);axes[1].axvline(0,color='#637487',lw=1,ls='--')
axes[1].set_xlim(-.7,1.23);axes[1].set_ylim(-.7,4.6)
axes[1].set_xlabel('Difference in percentage points (paired 95% CI)')
axes[1].set_title('All-15 macro Dice: 100 paired patients')
axes[1].grid(axis='x',alpha=.15)
fig.tight_layout()
fig.savefig(OUT/'cardinality_paired.png',dpi=180,bbox_inches='tight')
fig.savefig(OUT/'cardinality_paired.pdf',bbox_inches='tight');plt.close(fig)

source=ROOT.parent/'legacy5_test100_failure_review_20261021/figures/case_00102_zoom.png'
shutil.copyfile(source,OUT/'case_00102_zoom.png')
print(json.dumps({'figures':sorted(x.name for x in OUT.iterdir())}))
