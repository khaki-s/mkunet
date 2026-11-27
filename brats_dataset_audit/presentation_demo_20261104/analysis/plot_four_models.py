#!/usr/bin/env python3
"""Publication/export figures from computed JSON, without patient images."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=Path(__file__).resolve().parent
d=json.loads((p/'four_model_analysis.json').read_text())
meta=json.loads((p/'model_metadata.json').read_text())
models=['ModDrop','SmallGeneralist','FullSizeGeneralist','SharedJoint']
labels=['ModDrop','Independent small generalist','Independent full-size generalist','Shared joint']
colors=['#6B7C93','#008A88','#7059AB','#D57C34']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white'})

fig,axes=plt.subplots(1,3,figsize=(14,4.6),sharex=True)
for ri,region in enumerate(['WT','TC','ET']):
    ax=axes[ri]
    for key,label,color in zip(models,labels,colors):
        y=[100*d['models'][key]['groups'][f'{k}mod'][region] for k in range(1,5)]
        ax.plot(range(1,5),y,'o-',label=label,color=color,linewidth=2,markersize=5)
    ax.set_title(region);ax.set_xticks(range(1,5));ax.set_xlabel('Available modalities')
    ax.grid(axis='y',color='#E5E9EE');ax.set_axisbelow(True)
axes[0].set_ylabel('Mean Dice (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.02))
fig.suptitle('Test100: cardinality-stratified performance',y=1.02)
fig.tight_layout(rect=(0,.13,1,1))
for ext in ['png','pdf','svg']:fig.savefig(p/f'cardinality_comparison.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(13,4.8))
for ax,group,title in zip(axes,['4mod','all15'],['All four modalities','All 15 modality subsets']):
    for mi,(key,label,color) in enumerate(zip(models,labels,colors)):
        ys=np.array([100*d['models'][key]['groups'][group][r] for r in ['WT','TC','ET']])
        xs=np.arange(3)+(mi-1.5)*.14
        ax.scatter(xs,ys,s=55,color=color,label=label)
        for x,y in zip(xs,ys):ax.annotate(f'{y:.2f}',(x,y),textcoords='offset points',xytext=(0,8+mi*8),ha='center',fontsize=9,color=color)
    ax.set_xticks(range(3),['WT','TC','ET']);ax.set_title(title);ax.grid(axis='y',color='#E5E9EE');ax.set_axisbelow(True)
    lo,hi=ax.get_ylim();ax.set_ylim(lo-.4,hi+1.2)
axes[0].set_ylabel('Mean Dice (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.02))
fig.tight_layout(rect=(0,.15,1,1))
for ext in ['png','pdf','svg']:fig.savefig(p/f'full_and_all15_comparison.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)

fig,ax=plt.subplots(figsize=(10,5))
for key,label,color in zip(models,labels,colors):
    x=meta[key]['total_parameters']/1e6;y=100*d['models'][key]['groups']['all15']['region_macro']
    ax.scatter(x,y,s=100,color=color)
    offset={'ModDrop':(8,-18),'SmallGeneralist':(8,8),'FullSizeGeneralist':(-8,8),'SharedJoint':(8,-18)}[key]
    ax.annotate(f'{label}\n{x:.2f} M / {y:.3f}%',(x,y),xytext=offset,textcoords='offset points',
                ha='right' if key=='FullSizeGeneralist' else 'left',fontsize=11,color=color)
ax.set_xlim(27,74);ax.set_ylim(83.3,84.45);ax.set_xlabel('Total parameters (millions)')
ax.set_ylabel('All15 mean Dice across WT / TC / ET (%)')
ax.set_title('Capacity and observed performance: one seed, matched test protocol')
ax.grid(color='#E5E9EE');ax.set_axisbelow(True);fig.tight_layout()
for ext in ['png','pdf','svg']:fig.savefig(p/f'capacity_performance.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
print('Saved 3 figures in PNG/PDF/SVG')
