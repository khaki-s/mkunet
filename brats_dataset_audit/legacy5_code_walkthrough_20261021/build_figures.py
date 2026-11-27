"""Render the inspected Legacy5 computation graph and saved training diagnostics.

Reads existing local artifacts; does not run inference, CUDA, or training.
"""
from pathlib import Path
import collections
import hashlib
import json
import csv
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties
import numpy as np

HERE = Path(__file__).resolve().parent
RESULT = Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres')
SOURCE = Path('/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2')
FONT = FontProperties(family=['DejaVu Sans', 'Droid Sans Fallback'])
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback'], 'font.size': 12,
                     'axes.unicode_minus': False, 'svg.fonttype': 'path',
                     'savefig.facecolor': 'white'})
BLUE, ORANGE, PURPLE, GRAY = '#2463a5', '#bb641e', '#8055a1', '#556575'
names = ['T1', 'T1ce', 'T2', 'FLAIR', 'Generalist']
regions = ['WT', 'TC', 'ET']


def box(ax, xy, w, h, label, color=BLUE, fs=13):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.015,rounding_size=0.04',
                              linewidth=1.6, edgecolor=color, facecolor=color+'0c'))
    ax.text(x+w/2, y+h/2, label, ha='center', va='center', fontsize=fs,
            color='#182a3b', fontproperties=FONT, linespacing=1.5)


def arrow(ax, a, b, color=GRAY, text=None, rad=0, dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=17,
                               linewidth=1.7, color=color,
                               linestyle='--' if dashed else '-',
                               connectionstyle=f'arc3,rad={rad}'))
    if text:
        ax.text((a[0]+b[0])/2, (a[1]+b[1])/2+.09, text,
                ha='center', va='bottom', color=color, fontsize=11, fontproperties=FONT)


def save(fig, name):
    fig.savefig(HERE/'figures'/f'{name}.png', dpi=190, bbox_inches='tight')
    fig.savefig(HERE/'figures'/f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


def read_data():
    contract = json.loads((RESULT/'fold_0/agent_experiment.json').read_text())
    recorded = json.loads((RESULT/'fold_0/agent_v2_source_hashes.json').read_text())
    files = ['agent_v2/generalist/network.py', 'agent_v2/generalist/blocks.py',
             'agent_v2/generalist/trainer.py', 'agent_v1/blocks.py', 'agent_v1/network.py',
             'agent_v1/trainer.py', 'semantic_moe/blocks.py']
    hashes = {n: {'sha256': hashlib.sha256((SOURCE/n).read_bytes()).hexdigest(),
                  'matches_training_record': hashlib.sha256((SOURCE/n).read_bytes()).hexdigest()==recorded[n]}
              for n in files}
    last = None
    for line in (RESULT/'fold_0/module_diagnostics.jsonl').open():
        d = json.loads(line)
        if d.get('kind') == 'GENERALIST_15_MASK_PATCH_PROBE':
            last = d
    sums = collections.defaultdict(lambda: [0, 0., 0., 0.])
    for row in csv.DictReader((RESULT/'fold_0/test100_15_modalities/routing_per_case.csv').open()):
        if int(row['mask_code']) != 15:
            continue
        x = sums[(row['region'], row['modality'])]
        x[0] += 1
        for i, key in enumerate(['weight', 'beta', 'effective_weight'], 1):
            x[i] += float(row[key])
    table = [{ 'region': r, 'expert': n, 'n_cases': x[0],
               'weight': x[1]/x[0], 'beta': x[2]/x[0], 'effective_weight': x[3]/x[0]}
             for (r,n),x in sums.items()]
    data = {'result_directory': str(RESULT), 'training_options': contract['options'],
            'plans': contract['data_and_plans'], 'source_verification': hashes,
            'last_training_probe': {'epoch_zero_based': last['epoch'],
                                    'mask15': last['masks']['15'], 'mask1': last['masks']['1'],
                                    'scope': 'final-epoch fixed validation patch; not test-set average or best checkpoint'},
            'best_test100_full_modality_routing': table,
            'routing_scope': '100 case-level window/TTA means, averaged with equal case weights'}
    (HERE/'evidence.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    return data


def architecture():
    fig,ax = plt.subplots(figsize=(15,8))
    ax.set(xlim=(0,15), ylim=(0,8)); ax.axis('off')
    ax.text(.25,7.65,'指定 Legacy5 模型：专家通信 → 修正专家预测 → 输出融合',
            fontsize=21, weight='bold', fontproperties=FONT)
    box(ax,(.3,3.15),2.15,1.3,'四模态 MRI\n缺失通道归零\n显式物理 mask')
    box(ax,(3.0,5.65),3.0,1.05,'Joint UNet\nencoder → decoder',BLUE)
    box(ax,(6.65,5.65),2.3,1.05,'主干 logits\nz_J',BLUE)
    box(ax,(3.0,2.85),3.0,1.65,'五个独立专家\nT1 / T1ce / T2 / FLAIR\nGeneralist（图像＋可用性）',ORANGE)
    box(ax,(6.65,3.2),2.3,1.0,'一轮同伴通信\n不接收自身消息',ORANGE)
    box(ax,(9.55,3.2),2.1,1.0,'修正后专家 logits\nz_m + 0.1 Δz_m',ORANGE,12)
    box(ax,(9.55,1.2),2.1,1.0,'专家输出加权和\nz_E = Σ w_m z̃_m',ORANGE,12)
    box(ax,(6.65,.65),2.3,1.15,'独立 router 读取 MRI\nWT / TC / ET 各 5 权重',PURPLE,12)
    box(ax,(12.15,5.45),2.4,1.45,'最终融合 logits\nz_F=(1−β) z_J+β z_E\n随后得到分割结果',PURPLE,12)
    box(ax,(12.15,2.55),2.4,1.1,'训练分割损失\n同时更新相关分支',PURPLE,12)
    arrow(ax,(2.45,4.3),(3,6.15),BLUE)
    arrow(ax,(2.45,3.8),(3,3.7),ORANGE)
    arrow(ax,(6,6.15),(6.65,6.15),BLUE)
    arrow(ax,(6,3.7),(6.65,3.7),ORANGE)
    arrow(ax,(8.95,3.7),(9.55,3.7),ORANGE)
    arrow(ax,(10.6,3.2),(10.6,2.2),ORANGE)
    arrow(ax,(2.2,3.15),(6.65,1.2),PURPLE,rad=.23)
    arrow(ax,(8.95,1.2),(9.55,1.7),PURPLE)
    arrow(ax,(8.95,6.15),(12.15,6.15),BLUE)
    ax.plot([11.65,14.85,14.85,13.35],[1.7,1.7,7.15,7.15],color=ORANGE,lw=1.7)
    arrow(ax,(13.35,7.15),(13.35,6.9),ORANGE)
    arrow(ax,(13.3,5.45),(13.3,3.65),PURPLE)
    ax.text(3.2,5.05,'主干先独立完成解码；专家特征没有送入其 encoder / skip / decoder',
            fontsize=12,color=BLUE,fontproperties=FONT)
    ax.text(.35,.14,'实线：前向数据流。训练时，最终损失通过融合公式回传主干；这与中间特征注入不同。',
            fontsize=12,color=GRAY,fontproperties=FONT)
    save(fig,'01_architecture')


def receiver():
    fig,ax=plt.subplots(figsize=(16,9))
    ax.set(xlim=(0,16),ylim=(0,9));ax.axis('off')
    ax.text(.25,8.6,'以接收专家 m 为例：消息和预测分歧一起决定修正量',fontsize=21,fontproperties=FONT)
    box(ax,(.25,6.7),2.6,1.05,'自己的 decoder 特征\nh_m：64×16×20×14',BLUE,12)
    box(ax,(.25,4.35),2.6,1.05,'其他可用专家特征 h_j\n发送者 j ≠ m',ORANGE,12)
    box(ax,(3.4,6.7),2.25,1.05,'各自 1×1×1 投影\nH_m：16 通道',BLUE,12)
    box(ax,(3.4,4.35),2.25,1.05,'各自 1×1×1 投影\nH_j：16 通道',ORANGE,12)
    box(ax,(6.2,6.7),3.5,1.05,'空间平均 → Q / K → softmax\n每个接收者、每个区域的一组 A_mj',PURPLE,12)
    box(ax,(6.2,4.35),3.5,1.05,'空间 V：每区域 16 通道\n按 A_mj 聚合 → 三个消息图 M',ORANGE,12)
    box(ax,(.25,1.7),2.6,1.1,'自己和同伴原始 logits\nz_m 与 z_j',GRAY,12)
    box(ax,(3.4,1.7),2.25,1.1,'降采样 logits\n再 sigmoid 得概率',GRAY,12)
    box(ax,(6.2,1.7),3.5,1.1,'按相同 A_mj 聚合概率\n减去自己的概率 → 三张分歧图 D',PURPLE,12)
    box(ax,(10.4,4.0),2.4,1.65,'拼接 67 通道\n自身 H：16\n三个消息 M：48\n三个分歧 D：3',ORANGE,12)
    box(ax,(13.35,4.0),2.4,1.65,'修正网络 C_m\n3³ 卷积 67→16\nLeakyReLU\n1³ 卷积 16→3',ORANGE,12)
    box(ax,(12.65,1.35),3.1,1.35,'上采样到原尺寸\n修正自己的 logits\nz̃_m = z_m + 0.1 Δz_m',PURPLE,11)
    arrow(ax,(2.85,7.2),(3.4,7.2),BLUE)
    arrow(ax,(2.85,4.9),(3.4,4.9),ORANGE)
    arrow(ax,(5.65,7.2),(6.2,7.2),BLUE)
    arrow(ax,(5.65,4.9),(7.1,6.7),ORANGE)
    arrow(ax,(5.65,4.9),(6.2,4.9),ORANGE)
    arrow(ax,(8,6.7),(8,5.4),PURPLE)
    arrow(ax,(2.85,2.25),(3.4,2.25),GRAY)
    arrow(ax,(5.65,2.25),(6.2,2.25),GRAY)
    ax.plot([4.5,4.5,11.6],[7.75,8.05,8.05],color=BLUE,lw=1.7)
    arrow(ax,(11.6,8.05),(11.6,5.65),BLUE)
    ax.text(9.8,7.95,'自身 H 也保留',fontsize=11,color=BLUE,fontproperties=FONT)
    arrow(ax,(9.7,4.9),(10.4,4.9),ORANGE)
    arrow(ax,(9.7,2.25),(10.7,4),PURPLE)
    arrow(ax,(12.8,4.9),(13.35,4.9),ORANGE)
    arrow(ax,(14.55,4),(14.55,2.7),ORANGE)
    ax.text(.35,.65,'A 没有空间维度；M、D 和卷积修正保留空间变化。所有专家同时读取通信前的状态，只通信一轮。',
            fontsize=13,color=GRAY,fontproperties=FONT)
    ax.text(.35,.18,'尺寸按单个样本表示，省略 batch；输入 patch 为 128×160×112。A 还用于概率分歧路径。',
            fontsize=12,color=GRAY,fontproperties=FONT)
    save(fig,'02_receiver_detail')


def attention_figure(data):
    x=data['last_training_probe']['mask15']
    a=np.array(x['message_attention'])[0]  # receiver, region, sender
    w=np.array(x['weights'])[0]
    fig=plt.figure(figsize=(15,9.0))
    gs=fig.add_gridspec(2,3,height_ratios=[1, .9],hspace=.68,wspace=.35)
    for c,r in enumerate(regions):
        ax=fig.add_subplot(gs[0,c])
        cm=plt.get_cmap('Blues').copy();cm.set_bad('#e9edf1')
        arr=np.ma.masked_where(np.eye(5,dtype=bool),a[:,c,:])
        im=ax.imshow(arr,vmin=0,vmax=.30,cmap=cm)
        ax.set_xticks(range(5),names,rotation=30,ha='right',fontsize=9)
        ax.set_yticks(range(5),names,fontsize=9)
        ax.set_title(f'{r} 同伴通信 A',fontproperties=FONT,fontsize=15)
        ax.set_xlabel('发送者',fontproperties=FONT);ax.set_ylabel('接收者',fontproperties=FONT)
        for i in range(5):
            for j in range(5):
                ax.text(j,i,'—' if i==j else f'{a[i,c,j]:.4f}',ha='center',va='center',fontsize=8,
                        color=GRAY if i==j else 'white')
    ax=fig.add_subplot(gs[1,:])
    ax.imshow(w,vmin=0,vmax=.8,cmap='YlOrBr',aspect='auto')
    ax.set_xticks(range(5),names,fontsize=12)
    ax.set_yticks(range(3),regions,fontsize=12)
    ax.set_title('同一 patch 的输出路由 w：与上面的通信 A 是两个独立模块',fontproperties=FONT,fontsize=16,pad=12)
    for i in range(3):
        for j in range(5):
            ax.text(j,i,f'{w[i,j]:.4f}',ha='center',va='center',fontsize=14,
                    color='white' if w[i,j]>.5 else '#192f40')
    fig.suptitle('真实记录：epoch 299（第300轮）的全模态固定验证 patch',fontproperties=FONT,fontsize=21,y=.995)
    fig.text(.07,.01,'通信接近均匀，不代表消息无效；输出路由明显偏向 FLAIR / T1ce。这里只展示一个训练末轮探针，不能推广到所有病例。',
             fontproperties=FONT,fontsize=12,color=GRAY)
    save(fig,'03_saved_attention_and_routing')


def coefficients(data):
    table={(r['region'],r['expert']):r for r in data['best_test100_full_modality_routing']}
    rows=[]
    for c in regions:
        rows.append([1-table[c,'T1']['beta']]+[table[c,n]['effective_weight'] for n in names])
    mat=np.array(rows)
    labels=['Joint',*names]
    colors=['#2463a5','#c9b07d','#c95a33','#4e9992','#88a84f','#a576b0']
    fig,ax=plt.subplots(figsize=(13,4.8))
    left=np.zeros(3)
    for j,(lab,col) in enumerate(zip(labels,colors)):
        ax.barh(np.arange(3),mat[:,j],left=left,color=col,label=lab,height=.58,edgecolor='white')
        for c in range(3):
            if mat[c,j]>.055:
                ax.text(left[c]+mat[c,j]/2,c,f'{100*mat[c,j]:.1f}%',ha='center',va='center',fontsize=12,color='white')
        left+=mat[:,j]
    ax.set_yticks(range(3),regions,fontsize=14);ax.invert_yaxis()
    ax.set_xlim(0,1);ax.set_xticks([0,.2,.4,.6,.8,1],['0%','20%','40%','60%','80%','100%'])
    ax.set_xlabel('最终 logits 的直接混合系数：Joint 为 1−β，各专家为 β×w',fontproperties=FONT,fontsize=13)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=6,frameon=False)
    ax.spines[['top','right','left']].set_visible(False)
    fig.suptitle('checkpoint_best：test100 全模态下的平均输出系数',fontproperties=FONT,fontsize=20,y=.98)
    fig.text(.125,.865,'每病例先汇总滑窗 / TTA，再对100病例等权平均。系数大小不等于准确率或因果贡献。',
             fontproperties=FONT,color=GRAY,fontsize=11)
    fig.subplots_adjust(top=.78,bottom=.3)
    save(fig,'04_best_output_coefficients')


if __name__=='__main__':
    data=read_data()
    architecture();receiver();attention_figure(data);coefficients(data)
    print(json.dumps({'output':str(HERE),'source_hashes_match':all(x['matches_training_record'] for x in data['source_verification'].values()),
                      'figures':4,'probe_epoch':data['last_training_probe']['epoch_zero_based']},ensure_ascii=False))
