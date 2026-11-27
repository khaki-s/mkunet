"""Build a native-text PPTX, a PDF, and PNG previews from one slide layout.

No external dependencies beyond the user's existing numpy/matplotlib/Pillow.
No training, model inference, or network calls are performed.
"""
from pathlib import Path
import csv
import json
import math
import re
import collections
import zipfile
import posixpath
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
from PIL import Image, ImageOps, ImageDraw

from pptx_writer import NativeSlide, write_pptx
import build_figures

HERE=Path(__file__).resolve().parent
FIG=HERE/'figures';PREVIEW=HERE/'slides';PREVIEW.mkdir(exist_ok=True)
FONT=FontProperties(family=['DejaVu Sans','Droid Sans Fallback'])
plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],
                     'svg.fonttype':'path','axes.unicode_minus':False,'figure.max_open_warning':0})
W,H=13.3333333333,7.5
BLUE='#2463a5';ORANGE='#bb641e';PURPLE='#8055a1';INK='#233346';GRAY='#556575'
RESULT=build_figures.RESULT
SOURCE=build_figures.SOURCE
MASKS=[8,1,2,4,9,10,12,3,5,6,11,13,14,7,15]
NAMES=['FLAIR','T1','T1ce','T2','Generalist']
REGIONS=['ET','TC','WT']
BITS={'T1':1,'T1ce':2,'T2':4,'FLAIR':8}
SLIDES=[];LAYOUT=[];OUTLINE=[]


def aggregate():
    rows=list(csv.DictReader((RESULT/'fold_0/test100_15_modalities/routing_per_case.csv').open()))
    groups=collections.defaultdict(list);keys=set();sums=collections.defaultdict(float)
    max_effective=0.;max_missing=0.;betas=collections.defaultdict(set)
    for r in rows:
        k=(r['case_id'],int(r['mask_code']),r['region'],r['modality'])
        if k in keys:raise ValueError('Duplicate route row')
        keys.add(k)
        w,b,e=map(float,[r['weight'],r['beta'],r['effective_weight']])
        max_effective=max(max_effective,abs(w*b-e))
        if r['present']=='0':max_missing=max(max_missing,abs(w))
        sums[k[:3]]+=w;betas[r['region']].add(b)
        groups[k[1:]].append(r)
    max_sum=max(abs(v-1) for v in sums.values())
    assert len(rows)==22500 and max_sum<1e-6 and max_effective<1e-6 and max_missing==0
    assert all(len(v)==1 for v in betas.values())
    out=[]
    for row_index,mask in enumerate(MASKS,1):
        mods='+'.join(n for n in ['FLAIR','T1','T1ce','T2'] if mask&BITS[n])
        for region in REGIONS:
            for name in NAMES:
                rs=groups[mask,region,name]
                assert len(rs)==100 and len({r['case_id'] for r in rs})==100
                ws=np.array([float(r['weight']) for r in rs])
                es=np.array([float(r['effective_weight']) for r in rs])
                b=float(rs[0]['beta'])
                out.append(dict(display_row=row_index,mask_code=mask,modalities=mods,
                                region=region,expert=name,n_cases=100,
                                mean_weight=float(ws.mean()),sd_case_weight=float(ws.std(ddof=1)),
                                beta=b,joint_coefficient=1-b,mean_effective_weight=float(es.mean())))
    with (HERE/'weights_15_masks.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
    check={'source_rows':len(rows),'n_cases':100,'n_masks':15,'n_regions':3,'n_experts':5,
           'max_case_weight_sum_error':max_sum,'max_effective_vs_beta_times_weight_error':max_effective,
           'max_abs_weight_for_missing_expert':max_missing,
           'beta_by_region':{k:list(v)[0] for k,v in betas.items()},
           'mean_scope':'Equal-case mean of already recorded equal-window/TTA means',
           'display_column_order':NAMES,'display_region_order':REGIONS,'display_mask_order':MASKS,
           'checkpoint':'checkpoint_best.pth','rounding':'two decimals in heatmaps; full precision in CSV'}
    (HERE/'weight_verification.json').write_text(json.dumps(check,ensure_ascii=False,indent=2)+'\n')
    return {(r['mask_code'],r['region'],r['expert']):r for r in out},check


def heatmap(table,effective=False,one_region=None):
    regs=[one_region] if one_region else REGIONS
    labels=(['Joint'] if effective else [])+['FLAIR','T1','T1ce','T2','G']
    width=16 if len(regs)==3 else 8.5
    fig=plt.figure(figsize=(width,6.9 if len(regs)==3 else 8.4))
    ratios=[2.1]+[len(labels)]*len(regs)+[.26]
    gs=fig.add_gridspec(1,len(ratios),width_ratios=ratios,wspace=.10)
    ax=fig.add_subplot(gs[0,0]);ax.set(xlim=(-1.6,3.7),ylim=(14.5,-.5));ax.axis('off')
    for j,n in enumerate(['FLAIR','T1','T1ce','T2']):
        ax.text(j,-1.02,'FL' if n=='FLAIR' else n,ha='left',fontsize=11,rotation=55,fontweight='bold')
    ax.text(-1.15,-1.02,'行',ha='center',fontsize=12,fontproperties=FONT)
    for i,mask in enumerate(MASKS):
        ax.text(-1.15,i,str(i+1),ha='center',va='center',fontsize=14)
        for j,n in enumerate(['FLAIR','T1','T1ce','T2']):
            ax.scatter(j,i,s=45,facecolors='#1e2935' if mask&BITS[n] else 'white',
                       edgecolors='#56616b',linewidths=1.1)
    for ri,reg in enumerate(regs):
        ax=fig.add_subplot(gs[0,ri+1]);mat=[]
        for mask in MASKS:
            row=[]
            if effective:row.append(table[mask,reg,'T1']['joint_coefficient'])
            row.extend(table[mask,reg,n]['mean_effective_weight' if effective else 'mean_weight'] for n in NAMES)
            mat.append(row)
        mat=np.array(mat)
        im=ax.imshow(mat,vmin=0,vmax=1,cmap='YlGn',aspect='auto')
        ax.set_xticks(range(len(labels)),labels,fontsize=14,rotation=30,ha='left')
        ax.xaxis.tick_top();ax.tick_params(axis='both',which='both',length=0)
        ax.set_yticks([])
        ax.set_xticks(np.arange(-.5,len(labels),1),minor=True)
        ax.set_yticks(np.arange(-.5,15,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=1.8)
        ax.set_title({'ET':'Enhancing tumor · ET','TC':'Tumor core · TC','WT':'Whole tumor · WT'}[reg],
                     fontsize=17,pad=48,fontweight='bold')
        for i in range(15):
            for j in range(len(labels)):
                ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=16,
                        color='white' if mat[i,j]>.55 else '#152d22')
        for spine in ax.spines.values():spine.set_visible(False)
    cb=fig.add_subplot(gs[0,-1]);fig.colorbar(im,cax=cb,ticks=[0,.2,.4,.6,.8,1]);cb.tick_params(labelsize=12)
    title='最终输出系数：Joint 为 1−β，专家为 β×w' if effective else '专家内部路由权重 w：每行五位专家权重之和为 1'
    fig.suptitle(title,fontproperties=FONT,fontsize=21,y=.995)
    fig.text(.04,.035,'数据：checkpoint_best · test100×15；每病例先平均滑窗/TTA，再对100病例等权平均。G=Generalist，始终可用。',
             fontproperties=FONT,fontsize=12)
    fig.text(.04,.008,'显示两位小数，行和可能有舍入误差；缺失模态以左侧圆点为准。',fontproperties=FONT,fontsize=11,color=GRAY)
    fig.subplots_adjust(top=.80,bottom=.10,left=.035,right=.963)
    name=('06_effective_weights_15m' if effective else '05_router_weights_15m')+(f'_{one_region}' if one_region else '')
    fig.savefig(FIG/f'{name}.png',dpi=210,bbox_inches='tight')
    fig.savefig(FIG/f'{name}.svg',bbox_inches='tight');plt.close(fig)
    return FIG/f'{name}.png'


def beta_plot(check):
    fig,ax=plt.subplots(figsize=(10,2.1));b=[check['beta_by_region'][r] for r in REGIONS]
    ax.imshow([b],cmap='YlGn',vmin=0,vmax=1,aspect='auto')
    ax.set_xticks(range(3),REGIONS,fontsize=18);ax.xaxis.tick_top();ax.set_yticks([])
    for j,v in enumerate(b):ax.text(j,0,f'{v:.6f}',fontsize=25,ha='center',va='center',color='white')
    for spine in ax.spines.values():spine.set_visible(False)
    fig.tight_layout();p=FIG/'07_beta.png';fig.savefig(p,dpi=200,bbox_inches='tight');plt.close(fig);return p


def wrap(s,w,size):
    cap=w*72/size*.96;out=[]
    for raw in s.split('\n'):
        cur='';width=0
        for token in re.findall(r'[A-Za-z0-9_./×+-]+|[ \t]+|.',raw):
            units=sum(1.0 if ord(ch)>0x2e80 else (.62 if ch not in ' il.,:;|!' else .32) for ch in token)
            if width+units>cap and cur and token not in '，。、；：！？）】':
                out.append(cur.rstrip());cur='';width=0
            if not cur:token=token.lstrip()
            cur+=token;width+=units
        out.append(cur.rstrip())
    return '\n'.join(out)


class Slide:
    def __init__(self,title,subtitle='',notes='',source=''):
        self.n=len(SLIDES)+1;self.title=title;self.notes=notes;self.source=source
        self.native=NativeSlide(title,notes+'\n\n代码／数据：\n'+source)
        self.fig,self.ax=plt.subplots(figsize=(W,H));self.fig.subplots_adjust(0,0,1,1)
        self.ax.set(xlim=(0,W),ylim=(H,0));self.ax.axis('off');self.boxes=[]
        self.rect(0,0,W,.11,BLUE)
        self.text(.48,.35,12.35,.65,title,30,bold=True,nowrap=True)
        if subtitle:self.text(.5,1.03,12.3,.5,subtitle,17,color=GRAY)
        self.text(.5,7.19,11,.2,'Legacy5 代码讲解与真实权重分析  |  2026-10-21',10,color=GRAY)
        SLIDES.append(self)

    def rect(self,x,y,w,h,color,line=None):
        self.ax.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor=line or color,lw=1))
        self.native.rect(x,y,w,h,color.lstrip('#'),line.lstrip('#') if line else None)

    def text(self,x,y,w,h,s,size=20,color=INK,bold=False,nowrap=False,font=None):
        s=s if nowrap else wrap(s,w,size)
        lines=s.count('\n')+1;need=lines*size*1.17/72
        if need>h+.06:LAYOUT.append({'slide':self.n,'kind':'text_height','need':need,'h':h,'text':s[:60]})
        if x<-.01 or y<-.01 or x+w>W+.01 or y+h>H+.01:LAYOUT.append({'slide':self.n,'kind':'bounds','text':s[:60]})
        fp=FontProperties(family=['DejaVu Sans Mono','Droid Sans Fallback']) if font else FONT
        self.ax.text(x,y,s,ha='left',va='top',fontsize=size,color=color,fontproperties=fp,
                     fontweight='bold' if bold else 'normal',linespacing=1.17)
        self.native.text(x,y,w,h,s,size,color.lstrip('#'),bold,'Consolas' if font else 'Microsoft YaHei')
        self.boxes.append((x,y,w,h))

    def image(self,path,x,y,w,h):
        im=Image.open(path);ratio=im.width/im.height
        aw=min(w,h*ratio);ah=aw/ratio;x+=(w-aw)/2;y+=(h-ah)/2
        self.ax.imshow(im,extent=(x,x+aw,y+ah,y),aspect='auto',zorder=2)
        self.native.picture(x,y,aw,ah,path)

    def formula(self,s,x,y,w,h,size=28):
        path=FIG/f'formula_{self.n}_{len(self.native.images)}.png'
        fig,ax=plt.subplots(figsize=(w,h));fig.subplots_adjust(0,0,1,1);ax.axis('off')
        ax.text(.5,.5,'$'+s+'$',ha='center',va='center',fontsize=size,color=INK,transform=ax.transAxes)
        fig.savefig(path,dpi=210,transparent=False);plt.close(fig)
        self.image(path,x,y,w,h)

    def panel(self,x,y,w,h,heading,text,color=BLUE,size=20):
        self.rect(x,y,w,h,'#f3f6fa',color)
        self.text(x+.18,y+.18,w-.36,.5,heading,22,color=color,bold=True)
        self.text(x+.18,y+.9,w-.36,h-1.05,text,size)

    def code(self,text,x,y,w,h,size=16):
        self.rect(x,y,w,h,'#f0f3f7')
        self.text(x+.16,y+.15,w-.32,h-.25,text,size,nowrap=True,font=True)


def build_slides(table,check):
    src=lambda f,line: str(SOURCE/f)+f':{line}'
    reg='/data02/chujingyi/nnUNet/nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSAgentGeneralistV2Loss300.py:25'
    router=heatmap(table);eff=heatmap(table,True);bp=beta_plot(check)
    for r in REGIONS:heatmap(table,one_region=r)
    s=Slide('五专家如何交流，又怎样影响最终分割？','指定模型：BraTSAgentGeneralistLegacyV2Loss300',
            '本报告只解释用户指定的 Legacy5 模型。一个 joint UNet 加四个单模态专家和一个独立 Generalist，共六个分支。专家之间有特征消息交换，交流后修正专家自身 logits；再进行专家内部路由和主干／专家输出混合。主干中间特征没有接收专家消息。',reg)
    s.text(.65,1.9,12,1.2,'专家间特征通信\n＋区域分头的 logits 晚期融合',32,bold=True,color=BLUE)
    s.panel(.65,3.7,12,2.15,'先明确一个关键边界','通信改的是专家自己的预测。主干先独立完成解码，之后在输出端混合；训练时再通过融合损失回传梯度。',size=23)
    s.text(.7,6.25,12,.55,'依据：训练配置、关键源码哈希、checkpoint 及 test100×15 已保存记录。',18,color=GRAY)

    s=Slide('01｜实际有哪些分支？','五位专家按输入信息分工，每位都输出 WT / TC / ET。',
            '主干使用四通道缺失归零图像。T1、T1ce、T2、FLAIR 专家各看一个模态。Generalist 使用四通道图像及四通道广播的可用性标志，共8通道；它不等于主干，也看不到缺失图像。实际训练 options 为 communication=true、local_only=false、include_self=false、output_gate=false、conditional_beta=false、fixed_identity、通信一轮。',str(RESULT/'fold_0/agent_experiment.json'))
    s.panel(.55,1.75,5.95,3.1,'一个主干＋五个专家','Joint：可用四模态\n四位 specialist：各自单模态\nGeneralist：可用图像＋可用性位\n各分支的参数独立。',size=21)
    s.panel(6.75,1.75,6.0,3.1,'这个 Legacy 配置实际开启什么','只接收其他可用专家的消息\n不使用注意力输出 gate\n通信一轮，残差系数固定 0.1\nbeta 为三个全局可训练标量',ORANGE,21)
    s.text(.65,5.4,12,.95,'物理 mask 是4位；expert mask 追加 Generalist 后是5位。缺失单模态专家不执行，也不发送消息，输出融合权重为0。',22)

    s=Slide('02｜从 MRI 到最终输出的计算图','橙色是专家路径，蓝色是主干路径。',
            '观察前向顺序：joint_outputs = decoder(encoder(x)) 在专家计算之前已完成；随后计算 local, states，通信 refined，独立 router 的 weights 和 beta，先融合专家再与 joint 混合。图中没有从专家到主干 encoder／decoder 的箭头。',src('agent_v2/generalist/network.py',31))
    s.image(FIG/'01_architecture.png',.38,1.55,12.6,5.4)

    s=Slide('03｜专家拿什么来交流？','用的是 decoder 中间特征和原始预测，不是文字对话。',
            'FeatureUNet 在解码过程中保留 feature_level=3 的状态。本 plans 的 patch 是128×160×112，1/8尺度为16×20×14，通道数64。每个专家的完整 logits 为3×128×160×112。独立1×1×1投影把64通道映到16通道。Q/K来自空间平均，V保留空间图。',src('agent_v1/blocks.py',28)+'\n'+src('agent_v1/blocks.py',43))
    s.panel(.55,1.8,5.9,3.6,'每个专家提供两样东西','原始预测 z_m\n[B, 3, 128, 160, 112]\n\n1/8尺度 decoder 状态 h_m\n[B, 64, 16, 20, 14]',BLUE,20)
    s.panel(6.7,1.8,6.05,3.6,'先投影到共同的消息空间','每位专家有自己的 1×1×1 Conv\n64 通道 → 16 通道\n\nH_m 用于 Q / K、空间 V\n同一位置仍保留三维结构。',ORANGE,20)
    s.text(.6,5.8,12,.7,'小特征图用于低成本交流；完整预测仍在原 patch 分辨率输出。',23)

    s=Slide('04｜Q / K：决定接收谁的消息','每个接收专家、每个区域头各有一组同伴注意力。',
            '先对投影后的H做空间平均，得到每专家16维摘要。共享的Linear把摘要映成三个16维query/key。接收者m的query与发送者j的key做点积，除以sqrt(16)，然后只在可用且不等于自身的发送者上softmax。q表示需求、k表示可提供内容只是帮助理解的比喻；它们由分割损失训练，没有显式语义标签。',src('agent_v2/generalist/blocks.py',147))
    s.formula(r'\bar H_m=\mathrm{GAP}(H_m),\quad q_{m,c}=W^Q_c\bar H_m,\quad k_{j,c}=W^K_c\bar H_j',.6,1.7,12.1,.95,26)
    s.formula(r'A_{m,c,j}=\mathrm{maskedSoftmax}_{j}\left(\frac{q_{m,c}^{T}k_{j,c}}{\sqrt{16}}\right)',.6,2.75,12.1,1.0,29)
    s.code("pooled = stack([h.mean((2,3,4)) for h in projected], 1)\nq = self.query(pooled).reshape(b, n, 3, d)\nk = self.key(pooled).reshape(b, n, 3, d)\nscores = einsum('bmcd,bncd->bmcn', q, k) / sqrt(d)",.65,4.05,12,1.55,17)
    s.text(.65,5.95,12,.75,'A 的形状：[B, 5个接收者, 3个区域, 5个发送者]；同一 patch 内，A 不随体素位置变化。',21)

    s=Slide('05｜谁能与谁交流？','Legacy：只允许可用同伴；自身对应的对角线恒为0。',
            'edges=mask[:, :, None] & mask[:, None, :]，再去掉单位阵。全模态时每个专家有4个发送者候选，共5×4=20条有向边，每条又分WT/TC/ET。单物理模态时仍有specialist与Generalist两节点；双方各只有一个同伴，所以注意力必然为1，这时Q/K没有选择空间，但V和修正网络仍可起作用。所有消息读取通信前的local和states，所以是同步一轮而非循环多轮。',src('agent_v2/generalist/blocks.py',151))
    s.panel(.55,1.8,5.95,3.65,'全模态：五位专家同时工作','每个接收者可以听四位同伴\nA 的对角线为0\n各区域沿发送者轴归一化\nT1→T1ce 与 T1ce→T1 可以不同',ORANGE,21)
    s.panel(6.75,1.8,6.0,3.65,'单模态：specialist ↔ Generalist','双方分别只有一个可用同伴\nA 必然为1，并非学会了强偏好\n没有增加新的影像观测\n空间消息和修正网络仍可工作',BLUE,21)
    s.text(.65,5.85,12,.75,'所有专家都读取“通信前”的状态和预测，只交流一轮；没有把新预测再发回去反复迭代。',22)

    s=Slide('06｜V 与预测分歧：消息具体装了什么？','注意力 A 没有空间维度，消息和分歧图有空间维度。',
            '共享1×1×1 value卷积把每个H映成48通道，reshape成3个区域×16通道的空间value。按同一个A聚合出每个区域的消息M。另一条路径先降采样logits，再sigmoid，按A聚合同伴概率，减自身概率得到分歧D。正分歧表示同伴平均概率更高，但不直接规定最终增减；修正卷积综合信息学习。',src('agent_v2/generalist/blocks.py',169))
    s.formula(r'M_{m,c}(v)=\sum_{j\in\mathcal{A},\ j\ne m}A_{m,c,j}\,V_{j,c}(v)',.6,1.8,12.1,1.0,29)
    s.formula(r'p_{j,c}^{L}(v)=\sigma(\mathcal{R}(z_{j,c})(v)),\quad D_{m,c}(v)=\sum_j A_{m,c,j}p_{j,c}^{L}(v)-p_{m,c}^{L}(v)',.6,3.0,12.1,1.05,25)
    s.panel(.65,4.55,12,1.7,'通俗理解','M 传递同伴的空间证据；D 标出“同伴与我在哪里意见不一致”。R 表示降到通信尺度，公式针对有效接收者。',size=21)

    s=Slide('07｜接收专家内部的完整修正流程','三个区域头的消息最终一起交给该专家自己的修正网络。',
            '自身H有16通道，三个区域消息各16通道合计48，分歧有3通道，总计67。每个接收者有自己的修正网络。Q/K/V的线性映射或卷积在专家之间共享，而前面的投影和后面的correct头各专家独立。修正网络输出3个低分辨率残差，再上采样到完整patch。',src('agent_v2/generalist/blocks.py',184))
    s.image(FIG/'02_receiver_detail.png',.35,1.55,12.65,5.4)

    s=Slide('08｜通信怎样改变专家的预测？','保留原预测，在其上添加一个学习到的残差。',
            '把自身H、三个M和三个D拼接67通道，经Conv3d(67,16,3,padding=1)、LeakyReLU、Conv3d(16,3,1)，得到delta并上采样。rho为buffer，tanh(rho)=0.1固定不训练。最后卷积零初始化使通信刚启用时是恒等映射。0.1乘的是logit残差，不能解释为只修改10%像素或只产生10%贡献。',src('agent_v2/generalist/blocks.py',125)+'\n'+src('agent_v2/generalist/blocks.py',184))
    s.formula(r'\widetilde z_m=z_m+0.1\,\mathcal{U}\left(C_m([H_m;M_{m,WT};M_{m,TC};M_{m,ET};D_m])\right)',.5,1.85,12.3,1.1,26)
    s.code("state = cat((projected[m], message.flatten(1,2), disagreement), 1)\ndelta = resize_trilinear(self.correct[m](state), local[m].shape[2:])\nrefined_m = local[m] + self.rho[m].tanh() * delta",.65,3.25,12,1.3,16)
    s.text(.65,5.05,12,1.2,'这里的拼接发生在“专家修正器”内部。输出是修正后的专家 logits；joint UNet 的中间特征没有参与这次拼接。',23,color=ORANGE)

    s=Slide('09｜四种系数，回答四个不同问题','参考图展示的 gating weights，在这里对应 w。',
            'A是专家间通信注意力；w是专家输出路由；beta是主干与专家集合的混合比例；beta乘w才是每个修正后专家logits在最终输出前的直接系数。beta只有三个，分别对应WT/TC/ET，不是每专家一个beta。w在每个patch变化，但没有空间维度；beta在所有病例、mask、位置共享。',src('agent_v2/generalist/blocks.py',63))
    s.panel(.55,1.8,3.95,3.9,'A：消息权重','“我听谁的消息？”\n接收者×区域×发送者\n用于生成专家修正量\n与参考图的 w 分开。',ORANGE,20)
    s.panel(4.7,1.8,3.95,3.9,'w：专家内部路由','“专家集合采用谁？”\n每区域5位专家\n可用专家权重之和为1\n参考图应画这个量。',BLUE,20)
    s.panel(8.85,1.8,3.95,3.9,'β 与 β×w','β：“采用多少专家集合？”\n每区域一个全局标量\nβ×w：“最终专家系数”\n主干系数为 1−β。',PURPLE,20)

    s=Slide('10｜按参考样式：15种组合的专家路由 w','真实数据：checkpoint_best，test100；列顺序按参考图调整，并追加 G。',
            '这是用户参考图对应的量。横向列为FLAIR、T1、T1ce、T2、Generalist，三个面板按ET、TC、WT排列。左边黑点代表物理模态存在，空心点代表缺失。Generalist始终有效。每个mask、每个区域的五列精确数值之和为1，显示两位小数会有舍入误差。它不是beta，也不是beta乘w。统计是每病例窗口/TTA均值再对100病例等权平均。',str(RESULT/'fold_0/test100_15_modalities/routing_per_case.csv'))
    s.image(router,.25,1.55,12.8,5.5)

    s=Slide('11｜怎样读这张 w 热图？','取三个真实例子；数字表示专家集合内部比例。',
            '全模态时ET的T1ce权重约0.7602，WT的FLAIR权重约0.5126。这些是100病例平均，不能说每个patch都一样。只有T2时，ET在T2和Generalist之间大约0.5205/0.4795，说明Generalist在部分缺失组合更常被采用。单模态并非只剩一个专家，所以不应该像四专家参考图一样强制画成1。',str(HERE/'weights_15_masks.csv'))
    full=lambda r,n:table[15,r,n]['mean_weight']
    s.panel(.55,1.8,3.95,3.65,'全模态 · ET',f'T1ce：{full("ET","T1ce"):.4f}\nGeneralist：{full("ET","Generalist"):.4f}\n\n表示专家集合中更偏向\nT1ce 分支的输出。',ORANGE,21)
    s.panel(4.7,1.8,3.95,3.65,'全模态 · WT',f'FLAIR：{full("WT","FLAIR"):.4f}\nGeneralist：{full("WT","Generalist"):.4f}\n\n不同区域头可以形成\n不同的专家偏好。',BLUE,21)
    s.panel(8.85,1.8,3.95,3.65,'仅 T2 · ET',f'T2：{table[4,"ET","T2"]["mean_weight"]:.4f}\nGeneralist：{table[4,"ET","Generalist"]["mean_weight"]:.4f}\n\n此时仍有两位专家，\n两列之和才为1。',PURPLE,21)
    s.text(.65,5.9,12,.65,'权重高，表示融合比例高；它不直接等于准确率、图像质量或删除该专家后的性能下降。',21)

    s=Slide('12｜β到底是什么？','β 只有三个值：ET / TC / WT 各一个，并非每位专家一个。',
            '实际conditional_beta=False。beta=sigmoid(beta_logit)，跨病例、mask和体素共享。checkpoint_best的beta约ET0.557119、TC0.540300、WT0.617057。它们分别控制专家集合与joint的混合。与epoch299训练探针的beta有细小不同，因为best的stage_epoch为297；本报告测试热图统一使用best。',src('agent_v2/generalist/blocks.py',72))
    s.image(bp,1.1,1.7,11.1,1.6)
    s.formula(r'z_{F,c}=(1-\beta_c)z_{J,c}+\beta_c z_{E,c}',.7,3.55,11.9,1.0,34)
    s.text(.7,5.05,11.9,1.15,'β=0.5571 表示：ET 输出中，主干直接系数约0.4429，专家集合直接系数约0.5571。集合内部再按 w 分给五位专家。',23)

    s=Slide('13｜最终直接系数：把主干也画进来','这一页才显示每个分支在最终 logits 前乘了多少。',
            '主干列是1-beta，五位专家列是beta乘w，每一行六列之和为1。与上一张w图保持同一0到1色标。由于beta对mask不变，同一区域的Joint列在15行相同。系数针对修正后专家logits，某专家证据还可通过通信进入其他专家，所以不能将这张图视为完整因果贡献图。',str(HERE/'weights_15_masks.csv'))
    s.image(eff,.25,1.55,12.8,5.5)

    s=Slide('14｜全模态时，最终结果由哪些分支组成？','六个直接系数加起来为1；图中展示100病例的平均系数。',
            '例如ET：Joint约0.442881，T1ce约0.423528，Generalist约0.032714。T1ce在专家集合内的0.760211需要乘beta0.557119才得到最终直接系数0.423528。Generalist还有发送消息到其他专家的间接路径，所以直接系数小不能直接判定它没有作用。',str(RESULT/'fold_0/test100_15_modalities/routing_per_case.csv'))
    s.image(FIG/'04_best_output_coefficients.png',.55,1.65,12.1,4.2)
    s.text(.7,6.2,11.9,.55,'例：ET 的 T1ce 系数 = 0.557119 × 0.760211 ≈ 0.423528。',23,color=PURPLE)

    s=Slide('15｜通信注意力 A 与输出路由 w 的真实差别','下图来自训练最后一轮的一个固定验证 patch；不冒充 best/test100 平均。',
            'epoch299固定全模态探针中，各通信非对角注意力约0.2491到0.2509，接近对四位同伴均匀分配；而输出router的ET偏向T1ce、WT偏向FLAIR。两者是不同参数、不同输入和不同用途的模块。接近均匀不能证明消息无效，但不足以宣称此探针已经学到强选择性通信。',str(RESULT/'fold_0/module_diagnostics.jsonl'))
    s.image(FIG/'03_saved_attention_and_routing.png',.55,1.55,12.1,5.45)

    s=Slide('16｜结合 forward 看：在哪里与主干融合？','核心顺序（省略分阶段和DS判断）：主干先解码，再于输出端融合。',
            '下面是真实forward的核心顺序，局部变量稍作简化以适合展示。joint_outputs独立于专家分支；local_predictions参数中的joint只作输出形状、dtype、device和零张量模板，不把joint特征交给专家。最终只替换最高分辨率输出，深监督低分辨率输出继续来自joint。当前baseline方式构建主干，仓库其他skip-MoE实现不属于这个模型。',src('agent_v2/generalist/network.py',31))
    s.code("joint_outputs = self.decoder(self.encoder(x))\njoint = joint_outputs[0]\nlocal, states = self.semantic.local_predictions(x, joint, mask, True)\nrefined, attention = self.communication(local, states, expert_mask)\nweights = self.semantic.weights(x, mask)\nbeta = self.semantic.beta(x, mask)\nmoe = self.semantic.fuse(refined, weights)\nblend = beta[:, :, None, None, None]\nfinal = (1 - blend) * joint.float() + blend * moe",.6,1.8,12.15,2.9,17)
    s.panel(.65,5.15,12,1.7,'应该怎样准确表述','专家通信先修正专家输出，再在 logits 层与主干融合。当前没有专家特征注入 joint 的 encoder、skip 或 decoder。',ORANGE,20)

    s=Slide('17｜为什么消息、router和专家能够学会合作？','监督来自分割真值；并非手工设定哪个模态永远负责哪个区域。',
            '融合启用后，L=main+0.25 local+0.25 expert_fusion+lambda refined。main包含最高分辨率融合输出与joint低分辨率深监督，并使用当前ExclusiveHierarchyLoss；local和expert_fusion使用区域基础损失；refined使用显式非负BCE+(1-Dice)。local与refined按每患者可用专家平均，再按患者平均。前50轮主干与专家分别训练；epoch50起融合和模态drop；epoch100起通信，refined系数从0爬升，epoch119达到0.1。',src('agent_v2/generalist/trainer.py',57)+'\n'+src('agent_v1/network.py',35))
    s.formula(r'L=L_{main}+0.25L_{local}+0.25L_{expert\ fusion}+\lambda_eL_{refined}',.6,1.8,12.1,1.0,28)
    s.panel(.55,3.15,3.95,2.45,'epoch 0—49','主干与专家分别受监督\n尚未启用最终专家融合',BLUE,20)
    s.panel(4.7,3.15,3.95,2.45,'epoch 50—99','启用 router 与 beta 融合\n开始缺失模态训练',ORANGE,20)
    s.panel(8.85,3.15,3.95,2.45,'epoch 100—299','启用一轮专家通信\n修正辅助权重升至0.1',PURPLE,20)
    s.text(.65,6.05,12,.65,'交流有用与否最终由分割损失驱动；当前没有专门监督 A 等于“真实专家质量”的标签。',20)

    s=Slide('18｜专家怎样影响主干的学习？','前向特征没有注入；训练通过共享的最终损失形成耦合。',
            '对最高分辨率主损失，偏导dL/dzJ=d0*(1-beta)*dL0/dzF，因为当前w和beta不读取joint特征，专家参数独立。再通过joint解码器、编码器链式传播，叠加低分辨率深监督。改变专家输出会改变融合预测zF，从而改变损失导数；长期共同优化可以改变joint学到的参数。固定输入和joint参数时，仅改变专家消息不会改变本次已经算出的原始joint特征和logits。专家辅助loss本身不直接更新joint。',src('agent_v2/generalist/network.py',35)+'\n'+src('agent_v2/generalist/trainer.py',57))
    s.formula(r'\frac{\partial L}{\partial z_{J,c}(v)}=d_0(1-\beta_c)\frac{\partial L_0}{\partial z_{F,c}(v)}',.65,1.85,12,1.15,32)
    s.panel(.55,3.45,5.95,2.7,'推理时','先得到原始 joint 预测\n再与专家集合混合\n改变消息可以改变 final\n不会改写已算出的 joint 特征',BLUE,20)
    s.panel(6.75,3.45,6.0,2.7,'训练时','专家改变融合预测与损失导数\n共同的主损失回传 joint\n低分辨率深监督继续训练主干\n辅助专家损失不直接更新 joint',PURPLE,20)

    s=Slide('19｜一个体素的例子：输出融合可以改变判断','以下 z 数值是教学示例；beta 使用 best 模型真实值。',
            '取ET头，假设某体素joint logit=1、专家集合logit=-1。joint自身sigmoid为0.731；按beta0.557119混合得到final约-0.114237，sigmoid约0.471。这说明最终预测可以从前景倾向转成背景倾向，但joint内部特征和它的原始logit仍为原值。训练时，融合结果对应新的损失梯度再改变参数。此例不来自真实病例，不声称该变化一定正确。',src('agent_v2/generalist/network.py',47))
    b=check['beta_by_region']['ET'];zf=1-2*b
    s.formula(r'z_J=1,\quad z_E=-1,\quad \beta_{ET}=0.557119',.65,1.9,12,1.0,31)
    s.formula(r'z_F=0.442881\times1+0.557119\times(-1)\approx-0.114237',.65,3.1,12,1.0,29)
    s.text(.8,4.65,11.7,1.25,f'主干自身概率：0.731\n融合后概率：{1/(1+math.exp(-zf)):.3f}  →  最终判断可以变化',27,color=PURPLE,bold=True)

    s=Slide('20｜汇报时，可以怎样描述这个模型？','把计算机制与已经得到的证据对应起来。',
            '可直接使用：本模型采用独立主干和五专家，基于区域分头的同伴注意力，在低分辨率特征上聚合空间消息，并结合预测分歧残差修正专家logits；随后使用区域条件router融合专家，并与joint logits通过可学习beta混合。限定：router和通信注意力在patch内无逐体素路由，beta是全局的；没有主干特征注入。权重图说明采用比例，不是准确率或完整因果贡献。',src('agent_v2/generalist/network.py',31)+'\n'+src('agent_v2/generalist/blocks.py',134))
    s.panel(.65,1.8,12,2.65,'可直接用于汇报的描述','本模型通过区域分头的同伴注意力聚合专家空间消息，并结合预测分歧修正各专家的 logits；随后由区域路由融合五个专家，再与 joint UNet 的输出进行可学习混合。',size=23)
    s.text(.7,4.95,11.9,1.45,'图中 w：专家集合内部的采用比例。\n最终专家系数：β×w；主干系数：1−β。\n目前的机制是输出层融合和训练耦合。',24,color=BLUE)

    s=Slide('21｜代码定位：按这个顺序阅读即可','完整绝对路径和逐页讲解保存在演讲者备注及讲解稿。',
            '源码根目录为/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2。注册类路径在training/nnUNetTrainer/variants/brats2021_audit。关键forward、通信、FeatureUNet与router当前文件哈希与训练时保存记录一致，实际checkpoint亦确认beta、rho、通信激活状态及张量维度。',str(RESULT/'fold_0/agent_v2_source_hashes.json'))
    lines=[('模型选项','trainer 注册文件 :25','Legacy：同伴消息，无 gate'),
           ('总 forward','agent_v2/generalist/network.py :31','先 joint，再通信，最后两级融合'),
           ('专家状态','agent_v1/blocks.py :28 / :43','取1/8尺度 decoder 状态'),
           ('专家通信','agent_v2/generalist/blocks.py :134','Q/K/V、mask、分歧与残差'),
           ('输出权重','agent_v2/generalist/blocks.py :63','w、beta、fuse'),
           ('训练损失','agent_v2/generalist/trainer.py :57','主损失与三个专家辅助项')]
    y=1.8
    for a,b,c in lines:
        s.rect(.6,y,12.15,.66,'#f2f5f9')
        s.text(.75,y+.1,1.65,.45,a,18,color=BLUE,bold=True)
        s.text(2.4,y+.1,6.3,.45,b,17,nowrap=True)
        s.text(8.65,y+.1,3.8,.45,c,16)
        y+=.8

    s=Slide('22｜统计范围与交付文件','图中的数据来自已完成评估；本次没有启动训练或重新推理。',
            '已保存test100_15_modalities manifest status complete，100病例15mask，路由22500行。每病例滑窗/TTA已等权平均，再按病例等权平均。已验证无重复记录、每组100病例、缺失专家权重严格0、五专家权重和约1、effective约beta乘w。热图按参考图顺序FLAIR/T1/T1ce/T2追加G，区域ET/TC/WT。通信注意力图另来自epoch299固定验证patch，明确区别于best测试路由。CSV保留全精度。PPT普通文字可编辑，公式和图表以图片嵌入，同时提供SVG和PNG。',str(HERE/'weight_verification.json'))
    s.panel(.55,1.8,5.95,3.65,'统计方法','100 个病例 × 15 种物理模态组合\n三种区域 × 五位专家\n共22,500条病例级路由记录\n每病例平均后，再按病例平均\n图示两位小数；CSV保留精度',BLUE,20)
    s.panel(6.75,1.8,6.0,3.65,'交付内容','PPTX：可编辑正文＋逐页备注\nPDF：快速预览和分享\nPNG / SVG：四类权重与流程图\nCSV / JSON：原统计和检查证据\n讲解稿：公式、代码对应和读图方法',PURPLE,20)
    s.text(.65,5.95,12,.7,'解释边界：这些系数说明融合比例；单个探针、平均权重和注意力图不能单独证明因果贡献。',21)


def export():
    pdf=HERE/'Legacy5_test100_失败病例与改进方案_v2.pdf'
    with PdfPages(pdf) as pages:
        for s in SLIDES:
            s.text(12.05,7.19,.8,.2,f'{s.n:02d} / {len(SLIDES):02d}',10,color=GRAY,nowrap=True)
            s.fig.savefig(PREVIEW/f'{s.n:02d}.png',dpi=135,facecolor='white')
            pages.savefig(s.fig,facecolor='white')
            OUTLINE.append({'slide':s.n,'title':s.title,'notes':s.notes,'source':s.source})
            plt.close(s.fig)
    ppt=HERE/'Legacy5_test100_失败病例与改进方案_v2.pptx'
    write_pptx(ppt,[s.native for s in SLIDES],'Legacy5 test100：失败病例、GT/预测误差与改进方案')
    (HERE/'slide_outline.json').write_text(json.dumps(OUTLINE,ensure_ascii=False,indent=2)+'\n')
    notes=['**Legacy5 test100：逐页汇报讲解稿（优化版）**','',
           '本次依据用户指定结果目录。普通文字在 PPT 内可编辑，图表／公式嵌入清晰图片。详细代码路径见各页备注。',
           '', '最终融合公式：', '',r'\[z_{F,c}(v)=(1-\beta_c)z_{J,c}(v)+\beta_c\sum_m w_{c,m}\widetilde z_{m,c}(v).\]',
           '', '参考图的 gating weights 对应 w；beta 每个区域只有一个；每专家最终直接系数为 beta×w。','']
    for s in OUTLINE:
        notes += [f'**第{s["slide"]}页｜{s["title"]}**','',s['notes'],'','代码／数据：','',f'```text\n{s["source"]}\n```','']
    (HERE/'讲解稿.md').write_text('\n'.join(notes)+'\n')
    # All generated XML parses; all internal relationship targets exist.
    with zipfile.ZipFile(ppt) as z:
        files=set(z.namelist());missing=[]
        for n in files:
            if n.endswith(('.xml','.rels')):ET.fromstring(z.read(n))
            if n.endswith('.rels'):
                root=ET.fromstring(z.read(n))
                base='' if n=='_rels/.rels' else posixpath.dirname(posixpath.dirname(n))
                for rel in root:
                    if rel.attrib.get('TargetMode')=='External':continue
                    target=posixpath.normpath(posixpath.join(base,rel.attrib['Target']))
                    if target not in files:missing.append((n,target))
        if missing:raise ValueError(missing)
        texts=[t.text for n in files if n.startswith('ppt/slides/slide') and n.endswith('.xml') for t in ET.fromstring(z.read(n)).iter('{http://schemas.openxmlformats.org/drawingml/2006/main}t')]
    qa={'slides':len(SLIDES),'notes':len(SLIDES),'pptx_xml_valid':True,'missing_relationship_targets':missing,
        'native_text_runs':len(texts),'layout_issues':LAYOUT,'pdf':str(pdf),'pptx':str(ppt),
        'rendering_note':'PNG previews and PDF use the same layout model; no LibreOffice/PowerPoint renderer is installed in this environment.'}
    (HERE/'presentation_verification.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2)+'\n')
    # A contact sheet is convenient for checking all slides together.
    thumbs=[]
    for p in sorted(PREVIEW.glob('[0-9][0-9].png')):
        im=Image.open(p).convert('RGB');im.thumbnail((400,225));thumbs.append(im)
    rows=math.ceil(len(thumbs)/4);sheet=Image.new('RGB',(1640,rows*245+10),'#dfe5ec')
    for i,im in enumerate(thumbs):sheet.paste(im,(10+(i%4)*410,10+(i//4)*245))
    sheet.save(HERE/'contact_sheet.png')
    print(json.dumps(qa,ensure_ascii=False))


if __name__=='__main__':
    table,check=aggregate()
    data=build_figures.read_data()
    build_figures.architecture();build_figures.receiver()
    build_figures.attention_figure(data);build_figures.coefficients(data)
    build_slides(table,check)
    export()
