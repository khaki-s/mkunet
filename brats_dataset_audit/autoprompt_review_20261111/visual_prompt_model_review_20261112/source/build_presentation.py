"""Editable local PPTX plus matching raster PDF/preview; no Office dependency."""
import sys
from pathlib import Path
sys.path.insert(0,'/tmp/brats_pptx_deps')
import json,csv,math,textwrap
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
from fontTools.ttLib import TTFont
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parents[1]
W,H=13.333333,7.5
SCALE=120
NAVY='#182c46';TEAL='#147d85';GOLD='#d59b36';ROSE='#b75073';MUTED='#5c6d7d';PALE='#edf4f5';BG='#f9fbfc';LINE='#dce5eb'
FONT_LATIN='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONT_BOLD='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
FONT_ZH='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
ZH_CMAP=TTFont(FONT_ZH).getBestCmap()
prs=Presentation();prs.slide_width=Inches(W);prs.slide_height=Inches(H)
slides=[];audit=[]


def px(x):return round(x*SCALE)
def rgb(c):return RGBColor.from_string(c.lstrip('#'))
@lru_cache(maxsize=200)
def cached_font(size,bold,cjk):
    return ImageFont.truetype(FONT_ZH if cjk else FONT_BOLD if bold else FONT_LATIN,round(size*SCALE/72))
def font_for(ch,size,bold=False):
    return cached_font(size,bold,ord(ch) in ZH_CMAP)
@lru_cache(maxsize=50000)
def glyph_width(ch,size,bold=False):return font_for(ch,size,bold).getlength(ch)
def length(text,size,bold=False):return sum(glyph_width(c,size,bold) for c in text)
def wrap(text,width,size,bold=False):
    lines=[]
    for paragraph in str(text).split('\n'):
        current=''
        for char in paragraph:
            if current and length(current+char,size,bold)>width:
                lines.append(current.rstrip());current=char.lstrip()
            else:current+=char
        lines.append(current)
    return lines


class Slide:
    def __init__(self,title,section='模型对照',subtitle='',notes=''):
        self.slide=prs.slides.add_slide(prs.slide_layouts[6])
        self.image=Image.new('RGB',(px(W),px(H)),BG)
        self.draw=ImageDraw.Draw(self.image);self.title=title;self.n=len(slides)+1
        self.slide.background.fill.solid();self.slide.background.fill.fore_color.rgb=rgb(BG)
        self.rect(0,0,W,.09,TEAL)
        self.text(.55,.27,11.9,.27,section.upper(),11,TEAL,bold=True)
        self.text(.55,.67,12.2,.63,title,28,NAVY,bold=True)
        if subtitle:self.text(.57,1.36,12.1,.38,subtitle,13,MUTED)
        self.rect(.55,7.05,12.2,.009,LINE)
        self.text(.57,7.14,11.4,.20,'BraTS2021 · 源码 / 保存结果核验 · 2026-11-12',9,MUTED)
        self.text(12.05,7.12,.7,.24,f'{self.n:02}',11,TEAL,align='right')
        if notes:self.slide.notes_slide.notes_text_frame.text=notes
        slides.append(self)

    def rect(self,x,y,w,h,color=PALE,radius=0):
        shape=self.slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
        shape.fill.solid();shape.fill.fore_color.rgb=rgb(color);shape.line.fill.background()
        bounds=[px(x),px(y),px(x+w),px(y+h)]
        if radius:self.draw.rounded_rectangle(bounds,radius=px(radius),fill=color)
        else:self.draw.rectangle(bounds,fill=color)
        return shape

    def text(self,x,y,w,h,text,size=20,color=NAVY,bold=False,align='left'):
        original=size
        while True:
            lines=wrap(text,px(w),size,bold)
            line_height=size*SCALE/72*1.2
            if len(lines)*line_height<=px(h)+2:break
            size-=.5
            if size<10:raise ValueError(f'Text does not fit slide {self.n}: {text}')
        shape=self.slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
        tf=shape.text_frame;tf.clear();tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.word_wrap=False
        from pptx.enum.text import PP_ALIGN
        for i,line in enumerate(lines):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
            p.alignment={'left':PP_ALIGN.LEFT,'center':PP_ALIGN.CENTER,'right':PP_ALIGN.RIGHT}[align]
            p.space_before=Pt(0);p.space_after=Pt(0);p.line_spacing=1.2
            r=p.add_run();r.text=line;r.font.name='DejaVu Sans';r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=rgb(color)
            props=r._r.get_or_add_rPr();ea=OxmlElement('a:ea');ea.set('typeface','Droid Sans Fallback');props.append(ea)
            line_width=length(line,size,bold)
            xpos=px(x)+(px(w)-line_width)*({'left':0,'center':.5,'right':1}[align])
            baseline=px(y)+i*line_height+size*SCALE/72*.95
            for ch in line:
                font=font_for(ch,size,bold);self.draw.text((xpos,baseline),ch,font=font,fill=color,anchor='ls');xpos+=glyph_width(ch,size,bold)
        audit.append(dict(slide=self.n,text=str(text),font_size=size,requested_font_size=original,lines=len(lines),bounds=[x,y,w,h]))
        return shape

    def card(self,x,y,w,h,title,body,accent=TEAL,size=19):
        self.rect(x,y,w,h,'#ffffff',radius=.09);self.rect(x,y,.045,h,accent)
        if h<1.6:
            self.text(x+.19,y+.1,w-.38,.35,title,18,accent,bold=True)
            self.text(x+.19,y+.54,w-.38,h-.64,body,size,NAVY)
        else:
            self.text(x+.19,y+.18,w-.38,.4,title,21,accent,bold=True)
            self.text(x+.19,y+.81,w-.38,h-1.0,body,size,NAVY)

    def image_fit(self,path,x,y,w,h):
        path=Path(path);im=Image.open(path).convert('RGB')
        ratio=min(w/im.width,h/im.height);fw,fh=im.width*ratio,im.height*ratio
        xx,yy=x+(w-fw)/2,y+(h-fh)/2
        self.slide.shapes.add_picture(str(path),Inches(xx),Inches(yy),width=Inches(fw),height=Inches(fh))
        self.image.paste(im.resize((px(fw),px(fh)),Image.Resampling.LANCZOS),(px(xx),px(yy)))

    def equation(self,latex,x=.75,y=1.95,w=11.8,h=1.0):
        folder=OUT/'figures/formulas';folder.mkdir(exist_ok=True)
        path=folder/f'eq_{self.n}_{len(self.slide.shapes)}.png'
        fig=plt.figure(figsize=(12,1.3));fig.text(.5,.5,'$'+latex+'$',ha='center',va='center',fontsize=25,color=NAVY)
        fig.savefig(path,dpi=200,bbox_inches='tight',pad_inches=.14,facecolor='white');plt.close(fig)
        self.image_fit(path,x,y,w,h)

    def table(self,headers,rows,x=.6,y=1.95,w=12.1,row_h=.55,widths=None,size=16):
        widths=widths or [1/len(headers)]*len(headers)
        widths=[a/sum(widths)*w for a in widths]
        for i,row in enumerate([headers,*rows]):
            xx=x
            for j,value in enumerate(row):
                self.rect(xx,y+i*row_h,widths[j]-.02,row_h-.025,NAVY if i==0 else '#ffffff' if i%2 else PALE)
                self.text(xx+.1,y+i*row_h+.08,widths[j]-.22,row_h-.1,str(value),size,'#ffffff' if i==0 else NAVY,bold=i==0)
                xx+=widths[j]


def two(title,left,right,section='模型对照',subtitle='',notes='',y=1.95,h=4.65):
    s=Slide(title,section,subtitle,notes)
    s.card(.6,y,5.95,h,*left);s.card(6.76,y,5.95,h,*right,accent=ROSE)
    return s


def main():
    s=Slide('独立小 Generalist 与 SharedJoint LegacyV2','结构 / 损失 / 提示审计','基于实际代码和保存结果，区分已验证事实与解释假说',notes='交付目录内03_模型结构与损失详解.md包含所有精确公式及源码链接。02_prompt含义与零提升解释.md解释用户澄清的ΔDice为0。本次只读分析，不训练、不重新分割。')
    s.rect(.6,2.0,8.0,3.2,NAVY,radius=.12)
    s.text(.9,2.35,7.4,1.2,'核心问题：\n第五个“联合专家”是否独立？',30,'#ffffff',bold=True)
    s.text(.9,3.95,7.2,.8,'输入编码、参数角色与监督路径共同决定差异。',20,'#cbe4e7')
    s.card(8.86,2,3.85,3.2,'本次交付','5例真实可视化\n模型与损失公式\n五轮提示动作证据\nΔDice=0的机制',size=19)
    s.text(.7,5.65,11.6,.75,'模型比较：test100 / best checkpoints\n提示审计：val80 / GT模拟人工点框；与自动提示流水线结果分开报告。',18,MUTED)

    two('先把结论分成“事实”和“假说”',('已由代码与结果确认','小G是独立的第五专家；Shared第五节点复用主干J。\n\n两者有输入、local分母和J梯度路径差异。\n\njoint按最大错误块选点，会连续忽略小区域。'),('需要实验验证的解释','角色分离可能减轻主干的多目标负担。\n\n小容量可能形成隐式约束，但没有G专属显式正则。\n\n权重与单seed性能不能证明因果。'),notes='generalist/network.py; shared_joint/network.py; generalist/trainer.py; shared_joint/trainer.py; prompt_sampling.py。')

    s=Slide('结构区别：独立联合估计 vs 共享主干节点',subtitle='两个模型都做单轮专家通信，再融合logits；不是把mask拼接后重新解码。',notes='独立G: generalist/network.py:29；Shared: shared_joint/network.py:39。Shared的J只前向一次，不detach。')
    for x,label,items,color in [(.65,'独立小G',['4 MRI → 主干J → 直接旁路','4个单模态专家 + 独立G','五节点通信 → 专家混合','旁路J + 专家混合 → final'],TEAL),(6.8,'SharedJoint',['4 MRI → 主干J → 直接旁路','4个单模态专家 + 同一个J','五节点通信 → 专家混合','旁路J + 专家混合 → final'],ROSE)]:
        s.text(x,1.9,5.8,.4,label,22,color,bold=True)
        for i,line in enumerate(items):
            s.rect(x,2.5+i*.83,5.8,.61,PALE if color==TEAL else '#f7edf2',radius=.06)
            s.text(x+.15,2.62+i*.83,5.5,.32,line,18,NAVY)
    s.text(.75,6.32,11.9,.4,'J与G都有多模态视野；独立参数、额外可用性编码和辅助目标分工才是关键。',17,TEAL)

    s=Slide('参数与实现：不只是把第五节点缩小',notes='model_comparison/parameter_verification.json按参数对象去重。小专家使用vendor UNet，J使用PlainConvUNet；Shared第五节点就是J的live tensors。')
    s.table(['对比项','独立小G','SharedJoint'],[['独立分割网络','J + 4物理专家 + G','J + 4物理专家'],['第五节点宽度','[8,16,32,64,80,80]','J: [32,64,128,256,320,320]'],['第五节点实现','vendor UNet，独立参数','复用J / PlainConvUNet'],['唯一参数总量','40,586,247','38,660,696'],['第五节点raw local','有，G独立监督','无，J不重复计入local'],['第五节点refined','有，监督通信后G','有，监督通信后J']],row_h=.63,widths=[1.3,2.1,2.4],size=17)
    s.text(.8,6.58,11.6,.27,'Shared只前向一次J，不detach；参数共享本身就是结构与训练差异。',15,TEAL,bold=True)

    s=Slide('输入8通道：后4张图是“模态是否存在”',subtitle='通道顺序：T1、T1ce、T2、FLAIR。J始终只接收前4张MRI。',notes='generalist/blocks.py:local_predictions。broadcast(a)在全空间为常量，非GT、非mask。')
    s.equation(r'x_G=\mathrm{concat}[x_a,\mathrm{broadcast}(a)]',y=1.95,h=.85)
    s.table(['位置','内容','T2缺失时的某体素'],[['0–3','已屏蔽MRI强度','[1.2, −0.7, 0, 0.4]'],['4–7','可用性0/1常量图','[1, 1, 0, 1]']],y=3.05,row_h=.7,widths=[1,2,2.7],size=19)
    s.card(.65,5.35,12.03,1.25,'解释作用','G能区分“正常强度为0”与“模态不可用”；Shared的J卷积没有额外4张availability输入。',size=17)

    s=Slide('local → refined → fusion → final：四个位置',notes='local_experts是通信前；experts是通信后；moe是专家混合；final是与J旁路相加后的输出。')
    for i,(title,body) in enumerate([('local','自身输入产生 zₘ'),('refined','z̃ₘ = zₘ + 0.1 Δₘ'),('fusion','zE = Σ wₘ z̃ₘ'),('final','zF = (1−β)zJ + βzE')]):
        s.card(.6+i*3.08,2.0,2.91,2.15,title,body,size=18)
    s.text(.8,4.65,11.8,1.15,'local不是局部提示ROI；refined不是nnInteractive纠错结果。\n这里四个名字属于原分割模型训练计算图。',23,TEAL,bold=True)
    s.text(.8,6.02,11.8,.5,'所有z均为WT/TC/ET三个sigmoid区域头的logits。',18,MUTED)

    s=Slide('通信怎么发生：Q/K决定“听谁”，V传空间信息',notes='GeneralistCommunication3D.forward；当前Legacy include_self=False、output_gate=False；rho固定tanh=0.1，零初始化纠错头末层。')
    s.equation(r'\alpha_{m,c,n}=\mathrm{softmax}_{n\ne m}\left(Q_c(\bar h_m)^\top K_c(\bar h_n)/\sqrt{d}\right)',y=1.9,h=.9)
    s.equation(r'M_{m,c}=\sum_n\alpha_{m,c,n}V_c(h_n),\qquad \widetilde z_m=z_m+0.1\Delta_m',y=3.0,h=.85)
    s.text(.8,4.25,11.8,1.8,'先投影decoder特征，池化生成Q/K；V保留低分辨率空间图。\n纠错头读取本节点特征、消息和预测分歧。\n两个Legacy均为peer-only、无输出gate、单轮通信。',21)

    s=Slide('w、β、α分别控制不同事情',notes='generalist/blocks.py:weights,beta,fuse及通信forward；conditional_beta=False。')
    s.table(['量','作用','当前设置'],[['α','节点间消息分配','按接收节点、区域、发送节点计算'],['w','专家输出内部的混合','按MRI patch、区域，在有效节点中softmax'],['β','J旁路 / 专家混合的总比例','WT/TC/ET三个可学习全局标量']],row_h=.85,widths=[.5,1.7,3.0],size=18)
    s.equation(r'z_{F,c}=(1-\beta_c)z_{J,c}+\beta_c\sum_mw_{c,m}\widetilde z_{m,c}',y=5.55,h=.8)

    s=Slide('相同test100：WT/TC略优，ET并非处处更优',subtitle='Dice (%)；同一100例、各自checkpoint_best。15组合均值包含缺失模态。',notes='tables/model_test100_scores.csv由两模型原始per_case_metrics.csv重算。单seed，未做显著性推断。')
    s.table(['范围/模型','WT','TC','ET'],[['全模态 / 小G','92.327','93.324','89.110'],['全模态 / Shared','92.031','93.008','89.200'],['15组合 / 小G','89.025','85.853','77.557'],['15组合 / Shared','88.775','85.524','77.320']],row_h=.67,widths=[2.2,1,1,1],size=20)
    s.text(.8,5.8,11.8,.8,'全模态小G−Shared：WT +0.296pp，TC +0.316pp，ET −0.090pp。\n描述观察趋势；不把约0.3pp写成“巨大提升”。',19,TEAL,bold=True)

    s=Slide('基础区域损失 L_R：BCE减去soft Dice',notes='DC_and_BCE_loss；MemoryEfficientSoftDiceLoss返回负Dice。两份plans的batch_dice=False，smooth=1e-5，无ignore。')
    s.equation(r'D_{bc}=\frac{2\sum_vp_{bcv}y_{bcv}+\epsilon}{\sum_vp_{bcv}+\sum_vy_{bcv}+\epsilon}',y=1.95,h=1.0)
    s.equation(r'L_R(z,y)=\mathrm{BCEWithLogits}(z,y)-\frac{1}{3B}\sum_{b,c}D_{bc}',y=3.25,h=.95)
    s.text(.8,4.65,11.7,1.4,'p = sigmoid(z)，通道为WT/TC/ET；先按患者/区域计算Dice，再平均。\nBCE与Dice系数均为1；ε=10⁻⁵。\n因此总loss可以为负，不能靠其绝对大小判断训练强弱。',20)

    s=Slide('main：最高层final + 主干粗尺度深监督',notes='nnUNetTrainer._build_loss，DeepSupervisionWrapper；最高层来自parts.output[0]=final，粗尺度是joint_outputs[1:]。')
    s.equation(r'L_{\rm main}=\sum_s d_s\,[L_R^{(s)}+0.1L_{\rm excl}^{(s)}+0.05L_{\rm hier}^{(s)}]',y=1.95,h=.9)
    s.table(['网格','被监督输出','深监督权重'],[['128×160×112','最终融合final','8/15'],['64×80×56','J粗尺度','4/15'],['32×40×28','J粗尺度','2/15'],['16×20×14','J粗尺度','1/15'],['8×10×7','J最粗尺度','0']],y=3.1,row_h=.5,widths=[1.5,2,1],size=17)

    s=Slide('exclusive第一步：把嵌套概率变成互斥概率',notes='baseline/blocks.py:regions_to_exclusive。向上hierarchy closure，不是欧氏最优投影。q四类和为1。')
    s.equation(r'\hat p_E=p_E,\quad\hat p_T=\max(p_T,p_E),\quad\hat p_W=\max(p_W,\hat p_T)',y=1.95,h=.8)
    s.equation(r'(q_{BG},q_{ED},q_{NCR},q_{ET})=(1-\hat p_W,\hat p_W-\hat p_T,\hat p_T-\hat p_E,\hat p_E)',y=3.0,h=.8)
    s.card(.65,4.25,12.03,2.15,'数值例子','(WT,TC,ET) = (0.9,0.8,0.2)\n→ (BG,ED,NCR,ET) = (0.1,0.1,0.6,0.2)\nWT概率高，仍可能把内部水肿和核心组成分错。',size=20)

    s=Slide('exclusive第二步：直接监督ED / NCR / ET组成',notes='ExclusiveHierarchyLoss.forward。t=(yWT-yTC,yTC-yET,yET)；背景q虽构造但不进入exclusive三类平均。空类用q均值。')
    s.equation(r't_{ED}=y_W-y_T,\quad t_{NCR}=y_T-y_E,\quad t_{ET}=y_E',y=1.95,h=.8)
    s.card(.65,3.05,5.88,2.45,'该患者GT中存在此类','使用 1 − soft Dice(qᵣ,tᵣ)，\n按该患者/该类计算。\n再对3类、所有患者取平均。',size=20)
    s.card(6.78,3.05,5.88,2.45,'该患者GT中没有此类','使用 mean(qᵣ) 惩罚假阳性，\n避免空类别Dice近奇异。\n背景不进入这项平均。',accent=GOLD,size=20)
    s.text(.8,5.95,11.6,.55,'exclusive没有惩罚WT与TC的正常重叠；它针对互斥组织组成。',21,TEAL,bold=True)

    s=Slide('hierarchy：惩罚原始概率违反嵌套关系',notes='baseline/blocks.py:57。注意使用闭包前p而非q。两模型相同。')
    s.equation(r'L_{\rm hier}=\mathrm{mean}_{b,v}\,[\mathrm{ReLU}(p_T-p_W)+\mathrm{ReLU}(p_E-p_T)]',y=1.95,h=1.0)
    s.card(.65,3.3,5.88,2.2,'合法例子','(0.9,0.8,0.2) → 惩罚0\nWT ≥ TC ≥ ET\n模型原始概率已满足包含关系。',size=20)
    s.card(6.78,3.3,5.88,2.2,'违反例子','(0.4,0.7,0.6) → 惩罚0.3\nTC > WT\n梯度推动WT增大、TC减小。',accent=ROSE,size=20)
    s.text(.8,6.0,11.7,.5,'0.1与0.05是设定系数，不表示损失或梯度的10%与5%。',19,MUTED)

    s=Slide('local：独立G与Shared的直接监督预算不同',notes='generalist/trainer.py:57与shared_joint/trainer.py:57。raw J不计入Shared local。k为该患者可用物理专家数。')
    s.equation(r'L_{local}^{G}=\mathrm{mean}_b\frac{\sum_{m\in P_b}L_R(z_m,y)+L_R(z_G,y)}{k_b+1}',y=1.9,h=.9)
    s.equation(r'L_{local}^{SJ}=\mathrm{mean}_b\frac{\sum_{m\in P_b}L_R(z_m,y)}{k_b}',y=3.0,h=.9)
    s.table(['融合阶段每个物理专家系数','小G','Shared'],[['4模态','0.25/5 = 0.05','0.25/4 = 0.0625'],['1模态','0.25/2 = 0.125','0.25/1 = 0.25']],y=4.35,row_h=.64,widths=[2,1.5,1.5],size=18)
    s.text(.8,6.35,11.6,.35,'同样外部0.25，归一化分母不同；这是显式loss系数，不是实测梯度范数。',16,MUTED)

    s=Slide('fusion：混合专家本身必须具备分割能力',notes='parts.moe是zE；fusion=region_aux_loss(parts.moe,highest)。zE不含beta。独立G的zE不使用J，Shared的zE使用J。')
    s.equation(r'z_E=\sum_m w_m\widetilde z_m,\qquad L_{fusion}=L_R(z_E,y)',y=1.95,h=1.0)
    two_body='若只监督final，当β较小时，专家混合得到的最终监督会减弱。\n\nfusion直接让专家混合对齐GT。'
    s.card(.65,3.35,5.88,2.95,'为什么额外监督',two_body,size=20)
    s.card(6.78,3.35,5.88,2.95,'梯度流向','路由w、专家、已开启的通信模块。\n\n不直接更新β；Shared中还通过第五节点及消息路径更新J。',accent=ROSE,size=20)

    s=Slide('refined：逐节点监督通信后的分割',notes='positive_region_loss; observed_expert_loss。两者refined分母均为k+1，小G第五项是G，Shared第五项是J。')
    s.equation(r'L_{refined}=\mathrm{mean}_b\frac{1}{k_b+1}\sum_{m\in O_b}L_+(\widetilde z_m,y)',y=1.95,h=.95)
    s.equation(r'L_+=\mathrm{BCE}+(1-D)=L_R+1',y=3.1,h=.85)
    s.text(.8,4.35,11.6,1.65,'每个通信后节点都直接受监督，不再乘路由w；小w节点也不能隐藏。\n第五项：独立G监督 z̃G；Shared监督 z̃J。\n相同logits下，L₊与L_R梯度相同；关键是监督位置、路径和λ(t)。',21)

    s=Slide('三阶段日程：同一batch，一个总loss反传',notes='agent_v1/network.py:set_epoch; refined_weight=(t-100)/19 capped*0.1。训练从头、seed0。')
    s.table(['epoch（从0计）','启用内容','总损失'],[['0–49','完整模态，分支预热','main + local'],['50–99','模态丢弃、路由、β','main + 0.25 local + 0.25 fusion'],['100–299','再开启1轮通信','上述 + λ(t) refined']],row_h=.95,widths=[1,1.6,2.6],size=17)
    s.equation(r'\lambda(t)=0.1\min[1,\max(0,(t-100)/19)]',y=5.5,h=.8)
    s.text(.8,6.45,11.6,.3,'epoch100为0，119升至0.1；不是一开始全部辅助项都满权重。',15,MUTED)

    s=Slide('反向传播：Shared让J承担额外监督路径',notes='agent_v1/trainer.py:127一次zero_grad/backward/step；Shared joint_node_detached=False。每个batch一次总loss，不是分别轮流训练六套网络。')
    s.table(['参数','独立G','SharedJoint'],[['J','main旁路 + 粗尺度','同左 + fusion/refined + 发送消息'],['物理专家','local + main/fusion/refined','同类路径，local分母不同'],['G','独立参数，四类监督路径','不存在独立G参数'],['w / β','w: main+fusion；β: main','同左'],['QKV/纠错头','开启后的main/fusion/refined','同类loss，但节点包含共享J']],row_h=.66,widths=[.85,2.1,2.7],size=16)
    s.text(.8,6.4,11.5,.35,'路径增多不等于已证明“梯度冲突”；需实测各loss对J的梯度余弦。',17,TEAL,bold=True)

    two('“只监督最高分辨率”不等于只训练最后一层',('专家和小G','最高分辨率3头输出与同尺寸GT比较。\n\nencoder / 瓶颈 / decoder均通过链式法则获得梯度。\n\n仅未使用的粗尺度分割头冻结。'),('J与最终输出','main最高层监督final融合结果，粗层监督J。\n\n同一优化器SGD：lr0.01、momentum0.99、weight decay3e−5。\n\nbatch2、300epochs、250iter/epoch；梯度裁剪12。'),notes='generalist/blocks.py seg_layers[:-1].requires_grad_(False)；agent_v1/trainer.py一次反传。')

    s=Slide('全模态输出路径系数：先乘β，再看专家占比',subtitle='每个区域：J旁路 + β×各节点w = 1。图中第五列为通信后的G或J。',notes='原model_comparison/fullmodality_coefficients.png；100病例等权，滑窗/TTA先按病例汇总。描述性路径系数非因果贡献。')
    s.image_fit(OUT/'figures/fullmodality_coefficients.png',.65,1.9,12.0,4.75)

    s=Slide('15种模态组合：专家内部条件路由w',subtitle='同一100例、各自best；缺失物理专家权重为0，第五节点一直可用。',notes='原routing_conditional.png。该图只显示w，不含J旁路，不能把它当最终输出占比。')
    s.image_fit(OUT/'figures/routing_conditional.png',.65,1.85,12,4.95)

    s=Slide('15种模态组合：β×w与J直接旁路',subtitle='把主干路径放回图中，才能比较两个模型的实际logit混合。',notes='原routing_effective_paths.png。间接通信依赖不可能仅靠这些系数完整分解。')
    s.image_fit(OUT/'figures/routing_effective_paths.png',.65,1.85,12,4.95)

    s=Slide('Shared的β高，并不代表忽略了主干J',notes='Shared zJ_refined=zJ+0.1deltaJ。展开raw J系数=1-beta+beta*wJ；不能视为两个独立模型，也不等于总梯度或因果贡献。')
    s.equation(r'z_F=(1-\beta+\beta w_J)z_J+0.1\beta w_J\Delta_J+\beta\sum_{m\in P}w_m\widetilde z_m',y=1.95,h=.95)
    s.table(['区域','小G的J旁路','Shared raw J展开系数'],[['WT','38.294%','38.280%'],['TC','45.970%','41.744%'],['ET','44.288%','41.729%']],y=3.2,row_h=.66,widths=[.7,1.8,2.6],size=20)
    s.text(.8,6.18,11.6,.5,'WT几乎相等；“Shared只留15%的J所以变差”不成立。',21,TEAL,bold=True)

    two('可以讲的故事：把直接分割与多模态协商分工',('结构动机','强J保留直接预测与多尺度监督。\n\n轻量G编码缺失信息，独立监督后参与通信，提供额外联合估计。\n\n主干与通信节点有不同参数角色。'),('证据边界','小容量可作为隐式约束假说。\n\n没有G专属熵、KL、独立性或多样性正则。\n\nexclusive/hierarchy双方共有；当前单seed结果不证明唯一原因。'),notes='本页是机制解释和研究假说，不是因果结论。输入编码、网络实现、local分母也不同。')

    s=Slide('把故事做实：五个最有信息量的受控对照',notes='建议后续研究，不是本次已经跑完的结果。需保留原实验并新目录配对运行。')
    s.table(['优先项','控制什么','回答什么'],[['1','Shared也输入4张availability图','是否来自缺失信息编码'],['2','对齐物理专家local显式系数','是否来自监督预算差异'],['3','固定 / 对齐β','是否来自混合比例'],['4','匹配参数量，多seed配对','是否稳定、是否仅容量差异'],['5','记录梯度余弦与误差相关','角色分离的优化/互补证据']],row_h=.72,widths=[.6,2.0,2.6],size=18)

    s=Slide('ED / ET / NCR / joint：错误来源，不是四个输出头','提示协议',notes='prompt_sampling.py TARGETS；内部label0=BG,1=ED,2=NCR,3=ET。joint与模型主干J无关。')
    s.table(['条件','候选错误','实际head'],[['ED','仅ED的FN与FP','由当前类→GT类决定'],['ET','仅ET的FN与FP','可能是WT / TC / ET'],['NCR','仅NCR的FN与FP','例如NCR→ET为ET+'],['joint','3类×FN/FP一起竞争','三类共享总预算5轮']],row_h=.8,widths=[.7,2,2.5],size=20)
    s.text(.8,6.28,11.5,.45,'四个target各自从同一个初始mask重启；不是先ED再ET再NCR逐段累加。',17,TEAL,bold=True)

    s=Slide('五个点：每轮重算错误，贪心选择最大连通域','提示协议',notes='prompt_sampling.py:_largest_error与select_prompt；6邻域，按体素数最大；EDT按spacing；并列用稳定seed。')
    for i,(title,body) in enumerate([('① 当前mask vs GT','按原子组织形成FN、FP'),('② 最大错误块','所有候选中体素数最多'),('③ 内部中心','距离边界最远，并列抽签'),('④ 执行并更新','下一轮重新计算当前错误')]):
        s.card(.65+i*3.06,2.0,2.88,2.85,title,body,size=20)
    s.text(.8,5.3,11.6,1.0,'不按最低Dice选择，不做区域体积归一化，不给ET/NCR保留名额。\n因此较大的ED错误可能连续占满5轮。',22,TEAL,bold=True)

    s=Slide('低Dice不等于错误体素最多：joint为什么没选ET','提示协议',notes='tables/joint_error_competition_saved_states.csv对00432和00061的保存状态0/1/3重新做六连通分析，与下一轮记录选择逐项核对。')
    competition=list(csv.DictReader((OUT/'tables/joint_error_competition_saved_states.csv').open(encoding='utf-8-sig')))
    data=[r for r in competition if r['case_id'].endswith('00432') and r['kind']=='point']
    s.table(['下一轮','ED最大错误块','NCR最大错误块','ET最大错误块','实际选择'],[[r['next_round'],r['ED_largest_error'],r['NCR_largest_error'],r['ET_largest_error'],r['selected_source']] for r in data],row_h=.75,widths=[.65,1.4,1.4,1.4,1],size=18)
    s.text(.8,5.3,11.7,1.15,'00432：ET Dice低于80%，但每轮ED块更大。\n五轮joint都操作WT；ET二值mask与初始完全一致，ΔDice精确为0。',22,TEAL,bold=True)

    s=Slide('点、框、点＋框：数量与信息量不同','提示协议',notes='select_prompt:box_axis2, padding2,max_extent64；负框按GT排除head阳性；point_box同一错误/中心/head/极性。')
    s.table(['方案','预算5的含义','额外几何信息'],[['点','5轮 / 5点','一个位置 + head + 正负方向'],['框','5轮 / 5框','axis2单层矩形，padding2，上限64'],['点＋框','5轮 / 5点+5框','每轮同一错误生成一对标注']],row_h=.9,widths=[.8,1.6,2.6],size=19)
    s.text(.8,5.95,11.7,.75,'当前位置、类型及框几何均由GT教师给出，是模拟人工实验。\n2D提示框与96³编辑ROI是两件事。',20,TEAL,bold=True)

    two('没有“下降就撤回，再换一个点挑最好结果”',('实际执行','每轮只选一个错误、运行一次更新。\n\n记录实际Dice，然后保留当前mask。\n\n下一轮从更新后的错误分布再选择。'),('00054的实际负例','ET初始79.688%。\n\n五点81.129%；五框78.870%；五轮点＋框78.711%。\n\n退步没有被隐藏或撤回。'),section='提示协议',notes='evaluation.evaluate_trajectory没有GT收益接受门、没有重试；每轮清空undo快照控制内存。')

    s=Slide('为什么能完全不变：单头、方向、空间与来源类约束','ΔDice = 0',notes='SpatiallyConstrainedNNInteractiveBackend；project_nested_logits；WT+可只BG->ED，ET-可只ET->NCR。跨区域影响不是每次都必然发生。')
    s.table(['约束','当前协议','对不变的解释'],[['单头','只保留动作head的delta','WT动作不自动修改全部区域'],['空间','ROI内，点/框周围8mm','范围外保持原样'],['方向','include只增，exclude只减','反方向proposal会被挡住'],['来源类','点仅允许改原预测同类；框不限','ED点支持可避开原NCR/ET'],['层级','保证ET⊆TC⊆WT及点击约束','允许联动，但不是必定联动']],row_h=.73,widths=[.75,2.15,2.6],size=17)

    s=Slide('ΔDice=0的直接证据：预算没有分给该区域','ΔDice = 0',notes='60 joint NIfTI重算；17个不变组合的二值mask精确相同。joint_vs_ET_only.csv为独立轨迹比较，不是替换某轮的反事实结果。')
    s.table(['病例 / 区域','joint五轮动作','实际二值mask'],[['00432 / TC、ET','全为ED错误 → WT','三种提示均与初始完全相同'],['00340 / TC、ET','全为ED错误 → WT','三种提示均与初始完全相同'],['00061 / TC、ET','全为ED错误 → WT−','点/框相同；点＋框少量联动'],['00043 / WT（点）','全为ED→ET / ET+','WT不变，TC与ET改善']],row_h=.8,widths=[1.3,1.7,2.5],size=18)
    s.text(.8,6.25,11.7,.4,'表中的+0.000是提升0个百分点，不是Dice变成0；已用实际mask核验。',19,TEAL,bold=True)

    s=Slide('给ET单独预算后：可以改善，也可以退步','ΔDice = 0',notes='相同初始mask，ET-only与joint分别运行。不是按GT挑选最优输出，也不是同一条轨迹中换点回滚。')
    s.table(['病例','提示','初始ET','joint第5轮','ET-only第5轮'],[['00432','点','76.209','76.209','79.977'],['00432','框','76.209','76.209','75.851'],['00432','点＋框','76.209','76.209','81.240'],['00061','点','79.816','79.816','74.648'],['00061','框','79.816','79.816','78.625'],['00061','点＋框','79.816','80.060','73.899']],row_h=.56,widths=[1,1,1,1.3,1.5],size=18)
    s.text(.8,6.35,11.6,.35,'joint存在预算偏向；专门提示某区域仍不保证Dice单调上升。单位：%。',17,TEAL,bold=True)

    s=Slide('五例病例图：固定层面、显示实际误差','病例可视化',notes='按初始WT/TC/ET中任一Dice∈[0.7,0.8]选患者并集。五例、六个低分组合；图按各区域初始错误最多层选片，分数为全3D。')
    selected=list(csv.DictReader((OUT.parent/'val_results/selected_cases.csv').open(encoding='utf-8-sig')))
    s.table(['病例','入选区域','初始WT','初始TC','初始ET'],[[r['case_id'][-5:],r['selection_regions'],r['WT_baseline_percent'],r['TC_baseline_percent'],r['ET_baseline_percent']] for r in selected],row_h=.65,widths=[1,1,1,1,1],size=20)
    s.text(.8,6.35,11.6,.35,'TP绿色、FP粉色、FN蓝色；三种提示从同一初始mask分别开始。',17,TEAL,bold=True)

    comments={
        '00043':('TC改善，WT可保持不变','点方案5轮均ED→ET。\nET+同时纳入TC，原WT无需改变。\n\nET：47.339→68.132%。\nTC：75.703→84.563%。'),
        '00054':('正确提示也可能退步','五点使ET提高。\n框和点＋框却使ET下降，所有动作仍被保留。\n\n这不是GT选择“最佳提示”的结果。'),
        '00061':('ED错误主导预算','五轮joint都来自ED错误、操作WT−。\n\n点/框的TC、ET精确不变。\n点＋框存在少量层级联动。'),
        '00340':('WT改善，核心无需被改动','五轮都选择ED错误，操作WT。\n\n三种提示均使TC/ET二值mask完全保持原样。'),
        '00432':('ET低分，但没有获得joint预算','五轮均选择ED错误、操作WT。\n\nTC/ET三种提示均精确不变。\nET-only点可达79.977%。')}
    for r in selected:
        c=r['case_id'];short=c[-5:];title,body=comments[short]
        s=Slide(c+'：'+title,'病例可视化',notes='figures/cases/'+c+'_overview.png及_errors.png；figures/prompts/'+c+'_five_rounds.png记录每轮真实提示。详细动作见tables/all_targets_round_actions.csv。')
        s.image_fit(OUT/'figures/cases'/f'{c}_errors.png',.6,1.8,8.15,4.95)
        s.card(8.98,2.05,3.72,4.3,'如何读这例',body,size=18)

    s=Slide('结论：按“结构事实 → 监督路径 → 实测现象”汇报','收束与复现',notes='详见同目录01_五例可视化索引.md、02_prompt含义与零提升解释.md、03_模型结构与损失详解.md。额外真正Dice=0的NCR失败例在说明文档附录，与用户澄清的ΔDice为0不同。')
    s.card(.65,1.95,3.88,3.25,'模型叙事','轻量独立G提供补充联合估计。\n\n与共享J的区别包含输入、参数角色和梯度预算。',size=20)
    s.card(4.73,1.95,3.88,3.25,'损失叙事','local / fusion / refined监督不同位置。\n\nexclusive与hierarchy是双方共有约束。',accent=GOLD,size=20)
    s.card(8.81,1.95,3.88,3.25,'提示叙事','joint贪心最大错误块会偏向大ED。\n\n未获预算 + 受限更新可使TC/ET精确不变。',accent=ROSE,size=20)
    s.text(.8,5.65,11.6,.85,'可复核产物：完整公式Markdown、五例PNG、逐轮CSV、错误块竞争表、源码哈希与审计JSON。\n原实验与训练流水线均未改动。',18,MUTED)

    deck=OUT/'独立小Generalist_vs_SharedJoint_结构损失与提示解释.pptx'
    prs.save(deck)
    pngs=[]
    for i,s in enumerate(slides,1):
        path=OUT/'slides_preview'/f'slide_{i:02}.png';s.image.save(path);pngs.append(path)
    images=[Image.open(p).convert('RGB') for p in pngs]
    images[0].save(OUT/'独立小Generalist_vs_SharedJoint_预览.pdf',save_all=True,append_images=images[1:],resolution=144)
    tw,th=400,225;cols=4;rows=math.ceil(len(slides)/cols)
    contact=Image.new('RGB',(cols*tw,rows*(th+28)),'#dce5eb');d=ImageDraw.Draw(contact)
    for i,im in enumerate(images):
        x=(i%cols)*tw;y=(i//cols)*(th+28)
        contact.paste(im.resize((tw,th),Image.Resampling.LANCZOS),(x,y))
        d.text((x+10,y+th+4),f'{i+1:02}',font=ImageFont.truetype(FONT_LATIN,16),fill=NAVY)
    contact.save(OUT/'slides_preview/contact_sheet.png')
    outline=[]
    for s in slides:outline.append(dict(number=s.n,title=s.title))
    (OUT/'slides_outline.json').write_text(json.dumps(outline,ensure_ascii=False,indent=2)+'\n')
    # Verify package can be reopened and that every shape remains within canvas.
    reread=Presentation(deck);assert len(reread.slides)==len(slides)
    errors=[]
    for i,slide in enumerate(reread.slides,1):
        for shape in slide.shapes:
            if shape.left<0 or shape.top<0 or shape.left+shape.width>prs.slide_width+10 or shape.top+shape.height>prs.slide_height+10:
                errors.append((i,shape.name))
    assert not errors,errors
    (OUT/'presentation_verification.json').write_text(json.dumps(dict(slides=len(slides),canvas='16:9',package_reopened=True,all_shapes_within_canvas=True,
        editable_text_and_shapes=True,equations_and_scientific_figures_embedded_as_images=True,
        preview_renderer='same layout rendered with Pillow, with explicit Latin/CJK font fallback',
        actual_PowerPoint_or_LibreOffice_render_performed=False,text_layout=audit),ensure_ascii=False,indent=2)+'\n')
    print('Saved',len(slides),'slides:',deck,flush=True)


if __name__=='__main__':main()
