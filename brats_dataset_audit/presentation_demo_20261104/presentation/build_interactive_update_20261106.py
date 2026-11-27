"""Add audited pilot results and mechanism diagrams to the user-selected PPTX.

Keeps a byte-for-byte backup. New text and diagrams use native editable OOXML.
PDF/PNG previews use the same layout, not an independent Office renderer.
"""
from pathlib import Path
import copy
import hashlib
import io
import json
import os
import posixpath
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET
from functools import lru_cache

import deck_layout as layout
from deck_layout import Slide, NAVY, TEAL, ORANGE, INK, MUTED, LIGHT
from pptx_writer import paras, EMU
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
OUT=HERE/'interactive_update_20261106'
A=OUT/'assets'
D=json.loads((OUT/'measured_results.json').read_text())
EXP=HERE.parents[1]/'interactive_val80_protocol_20261105'
CODE=Path('/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive')
TARGET=HERE/'BraTS_多专家消融与LLM交互分割汇报_20261104.before_protocol_20261105.pptx'
BACKUP=TARGET.with_name(TARGET.stem+'.before_interactive_20261106.pptx')
FULL=HERE/'BraTS_多专家消融与交互分割汇报_20261106.pptx'
CHAPTER='BraTS_nnInteractive实测与机制详解_20261106'
NNI='https://github.com/MIC-DKFZ/nnInteractive'
API=NNI+'/blob/master/nnInteractive/inference/inference_session.py'
AGENT='https://github.com/MIC-DKFZ/nninteractive-agent'
PAPER='https://arxiv.org/abs/2503.08373'
AGENT_PAPER='https://arxiv.org/abs/2610.31080'
P='http://schemas.openxmlformats.org/presentationml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PKG='http://schemas.openxmlformats.org/package/2006/relationships'
CT='http://schemas.openxmlformats.org/package/2006/content-types'
AA='http://schemas.openxmlformats.org/drawingml/2006/main'
APP='http://schemas.openxmlformats.org/officeDocument/2006/extended-properties'
NS={'p':P,'a':AA,'r':R}
layout.SLIDES.clear()
layout.NUMBER_OFFSET=43
layout.font=lru_cache(maxsize=256)(layout.font)


@lru_cache(maxsize=30000)
def glyph_width(ch,size):
    return layout.font(size,ord(ch)<0x3000).getlength(ch)


layout.text_width=lambda text,size:sum(glyph_width(ch,size) for ch in text)


def new(title,section,notes,*sources):
    return Slide(title,section,notes+'\n\n来源：\n'+'\n'.join(str(s) for s in sources),
        source='BraTS2021 · 两例开发 pilot / 固定 val80 来源 · 2026-11-06')


def t(s,x,y,w,h,text,size=19,color=INK,bold=False):
    s.text(x,y,w,h,text,size,color,bold)


def arrow(s,x,y,w=.4,down=False):
    t(s,x,y,w,.48,'↓' if down else '→',23,TEAL,True)


def panel(s,x,y,w,h,title,body,size=18,accent=TEAL):
    s.panel(x,y,w,h,title,body,size=size,accent=accent)


def joint(region):
    return next(r for r in D['joint_five_rounds'] if r['region']==region)


def record(kind,case,target='joint'):
    folder={'point':'pilot2_points','box':'pilot2_boxes','point_box':'pilot2_point_box'}[kind]
    return json.loads((EXP/'runs/local_v2_pointbox'/folder/'records'/target/(case+'.json')).read_text())


s=new('当前进展：三组真实 pilot 完成，收益与退步都已测量','F · 2026-11-06 结果更新',
    '本次读取正式runs/local_v2_pointbox下point、box、point_box三组输出，三组run状态均complete，'
    '各包含原val80中的BraTS2021_00020和00022两例，分别评价ED、ET、NCR、joint四个条件，共24条轨迹。'
    '每组8/8例-条件完成，没有失败或缺失。pilot=true，valid_for_full_cohort_reporting=false。'
    '因此不能称已完成完整val80或test100交互实验，也不能将24条相关轨迹当作24个独立病例。'
    '本次是冻结推理和未训练的几何过滤，没有Qwen、优化器、反向传播或参数更新。',EXP/'runs/local_v2_pointbox')
panel(s,.48,1.68,3.94,3.8,'已完成','2 个固定验证病例\n3 种提示模式\n4 种目标条件\n24 条轨迹，全部成功',20)
panel(s,4.69,1.68,3.94,3.8,'已观察','joint 五轮：ED 改善\nWT / TC / ET 均值提高\n点模式 NCR 均值不变\n框、配对出现 NCR 退步',20)
panel(s,8.9,1.68,3.94,3.8,'汇报范围','冻结 LegacyV2 起点\n冻结 nnInteractive 权重\nGT 模拟有限空间提示\n尚未引入 LLM',20,ORANGE)
s.banner('本页起为当前实测；两例开发结果不能外推到完整 val80、test100 或临床泛化。')

s=new('实验怎么跑：三种模式各自从相同初始 mask 开始','F · 实验设计与计数',
    '三种模式不串接结果。每个病例的每个目标条件均重新从相同M0开始。ED、ET、NCR条件只在对应原子类别的FN/FP中选错；'
    'joint在三类错误的候选连通域中竞争本轮总预算，不是每类各5轮。0/1/3/5是累计交互快照，不是训练epoch。'
    '每轮重新从当前预测与GT的差异生成提示。若目标已无错误则提前结束并沿用最后结果，记录真实标注数。'
    '本次科学配置除prompt_kind外相同；随机种子哈希包含kind，因此三种模式在等距并列点上不保证选同一坐标。',CODE/'evaluation.py',CODE/'prompt_sampling.py')
s.table(['模式','一轮新增','五轮最多标注','独立目标条件'],[
    ['point','1 点','5 点','ED / ET / NCR / joint'],
    ['box','1 个二维框','5 框','ED / ET / NCR / joint'],
    ['point_box','同一错误的 1 框 + 1 点','5 框 + 5 点 = 10','ED / ET / NCR / joint']],
    [2.0,3.55,3.45,3.4],row_h=.83,font_size=18)
t(s,.65,5.20,12, .78,'病例：00020、00022；每组 2 × 4 = 8 条轨迹，三组共 24 条。\njoint 共享五轮总预算；ED / ET / NCR 是另外三种独立实验。',19,NAVY,True)
s.banner('五轮配对与五点不具有相同标注预算；点、框的信息量和交互耗时也不同。')

s=new('joint 五轮结果：改善存在，NCR 代价也存在','F · 两例等权均值 / Dice %',
    '表中Dice由两例等权平均，括号内为相对同一初始预测的百分点变化。所有240个区域分组均值已从逐例记录重算；'
    'joint预算5的保存NIfTI也重算Dice并与记录逐项一致。显示到两位小数，差值先用未舍入值计算。'
    '配对ED均值提高1.6104pp，但NCR下降1.0273pp；点模式ET高于配对，不能宣布点框联合全面更好。'
    '两例样本不足以进行可靠的总体推断或宣称统计显著。',OUT/'measured_results.json',OUT/'all_pilot_metrics.csv')
rows=[]
for region in ['WT','TC','ET','ED','NCR']:
    r=joint(region)
    rows.append([region,f"{r['baseline']:.2f}"]+[
        f"{r[k]['dice']:.2f} ({r[k]['delta_pp']:+.2f})" for k in ('point','box','point_box')])
s.table(['区域','初始 M0','5 点','5 框','5 轮点框'],rows,[1.1,1.7,3.2,3.2,3.2],row_h=.68,font_size=18)
t(s,.65,5.88,12,.4,'括号：相对 M0 的 ΔDice（百分点）；本表均为 joint 总预算。',17,MUTED)
s.banner('point_box 每轮新增两次标注；当前数据不支持“联合提示全面优于单点”。',color=ORANGE)

s=new('每轮变化并不单调：不能只展示最后一次提升','F · 0 / 1 / 3 / 5 轮 joint 曲线',
    '曲线直接取正式pilot的summary，不是此前单病例探针。每轮修正后重新选当前错误，故后续轨迹依赖前序结果。'
    'NCR在框及配对模式下降，而joint可能优先修ED或ET，不代表NCR获得了五次针对性纠错。'
    '没有按GT选择最佳中间轮次、回滚退步或挑选最优结果。完整分组数据在CSV。',OUT/'all_pilot_metrics.csv')
s.picture(.45,1.62,12.43,4.48,A/'joint_round_curves.png')
s.banner('横轴是轮数：点/框每轮 1 个标注，配对每轮 2 个；还需要按标注数比较。')

s=new('逐例看五轮结果：00022 的 NCR 退步不可忽略','F · joint / Dice %',
    '按病例、条件列出初始与五轮结果。00022初始NCR为96.5231%，5框94.7470%，下降1.7761pp；'
    '五轮配对94.4686%，下降2.0546pp；5点保持96.5231%。00020的NCR三组均保持97.1876%。'
    '这些正式pilot数值与早期接口探针可能有细微差别，本报告以当前runs记录为准。',EXP/'runs/local_v2_pointbox')
rows=[]
for case in D['case_ids']:
    baseline=record('point',case)['baseline']
    rows.append([case[-5:],'M0']+[f"{100*baseline[r]['dice']:.2f}" for r in ['ED','NCR','ET','WT','TC']])
    for kind,label in [('point','5点'),('box','5框'),('point_box','5轮配对')]:
        m=record(kind,case)['budgets']['5']['metrics']
        rows.append([case[-5:],label]+[f"{100*m[r]['dice']:.2f}" for r in ['ED','NCR','ET','WT','TC']])
s.table(['病例','条件','ED','NCR','ET','WT','TC'],rows,[1.25,1.75,1.88,1.88,1.88,1.88,1.88],row_h=.48,font_size=16)
s.banner('00022：框的 NCR −1.78 pp；点框联合 −2.05 pp。报告 ET 时必须同时报告其他类别。',y=6.30,color=ORANGE)

s=new('四种目标条件都要看：修一个区域可能影响另一区域','F · 五轮 ΔDice / 两例均值',
    '三个面板是三种提示模式；每行是独立的ED、ET、NCR、joint目标选择条件，每列是评分区域。'
    '数值相对同一个初始M0，单位pp。颜色条固定在±2以便对照，超范围值用饱和色但仍显示原数值。'
    'NCR目标实验与joint的NCR评分是不同问题；不能把在某目标条件中的收益推广到所有交互条件。',OUT/'all_pilot_metrics.csv')
s.picture(.45,1.72,12.45,3.95,A/'all_target_delta_heatmap.png')
t(s,.65,5.85,12,.4,'行 = 本次优先纠错条件；列 = 实际评分区域；每种条件都从 M0 独立开始。',17,MUTED)
s.banner('同时报告平均变化、病例退步和跨类别副作用，再决定是否扩大到 val80。')

s=new('真实影像核查：框附近把部分正确 NCR 改成了 ET','F · 00022 / joint / 保存的 NIfTI',
    '图像取当前正式结果。切片选择规则：在五轮配对中“初始预测NCR且GT为NCR、最终变成ET”的体素最多的k切片，'
    '是用于解释已知退步的回顾性可视化，不能当独立前瞻案例。橙色NCR、粉色ET、青色ED。'
    '全体积核对：5框有1033个原NCR体素变成ET，其中802个在GT确属NCR；配对为1343和996；点为0和0。'
    '这些计数与区域Dice一起支持跨类别副作用的解释。点框局部过滤采用支持域并集，框支路没有逐体素源类别过滤，'
    '因此给一个点不能自动使整个框的修改都获得源类别保护。',OUT/'measured_results.json',CODE/'local_backend.py')
s.picture(.45,1.72,12.45,3.65,A/'case_00022_ncr_tradeoff.png')
t(s,.65,5.49,12, .65,'正确 NCR → ET：5点 0；5框 802；5轮配对 996 个体素（全体积计数）。\n这是回顾性副作用分析，不是新增模型预测。',18,ORANGE,True)
s.banner('点框联合采用“点邻域 ∪ 框邻域”；框分支不受点击处源类别的完整约束。',color=ORANGE)

s=new('完整输入输出：旧 UNet 的 mask 是起点，MRI 仍参与推理','G · 从文件到三维分割',
    'M0来自用户已有的LegacyV2五专家模型checkpoint_best.pth在fold0固定val80上导出的全模态mask15。'
    '交互流程直接读现有NIfTI，不重新运行该UNet。官方nnInteractive对每个调用只处理一个二值目标，'
    '因此本项目先将M0拆为WT、TC、ET；按本轮head选择FLAIR或T1ce；加二值mask与有限正负点/二维框。'
    '官方网络产生当前目标二值候选；本项目几何过滤、ROI融合、层级投影和已确认点约束生成更新后的四类标签。'
    'GT位于提示模拟器与评分器，不在模型输入箭头中。',CODE/'evaluation.py',CODE/'backends.py',CODE/'local_backend.py',CODE/'session.py')
for x,title,body in [(.48,'原自动分割','4 模态 MRI\n已训练 LegacyV2\n已保存四类 M0'),(4.75,'本项目适配','M0 → WT / TC / ET\n选 1 个原始 MRI 通道\n有限点 / 二维框'),(9.02,'官方冻结后端','影像 + 二值 mask\n+ 空间提示图\n输出一个二值候选')]:
    panel(s,x,1.70,3.82,2.12,title,body,17)
arrow(s,4.32,2.50);arrow(s,8.58,2.50)
panel(s,.48,4.25,5.82,1.65,'本项目输出合并','局部保护 + 编辑 ROI + 层级一致性\n更新 M(t+1)：0 BG / 1 ED / 2 NCR / 3 ET',18)
panel(s,6.60,4.25,6.24,1.65,'保存与评价','三维 NIfTI + 提示轨迹 + 每轮指标\n当前结果回灌，生成下一轮输入',18)
s.banner('原图不是仅供看图：对应的原始 MRI 强度体积会进入 nnInteractive 的第一输入通道。')

s=new('输入确实是你的旧 mask；官方支持“初始分割交互”','G · M0 来源与接口契约',
    '原始预测的manifest状态complete，provenance声明LegacyV2Loss300的fold_0/checkpoint_best.pth，'
    'SHA256为9d2c28bfdca458e3ab6e619f25c1ccfb27465ea1d073320333abab12fad5810c。'
    'mask15是四模态均可用的预测。两例数组均为240×240×155，间距1mm，MRI、GT与预测的shape和affine已核对。'
    '官方add_initial_seg_interaction支持外部提供的当前目标二值分割。支持该接口不意味着任意四类整数mask可不经适配直接塞入。'
    '本项目保存的是hard labels，不是旧UNet的soft logits；为内部三头会话构造±4.59512的初始化数值，'
    '这不是旧模型真实置信度。调用官方接口前又以>0转回二值mask。',EXP/'legacy_best_val80_mask15/manifest.json',CODE/'evaluation.py',API)
s.table(['层级','具体输入 / 处理','需要注意'],[
    ['已有文件','legacy_best_val80_mask15/*.nii.gz','实际在 predictions/mask_15/ 下'],
    ['旧模型来源','LegacyV2Loss300 / fold0 / best','读取已保存结果，不重新导出'],
    ['M0 数值','0 BG / 1 ED / 2 NCR / 3 ET','不是四模态影像，也不是 GT'],
    ['适配后','WT、TC、ET 三个二值 mask','每次只给本轮目标的 mask'],
    ['官方方法','add_initial_seg_interaction(...)','先初始化，再加本轮有限提示']],
    [1.55,6.15,4.7],row_h=.69,font_size=17)
s.banner('“支持已有 mask”是输入能力；是否改善必须用实际结果验证，不能从接口支持直接推出。')

s=new('四类 mask 怎么变成 nnInteractive 可用的二值输入','G · 同一原始体素网格',
    '标签转换：WT=M>0，TC=M>1，ET=M>2，等价WT={ED,NCR,ET}，TC={NCR,ET}。'
    '本地构造三头logits z_h=+4.59512或-4.59512；每轮仅抽取所选head的z>0作initial。'
    'ED为WT去除TC，NCR为TC去除ET，所以修改WT/TC/ET也会影响原子类别。'
    '这是层级二值目标适配，不是官方nnInteractive识别了ED、NCR、ET这些语义标签。',CODE/'evaluation.py',CODE/'session.py')
s.picture(.45,1.70,12.45,3.75,A/'mask_to_nested_heads.png')
t(s,.65,5.56,12,.62,'WT = M>0；TC = M>1；ET = M>2。\n当前需要修哪个 head，就把哪个二值 mask 与对应 MRI、提示一起送入官方会话。',19,NAVY,True)
s.banner('输出一个二值目标后，本项目再恢复四类标签，并维护 ET ⊆ TC ⊆ WT。')

s=new('API 真正接收什么：原始影像、二值 mask、坐标和正负性','G · 两例的具体形状',
    '这里形状按本项目nibabel原生数组(i,j,k)描述；不能不经转换把查看器屏幕x/y或病人世界坐标mm直接当数组索引。'
    '影像是float32原始强度，官方完成内部预处理，不是PPT截图或RGB渲染图。set_target_buffer只是指定输出存储，'
    '不等同于将旧mask作为输入；旧mask必须通过add_initial_seg_interaction提供。初始分割方法会清空旧交互，'
    '所以应先初始化再重放相关历史。include_interaction决定包含或排除当前二值目标。',CODE/'backends.py',API,NNI)
s.table(['接口 / 对象','本轮具体内容','形状 / 格式'],[
    ['set_image(raw)','WT: FLAIR；TC/ET: T1ce','float32 [1,240,240,155]'],
    ['set_target_buffer(out)','存储后端输出的空缓冲区','uint8 [240,240,155]'],
    ['add_initial_seg_interaction','当前 WT / TC / ET 二值 mask','uint8 [240,240,155]'],
    ['add_point_interaction','体素索引 + include=True/False','(i,j,k)，如 (96,142,74)'],
    ['add_bbox_interaction','二维切片框 + 正负性','[[i0,i1],[j0,j1],[k,k+1]]'],
    ['最终保存','合并后的四类标签体积','uint8 [240,240,155] + affine']],
    [3.65,4.35,4.4],row_h=.63,font_size=16)
s.banner('GT、整张错误图和自然语言文本均不传入当前 nnInteractive 分割 API。')

s=new('坐标不会直接变成语言 token，而是栅格化为空间通道','G · 本地 v1.0 权重的 8 通道',
    '本地v1.0权重输入为1个图像通道+7个交互通道。网络通道0是图像；交互索引0对应网络通道1的previous segmentation；'
    '交互索引1/2是框或lasso正/负，索引3/4是正/负点，索引5/6是正/负涂鸦。'
    '点坐标由官方PointInteraction编码为局部空间图；框坐标填入相应空间通道；这些与影像在早期拼接进入卷积。'
    '本项目真实权重探针在同次network pre-hook观察到[1,8,192,192,192]输入，正框121和正点257个非零体素。'
    '探针仅证明组合输入生效，不代表分割质量；不同权重的capability映射不能一概套用此顺序。'
    '源码中CorrectionSession还会构造供通用自定义纠错器使用的21通道中间tensor：4MRI+4可用性+3当前概率+3目标指示+3正点+3负点+1框。'
    '当前NNInteractiveBackend不直接将这个21通道tensor送给官方网络，而从session中另取单MRI、所选二值head和有限提示，经官方API重建这里的8通道输入。',EXP/'verification_paired_prompt_channels_20261105/verification_report.json',API,CODE/'session.py')
items=[('0','原始 MRI',TEAL),('1','当前二值 mask',TEAL),('2 / 3','正框 / 负框',ORANGE),
       ('4 / 5','正点 / 负点',ORANGE),('6 / 7','正 / 负涂鸦',MUTED)]
for i,(idx,body,color) in enumerate(items):
    x=.48+i*2.56
    s.rect(x,1.90,2.30,1.55,LIGHT)
    t(s,x+.15,2.04,2.0,.45,'通道 '+idx,20,color,True)
    t(s,x+.15,2.64,2.0,.45,body,17,INK)
t(s,2.5,3.70,9,.6,'拼接 → [batch=1, channels=8, 192,192,192]',23,NAVY,True)
panel(s,.48,4.55,6.03,1.50,'冻结 ResEnc-L','输出背景 / 目标两类 logits，再更新三维二值缓冲区。',18)
panel(s,6.79,4.55,6.05,1.50,'本次不使用的通道','未给涂鸦时该通道为空；框与 lasso 共用对应通道。',18)
s.banner('同次输入可同时包含点和框；实际 forward 的空间视野由裁块、缩放和细化流程决定。')

s=new('四种“范围”不要混淆：整图、模型 patch、编辑 ROI、提示框','G · 输入视野和允许修改范围',
    '本项目full_image_context=true，传完整单通道体积给官方后端。官方自行裁剪、归一化、AutoZoom和细化，'
    '本地基础网络patch为192³。应用层编辑ROI请求96³，两例均有足够尺寸；根据提示位置移动到有效图内。'
    '二维框是厚度1的标注；单边上限64像素是采样上限，不表示每个框固定64×64，也不是编辑ROI。'
    '8mm是输出候选增量的局部接受半径，不是点击编码半径或网络patch大小；点使用物理球，框使用距二维矩形的物理邻域。'
    '点框联合将二者支持域取并集，仍只能写回编辑ROI。',EXP/'protocol_local_correction_v2.json',CODE/'evaluation.py',CODE/'local_backend.py')
s.table(['范围','当前配置','用途'],[
    ['完整原图','240 × 240 × 155；单 MRI 通道','供官方后端读取影像上下文'],
    ['网络基础 patch','192 × 192 × 192','实际前向的空间输入；可缩放细化'],
    ['本项目编辑 ROI','请求 96 × 96 × 96','只允许在该区域合并候选修改'],
    ['二维提示框','1 层厚；面内边长 ≤64 voxel','有限定位标注，大小随当前错误变化'],
    ['局部接受邻域','点 / 矩形物理距离 ≤8 mm','过滤候选修改，并限制跨区副作用']],
    [2.6,4.4,5.4],row_h=.73,font_size=17)
s.banner('8 mm、96³、64 像素是当前验证候选参数，不是模型自动学出的最优值。')

s=new('一次冻结纠错怎么得到新 mask：模型建议，再按规则写回','G · 无参数更新的推理链',
    'network.eval()与torch.inference_mode()在后端显式启用，参数不更新。官方二值候选与当前目标mask比较，'
    '构造只作用于当前head的delta。局部过滤器include只允许正delta、exclude只允许负delta；'
    '点域仅允许修改与点击处当前预测原子类别一致的体素；框域不应用该类别过滤。'
    '会话仍应用ROI融合权重、层级投影ET⊆TC⊆WT、已确认点击约束。强制保持已知点正确不代表其他未标注体素正确。'
    '过滤和合并不读取GT，也不会用真实Dice决定接受或回滚。可见提升是当前固定权重、MRI、mask和有限提示共同作用的实测结果。',CODE/'backends.py',CODE/'local_backend.py',CODE/'session.py')
s.flow([('准备','当前目标 mask\n原始 MRI + 提示'),('官方后端','冻结权重\n提出二值候选'),('局部保护','8 mm / 方向\n点源类别保护'),('状态更新','ROI 融合 / 层级\n保留已确认点')],width=2.77,gap=.35,h=2.2,y=1.90)
t(s,.64,4.68,12.05,.9,'z(t+1) = 层级与点击约束 [ z(t) + ROI权重 × 允许域 × 有方向的候选增量 ]',22,NAVY,True)
s.banner('“冻结”是权重不变；没有保证全体积 Dice 每轮都增加，NCR 的实际退步已显示这一点。',color=ORANGE)

s=new('自动提示依赖 GT：当前自动化的是评价流程','H · GT 模拟用户的边界',
    '每轮先从当前M(t)与GT构造原子类别FN/FP，模拟器读取GT得到位置、头和正负性，框还读取GT几何与负框纯净性。'
    '模型仅收到原图、当前二值mask、有限坐标和正负性；评分器另用GT计算Dice/FP/FN。'
    '虽然没有密集GT输入分割器，提示中已包含来自GT的信息，故必须称GT-oracle层级转换协议。'
    '这不等同于模型或LLM自主发现错误。无GT部署仍需人工或视觉系统给位置与操作，并且不能直接知道真实Dice。',CODE/'prompt_sampling.py',CODE/'evaluation.py')
panel(s,.48,1.72,5.96,2.0,'橙色：只有模拟器能读 GT','当前 M(t) 对比 GT\n选错误域 → 位置、head、正负、框',20,ORANGE)
panel(s,6.78,1.72,6.06,2.0,'青色：冻结后端的实际输入','MRI + 当前二值 mask\n只接收有限点 / 框及 include / exclude',20)
arrow(s,6.43,2.48,.35)
panel(s,.48,4.17,5.96,1.75,'评分器','用 GT 计算 Dice / FP / FN 与跨类副作用；不决定回滚。',19,ORANGE)
panel(s,6.78,4.17,6.06,1.75,'下一轮','更新 M(t+1) 后再找新错误；无目标错误即停止。',19)
s.banner('GT 不进入分割器，仍不等于实验未使用 GT 信息；oracle 提示是必须披露的条件。',color=ORANGE)

s=new('点怎么自动找：最大三维错误连通域的内部点','H · 完全对应当前采样代码',
    '对于候选原子类别c，FN=(GT=c)&(M!=c)，FP=(M=c)&(GT!=c)。以3D六邻接分别连通域标记，'
    '按体素数选最大错误连通域；joint在ED、ET、NCR的FN/FP中统一比较，专项目标仅比较该类。'
    '体积并列以固定rng reservoir规则采样。对选中域padding1后计算带spacing的欧氏距离变换，'
    '取距域外最远的内部体素，并列时按种子抽一个。种子由全局seed、case_id、target、kind、step的SHA256稳定生成。'
    '因此不是随便点，也不是计算几何质心；质心可能落在错误域外。',CODE/'prompt_sampling.py',CODE/'evaluation.py')
s.flow([('形成错误图','该类 FN / FP\n只在模拟器内部'),('最大连通域','3D 六邻接\n按体素数排序'),('内部最远点','带间距的 EDT\n最大距离体素'),('转为空间动作','按旧类→GT新类\n选择 head 与正负')],width=2.77,gap=.35,h=2.2,y=1.95)
t(s,.65,4.72,12,.95,'并列选择由 seed=20261105 派生；每轮根据当前结果重算。\n不同 kind 的派生种子不同，因此不能假定三组每轮都在同一位置。',20,NAVY,True)
s.banner('有限点坐标、目标头和正负性来自 GT 模拟；整张错误图不会传给 nnInteractive。')

s=new('每轮选一处当前错误：12种类别转换归入六种头与正负组合','H · 层级转换语义 / 完整对应表',
    '原子类别有序编码BG=0、ED=1、NCR=2、ET=3。当前位置old=M(p)，new=GT(p)。'
    '若new>old：positive=true，选HEADS[new-1]；反之negative，选HEADS[new]。'
    '这样将正确类别转换编码为WT/TC/ET的包含或排除动作，再由会话保持层级与点击约束。'
    '例如ED原子FN可能是ET->ED，此时应排除TC，而不是笼统地说所有FN都给正点。'
    '这种协议提供了比无类别二值点更明确的语义信息，但它只对有限点明确GT类，不把GT整块复制到输出。'
    '原来六行相邻转换只是示例，容易被误读为仅有六种错误。本表现完整覆盖4×3=12种有向错误，'
    '按3个head×正负组合归为六行。每轮先选一个当前错误位置，再由该处当前预测与GT类确定其中一种转换；'
    'point_box只新增同头、同正负的一框一点，一次预测触发后得到新mask，再找下一处错误。'
    '例如00022的五轮联合提示是BG→ET、ED→BG、ED→ET、ED→ET、ED→ET，不要求覆盖不同转换。',CODE/'prompt_sampling.py',CODE/'session.py')
s.table(['head','正/负','预测 → GT：完整12种转换','本轮含义'],[
    ['WT','正','BG → ED','加入肿瘤范围'],
    ['TC','正','BG → NCR；ED → NCR','加入核心范围'],
    ['ET','正','BG → ET；ED → ET；NCR → ET','加入增强区域'],
    ['ET','负','ET → NCR','排除增强区域'],
    ['TC','负','NCR → ED；ET → ED','排除核心范围'],
    ['WT','负','ED → BG；NCR → BG；ET → BG','排除肿瘤范围']],
    [1.2,1.2,6.6,3.4],row_h=.65,font_size=17)
s.banner('六行表示六种 head/正负组合；实际有12种错误转换，每轮只针对选中的一处。')

s=new('框怎么画：当前错误切片的外接矩形，扩边后再限幅','H · 不是固定画一个 64×64 框',
    '与点使用同一个选中3D错误和anchor。固定box_axis=2，取anchor所在k切片。'
    '在该切片内进一步要求属于选中错误域且pred==old、GT==new；以二维四邻接取包含anchor的同转换区域。'
    '计算该区域最小外接矩形，面内每边向外扩2个体素，裁到图像边界；若单边超过64，围绕anchor限长。'
    '最终native-array半开区间[start,stop)，slice轴[k,k+1)厚一层。正框只定位，不等价于把框内全部写成正类。'
    '负框额外用GT将矩形收缩至不包含所选head的任何GT阳性像素，仍保留anchor；这额外使用了GT几何信息。',CODE/'prompt_sampling.py')
s.table(['步骤','当前规则','单位 / 细节'],[
    ['选择切片','box_axis=2；k=anchor[2]','原生数组第3轴，不直接等同屏幕坐标'],
    ['确定区域','同 old→new 的2D四邻接区域','只取含 anchor 的区域'],
    ['外接矩形','min/max 后每边加 padding=2','2 voxel；不是 2 mm 的通用定义'],
    ['限幅裁剪','每个面内边长最大 64','是上限；不是固定大小'],
    ['负框保护','收缩至无该 head 的 GT 阳性','额外依赖 GT，仍保留 anchor']],
    [2.1,5.0,5.3],row_h=.72,font_size=17)
s.banner('提示框是二维有限定位信息；既不是整个 GT 错误连通域，也不是三维编辑 ROI。')

s=new('真实负框例子：00020 第一轮，点和框都能追溯','H · GT 几何参与了负框收缩',
    '正式point_box/joint/00020的第一轮：source ED、FP最大3D域2125体素；anchor=(82,142,65)，'
    '该点预测ED而GT为BG，因此WT负提示。EDT最大距离2.8284mm。'
    '该切片同转换区域的扩边框原为i[77,100)、j[124,149)，为避开GT的WT阳性，'
    '收缩到i[82,100)、j[136,144)、k[65,66)，面积18×8=144像素。'
    '黄虚线为扩边后的候选（收缩前），青实线为最终框，白十字为点。'
    '图中的密集错误和GT仅作采样过程解释与回顾性可视化，不传给分割后端。',OUT/'measured_results.json',CODE/'prompt_sampling.py')
s.picture(.45,1.63,12.45,3.74,A/'prompt_00020.png')
t(s,.65,5.46,12,.72,'点 p=(82,142,65)；最终框 [[82,100],[136,144],[65,66]]。\nWT 负提示；最终框 18×8×1；黄色虚线是收缩前，青框是实际输入。',18,NAVY,True)
s.banner('框被 GT 指导收缩，因此它比单个负点包含更多信息；这种 oracle 条件需在汇报中明确。')

s=new('真实正框例子：00022 第一轮，定位漏掉的增强区域','H · 同一错误产生同头、同正负的一框一点',
    '正式point_box/joint/00022第一轮：ET FN最大3D域6034体素；anchor=(96,142,74)，'
    'pred=BG、GT=ET，所以ET正提示；EDT距离3.3166mm。'
    '框为i[84,109)、j[137,156)、k[74,75)，面内25×19=475像素；未触及64上限、无需负框收缩。'
    'point_box使用这一个错误选择结果同时生成一点一框，不是独立找两处位置。'
    '正框只是定位该区域，不会把整个25×19矩形或6034体素GT域当作分割标签输入。',OUT/'measured_results.json',CODE/'prompt_sampling.py')
s.picture(.45,1.63,12.45,3.74,A/'prompt_00022.png')
t(s,.65,5.46,12,.72,'点 p=(96,142,74)；框 [[84,109],[137,156],[74,75]]。\nET 正提示；25×19×1。输入 MRI 本轮选择 T1ce。',19,NAVY,True)
s.banner('全部坐标为当前 NIfTI 原生数组索引；可视化转置只用于显示，不改变模型输入坐标。')

s=new('点框同时提示怎么实现：先写入两个通道，最后触发预测','I · 官方接口的实际调用顺序',
    '每轮设置完整当前影像及输出缓冲区，add_initial_seg_interaction(current_mask,run_prediction=False)先初始化。'
    '随后重放同head有效历史框和已确认点，均False；新框False，新点True。'
    '初始化会清空旧交互，若顺序颠倒将丢失新提示。官方当前实现围绕最后交互定位推理中心，所以新点必须放历史之后。'
    '本轮框和点同anchor、同head、同正负，适合共同处于当前推理视野。一次公共预测触发可能包含AutoZoom/细化的多次网络forward，'
    '不能称底层只做一次前向。',CODE/'backends.py',CODE/'evaluation.py',EXP/'verification_paired_prompt_channels_20261105/verification_report.json',API)
panel(s,.48,1.72,12.36,3.60,'同一轮 point_box：公共 API 调用',
    'set_image(raw_mri)；set_target_buffer(output)\n'
    'add_initial_seg_interaction(current_mask, run_prediction=False)\n'
    '重放当前 head 的历史提示：全部 run_prediction=False\n'
    'add_bbox_interaction(box, include_interaction=positive, run_prediction=False)\n'
    'add_point_interaction(point, include_interaction=positive, run_prediction=True)',17)
t(s,.65,5.58,12,.42,'同一输入张量中：当前 mask 通道 + 点通道 + 框通道 + MRI；预测后更新状态。',18,NAVY,True)
s.banner('每轮 2 次新标注、1 次预测 API 触发；历史重放不重复计费，内部 forward 另论。')

s=new('同标注数再比较：四个标注时，配对并未全面领先','I · joint / 点4轮、框4轮、配对2轮',
    '为消除五轮配对消耗十个标注的明显预算差异，这里直接从逐轮steps提取相同4个新增标注的结果。'
    'point和box取第4轮；point_box取第2轮。全体积指标在每轮steps中都有记录，即使保存NIfTI快照只有0/1/3/5。'
    '计数相同仍不等于信息量或耗时完全相同，尤其框使用GT几何，且不同kind并列采样种子不同。'
    '因此当前比较是系统条件比较，不能单独证明点框通道存在因果协同。',OUT/'measured_results.json',CODE/'evaluation.py')
rows=[]
for r,label in zip(D['equal_four_annotations'],['4点 / 4调用','4框 / 4调用','2框+2点 / 2调用']):
    rows.append([label]+[f"{r['dice'][x]:.2f}" for x in ['WT','TC','ET','ED','NCR']])
s.table(['同为4次标注','WT','TC','ET','ED','NCR'],rows,[3.4,1.8,1.8,1.8,1.8,1.8],row_h=.86,font_size=18)
t(s,.65,5.44,12,.78,'配对在 WT 均值上略高；TC、ET、NCR 并未领先。\n计数可对齐，空间信息量与工具调用次数还需单独报告。',20,NAVY,True)
s.banner('不能只用“配对五轮 ED 更高”就宣布联合提示更高效或更优。',color=ORANGE)

s=new('耗时怎么报：GT 选点、后端推理与标注预算分开','I · joint 五轮 / 两例均值 / 秒',
    '时延来自正式pilot的timing_groups。cumulative_selection_seconds为GT提示生成；'
    'cumulative_inference_seconds包含session.apply_action的后端调用与相关处理，不是仅CUDA神经网络kernel。'
    'cumulative_interaction_seconds包含选点、注册、同步、后端处理及预测标签读取；指标计算、模型加载、文件读取、保存和汇总不在这个累计值中。'
    '两个病例、共享机器、单次运行不能稳定评估性能差异。可把这些数值称开发运行观测，不能称临床人工标注时间。',EXP/'runs/local_v2_pointbox')
rows=[]
for r,label in zip(D['timings'],['5点','5框','5轮点框']):
    rows.append([label,str(int(r['actual_prompts_mean'])),str(int(r['actual_tool_calls_mean'])),
        f"{r['cumulative_selection_seconds_mean']:.2f}",f"{r['cumulative_inference_seconds_mean']:.2f}",
        f"{r['cumulative_interaction_seconds_mean']:.2f}"])
s.table(['条件','标注数','预测调用','GT选提示','后端/处理','轮内累计'],rows,
    [2.1,1.45,1.65,2.3,2.45,2.45],row_h=.90,font_size=18)
t(s,.65,5.55,12,.56,'是程序运行时延；不含人工看图耗时，也不能与 LLM token/API 成本混算。',19,MUTED)
s.banner('若引入视觉大模型，应另外记录看图轮数、token、工具失败、重试和人工接管时间。')

s=new('LLM 可以补什么：当前流程自动执行，但错误位置由 GT 告知','J · 现状、文本 LLM 与视觉 agent',
    '当前正式pilot没有运行Qwen。规则代码已经能自动循环执行，但选错依赖GT，因此没有完成无GT自主纠错。'
    '纯文本LLM可解析“删掉这里的水肿”“改成增强”等意图，映射head、操作和用户已给位置；如果输入点框和动作完全相同，'
    '后端不变，加入文本解析本身不应被当作提升Dice的新分割能力。'
    '能看MRI和叠加mask的视觉大模型才可能替代GT/人工做候选定位、跨切片复查、提示规划与停止。'
    '这属于拟开展路线，不是本次已证明的效果，也不保证超过oracle提示。',CODE/'evaluation.py',AGENT,AGENT_PAPER)
s.table(['能力','当前 GT 规则流程','纯文本 LLM','能看图的视觉 agent'],[
    ['理解自然语言','不需要','可解析意图 / 类别','结合影像理解目标'],
    ['自动找到错误位置','GT 指出错误','仍需人工 / 外部坐标','可根据影像提出候选'],
    ['规划点 / 框与范围','固定采样规则','可组织已有工具动作','可看结果后调整提示'],
    ['判断结果与停止','固定预算 / GT无错','规则或人工反馈','多视图复查 + 停止策略'],
    ['真实 Dice','有 GT 才能计算','无 GT 不能直接知道','无 GT 仍不能直接知道']],
    [2.35,3.2,3.1,3.75],row_h=.72,font_size=17)
s.banner('LLM 的主要新增价值是无 GT 的定位、决策与流程控制；分割边界仍由后端及适配器执行。')

s=new('拟引入的视觉闭环：看图、定位、调用、复查，再决定下一步','J · 不读取 GT 的自动化路线',
    '拟议数据流：以T1ce/FLAIR和当前mask生成带坐标刻度的多切面视图及结构化区域统计，'
    '视觉大模型选择目标head、include/exclude、点和可选二维框，工具校验坐标、ROI和调用预算后交给同一个冻结后端。'
    '输出后重新生成视图和变化体积统计，模型复查跨切片边界、层级冲突和可疑跨类转换，再继续、停止或请人工确认。'
    '必须把屏幕坐标严格映射回native voxel坐标并记录affine，不能把视觉模型的一句方位描述直接当可靠3D定位。'
    '无GT时只能使用可解释代理指标或人工判断；不能用真实Dice作为部署停止条件。',AGENT,AGENT_PAPER,CODE/'schemas.py')
s.flow([('观察','T1ce / FLAIR\n多切面 + mask'),('视觉规划','目标与 include/exclude\n点 / 框坐标与范围'),('工具执行','坐标 / 预算校验\n冻结 nnInteractive'),('复查与停止','看新 mask 与变化\n继续 / 停止 / 人工')],width=2.77,gap=.35,h=2.35,y=1.92)
t(s,.65,4.82,12, .88,'建议动作结构：{ head: ET, operation: include, point: [96,142,74],\nbox: [[84,109],[137,156],[74,75]], reason: “疑似漏分区域” }',18,NAVY,True)
s.banner('上面的动作格式是拟议接口示例；本轮真实坐标来自 GT 模拟，不是视觉 LLM 已经定位。')

s=new('优化优先级：先降低框的副作用，再验证 LLM 的新增价值','J · 可检验的后续实验',
    '第一个优先问题是当前已观测到的NCR下降。可以在train320/val80界限内研究更保守的跨类别更新、'
    '框域的类别保护、支持域组合方式、边界与不确定性提示、半径参数和任务适配纠错器；这些均为待验证方案。'
    '不能用GT在测试时挑选保留哪个候选或回滚哪轮。第二步是完成val80开发评价并固定协议。'
    '将GT-oracle评价、无GT视觉agent、同坐标文本解析明确分开，按相同标注数、工具调用、时延和患者划分比较。'
    '需要训练的纠错器或视觉策略只用train320，val80选方案，最终一次性test100。'
    '官方nnInteractive Agent为2026-10-22预印本及开源原型，支持无额外训练的看图与工具闭环，'
    '其跨任务结果不能直接替代本项目BraTS多类边界的验证。',CODE/'local_backend.py',AGENT,AGENT_PAPER)
s.table(['阶段','具体动作','需要回答的问题'],[
    ['1 保护其他类别','查 NCR→ET；研究框域约束与半径','能否少退步，而非只提高 ET？'],
    ['2 扩大冻结评价','固定配置跑完整 val80，保留难例','两例趋势是否覆盖整个队列？'],
    ['3 文本解析对照','同一组位置 / 动作，对比规则与 LLM','是否只是交互更方便？'],
    ['4 无GT视觉策略','MRI+mask 选点框、复查与停止','能否减少人类定位与纠错工作？'],
    ['5 必要时训练','train320 训练；val80 选择；test100 冻结','领域适配是否改善收益/退步权衡？']],
    [2.15,5.2,5.05],row_h=.72,font_size=17)
s.banner('报告 Dice、改善/退步比例、FP/FN、标注数、工具调用和成本；不把 LLM 接入等同于已证明提升。')

s=new('证据在哪里：实测记录、实现代码和官方接口可逐项追溯','附录 · 当前补充章节的复核入口',
    '结果源为runs/local_v2_pointbox下三个pilot目录的run.json、summary.json、records和predictions；'
    '本补充章节measured_results.json保留来源、身份与提取数值，all_pilot_metrics.csv含全部480条逐例区域预算指标。'
    '图像均从保存的原始MRI、GT和预测读取，未生成合成患者图、未再次推理。'
    '本地API行为以安装的nnInteractive2.6.0/v1.0权重及本项目适配代码为准；官方master可能随时间变化。'
    '外部资料仅支撑通用输入/API能力和后续agent路线，不替代本地实测。PDF是相同布局的栅格预览，未经过Office独立渲染。',
    EXP/'runs/local_v2_pointbox',CODE,NNI,API,PAPER,AGENT,AGENT_PAPER)
s.table(['内容','文件 / 链接'],[
    ['本次结果','runs/local_v2_pointbox/pilot2_{points,boxes,point_box}/'],
    ['数值与验证','interactive_update_20261106/measured_results.json / all_pilot_metrics.csv'],
    ['提示算法','interactive/prompt_sampling.py；evaluation.py'],
    ['后端与合并','interactive/backends.py；local_backend.py；session.py'],
    ['官方 API / 论文','github.com/MIC-DKFZ/nnInteractive；arXiv:2503.08373'],
    ['后续 agent 依据','github.com/MIC-DKFZ/nninteractive-agent；arXiv:2610.31080']],
    [2.45,9.95],row_h=.67,font_size=16)
s.banner('本次只核对并可视化已有结果；没有新训练、GPU 推理或修改原始实验输出。')


def xml_bytes(root):
    return ET.tostring(root,encoding='utf-8',xml_declaration=True)


def validate(parts):
    names=set(parts)
    for name,data in parts.items():
        if name.endswith(('.xml','.rels')): ET.fromstring(data)
        if name.endswith('.rels'):
            ids=[]
            for rel in ET.fromstring(data):
                ids.append(rel.get('Id'))
                if rel.get('TargetMode')=='External':continue
                base='' if name=='_rels/.rels' else str(Path(name).parent.parent)
                target=posixpath.normpath(posixpath.join(base,rel.get('Target'))).lstrip('/')
                assert target in names,(name,target)
            assert len(ids)==len(set(ids)),name
    pres=ET.fromstring(parts['ppt/presentation.xml'])
    sl=pres.find(f'{{{P}}}sldIdLst')
    assert len({x.get('id') for x in sl})==len(sl)
    cts={x.get('PartName') for x in ET.fromstring(parts['[Content_Types].xml'])}
    for name in names:
        if re.fullmatch(r'ppt/(slides/slide|notesSlides/notesSlide)\d+\.xml',name):assert '/'+name in cts
    return len(sl)


def patch_shape_text(data,replacements):
    root=ET.fromstring(data);changes=[]
    for shape in root.findall('.//p:sp',NS):
        body=shape.find('p:txBody',NS)
        if body is None:continue
        old='\n'.join(
            ''.join(t.text or '' for t in p.findall('.//a:t',NS)) for p in body.findall('a:p',NS))
        new=old
        for before,after in replacements.items():new=new.replace(before,after)
        if new==old:continue
        ext=shape.find('p:spPr/a:xfrm/a:ext',NS)
        w,h=int(ext.get('cx'))/EMU,int(ext.get('cy'))/EMU
        rp=body.find('.//a:rPr',NS);size=int(rp.get('sz','1900'))/100
        color_node=rp.find('a:solidFill/a:srgbClr',NS)
        color=color_node.get('val') if color_node is not None else INK
        bold=rp.get('b')=='1'
        while True:
            text=layout.wrapped(new,size,w)
            needed=(len(text.split('\n'))*size*1.15+3)/72
            if needed<=h+.035:break
            size-=.5
            assert size>=13,(old,new,w,h)
        for p in list(body.findall('a:p',NS)):body.remove(p)
        fragment=ET.fromstring(f'<root xmlns:a="{AA}">{paras(text,size,color,bold)}</root>')
        for p in fragment:body.append(p)
        changes.append({'before':old,'after':text,'font_size':size})
    return xml_bytes(root),changes


def merge():
    if not BACKUP.exists():shutil.copy2(TARGET,BACKUP)
    with zipfile.ZipFile(BACKUP) as z:parts={n:z.read(n) for n in z.namelist()}
    assert validate(parts)==43
    original=dict(parts)
    # Remove obsolete statements of no real inference in the older background slides.
    edits={
        1:{'研究汇报 · 2026-11-04':'研究汇报 · 2026-11-06 更新',
           '本地交互 demo\n再决定是否训练纠错器':'两例三组 pilot 已完成\n机制、结果与 LLM 路线'},
        29:{'先做 demo：无需重训最佳 LegacyV2':'冻结后端：两例三组 pilot 已完成',
            '直接读取现有 LegacyV2 预测和同网格 MRI，准备单病例输入。':'读取原 LegacyV2 best-val80 的 mask15，配合同网格原始 MRI。',
            '网页选择 WT/TC/ET、正负点或切片框，输入文字，调用冻结后端。':'点、框、点框联合 × ED/ET/NCR/joint 均完成；本轮未使用 Qwen。',
            '支持原结果对照、继续修改、撤回和导出；明确 ED/NCR 点可分解为两次区域调用。':'独立条件均从相同 M0 开始，冻结权重，保存 0/1/3/5 轮。',
            '实际 Dice 提升需要运行模型后测量；当前已完成接口与数据测试，尚无真实推理成绩。':'两例仅供开发验证；框/配对出现 NCR 退步，结果与机制详见第44页起。'},
        30:{'已有权重与环境：单独环境最稳妥':'实测环境：冻结分割后端已可运行',
            '独立环境 /data02/chujingyi/envs/brats_prompt_demo':'实际环境 /database2/chujingyi_env/nninteractive',
            'PyTorch 2.7.1 / cu118 + nnInteractive 2.6.0 + Transformers 4.51.3':'PyTorch 2.7.1+cu118；nnInteractive 2.6.0；当前 pilot 未加载 Qwen。',
            '执行 demo/setup_environment.sh，再运行 demo.py preflight --require-qwen':'环境已配置；当前运行方式见 interactive_val80_protocol_20261105/。',
            '当前会话 CUDA 不可用；安装脚本与权重核对不等于已运行真实模型。':'真实冻结推理及结果保存已完成；最新实测见第44页起。'},
        31:{'三步启动真实病例交互网页':'网页 demo：与本轮无 LLM 的批量实验分开',
            '① 安装并设置 Python 路径':'① 网页 / Qwen 是另一路线，先按 demo 文档核对环境',
            'bash .../demo/setup_environment.sh；PY=.../envs/brats_prompt_demo/bin/python':'批量 pilot 使用 /database2/chujingyi_env/nninteractive/bin/python。',
            '只有一张可用 GPU 时可指定同一设备，但应先确认显存；不会自动启动训练。':'本轮 pilot 不启动网页或语言模型；这里保留为后续人工交互示例。'},
        34:{'从 FN 选正点\n从 FP 选负点':'按旧类→新类\n选 head 与正负',
            '固定 0 / 1 / 3 / 5 次用户操作预算；没有剩余错误就停止。':'保存 0 / 1 / 3 / 5 轮；点框联合每轮两标注；无目标错误即停。'},
        37:{'第一步：固定 LegacyV2 + Qwen + nnInteractive，测有限点/框实际能否改善。':'第一步已完成：冻结 LegacyV2 + nnInteractive，以 GT 模拟有限点/框。'},
        43:{'已通过 CPU / 语法 / 数据一致性检查；真实交互后的 Dice 改善仍待在可用 GPU 上测量。':'两例三组真实 pilot 已完成；当前结果与机制详解见第44页起，不代表完整 val80。'}
    }
    revised_notes={
        1:'本报告保留四模型test100×15消融与MPSL背景，新增第44—70页的当前实测与机制详解。三种提示模式、两个val80开发病例、四种目标条件均已完成冻结nnInteractive推理。当前批量实验没有Qwen或参数更新；结果包含区域改善与NCR退步，不代表完整val80/test100。',
        29:'实际读取现有LegacyV2Loss300 checkpoint_best的best-val80 mask15，配合同网格原始MRI。点、框、点框联合三组分别从M0出发，评价ED/ET/NCR/joint，总计24条两例轨迹。本轮未运行Qwen。具体输入、GT提示边界、预算和结果见第44页起。',
        30:'当前真实运行环境为/database2/chujingyi_env/nninteractive，nnInteractive2.6.0、PyTorch2.7.1+cu118；本地nnInteractive_v1.0权重已经完成真实推理。原网页/Qwen环境和安装脚本是独立demo路线，不能将其依赖状态等同于当前批量实验。',
        31:'本页保留后续人工网页交互的操作示例，执行前应核对demo/README_DEMO中的环境与Qwen依赖。当前正式pilot仅运行evaluate_regions.py及run_val80_all.sh中的冻结分割后端，既不启动网页，也不调用语言模型。',
        34:'当前正式模拟器为interactive/prompt_sampling.py与evaluation.py。GT用于构造原子类别FN/FP、最大错误连通域、EDT内部点、目标head与正负性，以及二维框几何和负框收缩。原子类别FN不总是正提示，必须由old→new的类别转换选择WT/TC/ET边界。GT密集错误图不进入后端。点/框0/1/3/5计标注，配对0/1/3/5计轮数、对应最多0/2/6/10标注。',
        37:'第一步已完成两例三组冻结推理：ED等区域有收益，框及配对的NCR存在退步。优先检查跨类别副作用，再扩展val80；如果需要训练，用train320训练局部纠错器，val80选择方案，最终固定test100。文本解析和无GT视觉agent属于后续独立对照。',
        43:'完整交付已更新为70页，第44—70页为当前两例pilot实测、输入输出、GT模拟点框、同时提示及LLM路线。PPT正文与流程图为可编辑OOXML；PDF/PNG为相同布局预览，不是Office独立渲染。两个开发病例的结果不能外推为完整val80/test100性能。'
    }
    changes={}
    for i,replacements in edits.items():
        replacements['BraTS2021 · 320 train / 80 val / 100 test · 2026-11-04']='BraTS2021 · 320 train / 80 val / 100 test · 2026-11-06'
        name=f'ppt/slides/slide{i}.xml'
        # Original manual wrapping may introduce newlines inside long sentences.
        root=ET.fromstring(parts[name])
        for shape in root.findall('.//p:sp',NS):
            body=shape.find('p:txBody',NS)
            if body is None:continue
            old='\n'.join(''.join(t.text or '' for t in p.findall('.//a:t',NS)) for p in body.findall('a:p',NS))
            for before,after in list(replacements.items()):
                if old.replace('\n','')==before.replace('\n','') and old!=before:
                    replacements[old]=after
        parts[name],changed=patch_shape_text(parts[name],replacements)
        assert changed,(i,'no replacements matched')
        changes[str(i)]=changed
        note=f'ppt/notesSlides/notesSlide{i}.xml'
        nroot=ET.fromstring(parts[note])
        # Replace obsolete status in speaker notes as well as in visible text.
        body=nroot.find('.//p:sp/p:txBody',NS)
        if body is not None:
            for paragraph in list(body.findall('a:p',NS)):body.remove(paragraph)
            current_notes='2026-11-06更新：'+revised_notes[i]+'\n\n来源：\n'+str(EXP)+'\n'+str(OUT/'measured_results.json')
            fragment=ET.fromstring(f'<root xmlns:a="{AA}">{paras(current_notes,14)}</root>')
            for p in fragment:body.append(p)
            parts[note]=xml_bytes(nroot)
    with zipfile.ZipFile(OUT/(CHAPTER+'.pptx')) as z:added={n:z.read(n) for n in z.namelist()}
    n=validate(added)
    content=ET.fromstring(parts['[Content_Types].xml'])
    presentation=ET.fromstring(parts['ppt/presentation.xml'])
    rels=ET.fromstring(parts['ppt/_rels/presentation.xml.rels'])
    slide_list=presentation.find(f'{{{P}}}sldIdLst')
    max_id=max(int(x.get('id')) for x in slide_list)
    media={name:'ppt/media/update20261106_'+Path(name).name for name in added if name.startswith('ppt/media/')}
    for source,dest in media.items():parts[dest]=added[source]
    for idx in range(1,n+1):
        number=43+idx
        for directory,prefix,mime in [('slides','slide','slide'),('notesSlides','notesSlide','notesSlide')]:
            source=f'ppt/{directory}/{prefix}{idx}.xml'
            dest=f'ppt/{directory}/{prefix}{number}.xml'
            parts[dest]=added[source]
            sr=f'ppt/{directory}/_rels/{prefix}{idx}.xml.rels'
            rr=ET.fromstring(added[sr])
            for rel in rr:
                typ=rel.get('Type')
                if typ==R+'/notesSlide':rel.set('Target',f'../notesSlides/notesSlide{number}.xml')
                elif typ==R+'/slide':rel.set('Target',f'../slides/slide{number}.xml')
                elif typ==R+'/image':
                    old=posixpath.normpath(posixpath.join('ppt',directory,rel.get('Target')))
                    rel.set('Target','../media/'+Path(media[old]).name)
            parts[f'ppt/{directory}/_rels/{prefix}{number}.xml.rels']=xml_bytes(rr)
            ET.SubElement(content,f'{{{CT}}}Override',PartName='/'+dest,
                ContentType=f'application/vnd.openxmlformats-officedocument.presentationml.{mime}+xml')
        rid=f'update20261106_slide{number}'
        ET.SubElement(rels,f'{{{PKG}}}Relationship',Id=rid,Type=R+'/slide',Target=f'slides/slide{number}.xml')
        ET.SubElement(slide_list,f'{{{P}}}sldId',{'id':str(max_id+idx),f'{{{R}}}id':rid})
    parts['[Content_Types].xml']=xml_bytes(content)
    parts['ppt/presentation.xml']=xml_bytes(presentation)
    parts['ppt/_rels/presentation.xml.rels']=xml_bytes(rels)
    app=ET.fromstring(parts['docProps/app.xml'])
    for tag in ('Slides','Notes'):
        node=app.find(f'{{{APP}}}{tag}')
        if node is not None:node.text=str(43+n)
    parts['docProps/app.xml']=xml_bytes(app)
    core=ET.fromstring(parts['docProps/core.xml'])
    dc='http://purl.org/dc/elements/1.1/'
    core.find(f'{{{dc}}}title').text='BraTS多专家消融与交互分割汇报（2026-11-06更新）'
    core.find(f'{{{dc}}}description').text='四模型背景与两例三组冻结nnInteractive实测；输入输出、点框生成、配对提示与LLM路线。'
    parts['docProps/core.xml']=xml_bytes(core)
    assert validate(parts)==43+n
    protected=[name for name in original if re.fullmatch(r'ppt/(slides/slide|notesSlides/notesSlide)\d+\.xml',name)
               and int(re.search(r'(?:slide|notesSlide)(\d+)\.xml',name).group(1)) not in edits]
    assert all(parts[name]==original[name] for name in protected)
    tmp=OUT/'full_deck.tmp.pptx'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in parts.items():z.writestr(name,data)
    with zipfile.ZipFile(tmp) as z:assert validate({n:z.read(n) for n in z.namelist()})==43+n
    shutil.copy2(tmp,FULL)
    shutil.copy2(tmp,TARGET)
    tmp.unlink()
    report={'original_slides':43,'added_slides':n,'total_slides':43+n,
        'modified_background_slides':changes,'original_backup':str(BACKUP),
        'backup_sha256':hashlib.sha256(BACKUP.read_bytes()).hexdigest(),
        'updated_user_file':str(TARGET),'dated_full_copy':str(FULL),
        'updated_sha256':hashlib.sha256(TARGET.read_bytes()).hexdigest(),
        'untouched_original_slide_and_notes_parts_preserved':True,
        'package_xml_and_relationships':'pass','native_editable_text_and_diagrams':True,
        'office_application_rendered':False,'new_gpu_inference':False}
    (OUT/'update_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return parts,report


def render_part(parts,index):
    """Render this project's simple native OOXML shapes for a local preview."""
    root=ET.fromstring(parts[f'ppt/slides/slide{index}.xml'])
    rels={r.get('Id'):r.get('Target') for r in ET.fromstring(parts[f'ppt/slides/_rels/slide{index}.xml.rels'])}
    im=Image.new('RGB',(round(layout.W*layout.DPI),round(layout.H*layout.DPI)),'white')
    draw=ImageDraw.Draw(im)
    for shape in root.find('p:cSld/p:spTree',NS):
        if shape.tag not in (f'{{{P}}}sp',f'{{{P}}}pic'):continue
        transform=shape.find('p:spPr/a:xfrm',NS)
        if transform is None:continue
        off,ext=transform.find('a:off',NS),transform.find('a:ext',NS)
        x,y=int(off.get('x'))/EMU*layout.DPI,int(off.get('y'))/EMU*layout.DPI
        w,h=int(ext.get('cx'))/EMU*layout.DPI,int(ext.get('cy'))/EMU*layout.DPI
        if shape.tag==f'{{{P}}}pic':
            rid=shape.find('p:blipFill/a:blip',NS).get(f'{{{R}}}embed')
            path=posixpath.normpath(posixpath.join('ppt/slides',rels[rid]))
            pic=Image.open(io.BytesIO(parts[path])).convert('RGB').resize((round(w),round(h)),Image.Resampling.LANCZOS)
            im.paste(pic,(round(x),round(y)));continue
        fill=shape.find('p:spPr/a:solidFill/a:srgbClr',NS)
        if fill is not None:draw.rectangle((round(x),round(y),round(x+w),round(y+h)),fill='#'+fill.get('val'))
        body=shape.find('p:txBody',NS)
        if body is None:continue
        yy=y
        for paragraph in body.findall('a:p',NS):
            text=''.join(t.text or '' for t in paragraph.findall('.//a:t',NS))
            rp=paragraph.find('.//a:rPr',NS)
            if rp is None:continue
            size=int(rp.get('sz'))/100
            col=rp.find('a:solidFill/a:srgbClr',NS);color=col.get('val') if col is not None else INK
            xx=x
            for ch in text:
                font=layout.font(size,ord(ch)<0x3000)
                draw.text((round(xx),round(yy+size*layout.DPI/72*.90)),ch,font=font,fill='#'+color,anchor='ls')
                xx+=glyph_width(ch,size)
            yy+=size*layout.DPI/72*1.15
    return im


def full_previews(parts,count):
    dest=OUT/'full_deck_previews';dest.mkdir(exist_ok=True)
    images=[];transcript=['# 完整汇报讲稿（2026-11-06更新）\n\n原43页背景已修订过期状态；第44页起为当前实测与机制详解。PDF/PNG为同布局预览，非Office独立渲染。\n']
    for index in range(1,count+1):
        im=render_part(parts,index);im.save(dest/f'{index:02d}.png')
        if index%20==0:print(f'Previewed {index}/{count} slides',flush=True)
        images.append(im.resize((1600,900),Image.Resampling.LANCZOS))
        root=ET.fromstring(parts[f'ppt/slides/slide{index}.xml'])
        text=[t.text or '' for t in root.findall('.//a:t',NS)]
        note=ET.fromstring(parts[f'ppt/notesSlides/notesSlide{index}.xml'])
        nt=[t.text or '' for t in note.findall('.//a:t',NS)]
        transcript.append(f'\n## {index:02d} '+(text[1] if len(text)>1 else '')+'\n\n'+'\n'.join(nt)+'\n\n可见文字：\n\n'+'\n'.join(text))
    pdf=FULL.with_suffix('.pdf')
    images[0].save(pdf,save_all=True,append_images=images[1:],resolution=120,quality=88)
    for part,start in enumerate(range(0,count,12),1):
        sheet=Image.new('RGB',(1440,1080),(220,226,232))
        for j,im in enumerate(images[start:start+12]):sheet.paste(im.resize((480,270)),((j%3)*480,(j//3)*270))
        sheet.save(OUT/f'full_contact_sheet_{part}.jpg',quality=92)
    (OUT/'完整汇报逐页讲稿_20261106.md').write_text('\n'.join(transcript))
    return str(pdf)


if __name__=='__main__':
    print('Exporting 27 editable supplementary slides',flush=True)
    verification=layout.export(OUT,CHAPTER,'BraTS：nnInteractive实测、输入输出、点框生成与LLM路线',date='2026-11-06')
    print('Merging with backed-up original presentation',flush=True)
    parts,report=merge()
    report['full_pdf_preview']=full_previews(parts,report['total_slides'])
    (OUT/'update_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='modified_background_slides'},ensure_ascii=False,indent=2))
