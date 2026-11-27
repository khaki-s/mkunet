"""Build the Chinese research briefing from measured results and audited sources."""
from pathlib import Path
import json
import csv
from deck_layout import Slide, export, TEAL, NAVY, ORANGE, INK, MUTED, LIGHT

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
A=HERE/'assets'
D=json.loads((ROOT/'analysis/four_model_analysis.json').read_text())
R=json.loads((ROOT/'references/slide_data.json').read_text())
MODELS=['ModDrop','SmallGeneralist','FullSizeGeneralist','SharedJoint']
SHORT=['ModDrop','独立小 Generalist','独立 FullSize','SharedJoint']
PAPER='https://papers.miccai.org/miccai-2025/paper/5230_paper.pdf'
REPO='https://github.com/kmu-ee-ailab/mpsl-vessel-seg'
NNI='https://github.com/MIC-DKFZ/nnInteractive'
DEMO='/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/demo.py'


def metric_rows(group):
    return [[n]+[f"{100*D['models'][m]['groups'][group][r]:.2f}" for r in ['WT','TC','ET','region_macro']] for n,m in zip(SHORT,MODELS)]


def note(text, *sources):
    return text+'\n\n来源：\n'+'\n'.join(sources)


s=Slide('从多专家自动分割到可控交互纠错','研究汇报 · 2026-11-04',note(
    '本报告核对四个模型的真实test100×15结果，解释独立Generalist与SharedJoint的非等价性，复核MPSL的训练/测试GT用途，交付冻结LegacyV2+Qwen+nnInteractive demo。所有交互提升均需真实推理验证，本次CPU测试不是模型质量实验。',str(ROOT)))
s.text(.62,1.80,12,1.25,'先确认已有增益来自哪里，\n再让有限人工提示修正 ED / ET / NCR。',30,NAVY,True)
s.panel(.62,3.53,3.85,1.8,'01 证据','四模型消融\n病例与模态组合对齐',size=19)
s.panel(4.73,3.53,3.85,1.8,'02 方法','MPSL、nnInteractive\n训练与测试输入输出',size=19)
s.panel(8.84,3.53,3.85,1.8,'03 落地','本地交互 demo\n再决定是否训练纠错器',size=19)
s.banner('数据：320 train / 80 val / 100 test；报告以现有 best checkpoint 为准。')

s=Slide('先回答最容易混淆的三个问题','结论先行',note(
    'Qwen2.5-7B-Instruct在当前实现中为纯文本动作解析器，不看MRI。nnInteractive为3D空间提示分割后端，不接收自然语言。测试GT模拟有限提示是一种交互评价协议，不能宣称模型自动发现错误。',NNI,str(ROOT/'references/01_MPSL_LLM_SOURCE_AUDIT.md')))
s.bullets(['nnInteractive 有预训练权重；当前接口接收影像、已有 mask 和空间提示。',
           'Qwen 把文字转为目标与操作；原生 nnInteractive 不直接读取文字 embedding。',
           'GT 可用于模拟用户选点和评分；无 GT 部署需要人工或视觉 agent 提供位置。',
           '先运行冻结模型 demo；不需要先重训 LegacyV2，也不需要先微调 Qwen。'],row=1.10,size=22)

s=Slide('四种结构：网络个数和第五节点不同','A · 已完成的自动分割实验',note(
    '参数量通过实际Dataset137 plans在CPU实例化计数。独立Generalist整网为主干+四单模态专家+Generalist共6分支；SharedJoint为5套分割网络、5个通信节点。',str(ROOT/'analysis/model_metadata.json')))
s.table(['简称','分割网络','第五通信节点','参数 / M'],[
    ['ModDrop','1','无专家节点','30.79'],['独立小 Generalist','6','独立小 UNet','40.59'],
    ['独立 FullSize','6','独立主干规模 UNet','69.45'],['SharedJoint','5','主干本身，共享权重','38.66']],
    [3.00,1.40,5.60,2.40],row_h=.77,font_size=18)
s.banner('“五专家”指五个专家节点；原独立 Generalist 模型另外还有一个 joint 主干。',y=6.35)

s=Slide('比较口径一致，但还不是纯结构单因素消融','A · 公平性核查',note(
    '四模型均训练至epoch299并有Training done。seed0，300×250，batch2，patch[128,160,112]，同split/plans，测试同100病例同15组合，TTA axes012、step.5，checkpoint_best。ModDrop exclusive_loss=false，而三个专家类true。相同随机种子不保证不同结构逐张量初始化/梯度相同。',str(ROOT/'analysis/training_audit.csv'),str(ROOT/'analysis/four_model_analysis.json')))
s.panel(.48,1.65,6.05,3.96,'已核对一致','300 轮 × 250 次迭代\nseed=0，batch=2，相同 plans / split\n同一 test100 × 15 组合\n同样 TTA、步长、best 选择规则',size=20)
s.panel(6.79,1.65,6.05,3.96,'仍需控制的变量','ModDrop 没有 ExclusiveLoss\n三个专家模型启用 ExclusiveLoss\n参数量、辅助监督及共享方式不同\n当前仅有一个训练种子',accent=ORANGE,size=20)
s.banner('可以比较最终系统表现；要证明第五专家的因果贡献，还需损失匹配与四专家对照。')

s=Slide('全模态：SharedJoint 的 ET 并没有变差','A · test100 / mask15 / Dice %',note(
    '每病例等权平均，数值来自per_case_metrics重新汇总。小Generalist的WT/TC最高，SharedJoint ET最高，但差值很小。不能称SharedJoint全面失败。',str(ROOT/'analysis/ablation_summary.csv')))
s.table(['模型','WT','TC','ET','三区域均值'],metric_rows('4mod'),[4.40,2.00,2.00,2.00,2.00],row_h=.79,font_size=19)
s.text(.64,5.92,12.1,.40,'SharedJoint − 小 Generalist：WT −0.296、TC −0.316、ET +0.090 个百分点。',18,TEAL,True)
s.banner('小 Generalist 更适合作为当前稳定起点；不能用单个区域的排序概括全部表现。')

s=Slide('缺失模态：FullSize 的全15均值略高','A · test100 × 15 / Dice %',note(
    '每患者在组内各mask等权，再患者等权；三区域宏平均为WT TC ET等权。15组合不是四种模态数类别等权（数量为4/6/4/1）。FullSize与小Generalist总体均值差0.088pp，其患者bootstrapCI跨0。',str(ROOT/'analysis/ablation_summary.csv'),str(ROOT/'analysis/paired_differences.csv')))
s.table(['模型','WT','TC','ET','三区域均值'],metric_rows('all15'),[4.40,2.00,2.00,2.00,2.00],row_h=.79,font_size=19)
s.text(.64,5.92,12.05,.40,'SharedJoint 仍高于 ModDrop；FullSize 相对小 Generalist 仅高 0.088 个百分点。',18,TEAL,True)
s.banner('目标是缺失模态鲁棒性时，必须同时报告全15及模态数分层结果。')

s=Slide('按模态数和患者配对比较差异','A · 配对统计',note(
    '图左为4/6/4/1种mask各自均值。图右按患者重采样20,000次，先在每患者内平均15mask及3区域，避免把1500个相关观测当独立样本。区间反映病例抽样差异，不覆盖多seed训练不确定性，属于探索性统计。',str(ROOT/'analysis/paired_differences.csv')))
s.picture(.38,1.52,12.58,4.78,A/'cardinality_paired.png')
s.banner('Shared − 小 G：全15均值 −0.272 pp，95% CI [−0.507, −0.056]；并非大幅崩溃。')

s=Slide('ED 与 NCR：交互纠错更直接的目标','A · 原子类别 / 全模态 Dice %',note(
    'Dataset137已转换：0BG/1ED/2NCR/3ET，WT={1,2,3},TC={2,3},ET={3}。NCR=坏死/非增强核心合并标签，不能单独评价纯NET。表为原评价口径；NCR有3GT空病例，各mask有效分母可能变化，CSV附固定97例GT阳性统计。',str(ROOT/'analysis/atomic_region_summary.csv'),'/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/dataset.json'))
rows=[[n]+[f"{100*D['models'][m]['atomic_regions']['4mod'][r]['dice_mean']:.2f}" for r in ['ED','NCR','ET']] for n,m in zip(SHORT,MODELS)]
s.table(['模型','ED 水肿','NCR / NET*','ET'],rows,[4.9,2.5,2.5,2.5],row_h=.77,font_size=18)
s.text(.60,5.72,12.1,.60,'* NCR 是坏死/非增强核心合并标签。空 GT 的误报与有效分母另报，不能静默改评价规则。',17,MUTED)
s.banner('WT 很高仍可能伴随 ED↔NCR↔ET 混淆：应保留“明确改成哪一类”的交互语义。')

s=Slide('独立 Generalist：同看 MRI，不等于同一个函数','A · 结构与监督',note(
    '独立Generalist输入4张已mask的MRI加4张availability广播图，8通道；主干4通道。即使FullSize同规模，参数独立、输入表示及监督路径仍不同。专家经local辅助监督及refined监督，joint有深监督与融合路径。只能提出独立表征互补假设，不能已证明是泛化原因。',str(ROOT/'analysis/01_FOUR_MODEL_RESULTS_AND_INTERPRETATION.md')))
s.panel(.48,1.68,6.05,3.95,'Joint 主干','4 通道已遮蔽 MRI\n独立主干参数 θJ\n主干 deep supervision / 最终融合\n提供完整分割与旁路输出',size=20)
s.panel(6.79,1.68,6.05,3.95,'独立 Generalist','4 MRI + 4 可用性图，共 8 通道\n另一套参数 θG；小型或 FullSize\n专家 local / refined 辅助监督\n在专家通信群体中提供多模态状态',size=20)
s.banner('同样的信息来源，不意味着 G(X, mask; θG) = J(X; θJ)。')

s=Slide('为什么独立分支与共享主干不等价','A · 计算图解释',note(
    '此页先忽略通信修正和router对输入的依赖来说明最简单的非等价。独立G=J只有在输出及参数约束均严格相同时才能作代数替换；共享会将多条梯度路径合并到同参数。启用QKV后还改变发送/接收状态以及残差，非等价更多。',str(ROOT/'analysis/01_FOUR_MODEL_RESULTS_AND_INTERPRETATION.md')))
s.panel(.48,1.65,12.36,1.55,'独立第五分支','z = (1−β) J + β [ wG G + Σ wm Em ]',size=25)
s.panel(.48,3.43,12.36,1.55,'共享第五分支：先看未启通信的形式','z = (1−β+βwJ) J + β Σ wm Em',size=25)
s.text(.67,5.34,11.95,.75,'独立参数被替换为共享参数，表征和梯度都改变。\n启用 QKV 后，消息发送、接收及修正路径也一起改变。',21)
s.banner('SharedJoint 是新的约束与优化问题，不是把同一条公式换一种画法。')

s=Slide('训练后的路由：不能用初始化解释最终结果','A · checkpoint_best / 全模态',note(
    '表中beta来自实际评估路由，w5为Generalist或Joint的组内权重。Joint原始logit的旁路和共享节点基础项可展开，但refinedJoint还含消息残差，不能把系数当完整因果贡献。smallET T1ce=.7602; shared=.3732。',str(ROOT/'analysis/routing_summary.csv')))
routes=list(csv.DictReader((ROOT/'analysis/routing_summary.csv').open()))
rows=[]
for m,n in zip(MODELS[1:],SHORT[1:]):
    sub=[r for r in routes if r['model']==m and r['mask_code']=='15' and r['node'] in ('Generalist','Joint')]
    lookup={r['region']:r for r in sub}
    rows.append([n,' / '.join(f"{float(lookup[r]['beta_mean']):.3f}" for r in ['WT','TC','ET']),
                 ' / '.join(f"{float(lookup[r]['weight_mean']):.3f}" for r in ['WT','TC','ET'])])
s.table(['模型','β：WT / TC / ET','第五节点 w：WT / TC / ET'],rows,[3.9,4.15,4.35],row_h=.87,font_size=18)
s.text(.66,5.32,12,.75,'SharedJoint 的 β 已训练到约 0.85；“初始化时主干占 0.84”不能解释最终表现。\n路由权重是直接混合系数，不是经过验证的因果贡献。',19)
s.banner('保存真实权重和干预结果，比依据结构图推测“专家在帮助谁”更有说服力。')

s=Slide('可以讲的机制：独立表征与共享约束的权衡','A · 证据与假设分开',note(
    '直接证据为模型配置、实际性能和权重。互补误差、共享梯度干扰均为待验证解释，不可编成既定结论。末轮固定验证patch原始融合对通信后融合增益极小：小G WT/TC/ET .0068/.0092/.0171pp；Shared在该patch为0。不是全test通信消融。',str(ROOT/'analysis/01_FOUR_MODEL_RESULTS_AND_INTERPRETATION.md')))
s.bullets(['已观察：独立小 G 在当前预算下兼顾表现与参数量；共享 G 节约约 1.93M 参数。',
           '合理假设：独立 G 可学习不同错误模式；共享会约束这一独立性，并合并优化路径。',
           '还不能证明：差异一定来自“梯度冲突”，或第五专家的作用全由 QKV 通信产生。',
           '下一步验证：损失匹配、四专家对照、可用性输入控制，以及同预算多 seed。'],row=1.10,size=21)

s=Slide('MPSL：点与操作语义驱动的血管纠错','B · MICCAI 2025',note(
    'Multimodal Prompt Sequence Learning for Interactive Segmentation of Vascular Structures. 本页为方法概括，后面详细区分论文与当前代码。不是开放式LLM对话系统，也不是3D多模态脑肿瘤模型。',PAPER,REPO))
s.flow([('当前状态','二维影像 I\n已有血管 mask M'),('用户提示','点 p\n操作文本 t'),('编码与序列','SAM / CLIP式文本\nPSM'),('修正输出','SAM-HQ decoder\n下一轮二值 mask')],width=2.75,gap=.34,h=2.2)
s.text(.66,4.94,12,.95,'操作：变细、变粗、连接、延伸、移除。\nTPP 预测操作类别；它不替用户决定错误点的位置。',22)
s.banner('MPSL 当前论文实现是点＋文本；源码传入 boxes=None。')

s=Slide('MPSL 的数据究竟长什么样','B · 默认二维配置',note(
    '依据cfg.py、dataset/chase.py、function_psm.py和text_encoder.py。TPP默认五类，ARCADE为四类；RGB图像1024、mask256为默认配置。不能直接把3D四通道MRI送进此模型。',REPO+'/blob/main/cfg.py',REPO+'/blob/main/function_psm.py'))
s.table(['输入 / 输出','代表形状','含义'],[
    ['图像 I','[B,3,1024,1024]','二维 RGB 裁块'],['当前 mask M','[B,1,256,256]','上一轮目标 / mask prompt'],
    ['点坐标、正负标签','[B,N,2]、[B,N]','位置与包含 / 排除'],['文本 t / TPP','操作字符串 / [B,5]','五类编辑意图'],
    ['输出 / 训练 GT','[B,1,256,256]','下一轮 logits / 二值监督']],
    [3.1,4.25,5.05],row_h=.73,font_size=17)
s.banner('文本负责操作语义；点负责定位；图像与当前 mask 提供边界和状态。')

s=Slide('阶段1：GT 构造错误，不必人工逐张点击','B · MPSL 训练',note(
    'dataset/chase.py读取Thick/Thin/Branching/disconn*/res_pred等预处理数据，按编辑类别构造错误mask与点。不是每步在线运行nnUNet。论文/README称微调imageencoder+HQ，但当前function.py冻结imageencoder，只明确解冻HQ。标准BCEWithLogits(pos_weight2)监督修正。',REPO+'/blob/main/dataset/chase.py',REPO+'/blob/main/function.py'))
s.flow([('训练图像与 GT','已有真实标签\n预处理错误 mask'),('模拟编辑任务','过厚 / 过薄\n断裂 / 漏支 / 假阳性'),('产生提示','已知操作文本\n对应正点或负点'),('学习修正','输入错误 mask\n输出对齐 GT')],width=2.75,gap=.34,h=2.15)
s.text(.66,4.87,12,.92,'示例：人为把血管变细 → 输入“变粗”与正点 → 用原 GT 监督修复。\n训练文本可由编辑类别生成，不要求人对每张训练图逐轮输入。',21)
s.banner('当前源码冻结 image encoder；与论文/README 的阶段1描述不同，复现时需标明。',color=ORANGE)

s=Slide('阶段2与3：先学操作，再学多轮纠错','B · MPSL 训练',note(
    'TPP代码为类别CE+maskBCE辅助；阶段3图像编码和TPP在no_grad，更新HQ/PSM。num_clicks*2是操作分类与mask解码交替，不是两倍真实点击。当前循环text_list.append注释，仅明确累积点/上一轮mask及当前文本。',REPO+'/blob/main/function_tpp.py',REPO+'/blob/main/function_psm.py'))
s.panel(.48,1.68,6.05,4.3,'阶段2 · TPP','输入：图像、错误 mask、点\n输出：五类操作分数\n监督：操作类别 + GT mask 辅助\n代码损失：CE + BCE\n位置仍来自用户/模拟器',size=20)
s.panel(6.79,1.68,6.05,4.3,'阶段3 · HQ + PSM','输入：图像、当前 mask、累积点\nTPP 提供本轮操作类别\n纠正后重新比较 GT，选下一点\n输出：下一轮 mask\n冻结图像编码器和 TPP',size=20)
s.banner('回灌模型自己的当前结果，训练模型处理上一轮仍未修好的错误。')

s=Slide('有 GT 的测试：模拟用户，不是自动找错','B · 三种场景必须分开',note(
    'MPSL eval.py调用validation_sam，GT用于get_next_click及评分，没有参数更新。当前eval random_click=True在最大FP/FN连通域内随机选点，与论文中心点击说明不同。部署不需要GT，但必须有其他提示来源。',REPO+'/blob/main/eval.py',REPO+'/blob/main/utils.py'))
s.table(['场景','提示由谁给','GT 的用途','更新模型？'],[
    ['训练','训练 GT 模拟','生成提示 + 分割损失','是'],['模拟交互测试','测试 GT 模拟','有限提示 + 指标评分','否'],
    ['真实人工使用','人给点和操作文字','不需要 GT','否'],['自动视觉 agent','视觉模型观察与定位','部署不读取 GT','通常否']],
    [2.8,3.15,4.35,2.1],row_h=.89,font_size=17)
s.banner('无 GT 时仍能输出修正 mask，但不能知道其真实 Dice。')

s=Slide('MPSL 复现前必须处理的源码差异','B · 不是仅下载 SAM 就完成 MPSL',note(
    '审查commit463bff759a8065093317a584d6384d518bef7f39。TextEncoder随机CLIPTextModel(CLIPTextConfig())后冻结，仅tokenizer加载；完整checkpoint如含CLIP可覆盖。--epoch未控制settings.EPOCH=5000循环，scheduler未step。helper只按显式参数修改并保留备份，属于适配fork。',str(ROOT/'references/02_MPSL_SETUP_AND_COMMANDS.md'),str(ROOT/'references/mpsl_source_helper.py')))
s.bullets(['原生代码没有框提示；阶段1图像编码器实际冻结。',
           '默认文本模型构造可能是随机 CLIP；必须核查 checkpoint 是否真正覆盖了权重。',
           'CLI 的 --epoch 未生效，调度器未 step；helper 仅修正 epoch 与 CLIP 加载。',
           'SAM / decoder 初始权重不等于训练好的 TPP + PSM；最终权重可用性需确认。'],row=1.10,size=21)

s=Slide('nnInteractive：有权重的三维交互分割后端','C · 先理解工具本身',note(
    'nnInteractive在nnU-Net体系内实现3D交互分割，具体本地checkpoint架构以plans.json为准。支持单幅3D标量影像与空间交互，输出目标二值mask。不是SAM Transformer，也没有原生文本编码器。',NNI,'https://arxiv.org/abs/2503.08373',str(ROOT/'references/03_NNINTERACTIVE_EXPLAINED.md')))
s.panel(.48,1.67,6.05,4.32,'与 SAM 类似的使用方式','加载已训练好的模型权重\n给图像和点/框等提示\n得到目标的分割结果\n可以在当前结果上继续交互',size=21)
s.panel(6.79,1.67,6.05,4.32,'与你当前 UNet 的区别','nnU-Net ResEnc-L 残差网络\n专门训练空间提示与多轮修正\n已有 mask 可以作为初始交互\n原生接口不接收自然语言文本',size=21)
s.banner('它可作为现成的纠错模型使用；不能把“有预训练权重”直接等同于 LLM。')

s=Slide('本地 nnInteractive：8 通道怎样进入网络','C · 已核对实际 checkpoint',note(
    '本地plans为ResidualEncoderUNet，6scales[32,64,128,256,320,320]，patch192cube。checkpointstem32×8×3×3×3，seghead2×320×1×1×1。legacyinputmapping1image1previous2points2scribbles2bbox/lasso。原文earlyprompting与SAM独立promptencoder不同。',str(ROOT/'references/03_NNINTERACTIVE_EXPLAINED.md'),str(ROOT/'references/nninteractive_facts.json')))
s.panel(.48,1.66,6.05,4.20,'8 个输入通道','1 图像 + 1 历史 mask\n2 正 / 负点空间图\n2 正 / 负涂鸦空间图\n2 正 / 负框或 lasso 图\n提示从第一层卷积就参与计算',size=20)
s.panel(6.79,1.66,6.05,4.20,'3D 残差 UNet','ResEnc-L / 6 个编码尺度\n基础 patch：192 × 192 × 192\n第一层：32 × 8 × 3 × 3 × 3\n输出：背景 / 当前目标 2 logits\n推理软件管理 AutoZoom 与细化',size=20)
s.banner('这里的 8 通道不是四模态 MRI + 文字；是一个影像通道与空间/历史提示。')

s=Slide('nnInteractive 怎样学会多轮修正','C · 作者预训练与本项目使用',note(
    '原论文2.1-2.3:多数据集模拟交互训练，GT生成初始交互并监督，预测后FP/FN产生下一提示。当前项目只加载预训练模型，不复现作者全训练课程。GT不作为部署输入。', 'https://arxiv.org/html/2503.08373v1#S2',str(ROOT/'references/03_NNINTERACTIVE_EXPLAINED.md')))
s.flow([('作者训练数据','3D 图像 + 目标 GT\n多数据集监督'),('模拟提示','GT产生初始点框\n预测后再找FP/FN'),('训练网络','当前mask + 历史提示\n预测并用GT监督'),('本项目使用','加载现成权重\n点击后只运行推理')],width=2.75,gap=.34,h=2.25)
s.text(.66,4.97,12,.82,'点击后得到新结果，不代表模型在当前测试病例上更新了参数。\n第一版 demo 是冻结权重的条件推理；训练本项目纠错器是后续独立实验。',21)
s.banner('训练时 GT 是老师；部署时空间提示来自用户，网络无需 GT。')

s=Slide('nnInteractive 输入输出：MRI 仍然必须提供','C · 当前已下载 v1.0 后端',note(
    'NNInteractiveBackend raw_image=[1,D,H,W]选定一个可用MRI通道；set_image→set_target_buffer→add_initial_seg_interaction(initial,run_prediction=False)→add_point/add_bbox。输出selectedbinarymask，适配器并回三嵌套区域。v1默认bbox3dFalse，2D切片框在一维厚度1。',NNI+'/blob/master/nnInteractive/inference/inference_session.py',str(ROOT/'demo/README_DEMO.md')))
s.flow([('影像','选定一个 MRI 通道\n例如 T1ce'),('当前目标','Legacy 的 ET/TC/WT\n初始二值 mask'),('空间提示','正 / 负点\n二维切片框'),('输出','修正后的三维\n目标二值 mask')],width=2.75,gap=.34,h=2.25)
s.text(.66,4.94,12,.82,'初始 Legacy mask 可以来自四模态；当前 nnInteractive 每次接收一个影像通道。\n编辑 ROI 是允许修改范围，切片框是提示；两者用途不同。',20)
s.banner('仅输入“UNet mask + 一句文字”不满足当前 nnInteractive 的调用接口。')

s=Slide('Qwen 在哪里：文字先变成工具动作','C · 当前 demo 的 LLM 设计',note(
    '本地LocalQwenGenerator使用Qwen2.5-7B-Instruct，AutoModelForCausalLM，无图像输入。LLMController仅允许已注册点/框/ROI ID和合法目标操作，禁止生成代码/坐标。文本不直接输入nnInteractive；MRI与空间交互由适配器传入。',str(ROOT/'demo/README_DEMO.md'),'/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/controller.py'))
s.flow([('用户','“ET 分多了”\n并选择负点 / ROI'),('Qwen','读取文字与对象 ID\n输出结构化 JSON'),('控制器','检查目标与点框\n调用分割工具'),('nnInteractive','MRI + mask + 点框\n输出修正 mask')],width=2.75,gap=.34,h=2.25)
s.text(.66,4.94,12,.85,'LLM 负责“理解意图、组织调用”；分割模型负责“根据图像修边界”。\nQwen 当前不看 MRI，不能单凭一句“这里不对”自动发现空间位置。',21)
s.banner('相同动作 + 相同空间提示 + 相同后端，应产生相同结果；LLM 的增益需单独验证。')

s=Slide('另一条路线：让文本特征真正进入分割网络','C · 后续研究设计',note(
    '当前demo是工具控制。直接文本条件分割需要编码器/投影/融合层与像素监督，MPSL CLIP式文本token或LISA/F-LMM等路线可参考，不能只将Qwen向量拼接到nnInteractive就假设语义对齐。多模态视觉agent能观察图像，需要视觉模型，不等于文本Qwen。',PAPER,'https://github.com/wusize/F-LMM',str(ROOT/'references/01_MPSL_LLM_SOURCE_AUDIT.md')))
s.table(['路线','文字怎样起作用','新增训练需求'],[
    ['当前：工具控制','Qwen → 类别/操作 → 工具 API','第一步可冻结现成模型'],
    ['文本条件纠错','CLIP/LLM embedding → decoder','图像-指令-修正目标配对训练'],
    ['视觉 agent','看 MRI / mask → 点框 / 检查','需视觉定位能力与任务验证']],
    [3.15,5.2,4.05],row_h=.88,font_size=18)
s.text(.67,5.40,12,.80,'对你目前的情况：先证明点/框能稳定修好 ED、ET、NCR，\n再增加文本对边界的调制或视觉 agent 的自主定位。',21)
s.banner('是否“融合 LLM”要按实际信息流描述，不能把 JSON 控制写成特征对齐。')

s=Slide('相关顶会依据：机制接近，但任务不相同','C · 论文阅读',note(
    'SegAgent最接近MLLM操作交互工具；SegLLM是多轮语言与mask上下文；F-LMM是冻结LMM注意力到mask；RaMA是目标域伪标签适配。均不能证明本项目零样本直接提升。',*[x['paper']+'\n'+x['code'] for x in R['references'][:4]]))
s.table(['论文 / 会议','核心机制','与你的设计关系'],[
    ['SegAgent · CVPR 2025','视觉 MLLM 输出点击，调用 SimpleClick','后续“自动观察+工具交互”'],
    ['SegLLM · ICLR 2025','语言、已有 mask、多轮历史联合建模','多轮意图与状态保持'],
    ['F-LMM · CVPR 2025','冻结 LMM + 可训练 mask head / SAM','真正文字-像素连接'],
    ['RaMA · MICCAI 2026','MLLM 审核 + 多 SAM + 伪标签适配','反馈训练，改善以后预测']],
    [3.6,4.65,4.15],row_h=.88,font_size=16)
s.banner('论文和作者代码的完整链接置于讲稿与 references/；不冒充已在 BraTS 复现。')

s=Slide('SegAgent：LLM 真正承担视觉选点的例子','C · CVPR 2025 / 与当前方案的差别',note(
    'SegAgent: Exploring Pixel Understanding Capabilities in MLLMs by Imitating Human Annotator Trajectories. 使用图像和当前mask及任务产生正负点击，交给SimpleClick迭代。作者发布推理/轨迹/权重，训练引导到LLaMA-Factory；不能说提供自包含完整训练脚本。',R['references'][0]['paper'],R['references'][0]['code']))
s.panel(.48,1.68,6.05,4.24,'训练：学习动作','图像、当前 mask、目标描述\n使用有监督数据构造交互轨迹\n学习输出下一步正 / 负点击\n不是只学习两句文字模板\n标注信息用于训练动作策略',size=20)
s.panel(6.79,1.68,6.05,4.24,'测试：视觉模型选位置','输入图像、当前mask与任务\nMLLM 输出空间点击动作\nSimpleClick 产生下一张 mask\n观察新状态再决定下一步\n不需要 test GT 来选择下一点击',size=20)
s.banner('若要让你的 LLM 自动定位 ED/ET/NCR 错误，需要这类视觉能力与相应验证。')

s=Slide('多轮语言模型与反馈训练：两类不同目标','C · SegLLM / F-LMM / RaMA',note(
    '依据作者论文与库。SegLLM是mask-aware多轮grounding；F-LMM冻结LMM训练像素连接模块；RaMA目标域伪标签生成+可靠性适配，与人工即时交互不同。train320已有GT，不能以LLM伪标签替代已有可靠监督。',*[x['paper']+'\n'+x['code'] for x in R['references'][1:4]]))
s.table(['方法','训练输入 / 监督','部署时输入 / 输出'],[
    ['SegLLM','图像 + 多轮文本 + mask 标注','图像/对话/已有mask → 新mask'],
    ['F-LMM','图像 + 文字 + mask，训练连接模块','图像/文字 → mask，点框非必需'],
    ['RaMA','目标域图像 + 审核后的伪标签','适配后的分割网络 → 自动mask']],
    [2.5,4.95,4.95],row_h=.90,font_size=17)
s.text(.66,5.48,12,.69,'你当前优先目标是改善“这个病例”；\n若要以后无人点击也改善，需要把训练反馈用于新模型，并重新独立评价。',20)
s.banner('有多组件不等于必须人工点选；测试输入由模型任务和已训练接口决定。')

s=Slide('新近官方方案：nnInteractive Agent','C · 2026-10-22 预印本',note(
    '官方MIC-DKFZ/nninteractive-agent，可加载已有mask，视觉agent通过MCP看影像并调用nnInteractive工具，迭代检查。此时agent为具视觉与工具调用能力的模型，不等于当前文本Qwen。论文目前按arXiv2026预印本标注。', 'https://arxiv.org/abs/2610.31080','https://github.com/MIC-DKFZ/nninteractive-agent'))
s.flow([('视觉观察','查看切片 / 3D显示\n理解文字目标'),('调用工具','发出点、框等\n空间交互指令'),('得到 mask','nnInteractive\n执行三维分割'),('检查与继续','看新结果\n继续或结束')],width=2.75,gap=.34,h=2.25)
s.text(.66,4.96,12,.84,'这是与你设想最接近的官方工程参考。\n当前应写“2026 预印本”，不能写成已核实的 CVPR / MICCAI 主会论文。',21)
s.banner('建议作为第二阶段研究对象；第一阶段仍由人提供可信的位置与类别。')

s=Slide('先做 demo：无需重训最佳 LegacyV2','D · 本次代码交付',note(
    'demo.py支持preflight prepare serve simulate score。GT-free bundle用现有mask初始化，不能恢复原概率。已有权重目录完整，但当前机器缺依赖且CUDA不可用，因此仅CPU回归与真实输入准备完成；绝不称已获得模型推理提升。',str(ROOT/'demo/README_DEMO.md'),str(ROOT/'demo/verification_demo.json')))
s.bullets(['直接读取现有 LegacyV2 预测和同网格 MRI，准备单病例输入。',
           '网页选择 WT/TC/ET、正负点或切片框，输入文字，调用冻结后端。',
           '支持原结果对照、继续修改、撤回和导出；明确 ED/NCR 点可分解为两次区域调用。',
           '实际 Dice 提升需要运行模型后测量；当前已完成接口与数据测试，尚无真实推理成绩。'],row=1.10,size=21)

s=Slide('已有权重与环境：单独环境最稳妥','D · 安装与预检',note(
    '本机lightmunet为旧torch2.0.1且无transformers/nnInteractive，不宜在原训练环境升级。setup固定torch2.7.1cu118、nnInteractive2.6.0、Transformers4.51.3，需目标GPU驱动支持。demo通过隔离包名加载本地适配代码，避免旧nnunetv2遮盖官方依赖。',str(ROOT/'demo/setup_environment.sh'),str(ROOT/'demo/preflight_current_host.json')))
s.panel(.48,1.67,12.36,1.8,'本地权重已找到','nnInteractive/nnInteractive_v1.0/fold_0/checkpoint_final.pth\nQwen2.5-7B-Instruct/（config、tokenizer、safetensors 分片）',size=19)
s.panel(.48,3.7,12.36,1.85,'独立环境 /data02/chujingyi/envs/brats_prompt_demo','PyTorch 2.7.1 / cu118 + nnInteractive 2.6.0 + Transformers 4.51.3\n执行 demo/setup_environment.sh，再运行 demo.py preflight --require-qwen',size=19)
s.banner('当前会话 CUDA 不可用；安装脚本与权重核对不等于已运行真实模型。',color=ORANGE)

s=Slide('三步启动真实病例交互网页','D · 完整命令见 demo/README_DEMO.md',note(
    '环境设置、CPU/GPU依赖、模型路径、prepare和serve完整可复制命令在README_DEMO。PPT示例在已有conda环境激活后，先export DEMO变量。终端在服务器运行，浏览器用SSH转发访问127.0.0.1:8765。',str(ROOT/'demo/README_DEMO.md')))
s.panel(.48,1.63,12.36,1.25,'① 安装并设置 Python 路径','bash .../demo/setup_environment.sh；PY=.../envs/brats_prompt_demo/bin/python',size=18)
s.panel(.48,3.05,12.36,1.25,'② 检查本地模型','"$PY" "$DEMO" preflight --require-qwen',size=20)
s.panel(.48,4.47,12.36,1.60,'③ 启动已有无 GT 病例包','"$PY" "$DEMO" serve --case .../cases/BraTS2021_00102.npz\n  --controller qwen --device cuda:0 --llm-device cuda:1 --output .../manual_run',size=18)
s.banner('只有一张可用 GPU 时可指定同一设备，但应先确认显存；不会自动启动训练。')

s=Slide('已有输入预览：这是初始预测，不是修正效果','D · BraTS2021_00102',note(
    '此图由真实T1ce和Legacy硬标签生成，不含GT，用于说明demo输入已准备。不是交互输出，也不能作为证明Dice提高的图。NPZ已经逐体素核对初始标签及affine，未存GT。',str(ROOT/'demo/initial_00102_t1ce.png'),str(ROOT/'demo/verification_demo.json')))
if (ROOT/'demo/initial_00102_t1ce.png').exists():s.picture(.55,1.53,12.2,4.75,ROOT/'demo/initial_00102_t1ce.png')
s.banner('无 GT 人工使用：看到哪里需要改 → 选目标与点/框 → 文字下达操作 → 检查结果。')

s=Slide('ED / NCR / ET：正例与负例不是同一信息量','D · 提示的类别语义',note(
    '明确原子类assignment拥有完整三区域约束。当前demo ED通过WT正+TC负，NCR通过TC正+ET负，两次视觉调用；若第二步失败回滚，成功撤回两步。普通负ET仅排除ET不能强制背景。当前尚未训练新的ED/NCR原生解码头。',str(ROOT/'demo/README_DEMO.md'),str(ROOT/'04_RECOMMENDED_ED_ET_NCR_TRAINING.md')))
s.table(['人工明确说','WT / TC / ET','含义'],[
    ['这里是 ED','1 / 0 / 0','保留肿瘤，排除核心与增强'],['这里是 NCR/NET','1 / 1 / 0','属于核心，但不属于增强'],
    ['这里是 ET','1 / 1 / 1','必要时同步纠正父区域'],['这里不是 ET','? / ? / 0','没有指定 ED、NCR 或背景']],
    [3.4,3.0,6.0],row_h=.86,font_size=18)
s.banner('一次明确类别标注可能触发两次工具调用：实验必须同时记录两种预算。')

s=Slide('GT 模拟点击：每轮重新定位当前错误','D · 可复现的交互评价',note(
    '模拟器独立读取GT，根据当前mask选最大FP/FN连通块内部点，后端仅收到有限空间提示。初始旧误差点静态回放与逐轮自适应是不同协议。simulate为单病例探索性pilot；score独立评价，不把GT交给Qwen。',str(ROOT/'demo/README_DEMO.md')))
s.flow([('当前预测 Mt','与 GT 比较\n模拟器可读 GT'),('有限提示 pt','从 FN 选正点\n从 FP 选负点'),('冻结后端','仅图像 / mask /提示\n不接收 GT'),('下一轮 Mt+1','评分、检查退步\n再选下一点')],width=2.75,gap=.34,h=2.25)
s.text(.66,4.98,12,.79,'固定 0 / 1 / 3 / 5 次用户操作预算；没有剩余错误就停止。\n在 test 上这样做是“GT 模拟用户”，不能称“模型无提示自动提升”。',20)
s.banner('GT 不进入分割器 ≠ 评价没有使用 GT 信息：错误位置来自模拟器，必须披露。')

s=Slide('为什么高 Dice 仍值得做局部纠错','E · 已计算的理想空间',note(
    '来自20261030 test100同Legacy best的oracle分析。最差5例完美修ET均值.92003；10例.93310；WTTC掩码完全固定时最优ET.96359。不是实际点击后模型成绩。该病例GT1037 TP16 FN1021，373GTET在predTC外。',str(ROOT.parent/'shared_joint_interaction_ceiling_20261030/02_TEST100_ORACLE_CEILING.md')))
s.table(['ET 条件','test100 平均 Dice','解释'],[
    ['当前真实预测','0.89110','已完成的模型结果'],['仅最差5例 ET 完美修好','0.92003','其余95例原样保留'],
    ['仅最差10例 ET 完美修好','0.93310','其余90例原样保留'],['固定 WT/TC，TC内 ET 完美','0.96359','严格父区域不变的条件上限']],
    [5.1,2.6,4.7],row_h=.85,font_size=18)
s.banner('这些是 GT oracle；不是训练后预期成绩，更不是“点5次就能达到”的保证。',color=ORANGE)

s=Slide('难例说明：ET 常被改判为其他肿瘤类别','E · 00102 回顾性分析',note(
    '图来自既有失败病例分析，使用GT选择局部放大，仅用于事后诊断，不是demo输入。00102 ET Dice.02805，WT内存在大量ET错分NCR/ED。GTET373mm3在predTC之外，如果锁死TC该例ET最多.78072。',str(ROOT.parent/'legacy5_test100_failure_review_20261021/figures/case_00102_zoom.png')))
s.picture(.42,1.55,12.48,4.70,A/'case_00102_zoom.png')
s.banner('针对类间混淆，应给“应改成哪一类”的正确信息；永久锁死 TC 可能限制 ET 修复。')

s=Slide('我的建议：先冻结推理，再训练局部纠错器','E · 针对你当前情况的推进顺序',note(
    '当前高质量Legacy初始分割，先评价已训练nnInteractive能否可靠改善ROI。若不可靠，在train320训练本地纠错器而非同时更新主干和LLM。官方nnInteractive推理包不等于公开了完整可直接复现训练课程，自己的训练须明确标注。',str(ROOT/'04_RECOMMENDED_ED_ET_NCR_TRAINING.md')))
s.bullets(['第一步：固定 LegacyV2 + Qwen + nnInteractive，测有限点/框实际能否改善。',
           '第二步：若领域差异导致修不好，用 train320 的真实错误训练局部纠错器。',
           '第三步：比较点、点+明确类别、点+文本；再考虑文本特征调制或视觉 agent。',
           '主干与语言模型初期都冻结，先把“能可靠修错且少退步”证明清楚。'],row=1.10,size=21)

s=Slide('训练要重点看难例，但不能只看最差区域','E · 采样课程：建议，尚非已验证最优配置',note(
    '50/25/25为本项目建议起始比例，需val80验证，非论文最优。ROI包括上下文/正常边界；不能把精确GT错误区域作为隐藏输入。现有训练CLI尚未实现这套随机1-5/无操作/原子类课程。',str(ROOT/'04_RECOMMENDED_ED_ET_NCR_TRAINING.md')))
s.panel(.48,1.78,3.95,3.84,'50% 明显错误','漏分 / 过分割\nED↔NCR↔ET 混淆\n小区域与完全漏检\n三类均衡抽样',size=21)
s.panel(4.69,1.78,3.95,3.84,'25% 普通病例','较轻边界错误\n常见正常形态\n保留上下文\n贴近实际分布',size=21)
s.panel(8.90,1.78,3.95,3.84,'25% 正确 / 停止','已正确区域\n无需继续修改\n学会保持与停止\n控制交互退步',size=21)
s.banner('只训练最差病例容易过度纠正；修好少数错误与保住多数正确体素同样重要。')

s=Slide('一轮一轮提示：训练时回灌自己的预测','E · 多轮课程',note(
    '建议随机1-5轮，现有train_corrector默认固定roundspercase3，以WTTCET误差点为主，不能把建议冒充已实现。每轮GT生成点并监督，但输入上一轮模型输出而非替换为GT。可detach轮间状态控制显存。真实稀疏反馈只能监督确认位置。',str(ROOT/'04_RECOMMENDED_ED_ET_NCR_TRAINING.md')))
s.flow([('初始 M0','训练MRI → Legacy\n冻结自动分割'),('提示 p1 / 修正','GT模拟有限提示\n纠错器输出 M1'),('提示 p2 / 修正','比较 M1 与 GT\n产生当前剩余错误点'),('停止 / 监督','随机1～5轮\n无错误提前停止')],width=2.75,gap=.34,h=2.25)
s.text(.66,4.96,12,.85,'完整训练 GT：可对所选 ROI 密集监督。\n真实人工稀疏反馈：只监督确认位置；未点击区域不能全部当背景。',21)
s.banner('不能每轮把输入 mask 换成 GT；模型必须学会处理自己上一步留下的错误。')

s=Slide('320 / 80 / 100：训练与评价边界','E · 实验协议',note(
    'GT模拟交互测试是合法评价方式但须明确oracle用户。已查看test误差后方案选择要回到val。train初始pred若来自同训练模型可能过易，可在320内部OOF或明确混入合成错误，不能挪用val/test标签补训。NCR3GTempty保留评价队列，另报有效分母和FPvolume。',str(ROOT/'04_RECOMMENDED_ED_ET_NCR_TRAINING.md')))
s.table(['数据','用途','GT 允许做什么'],[
    ['train320','学习纠错器参数','生成提示 + ROI 分割监督'],['val80','选择模型、ROI、预算','模拟交互 + 选择方案'],
    ['test100','冻结协议后的评价','有限提示模拟 + 独立评分'],['无 GT 新病例','真实人工交互','人给位置/类别；不报告真实 Dice']],
    [2.6,4.1,5.7],row_h=.88,font_size=18)
s.banner('主表评全队列；难例单列。NCR 空 GT 病例另报误报体积及有效分母。')

s=Slide('最小消融：把交互收益与 LLM 收益分开','E · 下一步优先实验',note(
    'I1/I2固定同一动作回放可评价解析一致性；闭环oracle每方法重新选点会产生不同轨迹，适合评价交互系统而非孤立LLM模块。所有报告至少WTTCET ED NCR，FP FN退步耗时。',str(ROOT/'04_RECOMMENDED_ED_ET_NCR_TRAINING.md')))
s.table(['编号','配置','回答的问题'],[
    ['I0','原 LegacyV2，无提示','自动分割起点'],['I1','点/框 + 规则控制 + nnInteractive','空间交互能否可靠修错'],
    ['I2','同样点框 + Qwen + 同一后端','语言解析是否正确、是否退步'],['I3','train320 训练纠错器 + 冻结 Qwen','领域适配是否带来更多提升'],
    ['I4','文本特征或视觉 agent（后续）','学习语义/定位是否值得复杂度']],
    [1.0,6.35,5.05],row_h=.77,font_size=17)
s.banner('每轮报告 Dice、FP/FN、退步率和时延；用户标注数与工具调用数分别记录。')

s=Slide('学习 SAM + CLIP：需要哪些权重与代码','附录 · MPSL 路线的执行边界',note(
    '教程提供官方SAM ViTL权重、openai/clip-vit-base-patch32本地权重、decoder提取与三阶段训练命令。最终TPP/PSM权重未核实发布，必须按作者数据或适配数据训练。自动patch只修CLIP加载与epoch参数，未宣称消除了所有论文/代码差异。',str(ROOT/'references/02_MPSL_SETUP_AND_COMMANDS.md')))
s.bullets(['独立环境安装作者依赖；固定源码 commit，运行 source helper 审查。',
           '准备 SAM ViT-L 权重和完整 CLIP 文本权重；tokenizer 文件不等于文本模型权重。',
           '准备二维训练数据与错误 mask，依次训练 HQ、TPP、PSM；不能直接输入四模态3D。',
           '本次提供安装、下载、审查和三阶段命令；未伪造最终 TPP/PSM checkpoint。'],row=1.10,size=21)

s=Slide('交付文件与当前可验证状态','附录 · 可直接复查',note(
    '主目录README给全部入口。PPT为nativeOOXML可编辑文字和形状，PDF/PNG由相同布局生成不是独立Office导出。当前CUDA及依赖阻塞详见preflight，未真实nnInteractive/Qwen推理或患者训练。',str(ROOT)))
s.bullets(['presentation/：PPTX、PDF、逐页讲稿、预览图及生成脚本。',
           'analysis/：四模型真实数值、原子区域表、配对统计、训练与路由核查。',
           'references/：MPSL与相关论文源码依据、环境和权重命令。',
           'demo/：真实无GT输入包、安装脚本、网页操作和模拟评价命令。'],row=1.02,size=21)
s.banner('已通过 CPU / 语法 / 数据一致性检查；真实交互后的 Dice 改善仍待在可用 GPU 上测量。',color=ORANGE)

if __name__=='__main__':
    result=export(HERE,'BraTS_多专家消融与LLM交互分割汇报_20261104','BraTS 多专家消融与 LLM 交互分割汇报')
    print(json.dumps(result,ensure_ascii=False,indent=2))
