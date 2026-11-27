"""Append an editable 13-slide clarification, preserving all original slide parts.

Run --build-only to preview without touching the original. The default invocation
backs up the original and appends once. An OOXML custom property prevents repeated
invocations from duplicating the chapter. No training or inference is performed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import posixpath
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET

import deck_layout as layout
from deck_layout import Slide, TEAL, NAVY, ORANGE, INK, MUTED, LIGHT

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AUDIT = ROOT.parent / 'interactive_val80_protocol_20261105'
OUT = HERE / 'protocol_update_20261105'
TARGET = HERE / 'BraTS_多专家消融与LLM交互分割汇报_20261104.pptx'
BACKUP = HERE / 'BraTS_多专家消融与LLM交互分割汇报_20261104.before_protocol_20261105.pptx'
CHAPTER = 'BraTS_训练验证与交互预算澄清_20261105'
MARKER = 'BraTSProtocolClarification20261105'
PAPER = 'https://papers.miccai.org/miccai-2025/paper/5230_paper.pdf'
REPO = 'https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/463bff759a8065093317a584d6384d518bef7f39/'
NNI = 'https://arxiv.org/html/2503.08373v1'
LOCAL = '/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PKG = 'http://schemas.openxmlformats.org/package/2006/relationships'
CT = 'http://schemas.openxmlformats.org/package/2006/content-types'
CP = 'http://schemas.openxmlformats.org/officeDocument/2006/custom-properties'
VT = 'http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes'
APP = 'http://schemas.openxmlformats.org/officeDocument/2006/extended-properties'
ET.register_namespace('p', P)
ET.register_namespace('a', 'http://schemas.openxmlformats.org/drawingml/2006/main')
ET.register_namespace('r', R)
ET.register_namespace('vt', VT)


def notes(text, *sources):
    return text + '\n\n来源与复核位置：\n' + '\n'.join(sources)


def slide(title, note, source='本项目协议澄清 · 320 train / 80 val / 100 test · 2026-11-05'):
    return Slide(title, 'F · 补充说明 / 2026-11-05', note, source=source)


def build_chapter(offset=43):
    layout.SLIDES.clear()
    layout.NUMBER_OFFSET = offset

    s = slide('这次 val80 是评价，不是重新训练', notes(
        '先澄清之前沟通中的混淆：本轮实现的是冻结模型的交互可行性评价。prepare_manifest要求病例ID与原始fold0的val集合一致，并未再划分val80。evaluation.py不创建optimizer、不调用backward，也不保存训练checkpoint。session.apply_action使用no_grad，后端使用inference_mode。每轮改变的是当前病例的mask，而非模型参数。下面训练公式只说明训练与推理的区别，不代表本次设计了新的损失。',
        LOCAL+'evaluation_manifest.py', LOCAL+'evaluation.py', LOCAL+'session.py', LOCAL+'backends.py'))
    s.panel(.48,1.68,6.05,3.90,'当前：固定模型，修改病例 mask',
        'pₖ = 模拟器(GT, 当前 Mₖ)\nMₖ₊₁ = Fθ₀(MRI, Mₖ, pₖ)\n\nθ₀ 每轮相同；只保存新的预测。',size=22)
    s.panel(6.79,1.68,6.05,3.90,'真正训练：计算损失，更新参数',
        'Lₖ = 分割损失(预测, GT)\nθ ← θ − η∇θ Lₖ\n\n使用 train320；保存学习到的权重。',accent=ORANGE,size=22)
    s.banner('看到 GT、当前 mask、多轮循环，并不意味着发生了参数训练。')

    s = slide('原来的 320 / 80 / 100 划分保持不变', notes(
        '两条路线都沿用原病例划分。A只加载现成模型：val80用于方案开发和可行性检查，test100在协议固定后评价。B真正训练纠错器：训练病例来自train320，val80不反传而是选择checkpoint和协议，test100最终评价。A是可选的低成本对照，并非必须先完成A才能训练B。Legacy已在train320学习过，训练病例的错误分布不能替代验证队列的可行性结论。这里的80来自用户原有split，不是MPSL规定的样本数。',
        str(ROOT/'references/04_MPSL_与本项目训练评价澄清_20261105.md'), LOCAL+'evaluation_manifest.py'))
    s.table(['路线','train320','val80','test100'],[
        ['A 冻结后端评价','本轮不训练','检查可行性／选协议','固定后评价'],
        ['B 训练交互纠错器','模拟提示＋更新θ','验证／选checkpoint','最终固定评价']],
        [3.15,2.65,3.30,3.30],row_h=1.02,font_size=18)
    s.text(.66,5.05,12.05,.95,'可以直接选择路线 B 学习参数。\n路线 A 是可选对照，不是“先用 val 训练后端”的必要步骤。',23,NAVY,True)
    s.banner('病例身份不变：val80 仍是验证集，不能一边反传、一边称它为未参与训练的验证集。')

    s = slide('MPSL 学的是“点 + 操作语义”的提示序列', notes(
        'MPSL的multimodal指点与文本，不是MRI模态。论文一轮输入为图像I、当前mask M_k、点p_k、文本t_k，输出下一mask。SAM图像/空间提示编码与CLIP文本编码、PSM和SAM-HQ decoder结合。三阶段为编辑能力预训练、TPP操作分类、PSM序列学习与HQ微调。本文的操作是有限编辑类别，不能等同于通用LLM对话。当前项目调用已有nnInteractive，不包含MPSL的TPP/PSM训练。论文与源码参数冻结细节存在差异，保持此前源码核查说明。',
        PAPER+'#page=3', PAPER+'#page=4', REPO+'function_psm.py'))
    s.flow([('输入状态','图像 I\n当前 mask Mₖ'),('一组提示','点 pₖ\n操作文本 tₖ'),
            ('序列模型','累积提示 + PSM\nSAM-HQ 解码'),('下一状态','输出 Mₖ₊₁\n继续下一次提示')],
           y=1.83,width=2.75,gap=.34,h=2.2)
    s.text(.64,4.55,12.05,1.18,'作者训练：编辑能力 → TPP 操作预测 → PSM / HQ 多轮学习。\n当前项目：Legacy 初始分割 → 冻结 nnInteractive → 点／框修正。',22)
    s.banner('借鉴连续交互的评估思想；本轮没有声称复现 MPSL 的训练架构。')

    s = slide('MPSL 的六个数据集怎样划分', notes(
        '数据数量来自正式论文§3.1（PDF第5–6页）。FIREFLY404/45、HRF36/9、CHASE22/6、OCTA3mm140/10/50、OCTA6mm240/10/50、ARCADE1000/200。未单列test不等于不存在任何评价：当前eval.py在FIREFLY/HRF/CHASE上读取val，在ARCADE上读取seg_val，在OCTA上读取test。没有证据表明它把val再切成训练集。这些都是血管数据，与用户BraTS500的320/80/100不同。',
        PAPER+'#page=5', PAPER+'#page=6', REPO+'eval.py#L93'),
        '来源：MPSL，MICCAI 2025，§3.1 / PDF pp.5–6；作者 eval.py')
    s.table(['数据集','train','val','另列 test'],[
        ['FIREFLY','404','45','未单列'],['HRF','36','9','未单列'],['CHASE','22','6','未单列'],
        ['OCTA-3mm','140','10','50'],['OCTA-6mm','240','10','50'],['ARCADE','1000','200','未单列']],
        [4.40,2.60,2.60,2.80],row_h=.61,font_size=18)
    s.banner('论文支持区分训练与评价；不要求把你的 val80 重新切分并训练。')

    s = slide('看调用链：train_sam 与 validation_sam', notes(
        '作者固定commit463bff759a8065093317a584d6384d518bef7f39。train.py86–114行分别创建train与val loader；134/140/147行只把nice_train_loader交给各阶段train_sam，157/177/192行把nice_test_loader交给validation_sam。这个名为test的loader实际多是val。function_psm训练230–240行明确backward和step，验证286行开始，399行no_grad，467行仍用GT取下一点。eval.py虽残留创建Adam对象，实际评价调用链没有step；不能根据对象名称判断发生训练。',
        REPO+'train.py#L86', REPO+'function_psm.py#L230', REPO+'function_psm.py#L286', REPO+'eval.py#L93'))
    s.panel(.48,1.67,6.05,3.95,'训练调用链',
        "split='train' → train_loader\ntrain_sam(...)\nloss.backward()\noptimizer.step()\n参数 θ 发生更新",size=21)
    s.panel(6.79,1.67,6.05,3.95,'验证／评价调用链',
        "split='val' 或 'test' → loader\nvalidation_sam(...)\nnet.eval() + torch.no_grad()\n重新模拟提示、计算指标\n参数 θ 保持固定",size=21)
    s.banner('eval.py 读取 val 文件夹 ≠ 使用 val 训练；关键是是否反传和更新参数。')

    s = slide('GT 的角色：模拟提示与监督要分开', notes(
        '训练时GT既产生模拟提示又监督分割损失；模拟交互评价中GT只产生有限提示并计算指标；真实人工场景不需要GT，由人指定位置及编辑意图。MPSL每轮比较新mask与GT后产生下一点，代码训练和验证均如此，但只有训练分支更新参数。当前nnInteractive接口收到MRI、当前预测和点/框，不收到完整GT或密集错误图。GT提供了错误位置和类别信息，因此是oracle模拟交互评价，不能写成零提示自动识错能力。',
        PAPER+'#page=5', REPO+'function_psm.py#L254', REPO+'function_psm.py#L462', LOCAL+'evaluation.py'))
    s.table(['场景','谁提供提示','GT 用途','参数更新'],[
        ['MPSL / 纠错器训练','训练GT模拟','提示＋损失监督','有'],
        ['当前 val80 评价','验证GT模拟','有限提示＋评分','无'],
        ['固定协议 test100','测试GT模拟','有限提示＋评分','无'],
        ['真实无GT使用','人工点／框','不使用GT','无']],
        [3.30,2.65,4.05,2.40],row_h=.85,font_size=18)
    s.banner('同样都“看到 GT 的错误位置”，仍可分别属于训练和固定模型评价。')

    s = slide('0 / 1 / 3 / 5 是提示预算，不是 epoch', notes(
        '当前轨迹中第2和4次预测也必须完成，只是在预算表中重点保存0、1、3、5。M0为原始自动分割，M1第一次提示后，M3累计3次，M5累计5次。没有错误时停止，将最后结果带入后续预算并报告actual_prompts，不能虚报操作数或用GT选择最优中间结果。MPSL默认num_clicks10，num_clicks*2是交替TPP推断与mask解码，不能当20次点击。0/1/3/5是本项目选择的低预算记录点，不是论文硬性规定。',
        LOCAL+'evaluation.py#L107', REPO+'cfg.py#L93', REPO+'function_psm.py#L391'))
    for i in range(6):
        x=.58+i*2.06
        saved=i in (0,1,3,5)
        s.rect(x,2.03,1.85,1.70,LIGHT)
        s.text(x+.13,2.19,1.59,.58,f'M{i}',29,TEAL if saved else MUTED,True)
        s.text(x+.13,2.97,1.59,.54,'保存并报告' if saved else '继续回灌',16,TEAL if saved else MUTED)
        if i<5:s.text(x+1.86,2.67,.2,.35,'→',15,TEAL,True)
    s.text(.66,4.32,12.05,1.14,'同一个病例、同一套 θ₀；第 2、4 次也实际执行。\n保存的是 M0、M1、M3、M5 的 mask 和指标，不是 4 个训练 checkpoint。',22)
    s.banner('无错误即停止；预算 5 可以对应实际只点击 2 次，必须同时报告。')

    s = slide('joint：三类错误竞争同一份提示预算', notes(
        'joint是提示选择策略：将ED、ET、NCR当前FN/FP连通域列为候选，选择最大错误，发一个新提示，再基于新预测重新竞争。总5次不是每类5次，不保证三类各分到提示。右侧序列只是例子，非预设轨迹。ED-only/ET-only/NCR-only/joint各自从同一个M0重新开始。joint不表示联合训练、不合并三条独立纠错结果，更不是原自动分割实验中的SharedJoint训练类。80例×4条件为320条评价轨迹，与原train320病例集没有关系。',
        LOCAL+'prompt_sampling.py', LOCAL+'evaluation.py'))
    s.panel(.48,1.68,6.05,3.68,'每轮只选一个当前错误',
        '候选：ED / ET / NCR 的 FN、FP\n选当前最大的错误连通域\n提示一次 → 得到新预测\n再比较剩余错误，选择下一次',size=21)
    s.panel(6.79,1.68,6.05,3.68,'一个可能的轨迹（仅举例）',
        '1：ED 相关错误\n2：ET 相关错误\n3：ED 相关错误\n没有规定三类轮流或平均分配。',size=21)
    s.text(.67,5.69,12.0,.48,'80 例 × 4 条件 = 320 条评价轨迹；不是原来的 train320。',23,ORANGE,True)
    s.banner('joint 不是 BraTSAgentSharedJointLegacyV2Loss300；初始模型仍用最佳独立五专家。')

    s = slide('如果要“学习修正”：在 train320 更新参数', notes(
        '当前冻结评价并非训练前必经阶段。如果研究目标是训练可适配BraTS的纠错器，可直接在train320生成当前预测及GT模拟提示，计算损失学习；val80用来选checkpoint和提示策略；test100最终评估。训练初始错误应尽量接近实际推理，可在train320内部生成OOF预测或使用合理扰动；不能为获得未见错误而将val80直接挪作训练却继续当验证。现有train_corrector.py是项目自己的纠错器训练入口，训练集白名单为原train，不能表述为官方nnInteractive全部训练流程的复现。',
        '/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/train_corrector.py',
        str(ROOT/'references/04_MPSL_与本项目训练评价澄清_20261105.md')))
    s.flow([('train320','预测 + GT 模拟提示\n计算损失并更新 θ'),('val80','不反传\n选择模型与协议'),
            ('test100','固定 θ 与提示协议\n只做最终评价')],y=1.95,width=3.85,gap=.37,h=2.35)
    s.text(.67,4.84,12.0,1.02,'已有 train_corrector.py 是自定义纠错器路线；\n不等于官方 nnInteractive 全部数据、课程和训练代码的复现。',22)
    s.banner('冻结评价与训练适配是两条可选研究路线；训练时仍遵守原320/80/100的数据角色。')

    s = slide('哪些有文献支持，哪些是本项目的改编', notes(
        'MPSL支持点+操作文本、多轮错误模拟和在训练阶段学习；其代码boxes=None，不能为本项目框实验背书。nnInteractive支持3D空间提示、现成权重和模拟后续错误提示，其§4.1和§5.2区分不同提示条件。当前0/1/3/5、三类竞争、固定96ROI及沿用val80是本项目协议，不是文献保证最优。nnInteractive训练数据表列BraTS24 1251 MRI；与本地500例是否病例级重叠尚未核实，不能宣称foundation从未见过这些病例。本项目不在val/test更新参数和预训练数据重叠是两个不同层面。',
        PAPER, REPO+'function_psm.py#L399', NNI+'#S2.SS3', NNI+'#S4.SS1', NNI+'#A3'))
    s.table(['依据','支持的机制','不能直接推出'],[
        ['MPSL','点＋文本，连续提示学习','val80可反传；已验证框'],
        ['nnInteractive','3D点／框，模拟交互评价','必须80例；必须先冻结评价'],
        ['本项目协议','0/1/3/5，三类竞争预算','已经训练；保证Dice提升']],
        [2.80,4.70,4.90],row_h=.86,font_size=18)
    s.text(.65,5.43,12.0,.82,'预训练含 BraTS 系列；本地病例重叠未核实。\n可说“本项目未用 val/test 更新参数”，不可直接称严格未见数据的 zero-shot。',18,ORANGE,True)
    s.banner('文献支持方法机制；具体效果、阈值和数据独立性仍须按本项目证据报告。')

    s = slide('环境与权重已配置：无需重复安装', notes(
        '依据WEIGHTS_ENVIRONMENT_CHECK.md以及installed_weights_smoke_report_20261105.json。实际Python为/database2/chujingyi_env/nninteractive/bin/python；安装的nnInteractive2.6.0、官方nnunetv2 2.8.1、torch2.7.1+cu118。使用site-packages而非下载源码或旧训练仓库。真实checkpoint成功加载，合成64cube输入的正点和2D正框各真实forward一次，全部有限；不代表患者效果或完整val80时延。权重模型目录为nnInteractive_v1.0，不是父目录。检查明确eval/inference_mode，无梯度与参数更新。本页更新此前环境尚未配置的历史状态。',
        str(AUDIT/'WEIGHTS_ENVIRONMENT_CHECK.md'),str(AUDIT/'installed_weights_smoke_report_20261105.json')))
    s.text(.64,1.71,12.05,.40,'实际 Python：/database2/chujingyi_env/nninteractive/bin/python',18,TEAL,True)
    s.panel(.48,2.43,6.05,3.40,'已安装、已核实',
        'nnInteractive 2.6.0\n官方 nnunetv2 2.8.1\nPyTorch 2.7.1 + cu118\npip check：无依赖冲突',size=21)
    s.panel(6.79,2.43,6.05,3.40,'真实权重的合成 API 检查',
        'checkpoint 加载通过\n正点 / 二维正框前向通过\n内部 logits 有限，输出为二值 mask\n这不是 val80 的 Dice 实验',size=20)
    s.banner('不需要再 pip install，不需要 Qwen；已有安装与下载源码目录是不同路径。')

    real_root = AUDIT/'verification_real_case_20261105_local_v2'
    s = slide('局部交互修正：两例点提示改善，框仍有退步', notes(
        '这两例为val病例00020与00022的探索性功能验证，不是val80总体结果。原五专家Legacy网络及其参数完全不变，修改的是nnInteractive适配器。首次检查中00020的ED真阳性在第一点从24957降到16019，损失8938，而假阳性仅从4650降到1367，修正3283，表明大范围写回损坏原先正确区域；修正新点最后提交的API顺序后，原接法point5的ED仍只有0.710814。随后局部交互修正保留完整图像上下文，以FLAIR修WT、T1ce修TC/ET，仅在新提示8mm邻域按include/exclude方向写回，点提示还限制为当前同预测类别。这是本项目适配策略，不是某篇论文固定8mm设置的复现。GT只选择有限模拟提示并评分，没有用GT接受或回滚预测，没有参数更新。两例point与box各5次，共20次预测调用（autozoom/refinement可能在内部产生多次网络前向）。点5两例ED/WT改善，00022的ET/TC也改善，但NCR未被直接纠错，不能称NCR纠错已验证。00020的ED点1/3/5分别0.874283、0.871056、0.884130，不保证每轮单调。00022框5虽ED/ET/WT/TC改善，NCR却从0.965231降至0.947439，下降1.7792个百分点，框未通过保护其他区域的质量验收。应先按固定协议做pilot，再完整val80；如要学习参数仍只用train320。',
        str(real_root/'point/records/joint/BraTS2021_00020.json'),
        str(real_root/'point/records/joint/BraTS2021_00022.json'),
        str(real_root/'box/records/joint/BraTS2021_00022.json')),
        '冻结权重 · val 两例探索性检查 · Dice % · 不是 val80 均值')
    s.table(['病例','状态','ED','ET','NCR','WT','TC'],[
        ['00020','原始 / 0点','86.84','94.47','97.19','95.02','97.42'],
        ['00020','局部修正 / 5点','88.41','94.47','97.19','95.83','97.42'],
        ['00022','原始 / 0点','84.86','88.64','96.52','94.32','92.84'],
        ['00022','局部修正 / 5点','85.98','89.81','96.52','95.00','93.58'],
    ],[1.25,2.05,1.82,1.82,1.82,1.82,1.82],row_h=.68,font_size=17)
    s.text(.65,5.32,12.05,.47,'00022 框5：NCR 96.52 → 94.74（−1.78 pp）；不能称已稳定改善。',18,ORANGE,True)
    s.text(.65,5.88,12.05,.43,'适配器：新点最后提交；完整图像上下文＋局部、单方向写回，保护未选区域。',16,TEAL,True)
    s.banner('仅 2 例探索性；原五专家不变，无 GT 接受 / 回滚；局部保护不保证每步单调。')

    s = slide('逐条执行：明确输入、输出与是否训练', notes(
        '主要入口为逐条执行命令_不使用sh_20261105.txt，与原11.txt风格一致，展开Python路径、数据目录、checkpoint、输出与参数。run_val80_all.sh为可选等价总入口，可nohup顺序执行，但不替代逐条说明。原自动模型使用best预测val80只是推理，后续评估保存预算NIfTI/CSV/JSON，而非学习到的新checkpoint。test100应在完整val协议固定后单独运行；不在总val脚本中自动把test纳入调参。新总入口只使用已完成的初始预测，不自动导出或等待；缺文件时停止并明确提示，避免重复启动。',
        str(AUDIT/'逐条执行命令_不使用sh_20261105.txt'),str(AUDIT/'逐条执行教程_20261105.md'),
        str(AUDIT/'run_val80_all.sh'),str(AUDIT/'WEIGHTS_ENVIRONMENT_CHECK.md')))
    s.table(['步骤','输入 → 输出','训练？'],[
        ['使用已完成初始预测','既有 Legacy best mask → 交互评价起点','否'],
        ['点／框闭环评价','MRI＋当前mask＋有限提示 → 修正mask','否'],
        ['结果汇总','各预算预测＋GT → Dice／退步率／耗时','否']],
        [3.10,7.50,1.80],row_h=.84,font_size=18)
    s.text(.65,5.32,12.05,.83,'主入口：逐条执行命令_不使用sh_20261105.txt\n可选：bash run_val80_all.sh --pilot-only（先小样本，可先阅读再执行）',18,TEAL,True)
    s.banner('当前输出是新 mask、指标和提示记录；不是在 val80 训练出来的新模型权重。')
    installed = '/database2/chujingyi_env/nninteractive/lib/python3.11/site-packages/nnInteractive/inference/inference_session.py'
    s = slide('点与框可同时编码，但模型每次读取局部视野', notes(
        '已核对本地安装nnInteractive 2.6.0的inference_session.py。_legacy_default_capability的channel_mapping对应官方v1权重的7个interaction通道，prev_seg为0亦即-7，bbox2d/lasso为1、2即-6、-5，points为3、4即-4、-3，scribble为5、6即-2、-1。表中的正、负是include_interaction=True/False的二值目标语义，不是ED/ET/NCR通道。网络输入为1个MRI通道加7个interaction通道；没有text通道。add_initial_seg_interaction默认run_prediction=False，并调用reset_interactions清空此前历史，因此不能在加点后再随意加入initial。add_point_interaction、add_bbox_interaction、add_scribble_interaction和add_lasso_interaction默认True。_predict遇到多个new centers只选择最后一个center用于本次局部预测，但没有删除其他提示已经写入的通道；_build_network_input读取此局部crop内各通道并拼接MRI，所以不能保证全体积所有历史提示同时进入同一网络patch。历史强度还可能衰减。当前本地适配器每轮以当前二值头的mask重建initial，再重放同一头历史点，局部适配器启用历史框；不同二值头的提示不会混成同一目标。本轮新提示最后提交。我们使用公开add方法，不直接调用私有_predict。',
        installed+':230 _legacy_default_capability', installed+':1350 add_bbox_interaction', installed+':1430 add_point_interaction',
        installed+':1536 add_scribble_interaction', installed+':1553 add_lasso_interaction', installed+':1565 add_initial_seg_interaction',
        installed+':1667 _predict / :1787 _build_network_input', LOCAL+'backends.py'),
        '源码核对：已安装 nnInteractive 2.6.0 / 官方 v1 权重；不是其他 checkpoint 的通用通道承诺')
    s.table(['interaction 索引','保存内容','作用'],[
        ['0 / −7','初始／当前二值 mask','上一轮分割状态'],
        ['1 / −6','正框 / 正 lasso','包含该目标'],
        ['2 / −5','负框 / 负 lasso','排除该目标'],
        ['3 / −4','正点','包含该目标'],
        ['4 / −3','负点','排除该目标'],
        ['5 / −2','正 scribble','包含该目标'],
        ['6 / −1','负 scribble','排除该目标'],
    ],[3.10,4.65,4.65],row_h=.48,font_size=16)
    s.text(.65,5.71,12.05,.46,'网络输入：1 MRI ＋ 7 提示通道；点、框可共存，text 不在这些通道中。',18,TEAL,True)
    s.banner('最后一个新提示决定本次预测中心；历史通道仍在，但只读取当前 crop 内的内容。')

    s = slide('5点、5框与“点＋框5轮”是三个独立实验', notes(
        '原point与box各自从相同M0重置，分别最多5个点或5个框，不是同一轨迹先5点后5框。joint只表示ED/ET/NCR错误共享本实验预算，不代表点框混合。新增point_box同样从M0独立开始，每轮根据最新预测选同一错误，提供一个框和一个点。预算0/1/3/5计轮，对应0/2/6/10个人工标注，上限5点5框；如果无错误提前停止，实际数量更少。每轮适配器顺序为当前mask(initial=False且reset)、同头历史提示False、本轮框False、本轮点True，最后一次公开API调用触发一次预测调用。不是一次交10个，也不是默认每次add都True；一次预测调用内部可因autozoom/refinement执行多次网络前向。官方源码对多个中心同次入队有警告，选择最后point作为中心是本项目控制策略，不是官方推荐最优策略。point_box的信息量和操作成本高于同轮数point，应独立报告轮数、点数、框数、时延，不能称等信息量消融；先检查可见性和pilot效果。',
        LOCAL+'evaluation.py', LOCAL+'prompt_sampling.py', LOCAL+'backends.py', installed+':1698 多中心提示警告'))
    s.table(['独立轨迹','预算 5 的最大标注','每轮新输入','从哪里开始'],[
        ['point','5 点 / 0 框','1 点','相同 M₀'],
        ['box','0 点 / 5 框','1 框','相同 M₀'],
        ['point_box','5 点 / 5 框','同一错误的框＋点','相同 M₀'],
    ],[2.45,3.35,4.15,2.45],row_h=.69,font_size=18)
    s.text(.65,4.75,12.05,1.30,'每轮：当前 mask → 重放同头历史(False) → 新框(False) → 新点(True)\npoint_box 的 0 / 1 / 3 / 5 轮 = 最多 0 / 2 / 6 / 10 个标注。\njoint = 类别共享预算；每轮按新预测重新选错，无错即停止。',18,NAVY,True)
    s.banner('点框联合每轮一次预测调用，不承诺一次底层 forward；分别报告标注数、信息量与耗时。')
    return layout.export(OUT, CHAPTER, 'BraTS：训练、验证与交互预算澄清（补充章节）', date='2026-11-05')


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    return sha_bytes(Path(path).read_bytes())


def xml_bytes(root):
    return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def get_marker(parts):
    if 'docProps/custom.xml' not in parts:
        return None
    for prop in ET.fromstring(parts['docProps/custom.xml']):
        if prop.get('name') == MARKER:
            return json.loads(next(iter(prop)).text)
    return None


def validate_package(parts):
    names = set(parts)
    for name, data in parts.items():
        if name.endswith(('.xml', '.rels')):
            ET.fromstring(data)
        if not name.endswith('.rels'):
            continue
        relationships = ET.fromstring(data)
        ids = [rel.get('Id') for rel in relationships]
        assert len(ids) == len(set(ids)), ('duplicate relationship IDs', name)
        for rel in relationships:
            if rel.get('TargetMode') == 'External':
                continue
            base = '' if name == '_rels/.rels' else str(Path(name).parent.parent)
            target = posixpath.normpath(posixpath.join(base, rel.attrib['Target'])).lstrip('/')
            assert target in names, (name, target)
    pres = ET.fromstring(parts['ppt/presentation.xml'])
    slide_ids = pres.find(f'{{{P}}}sldIdLst')
    ids = [node.attrib['id'] for node in slide_ids]
    assert len(ids) == len(set(ids)), 'duplicate presentation slide ID'
    rels = {r.attrib['Id']: r for r in ET.fromstring(parts['ppt/_rels/presentation.xml.rels'])}
    for node in slide_ids:
        rel = rels[node.attrib[f'{{{R}}}id']]
        assert rel.get('Type') == R + '/slide'
    content_types = ET.fromstring(parts['[Content_Types].xml'])
    overrides = {node.get('PartName') for node in content_types if node.tag == f'{{{CT}}}Override'}
    for name in names:
        if re.fullmatch(r'ppt/(slides/slide|notesSlides/notesSlide)\d+\.xml', name):
            assert '/' + name in overrides, ('missing content type', name)
    return len(slide_ids)


def refresh_existing(original_bytes, original, infos, marker):
    """Replace only our appended slide/notes XML; never rebuild original slides."""
    with zipfile.ZipFile(OUT / (CHAPTER + '.pptx')) as archive:
        generated = {name: archive.read(name) for name in archive.namelist()}
    new_count = validate_package(generated)
    old_count = marker['appended_slides']
    assert new_count >= old_count
    assert not any(name.startswith('ppt/media/') for name in generated), 'Review image remapping before refresh'
    merged = dict(original)
    replaced = []
    content = ET.fromstring(merged['[Content_Types].xml'])
    presentation = ET.fromstring(merged['ppt/presentation.xml'])
    presentation_rels = ET.fromstring(merged['ppt/_rels/presentation.xml.rels'])
    slide_list = presentation.find(f'{{{P}}}sldIdLst')
    max_id = max(int(e.get('id')) for e in slide_list)
    for index in range(1, new_count + 1):
        number = marker['original_slides'] + index
        for kind, prefix in (('slides','slide'),('notesSlides','notesSlide')):
            source = f'ppt/{kind}/{prefix}{index}.xml'
            target = f'ppt/{kind}/{prefix}{number}.xml'
            merged[target] = generated[source]
            replaced.append(target)
            if index > old_count:
                assert target not in original
                rel_name = f'ppt/{kind}/_rels/{prefix}{index}.xml.rels'
                rels = ET.fromstring(generated[rel_name])
                for rel in rels:
                    typ = rel.get('Type')
                    if typ == R + '/notesSlide': rel.set('Target', f'../notesSlides/notesSlide{number}.xml')
                    elif typ == R + '/slide': rel.set('Target', f'../slides/slide{number}.xml')
                    elif typ == R + '/slideLayout': rel.set('Target', '../slideLayouts/slideLayout1.xml')
                    elif typ == R + '/notesMaster': rel.set('Target', '../notesMasters/notesMaster1.xml')
                merged[f'ppt/{kind}/_rels/{prefix}{number}.xml.rels'] = xml_bytes(rels)
                mime = ('application/vnd.openxmlformats-officedocument.presentationml.slide+xml'
                        if kind == 'slides' else 'application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml')
                ET.SubElement(content, f'{{{CT}}}Override', PartName='/' + target, ContentType=mime)
        if index > old_count:
            rid = f'protocol20261105_slide{number}'
            assert not any(rel.get('Id') == rid for rel in presentation_rels)
            ET.SubElement(presentation_rels, f'{{{PKG}}}Relationship', Id=rid, Type=R + '/slide', Target=f'slides/slide{number}.xml')
            ET.SubElement(slide_list, f'{{{P}}}sldId', {'id': str(max_id + index - old_count), f'{{{R}}}id': rid})
    metadata = {'[Content_Types].xml', 'ppt/presentation.xml', 'ppt/_rels/presentation.xml.rels', 'docProps/app.xml', 'docProps/custom.xml'}
    if new_count != old_count:
        merged['[Content_Types].xml'] = xml_bytes(content)
        merged['ppt/presentation.xml'] = xml_bytes(presentation)
        merged['ppt/_rels/presentation.xml.rels'] = xml_bytes(presentation_rels)
        app = ET.fromstring(merged['docProps/app.xml'])
        for tag in ('Slides', 'Notes'):
            element = app.find(f'{{{APP}}}{tag}')
            if element is not None: element.text = str(int(element.text) + new_count - old_count)
        merged['docProps/app.xml'] = xml_bytes(app)
        marker = dict(marker, appended_slides=new_count)
        custom = ET.fromstring(merged['docProps/custom.xml'])
        for prop in custom:
            if prop.get('name') == MARKER: next(iter(prop)).text = json.dumps(marker, ensure_ascii=False)
        merged['docProps/custom.xml'] = xml_bytes(custom)
    assert all(merged[name] == data for name,data in original.items() if name not in replaced and name not in metadata)
    total_count = marker['original_slides'] + new_count
    assert validate_package(merged) == total_count
    with zipfile.ZipFile(BACKUP) as archive:
        backup = {name: archive.read(name) for name in archive.namelist()}
    protected = {name: sha_bytes(data) for name,data in backup.items()
                 if name not in {'[Content_Types].xml','ppt/presentation.xml','ppt/_rels/presentation.xml.rels',
                                 'docProps/app.xml','docProps/custom.xml','_rels/.rels'}}
    assert all(sha_bytes(merged[name]) == value for name,value in protected.items())
    temporary = TARGET.with_suffix('.protocol_refresh.tmp.pptx')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,data in merged.items():
            archive.writestr(infos[name] if name in infos else name, data)
    with zipfile.ZipFile(temporary) as archive:
        saved = {name: archive.read(name) for name in archive.namelist()}
    assert validate_package(saved) == total_count
    assert all(sha_bytes(saved[name]) == value for name,value in protected.items())
    assert TARGET.read_bytes() == original_bytes, 'PPT changed during refresh'
    temporary.replace(TARGET)
    report = json.loads((OUT/'append_verification.json').read_text())
    report.update(status='refreshed_appended_slides_only', updated_sha256=sha_file(TARGET),
                  appended_slides=new_count, total_slides=total_count, marker=marker,
                  refreshed_parts=replaced, original_slide_and_notes_bytes_preserved=True,
                  all_original_nonmetadata_parts_preserved=True)
    (OUT/'append_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='protected_part_sha256'},ensure_ascii=False,indent=2))
    return report


def append_once(refresh=False):
    original_bytes = TARGET.read_bytes()
    with zipfile.ZipFile(TARGET) as archive:
        original = {info.filename: archive.read(info.filename) for info in archive.infolist()}
        infos = {info.filename: info for info in archive.infolist()}
    already = get_marker(original)
    if already:
        if refresh:
            return refresh_existing(original_bytes, original, infos, already)
        count = validate_package(original)
        assert count >= already['original_slides'] + already['appended_slides']
        result = {'status': 'already_appended_no_changes', 'slides': count,
                  'target_sha256': sha_bytes(original_bytes), 'marker': already}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    original_count = validate_package(original)
    if original_count != 43:
        raise ValueError(f'Expected 43 original slides; got {original_count}. Review before appending.')
    if BACKUP.exists() and BACKUP.read_bytes() != original_bytes:
        raise FileExistsError('A different backup already exists. Do not overwrite original history.')
    if not BACKUP.exists():
        shutil.copy2(TARGET, BACKUP)
    assert BACKUP.read_bytes() == original_bytes
    with zipfile.ZipFile(OUT / (CHAPTER + '.pptx')) as archive:
        generated = {name: archive.read(name) for name in archive.namelist()}
    chapter_count = validate_package(generated)
    assert chapter_count == 15
    merged = dict(original)
    content = ET.fromstring(merged['[Content_Types].xml'])
    presentation = ET.fromstring(merged['ppt/presentation.xml'])
    presentation_rels = ET.fromstring(merged['ppt/_rels/presentation.xml.rels'])
    slide_list = presentation.find(f'{{{P}}}sldIdLst')
    max_id = max(int(e.get('id')) for e in slide_list)
    existing_rel_ids = {rel.get('Id') for rel in presentation_rels}
    for index in range(1, chapter_count + 1):
        number = original_count + index
        for kind, prefix in (('slides', 'slide'), ('notesSlides', 'notesSlide')):
            source = f'ppt/{kind}/{prefix}{index}.xml'
            destination = f'ppt/{kind}/{prefix}{number}.xml'
            assert destination not in merged
            merged[destination] = generated[source]
            rel_name = f'ppt/{kind}/_rels/{prefix}{index}.xml.rels'
            rels = ET.fromstring(generated[rel_name])
            for rel in rels:
                typ = rel.get('Type')
                if typ == R + '/notesSlide':
                    rel.set('Target', f'../notesSlides/notesSlide{number}.xml')
                elif typ == R + '/slide':
                    rel.set('Target', f'../slides/slide{number}.xml')
                elif typ == R + '/image':
                    old_target = posixpath.normpath(posixpath.join(f'ppt/{kind}', rel.get('Target')))
                    new_target = 'ppt/media/protocol20261105_' + Path(old_target).name
                    assert new_target not in merged
                    merged[new_target] = generated[old_target]
                    rel.set('Target', '../media/' + Path(new_target).name)
                elif typ == R + '/slideLayout':
                    rel.set('Target', '../slideLayouts/slideLayout1.xml')
                elif typ == R + '/notesMaster':
                    rel.set('Target', '../notesMasters/notesMaster1.xml')
            merged[f'ppt/{kind}/_rels/{prefix}{number}.xml.rels'] = xml_bytes(rels)
            mime = ('application/vnd.openxmlformats-officedocument.presentationml.slide+xml'
                    if kind == 'slides' else 'application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml')
            ET.SubElement(content, f'{{{CT}}}Override', PartName='/' + destination, ContentType=mime)
        rid = f'protocol20261105_slide{number}'
        assert rid not in existing_rel_ids
        ET.SubElement(presentation_rels, f'{{{PKG}}}Relationship', Id=rid, Type=R + '/slide',
                      Target=f'slides/slide{number}.xml')
        ET.SubElement(slide_list, f'{{{P}}}sldId', {'id': str(max_id + index), f'{{{R}}}id': rid})
    merged['ppt/presentation.xml'] = xml_bytes(presentation)
    merged['ppt/_rels/presentation.xml.rels'] = xml_bytes(presentation_rels)
    app = ET.fromstring(merged['docProps/app.xml'])
    for tag in ('Slides', 'Notes'):
        element = app.find(f'{{{APP}}}{tag}')
        if element is not None:
            element.text = str(int(element.text) + chapter_count)
    merged['docProps/app.xml'] = xml_bytes(app)
    custom = ET.fromstring(merged['docProps/custom.xml']) if 'docProps/custom.xml' in merged else ET.Element(f'{{{CP}}}Properties')
    marker = {'date': '2026-11-05', 'original_slides': original_count,
              'appended_slides': chapter_count, 'original_sha256': sha_bytes(original_bytes),
              'backup': str(BACKUP)}
    prop = ET.SubElement(custom, f'{{{CP}}}property', {
        'fmtid': '{D5CDD505-2E9C-101B-9397-08002B2CF9AE}',
        'pid': str(max([int(p.get('pid', 1)) for p in custom] + [1]) + 1), 'name': MARKER})
    ET.SubElement(prop, f'{{{VT}}}lpwstr').text = json.dumps(marker, ensure_ascii=False)
    if 'docProps/custom.xml' not in merged:
        root_rels = ET.fromstring(merged['_rels/.rels'])
        ET.SubElement(root_rels, f'{{{PKG}}}Relationship', Id='protocolUpdateCustomProps',
                      Type=R + '/custom-properties', Target='docProps/custom.xml')
        merged['_rels/.rels'] = xml_bytes(root_rels)
        ET.SubElement(content, f'{{{CT}}}Override', PartName='/docProps/custom.xml',
                      ContentType='application/vnd.openxmlformats-officedocument.custom-properties+xml')
    merged['docProps/custom.xml'] = xml_bytes(custom)
    merged['[Content_Types].xml'] = xml_bytes(content)
    allowed_changes = {'[Content_Types].xml', 'ppt/presentation.xml', 'ppt/_rels/presentation.xml.rels',
                       'docProps/app.xml', 'docProps/custom.xml', '_rels/.rels'}
    protected = {name: sha_bytes(data) for name, data in original.items() if name not in allowed_changes}
    assert all(merged[name] == original[name] for name in protected)
    assert validate_package(merged) == original_count + chapter_count
    temporary = TARGET.with_suffix('.protocol_20261105.tmp.pptx')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in merged.items():
            archive.writestr(infos[name] if name in infos else name, data)
    with zipfile.ZipFile(temporary) as archive:
        saved = {name: archive.read(name) for name in archive.namelist()}
    assert validate_package(saved) == original_count + chapter_count
    assert all(sha_bytes(saved[name]) == value for name, value in protected.items())
    assert TARGET.read_bytes() == original_bytes, 'Original PPT changed while building; refusing replacement'
    temporary.replace(TARGET)
    report = {'status': 'appended', 'target': str(TARGET), 'backup': str(BACKUP),
              'original_sha256': sha_bytes(original_bytes), 'updated_sha256': sha_file(TARGET),
              'original_slides': original_count, 'appended_slides': chapter_count, 'total_slides': original_count + chapter_count,
              'original_slide_and_notes_bytes_preserved': True,
              'all_original_nonmetadata_parts_preserved': True,
              'protected_part_sha256': protected,
              'xml_parse': 'pass', 'relationships': 'pass', 'content_types': 'pass',
              'text_bounds': 'pass', 'reuse_original_layout_and_theme': True,
              'chapter_pdf': str(OUT / (CHAPTER + '.pdf')),
              'preview_note': 'Same-layout PNG/PDF previews, not independent Office rendering',
              'original_pdf_updated': False, 'marker': marker}
    (OUT / 'append_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k != 'protected_part_sha256'}, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-only', action='store_true')
    parser.add_argument('--refresh-update', action='store_true', help='Refresh only the previously appended chapter')
    args = parser.parse_args()
    if not args.build_only:
        with zipfile.ZipFile(TARGET) as archive:
            marker = get_marker({name: archive.read(name) for name in archive.namelist()})
        if marker and not args.refresh_update:
            append_once()
            return
    build_chapter()
    if not args.build_only:
        append_once(refresh=args.refresh_update)


if __name__ == '__main__':
    main()
