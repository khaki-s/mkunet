# -*- coding: utf-8 -*-
"""Insert the six principle pages after the cover of the SAM3 report pptx.

Run with the lightmunet env python (python-pptx installed there).
Input : BraTS2021_SAM3自提示后处理_汇报.pptx   (in the parent dir)
Output: BraTS2021_SAM3自提示后处理_汇报_v2.pptx (in the parent dir)
"""
import os
from PIL import Image
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, 'BraTS2021_SAM3自提示后处理_汇报.pptx')
OUT = os.path.join(BASE, 'BraTS2021_SAM3自提示后处理_汇报_v2.pptx')
FIG = os.path.join(HERE, 'figures')

TEAL, DARK, MUTED, BODY, LIGHT, FOOT_LN, WHITE, BG = (
    '007B78', '10263A', '476072', '1B344A', 'EDF3F6', 'DCE5EA', 'FFFFFF', 'F4F7F9')

prs = Presentation(SRC)
EMU_PAGE_W = 11704320
MARGIN = 548640


# ---------------------------------------------------------------- helpers
def set_run(run, size=15, bold=False, color=BODY):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    run.font.name = 'Aptos'
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn('a:ea'))
    if ea is None:
        ea = rPr.makeelement(qn('a:ea'), {})
        rPr.append(ea)
    ea.set('typeface', 'Microsoft YaHei')


def textbox(slide, x, y, w, h, lines, size, bold=False, color=BODY,
            align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    if isinstance(lines, str):
        lines = [lines]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        set_run(p.add_run(), size, bold, color)
        p.runs[-1].text = line
    return tb


def rect(slide, x, y, w, h, color):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(x), Emu(y),
                                Emu(w), Emu(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor.from_string(color)
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def set_slide_bg(slide, color=BG):
    cSld = slide._element.find(qn('p:cSld'))
    bg = cSld.find(qn('p:bg'))
    if bg is None:
        bg = cSld.makeelement(qn('p:bg'), {})
        cSld.insert(0, bg)
    bgPr = bg.find(qn('p:bgPr'))
    if bgPr is None:
        bgPr = bg.makeelement(qn('p:bgPr'), {})
        bg.append(bgPr)
    for child in list(bgPr):
        bgPr.remove(child)
    fill = bgPr.makeelement(qn('a:solidFill'), {})
    fill.append(bgPr.makeelement(qn('a:srgbClr'), {'val': color}))
    bgPr.append(fill)
    bgPr.append(bgPr.makeelement(qn('a:effectLst'), {}))


def shell(slide, title, subtitle, page_no, footnote):
    set_slide_bg(slide)
    rect(slide, 0, 0, EMU_PAGE_W, 91440, TEAL)
    textbox(slide, MARGIN, 448056, 10561320, 457200, title, 30, True, DARK)
    if subtitle:
        textbox(slide, 566928, 1024128, 10515600, 365760, subtitle, 15, False, MUTED)
    rect(slide, MARGIN, 6172200, EMU_PAGE_W - 2 * MARGIN, 11887, FOOT_LN)
    textbox(slide, MARGIN, 6291072, EMU_PAGE_W - 2 * MARGIN, 182880, footnote, 10, False, MUTED)
    textbox(slide, 10332720, 6272784, 822960, 182880, page_no, 11, True, TEAL,
            align=PP_ALIGN.RIGHT)


def card_side_title(slide, x, y, w, h, title, body_lines, body_size=14):
    """slide2 style: white card, teal left bar, title left / body right."""
    rect(slide, x, y, w, h, WHITE)
    rect(slide, x, y, 36576, h, TEAL)
    textbox(slide, x + 210312, y + 219456, 2167128, 329184, title, 17, True, TEAL)
    textbox(slide, x + 2404872, y + 210312, w - 2404872 - 182880, h - 210312 - 91440,
            body_lines, body_size, False, BODY)


def card_top_title(slide, x, y, w, h, title, body_lines, body_size=12):
    """narrow card: title on top, body below."""
    rect(slide, x, y, w, h, WHITE)
    rect(slide, x, y, 36576, h, TEAL)
    textbox(slide, x + 210312, y + 219456, w - 420624, 329184, title, 16, True, TEAL)
    textbox(slide, x + 210312, y + 588640, w - 420624, h - 588640 - 60000,
            body_lines, body_size, False, BODY)


def add_picture_fit(slide, path, x, y, w):
    im = Image.open(path)
    h = int(round(w * im.size[1] / float(im.size[0])))
    slide.shapes.add_picture(path, Emu(x), Emu(y), Emu(w), Emu(h))
    return h


# ------------------------------------------------------- 1. renumber old pages
OLD_TO_NEW = {'02': '08', '03': '09', '04': '10', '05': '11', '06': '12'}
for slide in prs.slides:
    for shape in slide.shapes:
        if shape.has_text_frame and shape.text_frame.text in OLD_TO_NEW:
            for p in shape.text_frame.paragraphs:
                for r in p.runs:
                    r.text = OLD_TO_NEW[r.text]

# ------------------------------------------------------- 2. build new pages
layout = prs.slide_layouts[0]
new_slides = []

# ---- page 02: overall flow architecture ----
s = prs.slides.add_slide(layout)
new_slides.append(s)
shell(s, '整体流程架构：从专家分歧到仅删除后处理',
      '三套冻结专家生成候选，SAM3 在轴位二维核实，nnInteractive 在原 192³ 网格执行删除，最后恢复嵌套并配对评分。',
      '02', '冻结方案固定配置 · SAM3 官方 1008² 图像编码 · nnInteractive 原 192³ 补丁')
h = add_picture_fit(s, os.path.join(FIG, 'fig_flow.png'), 566928, 1636776, 10561320)
steps = '① 专家投票   ② 3D 连通分量   ③ 点框+SDF   ④ SAM3 核实   ⑤ 负点负框   ⑥ margin≤2 删除   ⑦ 嵌套恢复'
textbox(s, MARGIN, 1636776 + h + 137160, EMU_PAGE_W - 2 * MARGIN, 329184,
        steps, 15, False, DARK, align=PP_ALIGN.CENTER)

# ---- page 03: SAM3 points / boxes / SDF mechanism ----
s = prs.slides.add_slide(layout)
new_slides.append(s)
shell(s, 'SAM3 点、框与 SDF 软提示的机制',
      'SDF 把二值种子变成带距离和方向的连续证据；点框给位置，SAM3 负责核实。',
      '03', '软 mask 双线性缩放到 SAM3 提示编码器输入尺寸 · 两变体共享同一组点框')
cw, ch, gap, y0 = 5110000, 1050000, 66000, 1636776
for i, (title, lines) in enumerate([
        ('点与框几何', ['分量内取 EDT 最深点（全票 ×1.4 加权）',
                       '框 = 种子 mask 包围盒 ±8 mm，并入分歧点']),
        ('SDF 软 mask', ['SDF = clip((d_fg − d_bg)/2, −6, 6)',
                         '前景内正、背景内负、边界为 0，±6 截断']),
        ('弱边界变体', ['同一 SDF × (1 − 0.75·exp(−(d_mm/3)²))',
                        '边界 3 mm 内衰减；动作只取 SDF 版本']),
        ('32 mm 支持范围', ['距被确认的点 32 mm 内',
                            '方向一致的专家分歧进入支持范围'])]):
    card_top_title(s, 566928, y0 + i * (ch + gap), cw, ch, title, lines, 12)
add_picture_fit(s, os.path.join(FIG, 'fig_sdf.png'), 5852160, 1636776, 5852160)

# ---- page 04: five steps ----
s = prs.slides.add_slide(layout)
new_slides.append(s)
shell(s, '自提示与删除的五个环节',
      '每个环节只做一件事；所有阈值在固定 val25 定案后冻结。',
      '04', '冻结阈值 · MIN_AGREEMENT 0.35/0.50 · margin 2 · 32 mm · 24 体素 · test100 不再调整')
cw, ch, gap, y0 = 10552176, 810000, 98000, 1636776
for i, (title, lines) in enumerate([
        ('① 专家分歧投票', ['三套冻结专家逐体素投票（votes ≥ 2）；原 mask 内有专家反对 → 疑似误分；',
                            '按 3D 连通分量分组：≥24 体素、每头最多 (2,1,1) 个，取 EDT 最深点（全票 ×1.4 加权）。']),
        ('② 点框几何', ['代表性轴位切片上，种子 = 原 mask 局部扣除该分量；prompt_geometry(padding=4, max_points=2)',
                        '生成点与框（分量包围盒 ±8 mm）；分歧点自身带符号并入共享提示。']),
        ('③ SAM3 核实', ['SAM3 编码 1008² 切片；multimask 3 候选按 IoU + 0.25×点标签服从度选最优；',
                         '候选与分量一致率 ≥ MIN_AGREEMENT 0.35 才接受（WT 少数派分支 0.50）。']),
        ('④ 负点负框', ['SAM3 判背景 ∩ 候选分量 → EDT 最深中心为负点、中心 ±24/25 体素为负框；',
                        '多切片按 深度×(0.5+0.5×一致率) 选最优；距确认点 32 mm 内同向分歧扩展支持。']),
        ('⑤ nnInteractive 删除', ['以最后负点为中心取原 192³ 补丁；支持范围 ∩ 补丁内，前景 − 背景 logit 差 margin ≤ 2',
                                  '的体素删除（只删不增）；TC=TC∩WT、ET=ET∩TC 恢复嵌套写回。'])]):
    card_side_title(s, 566928, y0 + i * (ch + gap), cw, ch, title, lines, 14)

# ---- page 05: route B fusion + residual model ----
s = prs.slides.add_slide(layout)
new_slides.append(s)
shell(s, '路线 B：三模型概率融合与 192³ 残差模型',
      '与冻结删除路线并行——直接学习"该改哪些体素"，是下一步改进的候选生成器。',
      '05', '新增误分 14,218 → 24,805 · 远处漏分覆盖 96 → 371 · GT 理想上限 +0.993 pp · 固定 val25 配对评分 · 路线 B 未进入 test100')
card_side_title(s, 566928, 1636776, 10552176, 1100000, '概率直接融合（不训练）', [
    '概率 → 有界 logit：z = logit(clip(p, 1/(1+e⁷), 1−1/(1+e⁷))) / 7（范围 [−1, 1]）',
    'anchor = 7 × (0.50·z_Baseline + 0.25·z_Audit + 0.25·z_Semantic)：三模型加权平均，不训练任何参数',
    '直接 0.5 二值化 → 固定 val25 WT/TC/ET +0.346 / +0.187 / +0.273 pp（WT 提升 0.346 pp）'], 13)
card_side_title(s, 566928, 2851776, 10552176, 1120000, '训练后的 192³ 残差模型（AppearanceProposal）', [
    'logits = anchor + 6·tanh(net(x)/3)：残差限幅 ±6；输入 14 通道 192³（4 MRI + 9 专家 logits + FLAIR 镜像差）',
    'Loss = 加权 BCE + 0.7×(1−Dice)；train100 × 12 轮 · AdamW · AMP fp16 · 峰值保留显存 1.258 GiB',
    '直接二值化 → 固定 val25 WT/TC/ET +0.192 / +0.248 / +0.345 pp'], 13)
add_picture_fit(s, os.path.join(FIG, 'fig_residual.png'), 3238734, 4108936, 5226852)

# ---- page 06: training & freezing ----
s = prs.slides.add_slide(layout)
new_slides.append(s)
shell(s, '三套模型的训练与冻结',
      '只有两条训练路径；推理时 SAM3 与 nnInteractive 完全冻结、零训练。',
      '06', '冻结方案全程不更新任何权重 · 阈值在 val25 定案后固定')
cw, ch, gap, y0 = 3350000, 4200000, 251088, 1636776
for i, (title, lines) in enumerate([
        ('基模型 · nnU-Net 多专家', [
            'Dataset137_BraTS2021 · 400 例四模态',
            'trainer：nnUNetTrainer_BraTS',
            'AgentGeneralistLegacyV2Loss300',
            '5 专家：T1 / T1ce / T2 / FLAIR',
            '单模态专家 + Generalist',
            '3 区域头 WT / TC / ET',
            '专家间 QKV 注意力通信',
            'router softmax 融合 logits',
            '300 epoch · 320 train / 80 val',
            'patch 128×160×112',
            '冻结三套副本作分歧来源',
            '（Baseline / Audit / Semantic）']),
        ('残差模型 · AppearanceProposal', [
            '输入 14 通道 192³：',
            '4 MRI + 9 专家 logits',
            '+ FLAIR 镜像差',
            'stem 12 → mid 20 → deep 32',
            'stride2 + skip 合并 + 1×1 三头',
            'logits = 7×anchor +',
            '6·tanh(net/3)，限幅 ±6',
            'Loss = 加权 BCE +',
            '0.7 × (1 − Dice)',
            'train100 × 12 轮',
            'AdamW · AMP fp16',
            '峰值保留显存 1.258 GiB',
            'val25 二值化：WT/TC/ET',
            '+0.192 / +0.248 / +0.345 pp']),
        ('冻结推理 · 零训练', [
            'SAM3：官方 sam3.pt',
            '1008² 图像编码器 +',
            'inst_interactive_predictor',
            'nnInteractive v2.6.0：',
            '冻结权重 · 原 192³ 补丁',
            'ResidualEncoderUNet',
            '卷积按深度分段控显存',
            '只做提示交互前向：',
            '无梯度、无微调',
            '四模态 test100 推理',
            '峰值保留显存 5.26 GiB',
            '阈值在 val25 定案后冻结',
            'test100 不再调整'])]):
    x = 566928 + i * (cw + gap)
    card_top_title(s, x, y0, cw, ch, title, lines, 12)

# ---- page 07: break-even criterion ----
s = prs.slides.add_slide(layout)
new_slides.append(s)
shell(s, '删除多少才算赚：判据与实测',
      '每次删除都同时删掉真阳性；只有逐例删除精确率超过盈亏点，平均 Dice 才上升。',
      '07', '判据与 V17 审计一致（SDF 新增 40,245 TP / 114,686 FP，新增精确率需超过 Dice/2）')
card_side_title(s, 566928, 1636776, 10552176, 1300000, '盈亏判据（推导）', [
    '删除 ΔP 个体素、其中 ΔT 个真阳性：Dice 下降 等价于 ΔT > (Dice/2)·ΔP',
    '等价条件：删除精确率 < 1 − Dice/2；判据须逐病例计算（各例用自己的 Dice）',
    'WT 平均 Dice 92.33% → 盈亏删除精确率 53.85%'], 14)
card_side_title(s, 566928, 3065776, 10552176, 1600000, '正式 test100 实测', [
    '合计删除 169.156 mL = 误分 95.585 mL + 真阳性 73.571 mL → 整体删除精确率 56.5%',
    '仅高出盈亏线 2.7 pp；逐例 39 升 / 39 降 / 22 平 → 平均 −0.034 pp',
    '亏损集中在小肿瘤与低 Dice 病例（分母小、Dice 非线性放大）；嵌套传播使 NCR −0.383 pp'], 14)
rect(s, 566928, 4795776, 10552176, 1180000, WHITE)
rect(s, 566928, 4795776, 36576, 1180000, TEAL)
textbox(s, 566928 + 210312, 4795776 + 182880, 10552176 - 420624, 365760,
        '结论：56.5% 的删除精确率"勉强过线"，不足以盈利 —— 方向是提高逐例删除精确率（门控 / 后验否决），而不是扩大删除量。',
        16, True, TEAL)
textbox(s, 566928 + 210312, 4795776 + 640080, 10552176 - 420624, 329184,
        '完整分析见《10_WT下降原因分析与改进代码计划_20261119.md》。',
        13, False, MUTED)

# ------------------------------------------------------- 3. move new slides after cover
sldIdLst = prs.slides._sldIdLst
ids = [el for el in sldIdLst]
for el in ids[-6:]:
    sldIdLst.remove(el)
pos = 1
for el in ids[-6:]:
    sldIdLst.insert(pos, el)
    pos += 1

prs.save(OUT)
print('saved', OUT)
