# -*- coding: utf-8 -*-
"""Generate the three principle-diagram PNGs for the SAM3 SDF self-prompt PPT.

Run with the lightmunet env python (has matplotlib + PIL + numpy).
Output: pptx_assets/figures/{fig_flow,fig_sdf,fig_residual}.png
"""
import os
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'figures')
os.makedirs(OUT, exist_ok=True)

# ---- Chinese font (verified available on this machine) ----
for cand in ('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',
             '/usr/share/fonts/truetype/arphic-gbsn00lp/gbsn00lp.ttf'):
    if os.path.exists(cand):
        font_manager.fontManager.addfont(cand)
        plt.rcParams['font.family'] = ['Droid Sans Fallback', 'DejaVu Sans']
        break
plt.rcParams['axes.unicode_minus'] = False

# ---- theme palette (matches the PPT) ----
TEAL = '#007B78'
DARK = '#10263A'
LIGHT = '#EDF3F6'
BODY = '#1B344A'
MUTED = '#476072'
WARN = '#A04E46'
ORANGE = '#F4BE9F'
LT_TEAL = '#9FD6D0'
CARD = '#E4F2EF'
BG = '#F4F7F9'
WHITE = '#FFFFFF'

plt.rcParams['figure.facecolor'] = BG
plt.rcParams['axes.facecolor'] = BG
plt.rcParams['savefig.facecolor'] = BG


def plain_axes(fig, xlim, ylim):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis('off')
    return ax


def box(ax, x, y, w, h, text, fc=WHITE, ec=TEAL, tc=BODY, fs=11.5, lw=1.8,
        bold=False, align='center'):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12',
                       fc=fc, ec=ec, lw=lw, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            color=tc, zorder=3, fontweight='bold' if bold else 'normal',
            linespacing=1.45)
    return p


def strip(ax, x, y, w, h, text, fc=DARK, fs=12.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.02,rounding_size=0.10',
                                fc=fc, ec='none', zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            color=WHITE, zorder=3, fontweight='bold')


def arrow(ax, p1, p2, color=MUTED, lw=2.2, style='-|>', ls='-'):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=16,
                                 color=color, lw=lw, linestyle=ls, zorder=4,
                                 shrinkA=1, shrinkB=1))


# =====================================================================
# fig_flow.png  overall pipeline architecture  (14 x 5 in)
# =====================================================================
def make_flow():
    fig = plt.figure(figsize=(14, 5), dpi=200)
    ax = plain_axes(fig, (0, 14), (0, 5))

    col_w, gap = 2.32, 0.50
    centers = [0.18 + col_w / 2 + i * (col_w + gap) for i in range(5)]
    top = 4.72
    strip_h = 0.34

    titles = ['输入', '① 三套冻结专家', '② SAM3 轴位核实',
              '③ nnInteractive 192³', '④ 输出与评分']
    for c, t in zip(centers, titles):
        strip(ax, c - col_w / 2, top, col_w, strip_h, t)

    # column content: list of (y, h, text, bold_lastline?)
    cols = [
        [(3.86, 0.66, '四模态 MRI\nT1 · T1ce · T2 · FLAIR'),
         (2.95, 0.72, '原始分割 mask\nnnU-Net 5 专家融合\nWT 包含 TC 包含 ET（嵌套）')],
        [(3.86, 0.60, 'Baseline / Semantic MoE / Agent\n三套权重冻结 · 逐体素独立投票'),
         (3.06, 0.62, '多数投票 votes ≥ 2\n与原 mask 不一致 → 疑似误分'),
         (2.26, 0.62, '3D 连通分量（26 连通）\n≥ 24 体素 · 每头最多 (2,1,1) 个')],
        [(3.86, 0.60, '1008² 图像编码器\n编码代表性轴位切片'),
         (3.06, 0.62, '共享点框 + SDF 软 mask（双变体）\nSDF = clip((d_fg − d_bg) / 2, −6, 6)'),
         (2.26, 0.62, 'SAM 判背景 与 候选分量 取交集\n一致率 ≥ 0.35 才接受')],
        [(3.86, 0.60, '原 mask → 负框 → 负点\n负点 = 补丁推理中心'),
         (3.06, 0.62, '32 mm 支持范围 交 192³ 补丁\n前景 − 背景 logit 差（margin）'),
         (2.26, 0.52, 'margin ≤ 2 → 删除体素\n只删不增')],
        [(3.86, 0.56, 'TC = TC 与 WT 的交集\nET = ET 与 TC 的交集（嵌套恢复）'),
         (3.06, 0.56, '写回原 NIfTI 网格\n配对评分 Dice / HD95')],
    ]
    for c, items in zip(centers, cols):
        x = c - col_w / 2
        for y, h, txt in items:
            box(ax, x, y, col_w, h, txt, fs=10.5)

    # horizontal arrows between columns
    for i in range(4):
        x1 = centers[i] + col_w / 2
        x2 = centers[i + 1] - col_w / 2
        arrow(ax, (x1, 3.35), (x2, 3.35))

    # route B lane at the bottom
    ax.add_patch(FancyBboxPatch((0.30, 0.28), 13.4, 1.52,
                                boxstyle='round,pad=0.02,rounding_size=0.16',
                                fc='#FBEFEA', ec=WARN, lw=1.8, ls=(0, (5, 3)),
                                zorder=1))
    ax.text(7.0, 1.56, '并行路线 B · 候选生成（先导 val25，未进入 test100）',
            ha='center', va='center', fontsize=12, color=WARN,
            fontweight='bold', zorder=3)
    ax.text(7.0, 1.02,
            '三模型概率直接融合  anchor = 7 × (0.50·z_Baseline + 0.25·z_Audit + 0.25·z_Semantic)   → 0.5 二值化 → WT/TC/ET  +0.346 / +0.187 / +0.273 pp',
            ha='center', va='center', fontsize=10.5, color=BODY, zorder=3)
    ax.text(7.0, 0.60,
            '训练 192³ 残差模型  logits = anchor + 6·tanh(net(x)/3)   直接二值化 → WT/TC/ET  +0.192 / +0.248 / +0.345 pp',
            ha='center', va='center', fontsize=10.5, color=BODY, zorder=3)
    # dashed connector from column 2 into lane B
    arrow(ax, (centers[1], 2.24), (centers[1], 1.82), color=WARN, lw=1.8,
          style='-|>', ls=(0, (4, 3)))

    fig.savefig(os.path.join(OUT, 'fig_flow.png'), dpi=200,
                bbox_inches='tight', pad_inches=0.12, format='png')
    plt.close(fig)


# =====================================================================
# fig_sdf.png  SDF heatmap + cross-section profile  (6.6 x 5 in)
# =====================================================================
def make_sdf():
    fig = plt.figure(figsize=(6.6, 5), dpi=200)
    ax1 = fig.add_axes([0.045, 0.40, 0.91, 0.55])
    ax2 = fig.add_axes([0.135, 0.075, 0.735, 0.26])

    # synthetic mask: outer ellipse minus inner ellipse, plus one blob
    yy, xx = np.mgrid[0:256, 0:256]
    outer = ((xx - 128) / 78) ** 2 + ((yy - 128) / 62) ** 2 <= 1
    inner = ((xx - 128) / 44) ** 2 + ((yy - 128) / 34) ** 2 <= 1
    blob = ((xx - 96) / 20) ** 2 + ((yy - 156) / 15) ** 2 <= 1
    mask = (outer & ~inner) | blob

    d = (distance_transform_edt(mask) - distance_transform_edt(~mask)).astype(float)
    sdf = np.clip(d / 2.0, -6.0, 6.0)
    weak = sdf * (1.0 - 0.75 * np.exp(-np.square(d / 3.0)))

    cmap = LinearSegmentedColormap.from_list(
        'sdf', ['#10263A', '#5A7A8C', '#EDF3F6', '#9FD6D0', '#007B78'])
    im = ax1.imshow(sdf, cmap=cmap, vmin=-6, vmax=6, origin='lower')
    cm = ax1.contour(mask.astype(float), levels=[0.5], colors='black', linewidths=1.2)
    cm.set_linestyle((0, (5, 4)))
    cs = ax1.contour(sdf, levels=[0], colors='white', linewidths=1.2)
    cs.set_linestyle((0, (5, 4)))
    ax1.set_title('SDF = clip( (d_fg − d_bg) / 2 , −6, 6 )：前景内为正、背景内为负',
                  fontsize=12, color=DARK, pad=6)
    ax1.set_xticks([])
    ax1.set_yticks([])
    cb = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.02)
    cb.set_label('SDF 值', fontsize=10, color=BODY)
    cb.ax.tick_params(labelsize=9)

    # cross-section at y=150 (crosses both ring and blob)
    row = 150
    xs = np.arange(256)
    ax2.plot(xs, sdf[row], color=TEAL, lw=2.2, label='SDF（软 mask 主变体）')
    ax2.plot(xs, weak[row], color=WARN, lw=2.0, ls='--',
             label='弱边界 = SDF × (1 − 0.75·e^(−(d/3)²))')
    ax2.axhline(6, color=MUTED, lw=1.0, ls=':')
    ax2.axhline(-6, color=MUTED, lw=1.0, ls=':')
    ax2.axhline(0, color=MUTED, lw=1.0, ls=':')
    ax2.set_ylim(-7.2, 7.2)
    ax2.set_xlabel('过中心截面（体素，1 mm 间距）', fontsize=10, color=BODY)
    ax2.set_ylabel('SDF 值', fontsize=10, color=BODY)
    ax2.tick_params(labelsize=9, colors=BODY)
    for spine in ax2.spines.values():
        spine.set_color('#B9C6CE')
    ax2.legend(fontsize=9, loc='upper right', framealpha=0.9,
               edgecolor='#B9C6CE')
    ax2.annotate('前景内 正', xy=(128, 4.2), xytext=(150, 5.4),
                 fontsize=10, color=TEAL, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.2))
    ax2.annotate('背景内 负', xy=(45, -4.8), xytext=(62, -6.3),
                 fontsize=10, color=WARN, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=WARN, lw=1.2))

    fig.savefig(os.path.join(OUT, 'fig_sdf.png'), dpi=200,
                bbox_inches='tight', pad_inches=0.12, format='png')
    plt.close(fig)


# =====================================================================
# fig_residual.png  AppearanceProposal architecture + formulas (12 x 4.4 in)
# =====================================================================
def make_residual():
    fig = plt.figure(figsize=(12, 4.4), dpi=200)
    ax = plain_axes(fig, (0, 12), (0, 4.4))

    # --- left: U-shaped architecture ---
    x0, w = 0.35, 2.20
    box(ax, x0, 3.52, w, 0.62, '输入 14 通道 · 192³\n4 MRI + 9 专家 logits + FLAIR 镜像差',
        fs=10, ec=MUTED)
    box(ax, x0, 2.72, w, 0.56, 'stem Conv3d 14→12 /2\nGN + SiLU → 96³', fs=10)
    box(ax, x0, 1.92, w, 0.56, 'mid 12→20 /2 ×2 conv\n→ 48³', fs=10)
    box(ax, x0, 1.12, w, 0.56, 'deep 20→32 /2 ×2 conv\n→ 24³', fs=10)

    x1 = x0 + w + 0.80
    box(ax, x1, 1.92, w, 0.56, 'coarse 32→20\n上采样合并 deep+mid', fs=10)
    box(ax, x1, 2.72, w, 0.56, 'merge 20→12\n上采样合并 coarse+stem', fs=10)
    box(ax, x1, 3.52, w, 0.62, 'output Conv3d 1×1 → 3 头\n+ native 1×1 短路 → 192³', fs=10)

    arrow(ax, (x0 + w / 2, 3.50), (x0 + w / 2, 3.30))
    arrow(ax, (x0 + w / 2, 2.70), (x0 + w / 2, 2.50))
    arrow(ax, (x0 + w / 2, 1.90), (x0 + w / 2, 1.70))
    arrow(ax, (x0 + w / 2, 1.12), (x1 + w / 2, 1.12))  # deep -> coarse (bottom of U)
    arrow(ax, (x0 + w, 2.20), (x1, 2.20), ls=(0, (4, 3)), lw=1.6)   # mid skip
    arrow(ax, (x0 + w, 3.00), (x1, 3.00), ls=(0, (4, 3)), lw=1.6)   # stem skip
    arrow(ax, (x1 + w / 2, 1.90), (x1 + w / 2, 2.50))
    arrow(ax, (x1 + w / 2, 2.70), (x1 + w / 2, 3.50))
    ax.text(x0 + w + 0.40, 1.44, '上采样', fontsize=9, color=MUTED, ha='center')

    # anchor path (bottom left)
    box(ax, x0, 0.12, w + 1.0, 0.72,
        '三模型概率融合（不训练）\nanchor = 0.50·z_B + 0.25·z_A + 0.25·z_S',
        fs=10, ec=WARN)

    # combine + head (middle column, no overlap with right panel)
    cx = 5.95
    ax.add_patch(plt.Circle((cx, 2.30), 0.30, fc=LT_TEAL, ec=TEAL, lw=2, zorder=2))
    ax.text(cx, 2.30, '+', ha='center', va='center', fontsize=16,
            color=DARK, zorder=3, fontweight='bold')
    arrow(ax, (x1 + w, 3.83), (cx - 0.32, 2.55))
    arrow(ax, (x0 + w + 1.0, 0.84), (cx, 1.98), color=WARN, lw=1.6)
    ax.text(cx - 1.35, 1.40, '×7', fontsize=11, color=WARN, fontweight='bold')
    bx, bw = cx + 0.55, 2.45
    box(ax, bx, 1.76, bw, 1.08,
        'logits = 7·anchor + 6·tanh(net(x)/3)\n'
        '（残差限幅 ±6）', fs=9.5, ec=DARK)
    arrow(ax, (cx + 0.32, 2.30), (bx, 2.30))
    box(ax, bx, 0.66, bw, 0.78, '→ sigmoid → p\np > 0.5 二值化 → 配对评分', fs=9.5, ec=DARK)
    arrow(ax, (bx + bw / 2, 1.74), (bx + bw / 2, 1.46))

    # --- right: formula panel (formula + annotation stacked per item) ---
    px, py, pw, ph = 9.15, 0.30, 2.72, 3.78
    ax.add_patch(FancyBboxPatch((px, py), pw, ph,
                                boxstyle='round,pad=0.02,rounding_size=0.14',
                                fc='#FDFEFE', ec='#B9C6CE', lw=1.4, zorder=1))
    lines = [
        ('z = logit( clip(p, 1/(1+e⁷), 1−1/(1+e⁷)) ) / 7', '概率 → 有界 logit，范围 [−1, 1]'),
        ('anchor = 7 × ( 0.50·z_B + 0.25·z_A + 0.25·z_S )', '三模型加权平均（无训练）'),
        ('logits = anchor + 6·tanh( net(x) / 3 )', '学习的残差，限幅 ±6'),
        ('Loss = 加权 BCE + 0.7 × ( 1 − Dice )', '区域头加权分类 + Dice 损失'),
        ('训练：train100 × 12 轮 · AdamW · AMP fp16', '峰值保留显存 1.258 GiB'),
        ('anchor 直接二值化', 'val25 WT/TC/ET  +0.346 / +0.187 / +0.273 pp'),
        ('训练后残差模型二值化', 'val25 WT/TC/ET  +0.192 / +0.248 / +0.345 pp'),
        ('新增误分 14,218 → 24,805', '远处漏分覆盖 96 → 371 · 上限 +0.993 pp'),
    ]
    y = py + ph - 0.26
    for i, (left, right) in enumerate(lines):
        hl = (i in (5, 6))
        ax.text(px + 0.18, y, left, fontsize=9.5, color=TEAL if hl else DARK,
                ha='left', va='center', fontweight='bold' if hl else 'normal')
        ax.text(px + 0.18, y - 0.185, right, fontsize=8, color=MUTED,
                ha='left', va='center')
        y -= 0.44

    fig.savefig(os.path.join(OUT, 'fig_residual.png'), dpi=200,
                bbox_inches='tight', pad_inches=0.12, format='png')
    plt.close(fig)


# =====================================================================
# fig_prompt_chain.png  self-prompt point/box generation chain (10.8 x 9.4 in)
# =====================================================================
def make_prompt_chain():
    PINK = '#E8A0A0'
    GRAY = '#C8CFD4'

    fig = plt.figure(figsize=(10.8, 9.4), dpi=200)
    ax = plain_axes(fig, (0, 10.8), (0, 9.4))

    ax.text(5.4, 9.02, '自提示点框生成链：三专家分歧 → SAM3 核实 → nnInteractive 负点负框',
            ha='center', va='center', fontsize=15, color=DARK, fontweight='bold')

    row_h, gap = 1.52, 0.30
    y0 = 8.42

    def step_row(i, title, lines, draw, y):
        top = y
        strip(ax, 0.30, top, 2.10, row_h, title, fs=12.5)
        box(ax, 2.55, top, 4.35, row_h, '\n'.join(lines), fs=9.8, ec='#B9C6CE',
            tc=BODY, lw=1.4)
        box(ax, 7.05, top, 3.45, row_h, '', fc='#FDFEFE', ec='#B9C6CE', lw=1.4)
        draw(ax, 7.05, top, 3.45, row_h)
        return top - row_h

    def draw1(ax, x, y, w, h):
        for i, name in enumerate(('B', 'A', 'S')):
            bx = x + 0.30 + i * 0.85
            box(ax, bx, y + h - 0.62, 0.62, 0.44, name, fs=11, ec=TEAL, tc=DARK, lw=1.6)
            arrow(ax, (bx + 0.31, y + h - 0.62), (x + 1.55, y + 0.78), color=MUTED, lw=1.4)
        ax.add_patch(plt.Circle((x + 1.62, y + 0.52), 0.34, fc=PINK, ec=WARN, lw=1.6, zorder=2))
        ax.text(x + 1.62, y + 0.52, '分量', ha='center', va='center', fontsize=9,
                color=DARK, zorder=3)
        ax.text(x + 2.55, y + 0.52, '原 mask 前景\n≥2 票反对\n→ 疑似误分', ha='left',
                va='center', fontsize=8.5, color=MUTED, linespacing=1.3)

    def draw2(ax, x, y, w, h):
        ax.add_patch(plt.Circle((x + 0.85, y + 0.72), 0.34, fc=CARD, ec=TEAL, lw=1.6, zorder=2))
        ax.add_patch(plt.Circle((x + 1.18, y + 1.02), 0.16, fc=PINK, ec=WARN, lw=1.2, zorder=3))
        ax.text(x + 0.85, y + 0.20, '原 mask + 分量', ha='center', va='center',
                fontsize=8, color=MUTED)
        arrow(ax, (x + 1.55, y + 0.72), (x + 2.05, y + 0.72), lw=2.0)
        ax.add_patch(plt.Circle((x + 2.62, y + 0.72), 0.30, fc='#D6EFEA', ec=TEAL, lw=1.6, zorder=2))
        ax.add_patch(Rectangle((x + 2.12, y + 0.44), 1.00, 0.60, fc='none', ec=DARK,
                               lw=1.2, ls=(0, (4, 3)), zorder=3))
        ax.plot([x + 2.62], [y + 0.72], 'o', color=TEAL, ms=4, zorder=4)
        ax.plot([x + 2.40], [y + 0.92], 'x', color=WARN, ms=6, mew=1.6, zorder=4)
        ax.text(x + 2.62, y + 0.16, '种子=扣除分量\n点(EDT最深)+框', ha='center',
                va='center', fontsize=8, color=MUTED, linespacing=1.3)

    def draw3(ax, x, y, w, h):
        ax.add_patch(Rectangle((x + 0.25, y + 0.42), 1.55, 0.86, fc=GRAY, ec='#8FA0A8',
                               lw=1.2, zorder=2))
        ax.add_patch(Rectangle((x + 0.55, y + 0.62), 0.75, 0.42, fc='none', ec=TEAL,
                               lw=1.2, ls=(0, (4, 3)), zorder=3))
        ax.plot([x + 1.12], [y + 0.83], 'o', color=TEAL, ms=4, zorder=4)
        ax.text(x + 1.02, y + 0.30, 'MRI 切片\n+ 点框', ha='center', va='center',
                fontsize=8, color=MUTED, linespacing=1.3)
        grad = np.linspace(0, 1, 50)[None, :]
        _sdf = LinearSegmentedColormap.from_list(
            '_sdf', ['#10263A', '#5A7A8C', '#EDF3F6', '#9FD6D0', '#007B78'])
        ax.imshow(grad, extent=[x + 2.05, x + 3.30, y + 0.52, y + 0.62], aspect='auto',
                  cmap=_sdf, vmin=-1, vmax=1, zorder=3)
        ax.text(x + 2.67, y + 0.34, 'SDF 软 mask（几何先验）', ha='center', va='center',
                fontsize=8, color=MUTED)
        ax.text(x + 1.65, y + 1.10, 'SAM3\n1008²', ha='center', va='center', fontsize=9.5,
                color=WHITE, zorder=3, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.35', fc=TEAL, ec='none'))
        for i in range(3):
            cx = x + 2.35 + i * 0.38
            ax.add_patch(plt.Circle((cx, y + 0.14), 0.13, fc='none', ec=MUTED, lw=1.2, zorder=3))
        ax.text(x + 2.73, y + 0.005, '3 候选', ha='center', va='center', fontsize=7.5, color=MUTED)

    def draw4(ax, x, y, w, h):
        ax.add_patch(plt.Circle((x + 0.75, y + 0.62), 0.30, fc=PINK, ec=WARN, lw=1.4, zorder=2))
        ax.add_patch(plt.Circle((x + 1.18, y + 0.62), 0.30, fc='#DCE5EA', ec=MUTED, lw=1.4, zorder=2))
        ax.add_patch(plt.Circle((x + 0.965, y + 0.62), 0.30, fc='#F4BE9F', ec='none', zorder=2))
        ax.text(x + 0.965, y + 0.62, '∩', ha='center', va='center', fontsize=11,
                color=DARK, zorder=3, fontweight='bold')
        ax.text(x + 0.965, y + 0.20, '分量 ∩ SAM背景', ha='center', va='center',
                fontsize=8, color=MUTED)
        ax.text(x + 0.965, y + 1.20, '一致率 = 交集 / 分量', ha='center', va='center',
                fontsize=8.5, color=DARK)
        ax.text(x + 2.55, y + 1.06, '≥ 0.35 接受', ha='center', va='center', fontsize=9,
                color=TEAL, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', fc='#D6EFEA', ec=TEAL, lw=1.2))
        ax.text(x + 2.55, y + 0.30, '< 0.35 拒绝', ha='center', va='center', fontsize=9,
                color=WARN, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', fc='#FBEFEA', ec=WARN, lw=1.2))
        arrow(ax, (x + 1.42, y + 0.62), (x + 2.10, y + 1.02), color=TEAL, lw=1.5)
        arrow(ax, (x + 1.42, y + 0.62), (x + 2.10, y + 0.30), color=WARN, lw=1.5)

    def draw5(ax, x, y, w, h):
        ax.add_patch(plt.Circle((x + 0.80, y + 0.62), 0.30, fc=PINK, ec=WARN, lw=1.6, zorder=2))
        ax.plot([x + 0.80], [y + 0.62], 'x', color=WARN, ms=8, mew=2.2, zorder=3)
        ax.add_patch(Rectangle((x + 0.42, y + 0.30), 0.76, 0.64, fc='none', ec=WARN,
                               lw=1.4, ls=(0, (4, 3)), zorder=3))
        ax.text(x + 0.80, y + 0.10, '负点/负框', ha='center', va='center', fontsize=8,
                color=WARN)
        arrow(ax, (x + 1.35, y + 0.62), (x + 1.85, y + 0.62), lw=2.2)
        box(ax, x + 1.85, y + 0.14, 1.45, 0.96, 'nnInteractive\n192³', fs=10.5, ec=DARK,
            tc=DARK, lw=1.8)
        ax.text(x + 1.85, y + 1.22, '①原 mask ②负框 ③负点', ha='left', va='center',
                fontsize=8.5, color=MUTED)

    rows = [
        ('第1步\n三专家投票',
         ['三专家逐体素投票，≥2 票为多数派',
          '原 mask 前景 ∧ 多数派反对 → 疑似误分',
          '3D 连通分量：≥24 体素 · 每头 (2,1,1)'],
         draw1),
        ('第2步\n种子几何',
         ['种子 = 原 mask 在窗口 ±8 mm 内扣除该分量',
          '点 = 种子 EDT 最深点(≤2) + 分歧点自身(负号)',
          '框 = 种子包围盒 (padding=4)'],
         draw2),
        ('第3步\nSAM3 核实',
         ['输入三样：轴向 MRI 切片(1008²) + 点框 + SDF 软 mask',
          'SDF = clip((d内−d外)/2, −6, 6)：种子的几何先验，非灰度',
          'multimask 3 候选 → 选 quality + 0.25×点服从度 最高'],
         draw3),
        ('第4步\n接受判定',
         ['agreement = (SAM 判背景 ∩ 候选分量) / 候选分量',
          'agreement ≥ 0.35 接受（WT 少数派分支 0.50）',
          '→ 生成"删除提案"'],
         draw4),
        ('第5步\n负点负框',
         ['交集 = SAM 判背景 ∧ 候选分量',
          '负点 = 交集 EDT 最深中心（按 深度×(0.5+0.5·一致率) 选切片）',
          '负框 = 交集包围盒 ∩ 中心 ±24/25 · 单 z 切片'],
         draw5),
    ]
    y = y0
    for i, (title, lines, draw) in enumerate(rows):
        y = step_row(i + 1, title, lines, draw, y)
        if i < 4:
            arrow(ax, (5.4, y + gap), (5.4, y + 0.02), lw=2.4)

    box(ax, 0.30, y - 0.42, 10.20, 0.42,
        '执行：nnInteractive 以负点为中心取原 192³ 补丁 · margin ≤ 2 的原前景体素删除（只删不增）→ 嵌套恢复 → 写回',
        fc='#E4F2EF', ec=TEAL, tc=DARK, fs=10.5, lw=1.6)

    fig.savefig(os.path.join(OUT, 'fig_prompt_chain.png'), dpi=200,
                bbox_inches='tight', pad_inches=0.12, format='png')
    plt.close(fig)


if __name__ == '__main__':
    make_flow()
    make_sdf()
    make_residual()
    make_prompt_chain()
    print('done:', os.listdir(OUT))
