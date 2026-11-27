"""Reorganize the code deck around completed test100 evidence and concrete errors."""
from pathlib import Path
from xml.sax.saxutils import escape
import json
import csv
import math
import matplotlib.pyplot as plt
import numpy as np
import build_presentation as bp
import build_figures as bf

HERE=Path(__file__).resolve().parent;FIG=HERE/'figures';AN=HERE/'analysis'
SUMMARY=json.loads((AN/'cohort_summary.json').read_text())
CASES=json.loads((AN/'selected_case_volume_evidence.json').read_text())
BYID={r['case_id'][-5:]:r for r in CASES}
Slide=bp.Slide
SRC=AN/'selected_case_volume_evidence.json'

NARRATIVES={
 '00493':{
  'title':'00493｜全模态下，ED同时多分和漏分',
  'subtitle':'TC Dice=0.926、ET=0.885；WT降到0.225，主要错误来自水肿。',
  'observation':'GT中中央病灶的ED没有完整覆盖，多个GT外的FLAIR高信号区域被判成ED。WT假阳性58.966mL，假阴性22.602mL；GT背景→ED为58.966mL。错误体素约83.6%距离GT WT边界超过2mm。',
  'interpretation':'这是相对于当前GT的大范围空间与语义错误，不能只归结为一圈边缘不平滑。Comm4同输入WT也仅0.252，提示该失败不是五专家模型独有。MRI高信号区与GT定义需要人工复核，但本次没有证据证明GT错误。',
  'direction':'优先从训练集外折预测挖掘类似背景高信号硬负例，学习局部可靠性与空间输出gate；验证是否需要更大范围上下文。先看原始joint、各专家预测及切断消息后的变化，再归因于某一专家。单纯提高ED召回可能放大本例FP。'},
 '00242':{
  'title':'00242｜肿瘤核心很好，但大片ED没有覆盖',
  'subtitle':'TC Dice=0.991、ET=0.973；ED Dice=0.497，主要是FN。',
  'observation':'ED真值112.999mL，TP37.788mL，FN75.211mL，FP仅1.215mL。GT ED中75.117mL被判为背景；预测ED的精确率约96.9%，召回率约33.4%。',
  'interpretation':'模型找到了核心，但没有覆盖GT规定的ED范围。约72.1%的错误位于GT ED边界2mm内，这与00493的大范围错位不同；距离指标仅描述几何，不能单独证明错误成因。Comm4的ED也约0.499。',
  'direction':'在训练/val上验证ED范围与边界的分层采样、较细尺度局部解码/修正，以及较大ROI上下文；此类FN病例可作为召回导向改进的目标，但必须同时检查00493类FP是否恶化。'},
 '00102':{
  'title':'00102｜ET漏分，实际主要是判成了NCR/ED',
  'subtitle':'全模态：ET真值1.037mL，仅0.016mL被分对；召回率1.54%。',
  'observation':'ET FN为1.021mL，其中0.648mL被判为NCR、0.373mL被判为ED，全部仍是其他肿瘤前景，并未被判成背景。ET Dice=0.028；同输入Comm4为0.458。',
  'interpretation':'局部放大可见GT橙色ET在预测中大部分变成紫色NCR。这说明当前个案的主问题是内部类别判别，而不只是没有找到病灶或目标太小。测试集中ET最小为1.037mL，没有ET≤1mL病例，不能据此声称普遍微小ET失效。此例对100例全模态ET均值差的贡献约−0.4304个百分点，整体ET均值差为−0.4425个百分点；这是描述性分解，不能据此删病例或按ID制定规则。',
  'direction':'训练集构建ET↔NCR/ED双向混淆的ROI和正负样本，验证细尺度decoder/提示修正器及多模态特征注入。当前loss已含互斥与层级项，不能把“再加同名互斥loss”当作解决方案；只增加ET召回还要检查00111的FP。'},
 '00111':{
  'title':'00111｜ET多分，大部分来自NCR改判',
  'subtitle':'ET假阳性12.319mL，其中11.908mL来自GT的NCR，约占96.7%。',
  'observation':'GT ET为5.899mL，预测17.200mL。ET TP4.881mL、FP12.319mL、FN1.018mL，Dice=0.423。GT NCR还另有8.218mL被判为ED。',
  'interpretation':'这张ET错误图的红色主要在真实肿瘤内部：FP是相对于ET类别定义，不能一概解释为正常脑组织误检。ET召回率82.7%而精确率28.4%；更需要抑制类别串扰。',
  'direction':'与00102联合定义双向类别混淆任务；使用训练GT中的NCR作为ET硬负例、ET作为正例，在多模态局部特征上学习判别。验证现有feature-injection新类及局部质量校准；阈值与损失系数在val选择。'},
 '00243':{
  'title':'00243｜T1-only：85.827mL病灶完全漏掉',
  'subtitle':'GT与预测没有重叠；全模态的WT Dice为0.907。',
  'observation':'T1-only时WT TP=0，FN85.827mL，另在其他位置产生FP3.368mL，Dice=0。ED82.870mL及ET2.957mL均完全漏分；全模态WT恢复到0.907。',
  'interpretation':'这不是小目标没有采到。完整病灶在该缺失输入条件下失去定位/识别，Comm4同输入也为0。当前只用可用T1作图，不把其他模态当作T1-only模型已观察到的证据。展示切片主要是FN，少量FP位于其他层面。',
  'direction':'验证训练集的单模态困难组合、全局定位/上下文、模态缺失条件化的质量判断；可将训练时全模态教师的一致性作为独立实验。输出低可信区域并允许人工ROI或补充模态。不能保证G或LLM能恢复缺失观测。'},
 '00588':{
  'title':'00588｜ET不错，但背景被分成NCR拖低TC',
  'subtitle':'T1ce+T2：ET Dice=0.910；TC Dice=0.422，大块FP来自背景。',
  'observation':'GT TC6.152mL，预测19.499mL，FP14.084mL。GT背景→NCR达13.821mL，NCR预测14.066mL而GT仅0.210mL。TC假阳性中约99.4%来自背景；约91.2%的TC错误距离GT边界超过2mm。',
  'interpretation':'原图中一块GT未标注的T2高信号区被判成NCR。Comm4同输入TC Dice=0.867，Comm5为0.422，说明平均受益不等于每例受益。两个TC预测连通域都碰到GT，直接删除无重叠小连通域不能解决这块错误。',
  'direction':'优先验证背景硬负例、局部专家质量与空间beta/路由，让模型在GT外高信号处能够拒绝错误分支。需要保留joint/专家分支输出做干预；仅凭这张最终图和平均路由不能断言是哪位专家造成。'},
 '00171':{
  'title':'00171｜GT没有NCR，预测0.960mL全部是FP',
  'subtitle':'NCR Dice=0；多数错误是GT的ET被改判成NCR，不是新增肿瘤位置。',
  'observation':'GT NCR为0，预测0.960mL，故TP=0、FN=0、FP=0.960mL。其中0.939mL来自GT ET、0.021mL来自GT ED。该例WT Dice仍为0.874。',
  'interpretation':'按NCR类别看，这些体素都是FP；按WT看，它们仍在真实肿瘤内。空GT的Dice0需要和非空GT完全漏检区分。100例中有3例NCR空GT，全模态均有NCR预测；缺失组合42条空GT记录中28条有FP。',
  'direction':'单列空类FP体积和非空类Dice，训练中包含空NCR的完整ROI及类别负例；验证类别质量/校准。不要从测试集挑体积阈值，也不要简单删除所有小NCR或把NCR负点一律当成背景。'},
}


def rename_slide(s,title):
 old=s.title;s.title=title;s.native.title=title
 for t in s.ax.texts:
  if t.get_text()==old:t.set_text(title)
 s.native.nodes=[x.replace(escape(old),escape(title)) for x in s.native.nodes]


def title_note(s,text,y=6.55,color=bp.GRAY,size=17):
 s.text(.6,y,12.1,.48,text,size,color=color)


def metric_strip(s,r):
 m=r['primary_metrics'];parts=[('Dice',f'{m["dice"]:.3f}',bp.PURPLE),('GT',f'{m["ref_mm3"]/1000:.3f} mL',bp.INK),('TP',f'{m["tp_mm3"]/1000:.3f} mL','#168744'),('FP',f'{m["fp_mm3"]/1000:.3f} mL','#d83232'),('FN',f'{m["fn_mm3"]/1000:.3f} mL','#2663c8')]
 for i,(label,value,color) in enumerate(parts):
  x=.55+i*2.48;s.rect(x,6.43,2.35,.5,'#f1f5f9');s.text(x+.08,6.52,2.2,.32,label+' '+value,16,color=color,nowrap=True)


def case_slide(key,zoom=False):
 r=BYID[key];n=NARRATIVES[key]
 notes=n['observation']+'\n\n解释边界：'+n['interpretation']+'\n\n针对性改进（待验证）：'+n['direction']
 s=Slide(n['title'],n['subtitle'],notes,str(SRC))
 image=FIG/(f'case_{key}_zoom.png' if zoom else r['figure'])
 s.image(image,.25,1.53,12.8,4.78)
 metric_strip(s,r)
 return s


def paired_slide(key,title,subtitle,explanation):
 r=BYID[key]
 s=Slide(title,subtitle,explanation+'\n同一行使用同一坐标、同一背景MRI。比较模型独立训练，不能等同于在同一个checkpoint中切断Generalist的因果干预。',str(SRC))
 s.image(FIG/r['paired_figure'],.3,1.6,12.7,3.8)
 s.rect(.6,5.55,12.1,1.2,'#f2f5f9',bp.PURPLE)
 s.text(.8,5.76,11.7,.8,explanation,19,color=bp.PURPLE)
 return s


def make_report():
 lines=['**Legacy5 test100：失败病例与针对性改进**','','本轮优化原PPT，将完整测试证据和病例放在主报告，将通信代码、公式和权重图移至附录。原PPT保留。没有训练新模型、重跑推理、改GT或调整测试阈值。','',
 '**交付文件**','','- [优化版PPT](Legacy5_test100_失败病例与改进方案_v2.pptx)','- [PDF预览](Legacy5_test100_失败病例与改进方案_v2.pdf)','- [逐页讲解稿](讲解稿.md)','- [7例完整体素证据](analysis/selected_case_volume_evidence.json)','- [全体100×15统计](analysis/cohort_summary.json)','- [逐病例指标CSV](analysis/all_case_mask_metrics_enriched.csv)','','**测试范围与整体结果**','','100个独立患者、15种可用模态组合，共1500份已保存预测、7500条分区域记录；使用所指定Legacy5的checkpoint_best。这里是test100，不能与此前val80混为一表。','',
 '| 区域 | 全模态平均Dice % | missing14平均Dice % | missing14非空GT下Dice<0.5次数／患者数 |','|---|---:|---:|---:|']
 for reg in ['WT','TC','ET','ED','NCR']:
  a=SUMMARY['summary']['full'][reg];b=SUMMARY['summary']['missing14'][reg]
  lines.append(f'| {reg} | {a["dice_mean"]*100:.2f} | {b["dice_mean"]*100:.2f} | {b["low_dice_lt_0_5_nonempty"]}／{b["patients_with_low_dice"]} |')
 lines += ['', '上述次数是case-mask，不是独立患者。NCR空GT另算；nonempty NCR在missing14的平均Dice为62.49%。该100例ET最小真值为1.037mL，没有ET≤1mL病例。','','与现有Comm4比较，missing14三区域均值提高0.3390个百分点；患者配对bootstrap 95%区间约[0.1210,0.5849]个百分点。65例患者均值提高、35例下降。全模态差为−0.0365个百分点，区间跨0。区间只反映当前seed0固定模型的患者抽样，不包含训练随机性。','',
 '**先读懂TP、FP、FN**','','- TP，绿色：当前目标区域分对的体素，是正确部分。','- FP，红色：预测属于当前目标，GT不属于；可能是背景，也可能是其他真实肿瘤类别。','- FN，蓝色：GT属于当前目标，预测没分成该目标；可能被分为背景，也可能被分为其他肿瘤类别。','',r'\[\mathrm{Dice}=\frac{2TP}{2TP+FP+FN}.\]','','错误类别随目标区域定义变化。例如ET→NCR对ET是FN，但按WT可能仍是TP。','','**7例的完整3D指标**','','| 病例／输入 | 目标 | Dice | GT mL | TP mL | FP mL | FN mL |','|---|---|---:|---:|---:|---:|---:|']
 for r in CASES:
  m=r['primary_metrics'];lines.append(f'| {r["case_id"][-5:]}／{r["modalities"]} | {r["region"]} | {m["dice"]:.3f} | {m["ref_mm3"]/1000:.3f} | {m["tp_mm3"]/1000:.3f} | {m["fp_mm3"]/1000:.3f} | {m["fn_mm3"]/1000:.3f} |')
 for r in CASES:
  key=r['case_id'][-5:];n=NARRATIVES[key]
  lines += ['',f'**{n["title"]}**','',n['observation'],'',f'![GT、预测及错误对照](figures/{r["figure"]})','',n['interpretation'],'','改进假设：'+n['direction']]
  if key in ['00102','00243','00588']:
   lines += ['',f'![配对比较](figures/{r["paired_figure"]})']
  if key=='00102':lines += ['','![ET局部放大](figures/case_00102_zoom.png)']
 lines += ['','**改造顺序与现有代码状态**','','1. 先验证已有FeatureLocal/FeatureComm新类：代码中已经实现专家→joint局部特征注入，但本目录没有找到这些类的训练结果；不能说本次Legacy5已用它，或它已经提高Dice。','2. 单独研究空间输出gate：当前w按patch共享、beta跨病例共享；尝试局部w(v)/beta(v)，允许背景硬负例处保留更可靠分支。其收益仍需train/val验证。','3. 针对00102/00111建立双向类别混淆的训练ROI，针对00493/00588建立背景硬负例，针对00242验证ED范围/边界采样。保持FP与FN分别监控。','4. 交互修正用于个案：已有接口和训练入口，真实修正器仍需训练；标明目标类和替换类。例如“ET负点”不等于背景点。','',
 '本次分析不能从最终mask反推出某个专家导致错误。需要保存joint、原始/修正专家输出并作输出边/消息边的固定权重干预，再定位改进环节。现有ExclusiveHierarchyLoss已包含互斥与层级约束，不重复把同名loss当作新增方案。','',
 '**后续实验与验证方式**','','以train/独立val选择采样、阈值和新结构；病例ID只用于复现本次展示，不作为训练规则。先比较旧Local5/Comm5与已实现FeatureLocal5/FeatureComm5，同预算；空间输出gate和质量监督另列消融。若两个分支都获益，不强行归因于通信。该test100已经用于错误分析，后续应说明这种选择过程，独立新数据用于更强泛化结论。','',
 '**可复核性与限制**','','7例中GT、显示MRI和预测的形状与affine一致，标签均为内部0/BG、1/ED、2/NCR、3/ET；原始文件hash与评估记录一致。重算全部5个区域的3D指标与保存CSV相符。图像仅做RAS轴重排，无插值配准。统计的距离/连通域定义与切片选择均保存到JSON。','',
 '图中选层依据GT/误差，只用于事后分析；某层可只显示FN，其他层仍可能存在FP。体积和Dice是全3D统计。7例按失败类型选择，用于解释，不代表随机临床样本；几何核查不等于证明GT语义一定正确。没有因测试病例修改标签或模型。','',
 '当前评估没有保存概率图，本次未进行概率校准或固定权重分支干预。因此“局部可靠性不足”等属于待验证解释，不能从最终硬mask和平均路由直接推断专家因果贡献。四专家/全模态配对预测的指标和文件hash另见[比较核查](analysis/comparison_and_limits_verification.json)。','',
 'PPT普通文字可编辑，图表/公式为清晰图片。PDF/PNG来自同一版式定义；当前环境无Office原生渲染器，已检查OOXML资源关系并检查预览。']
 (HERE/'README.md').write_text('\n'.join(lines)+'\n')


def main():
 # Prepare the original explanations, retaining a concise subset as appendices.
 table,check=bp.aggregate();data=bf.read_data()
 bf.architecture();bf.receiver();bf.attention_figure(data);bf.coefficients(data)
 bp.build_slides(table,check)
 old=list(bp.SLIDES);bp.SLIDES.clear()
 keep={1,2,4,7,8,9,10,12,13,15,16,18}
 for i,s in enumerate(old):
  if i not in keep:plt.close(s.fig)
 s=Slide('Legacy5 test100：哪里分错，下一步改什么','100例 × 15种输入组合｜GT、预测、TP/FP/FN与代码改进',
         '本次以指定Legacy5的完整test100为依据，重新组织报告。主报告先展示总体结果，再展示七类可复核病例及对应的改进假设；代码公式和权重图放入附录。原PPT保留。',str(AN/'cohort_summary.json'))
 s.text(.7,2,12,1.25,'从“平均Dice提高”\n走到“具体错误在哪里、该改哪一层”',30,bold=True,color=bp.BLUE)
 s.panel(.7,3.8,11.95,2.1,'这次新增的证据','1500份预测的总体统计；7例MRI/GT/预测对照；FP/FN来源的逐体素核查；四/五专家与缺失/全模态配对。',size=23)
 s.text(.75,6.35,11.8,.45,'绿色TP是分对；红色FP是多分；蓝色FN是漏分。所有体积按完整3D统计。',18,color=bp.GRAY)

 s=Slide('分析范围：测试、预测与GT已经对齐','本次使用checkpoint_best；没有重训、重跑推理或修改GT。',
         '完整test100 manifest为complete；100病例15mask，1500份预测7500条区域指标。两个模型的病例、输入、GT、TTA和滑窗协议匹配。七例独立核查原始NIfTI形状、affine、标签及hash，并重算全部五区域指标与CSV一致。可视图标准化到RAS，仅做重排/翻转。',str(AN/'selected_case_volume_evidence.json'))
 s.panel(.55,1.8,5.95,3.7,'全体统计','100个独立患者\n15种物理模态组合\n1500份已有预测\nWT / TC / ET / ED / NCR\n病例与模态组合分别统计',bp.BLUE,21)
 s.panel(6.75,1.8,6,3.7,'七例体素核查','GT / 预测 / MRI几何一致\nGT、MRI、预测hash匹配\n重算5区域指标与原CSV一致\n按相同切片和裁剪展示\nGT选层仅用于事后分析',bp.PURPLE,21)
 title_note(s,'体素方向、选层、裁剪、混淆矩阵、距离和连通域定义均保存在证据JSON。',6.05,size=20)

 method=old[2];rename_slide(method,'当前模型：通信修正专家，最后在logits层融合');bp.SLIDES.append(method)

 s=Slide('四专家对照有效：平均提高，也有个案退步','以下是完整test100的WT/TC/ET三区域均值；不与val80混用。',
         json.dumps(SUMMARY['comparison'],ensure_ascii=False)+'\n四专家CommV2与五专家Legacy相同通信/损失/预算。增加的是完整Generalist分支；不能把总体差归因到其中某一条消息或只归因于更多输入。置信区间按患者配对重采样5000次，不含训练seed变化。',str(AN/'cohort_summary.json'))
 for y,group,labelname in [(1.9,'full','全模态'),(3.65,'missing14','14种缺失组合')]:
  c=SUMMARY['comparison'][group];ci=c['paired_patient_bootstrap95_pp']
  s.rect(.6,y,12.1,1.45,'#f2f5f9');s.text(.8,y+.15,3.1,.5,labelname,24,color=bp.BLUE,bold=True)
  s.text(4.05,y+.13,8.3,.6,f'Comm4  {c["Comm4"]*100:.4f}%   →   Comm5  {c["Comm5"]*100:.4f}%',24)
  s.text(4.05,y+.8,8.3,.5,f'差值 {c["delta_pp"]:+.4f} 个百分点；配对95%区间 [{ci[0]:+.3f}, {ci[1]:+.3f}]',17,color=bp.PURPLE)
 title_note(s,'missing14：65例患者均值提高、35例下降。增加Generalist的收益并不覆盖每个病例。',5.85,size=21)

 s=Slide('均值之外：NCR和缺失输入仍有明显困难','低分次数按case-mask计算；同一个患者可以重复出现。',
         '全模态WT/TC/ET均值分别92.33/93.32/89.11%。missing14非空GT下低于0.5的次数：WT25(7患者)、TC84(18)、ET132(27)、ED112(28)、NCR424(66)。NCR的空GT另报；非空GT的missing14平均Dice62.49%。',str(AN/'cohort_summary.json'))
 s.image(FIG/'08_cohort_overview.png',.45,1.7,12.35,4.2)
 title_note(s,'本测试集ET最小1.037mL，ET≤1mL为0例；不要把所有低分都称为“微小ET失败”。',6.25,size=19)

 s=Slide('缺失哪种输入，平均结果怎样变化？','每行仍是同一批100患者；图为平均Dice，不是专家路由权重。',
         '该图按15种物理模态组合展示WT/TC/ET均值。T1-only ET均值59.99%，全模态ET89.11%。这是不同输入组合的描述性对照，不把模态数量差异忽略后称某模态独立因果作用。00102和00493即使全模态仍可失败，因此不能把全部错误解释为缺模态。',str(AN/'by_mask_region_summary.csv'))
 s.image(FIG/'09_dice_by_mask.png',.35,1.5,7.45,5.5)
 s.panel(8.15,1.8,4.55,4.7,'读图时看什么','T1-only的ET平均约60.0%\n全模态ET平均约89.1%\n\n缺失组合会放大困难\n但全模态也有失败病例\n需继续看具体FP/FN来源',bp.BLUE,20)

 s=Slide('怎样读错误图：颜色针对当前目标类别定义','GT标签色：ED青色、NCR紫色、ET橙色；错误色另外编码。',
         'TP=GT与预测当前类别的交集，为正确部分；FP=预测属于目标但GT不属于，FN=GT属于目标但预测没分成目标。FP可能来自背景，也可能来自别的真实肿瘤类别。ET被分成NCR对ET为FN，对WT仍可能是TP。图上切片与3D统计不等同。',str(SRC))
 s.panel(.55,1.8,3.95,2.65,'绿色 TP','分对的目标区域\nGT有，预测也有\n这是正确部分。','#168744',22)
 s.panel(4.7,1.8,3.95,2.65,'红色 FP','多分了当前类别\nGT没有，预测有\n可来自背景或其他类别。','#d83232',22)
 s.panel(8.85,1.8,3.95,2.65,'蓝色 FN','漏掉当前类别\nGT有，预测没分对\n也可能被判成另一类别。','#2663c8',22)
 s.formula(r'\mathrm{Dice}=\frac{2TP}{2TP+FP+FN}',.7,4.8,11.9,1.1,34)
 title_note(s,'例如ET→NCR：对ET是FN；按整个肿瘤WT看，这个位置仍可能分对。',6.3,size=21)

 case_slide('00493')
 case_slide('00242')
 case_slide('00102',zoom=True)
 paired_slide('00102','00102｜五专家比四专家差，差在ET类别','同一输入、同一位置：Comm4 ET Dice=0.458，Comm5=0.028。',
              '这里证明的是两个已训练模型的局部差异。还需保存joint/各专家分支并做固定权重干预，才能判断哪条融合路径造成退步。')
 case_slide('00111')
 case_slide('00243')
 paired_slide('00243','00243｜同一患者：T1-only与全模态的差别','T1-only WT Dice=0；全模态WT Dice=0.907。背景T1只用于对齐显示。',
              '85.827mL病灶在单模态条件下全部漏掉，不能解释为小目标未采到。先研究缺失证据下的定位/可靠性，再评价补模态或人工ROI的收益。')
 case_slide('00588')
 paired_slide('00588','00588｜平均收益没有阻止NCR大块假阳性','同为T1ce+T2：Comm4 TC Dice=0.867，Comm5=0.422。',
              'ET仍较好，TC退步主要来自NCR背景假阳性。两个TC连通域都接触GT；仅删无重叠小连通域不能解决此例。')
 case_slide('00171')

 s=Slide('错误不是一种：先把FP/FN来源拆开','同样低Dice，对应的改进方向可以相反。',
         '00493/00588主要有背景假阳性；00242主为ED范围欠分割；00102与00111是双向内部类别混淆；00243是缺失输入下完整病灶定位失败；00171是空NCR的类别假阳性。不能用单一召回优先、边界loss或小连通域删除覆盖全部。',str(SRC))
 rows=[('背景误检','00493 / 00588','训练硬负例；局部可靠性/空间输出gate'),
       ('ED范围欠分割','00242','ED分层采样；细尺度范围/边界修正'),
       ('ET ↔ NCR/ED','00102 / 00111','双向类别混淆ROI；多模态局部特征'),
       ('缺失时定位失败','00243','全局定位/上下文；不确定性与交互ROI'),
       ('空类/小类','00171','空GT单报FP体积；类别校准与负例')]
 y=1.85
 for a,b,c in rows:
  s.rect(.6,y,12.1,.8,'#f2f5f9');s.text(.75,y+.18,2.55,.45,a,21,color=bp.BLUE,bold=True)
  s.text(3.2,y+.2,2.55,.45,b,17,nowrap=True);s.text(5.9,y+.16,6.6,.58,c,18);y+=.93
 title_note(s,'以上为可验证的改进假设；这些最终预测不能单独证明某位专家是错误源头。',6.72,size=18)

 s=Slide('针对当前代码：先动哪几个位置？','已有特征注入与新的空间输出门控，需要分开验证。',
         'Legacy5的router是B×3×5、beta为三个全局标量；joint中间特征没有读专家。已有feature_injection包会由joint局部query读取同位置可用专家特征，之后继续decoder。对应FeatureLocal300/FeatureComm300已实现，但本结果目录没有找到训练结果。空间输出w(v)/beta(v)与质量监督不是当前Legacy5功能，也不等同已有feature injection。',str(bf.SOURCE/'agent_v2/feature_injection/network.py')+':28\n'+str(bf.SOURCE/'agent_v2/feature_injection/blocks.py')+':39')
 s.panel(.55,1.8,5.95,3.9,'优先验证：已有特征注入','FeatureLocal300 / FeatureComm300\njoint局部特征作query\n同位置可用专家作key/value\n残差注入后继续解码\n代码已实现，质量收益未验证',bp.BLUE,20)
 s.panel(6.75,1.8,6,3.9,'另做消融：空间输出门控','当前w在同一patch内固定\n当前beta跨病例和位置固定\n试验w(v) / beta(v)局部变化\n尤其检查背景FP处是否更可靠\n新增质量目标另列实验',bp.PURPLE,20)
 title_note(s,'先确认分支自身是否提供正确证据；更多特征或更大权重也可能放大错误。',6.25,size=20)

 s=Slide('训练改进要同时看两种相反错误','00102需要补ET；00111又需要抑制错误ET。',
         '当前ExclusiveHierarchyLoss已包含区域基础损失、互斥类别Dice/空类FP项及层级惩罚。GT内部类别仍会混淆，不能只说再加互斥loss。训练时用外折或独立验证样本建立双向混淆ROI，配对正负样本；同时记录ET FN、NCR→ET和BG→NCR，避免用总体均值掩盖副作用。针对ED范围也需同时监控FP病例。',str(bf.SOURCE/'baseline/blocks.py')+':34\n'+str(bf.SOURCE/'sampling.py')+':98')
 s.panel(.55,1.8,5.95,3.7,'采样和修正监督','训练集外折预测挖掘困难ROI\nET / NCR / ED双向类别样本\n背景高信号硬负例\nED范围与边界的分层样本\n真值只在train监督时使用',bp.BLUE,20)
 s.panel(6.75,1.8,6,3.7,'逐项验收，避免错误转移','ET漏分减少时，ET误分是否增加？\n抑制FP时，真实小类是否被删？\nED范围改善时，远处FP是否增加？\n空GT与非空GT分别报告\n不要同时更换多项机制',bp.ORANGE,20)
 title_note(s,'当前没有启用专门的类分层采样；原nnUNet前景采样不等于已覆盖这些困难类型。',6.05,size=19)

 s=Slide('人工修正：按错误类型给提示，不把负点当背景','已有交互后端和训练入口；真实修正器仍需要训练。',
         '针对00102可在漏分ET给正点；00111若确认为NCR，应提供明确NCR替换标签或目标类的负点；00588背景FP可给明确背景负例；00243给病灶ROI与前景点。ET负点只否定ET，不自动否定WT/TC。推理时只迭代局部预测，不自动启动主干训练。人工确认点只提供稀疏监督，未复核区域不是GT。',str(bf.SOURCE/'interactive'))
 s.panel(.55,1.8,5.95,3.65,'当前病例的即时纠错','漏ET：目标ET的正点\n类别错：明确要改成哪一类\n背景FP：背景负点或画笔\n整块漏检：ROI＋前景点\n局部修改、保留历史、可撤回',bp.BLUE,20)
 s.panel(6.75,1.8,6,3.65,'反馈训练的边界','先训练并验证局部修正器\n保存人工确认的标签范围\n其余体素保持未知/伪标签身份\n离线混合原数据再训练\nLLM解析意图，不自动制造真值',bp.PURPLE,20)
 title_note(s,'本轮只分析和制作PPT；没有用测试GT生成实际推理提示，也没有改写任何预测。',6.05,size=19)

 s=Slide('下一步实验：用val选择，保留清楚的归因','先验证一个机制，参数和阈值不在这些test病例上挑。',
         'A已有四/五专家为Generalist主对照。B旧Local5/Comm5 vs FeatureLocal5/FeatureComm5，同训练预算。C固定backbone和loss单测空间输出gate。D再加入训练ROI采样或类别质量监督。使用独立val80选结构/阈值/采样，后续独立数据验证；该test100已参与错误分析，要说明选择过程。保留所有患者，病例ID仅作复现，不作规则。',str(AN/'cohort_summary.json'))
 steps=[('A','已有：Comm4 ↔ Comm5','Generalist完整分支是否有用'),
        ('B','旧Local/Comm ↔ FeatureLocal/Comm','专家特征注入是否有用'),
        ('C','固定其他项，新增空间输出gate','局部采用比例是否更可靠'),
        ('D','再测困难ROI/类别质量监督','FP/FN和类别混淆是否同时改善')]
 y=1.8
 for n,name,question in steps:
  s.rect(.6,y,12.1,.97,'#f2f5f9');s.text(.8,y+.15,.6,.6,n,26,color=bp.BLUE,bold=True)
  s.text(1.6,y+.15,6.4,.55,name,21);s.text(8.0,y+.18,4.4,.55,question,18);y+=1.14
 title_note(s,'报告full/missing14、各区域FP/FN、类别混淆、小/空类、退步病例及成本；不只报一个平均值。',6.5,size=18)

 s=Slide('本次结果支持的判断','观察到的错误已经定位；具体机制原因仍需分支干预。',
         '本次的可复核事实包括：missing14总体优于Comm4但35患者均值下降；NCR和ET类别错误仍明显；七类体素错误不同；现有代码在patch内无空间路由，主干未接收专家中间特征。不能仅凭病例图证明Generalist因果伤害、某模态永远不可靠、或新feature/LLM必然改善。后续改进均为独立可验证实验。',str(SRC))
 s.text(.7,1.85,12,3.5,'1  平均提升存在，局部退步也存在。\n\n2  先区分背景FP、类别错分、范围FN和缺失定位。\n\n3  用局部可靠性、特征交互和针对性训练分别验证。\n\n4  每个改动都检查是否把一种错误换成另一种错误。',24,color=bp.BLUE)
 s.text(.75,6.05,11.8,.6,'后附：原模型专家组成、QKV、修正器、w/beta权重图、forward和梯度代码。',20,color=bp.GRAY)

 # Retain essential code/weight pages as appendices, renumbered once at export.
 appendices=[(1,'专家组成与实际Legacy开关'),(4,'通信Q/K的公式和代码'),(7,'专家内部完整修正流程'),
             (8,'67通道残差修正'),(9,'A、w、beta与最终系数'),(10,'15种组合的专家内部权重'),
             (12,'三个区域的真实beta'),(13,'包含主干的最终系数热图'),(15,'通信注意力与输出路由的差别'),
             (16,'forward：输出层在哪里融合'),(18,'最终损失如何回传主干')]
 for j,(i,title) in enumerate(appendices,1):
  page=old[i];rename_slide(page,f'附录{j:02d}｜{title}');bp.SLIDES.append(page)
 # Put the full field-of-view image for the zoomed ET case in an appendix.
 s=Slide('附录12｜00102完整视野与另一方向','局部放大用于看清类别；此页补充更大视野。',
         NARRATIVES['00102']['observation']+'\n完整3D指标包括局部放大图范围以外的FP/FN。',str(SRC))
 s.image(FIG/BYID['00102']['figure'],.25,1.55,12.8,4.8);metric_strip(s,BYID['00102'])

 for i,page in enumerate(bp.SLIDES,1):
  page.n=i
  oldfooter='Legacy5 代码讲解与真实权重分析  |  2026-10-21'
  newfooter='Legacy5 test100：病例误差与改进方案  |  2026-10-21'
  for t in page.ax.texts:
   if t.get_text()==oldfooter:t.set_text(newfooter)
  page.native.nodes=[x.replace(escape(oldfooter),escape(newfooter)) for x in page.native.nodes]
 bp.export();make_report()
 print(json.dumps({'main_slides':len(bp.SLIDES)-12,'appendix_slides':12,'total':len(bp.SLIDES),'output':str(HERE)},ensure_ascii=False))


if __name__=='__main__':main()
