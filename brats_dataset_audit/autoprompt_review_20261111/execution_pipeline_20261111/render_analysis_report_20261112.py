"""Write a human-readable result review from the independently audited summary."""
from pathlib import Path
from collections import Counter,defaultdict
import csv
import html
import json
import os

os.environ.setdefault('MPLCONFIGDIR','/tmp/brats_autoprompt_analysis_mpl_20261112')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE/'runs/quick_point_e10_r1_09bfbee739'
OUT=RUN/'predictions'
CODE=Path('/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/autoprompt_v1')
D=json.loads((OUT/'summary.json').read_text())
teacher_records=json.loads((RUN/'teacher/train320/dataset.json').read_text())['records']
for entry in D['teacher_diagnostics']['response_summary']:
    rows=[r for r in teacher_records if entry['action']=='ALL' or (r['teacher_prompt'] is not None and
          r['teacher_prompt']['head']+('+' if r['teacher_prompt']['positive'] else '-')==entry['action'])]
    for region in ('WT','TC','ET','ED','NCR'):
        entry[region+'_paired_n']=sum(r['actual_response'] is not None and r['actual_response']['delta_dice'][region] is not None for r in rows)


def csv_read(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))


def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|']+
        ['|'+'|'.join(str(x) for x in r)+'|' for r in rows])


def group(split,budget,region):
    return next(g for g in D['groups'] if (g['split'],g['budget'],g['region'])==(split,budget,region))


def pct(v,places=4):return f'{100*v:.{places}f}' if v is not None else '未定义'


def savefig(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=190,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)


prompt_data=csv_read('per_prompt_diagnostics.csv')
canonical_gt={'WT+':'ED','WT-':'BG','TC+':'NCR','TC-':'ED','ET+':'ET','ET-':'NCR'}
for row in prompt_data:
    row['teacher_transition_action_correct']=row['gt_class']==canonical_gt[row['action']]
with (OUT/'per_prompt_diagnostics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(prompt_data[0]));w.writeheader();w.writerows(prompt_data)
for split in ('val80','test100'):
    rows=[r for r in prompt_data if r['split']==split]
    D['prompt_diagnostics'][split]['teacher_transition_correct_prompts']=sum(r['teacher_transition_action_correct'] for r in rows)
    D['prompt_diagnostics'][split]['teacher_transition_action_precision']=float(np.mean([r['teacher_transition_action_correct'] for r in rows]))
for group_row in D['action_precision_summary']:
    rows=[r for r in prompt_data if r['split']==group_row['split']
          and (group_row['action']=='ALL' or r['action']==group_row['action'])
          and (group_row['round']=='ALL' or int(r['round'])==group_row['round'])]
    group_row['teacher_transition_correct_prompts']=sum(r['teacher_transition_action_correct'] for r in rows)
    group_row['teacher_transition_action_precision']=float(np.mean([r['teacher_transition_action_correct'] for r in rows]))
with (OUT/'action_precision_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(D['action_precision_summary'][0]));w.writeheader();w.writerows(D['action_precision_summary'])


plt.rcParams.update({'font.size':13,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(14,4.5))
for ax,region in zip(axes,['WT','TC','ET']):
    for split,colour in [('val80','#007D85'),('test100','#BD6234')]:
        ax.plot([0,1,3,5],[group(split,b,region)['mean_dice']*100 for b in [0,1,3,5]],
            '-o',color=colour,label=split,lw=2)
    ax.set_title(region,weight='bold');ax.set_xticks([0,1,3,5]);ax.set_xlabel('Automatic point budget')
    ax.set_ylabel('Mean 3D Dice (%)');ax.grid(alpha=.2)
axes[0].legend();fig.tight_layout();savefig(fig,'WT_TC_ET_budget_curves')

fig,axes=plt.subplots(1,2,figsize=(12.5,4.5))
for ax,region in zip(axes,['ED','NCR']):
    for split,colour in [('val80','#007D85'),('test100','#BD6234')]:
        ax.plot([0,1,3,5],[group(split,b,region)['mean_dice']*100 for b in [0,1,3,5]],'-o',color=colour,label=split,lw=2)
    ax.set_title(region,weight='bold');ax.set_xticks([0,1,3,5]);ax.set_xlabel('Automatic point budget')
    ax.set_ylabel('Mean 3D Dice (%)');ax.grid(alpha=.2)
axes[0].legend();fig.tight_layout();savefig(fig,'ED_NCR_side_effects')

actions=['WT+','WT-','TC+','TC-','ET+','ET-']
fig,axes=plt.subplots(1,2,figsize=(13.5,4.7))
x=np.arange(6)
for j,(label,counts,colour) in enumerate([
    ('train teacher',D['teacher_diagnostics']['action_distribution'],'#8193A4'),
    ('val80 policy',D['prompt_diagnostics']['val80']['action_distribution'],'#007D85'),
    ('test100 policy',D['prompt_diagnostics']['test100']['action_distribution'],'#BD6234')]):
    total=sum(counts.values());axes[0].bar(x+(j-1)*.25,[100*counts.get(a,0)/total for a in actions],width=.24,label=label,color=colour)
axes[0].set_xticks(x,actions);axes[0].set_ylabel('Share of all prompts (%)');axes[0].legend(fontsize=10)
axes[0].set_title('Action distribution: teacher vs learned policy')
for j,split in enumerate(['val80','test100']):
    rows=[r for r in D['action_precision_summary'] if r['split']==split and r['round']=='ALL' and r['action']!='ALL']
    lookup={r['action']:r for r in rows}
    vals=[100*lookup[a]['prompt_precision'] if a in lookup else np.nan for a in actions]
    axes[1].bar(x+(j-.5)*.34,vals,width=.32,label=split,color=['#007D85','#BD6234'][j])
axes[1].set_xticks(x,actions);axes[1].set_ylim(0,105);axes[1].set_ylabel('Selected point correct for its head/polarity (%)')
axes[1].set_title('Retrospective prompt precision (GT used only here)');axes[1].legend()
fig.tight_layout();savefig(fig,'action_distribution_and_precision')

fig,ax=plt.subplots(figsize=(8,4.3))
ax.plot([r['epoch'] for r in D['training_history']],[r['train_loss'] for r in D['training_history']],'-o',color='#007D85')
ax.set_xlabel('Epoch');ax.set_ylabel('Supervised training loss');ax.set_title('Training loss only: no validation checkpoint selection')
ax.grid(alpha=.2);fig.tight_layout();savefig(fig,'training_loss')

prompts=csv_read('per_prompt_diagnostics.csv')
long=csv_read('per_case_metrics_all_regions.csv')
first_groups=[]
for split in ('val80','test100'):
    for correct in (True,False):
        points=[r for r in prompts if r['split']==split and r['round']=='1' and (r['binary_prompt_correct']=='True')==correct]
        ids={r['case_id'] for r in points}
        rows=[r for r in long if r['split']==split and r['case_id'] in ids and r['budget']=='1']
        item={'split':split,'first_point_correct':correct,'n_cases':len(ids)}
        for region in ('WT','TC','ET','ED','NCR'):
            vals=[float(r['delta_pp']) for r in rows if r['region']==region and r['delta_pp']]
            item[region+'_mean_delta_pp']=float(np.mean(vals)) if vals else None
        first_groups.append(item)
with (OUT/'first_prompt_correctness_vs_outcome.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(first_groups[0]));w.writeheader();w.writerows(first_groups)

sections=['# 自动提示运行结果与后续训练调整分析（2026-11-12）',
f'分析目录：`{OUT}`。本次只读取已有结果，在CPU重算指标、核对文件、进行事后诊断；没有训练、调用分割模型或改写任何预测。',
'## 1. 已完成范围与判定',
'这次是训练过的自动点提示器（point），不是此前用GT生成点/框的oracle实验。train320生成1轮教师轨迹、320个训练状态，提示器训练10epochs；val80与test100各完成全部病例的无GT自动推理。每例保存0/1/3/5预算。原LegacyV2和nnInteractive未更新权重，GT只在训练教师与预测结束后的评分/本次诊断中使用。',
'`RESULTS.json`记录2026-11-12 12:17:57 CST完成。README中的“修复时尚未产生test Dice”是当时的状态，当前成绩以本次保存预测和重算汇总为准。流水线执行完成，不等于纠错质量达标。',
table(['集合','病例','保存mask','提示动作','停止情况'],[[s,D['coverage'][s]['complete_cases'],D['coverage'][s]['expected_masks'],D['prompt_diagnostics'][s]['n_prompts'],str(D['prompt_diagnostics'][s]['stop_reasons'])] for s in ('val80','test100')]),
'**核心结论：本版本平均上越改越差；五次提示不应被当成已证明有效的默认方案。WT/TC/ET在val和test都出现均值下降，ET和NCR最明显。**',
'## 2. 整体Dice与退步比例']
for split in ('test100','val80'):
    sections.append('### '+split+'：每个病例等权，三维Dice %')
    sections.append(table(['预算','WT','TC','ET','ED','NCR','WT/TC/ET均值'],[
        [b,*[pct(group(split,b,r)['mean_dice']) for r in ('WT','TC','ET','ED','NCR')],
         pct(next(g for g in D['macro_WT_TC_ET'] if g['split']==split and g['budget']==b)['mean_dice'])] for b in (0,1,3,5)]))
    sections.append(table(['区域','0→5变化pp','提高病例','退步病例','不变病例'],[
        [r,f"{group(split,5,r)['mean_delta_pp']:+.6f}",group(split,5,r)['improved'],group(split,5,r)['worsened'],group(split,5,r)['unchanged']] for r in ('WT','TC','ET','ED','NCR')]))
sections += ['![WT/TC/ET](WT_TC_ET_budget_curves.png)',
'区域空真值处理沿用原实现：预测和GT均为空时Dice为未定义，不静默填1。GT为空而存在误报时Dice为0。主表保留原有效分母，另列GT阳性分层：',
table(['集合/区域','GT阳性n','GT空n','阳性Dice0%','阳性Dice5%','GT空误报体积0→5 mm³'],[
    [s+'/'+r,group(s,0,r)['gt_positive_n'],group(s,0,r)['gt_empty_n'],pct(group(s,0,r)['gt_positive_mean_dice']),pct(group(s,5,r)['gt_positive_mean_dice']),
     str(group(s,0,r)['gt_empty_fp_mm3_mean'])+' → '+str(group(s,5,r)['gt_empty_fp_mm3_mean'])] for s in ('val80','test100') for r in ('ET','NCR')]),
'## 3. 每个病例的结果在哪里',
'- `test100_per_case_WT_TC_ET_0_1_3_5.csv`：100例；每例WT、TC、ET各有0/1/3/5四列，并列出五次提示后的Δpp、三头均值与实际提示数。',
'- `val80_per_case_WT_TC_ET_0_1_3_5.csv`：相同格式的80例验证结果。',
'- `test100_per_case_summary.json` / `val80_per_case_summary.json`：逐例完整五区域TP/FP/FN、Dice、实际预算与保存mask路径。',
'- `per_case_metrics_all_regions.csv`：180×4×5=3600条逐例-预算-区域记录，Dice为0—1原始精度。',
'- `summary.html`：可在浏览器搜索病例、切换集合，并按五次提示后的三头均值变化排序。',
'- 每例原始动作仍在 `test100/病例号/prediction.json` 或 `val80/病例号/prediction.json`，NIfTI仍为 `budget_0/1/3/5.nii.gz`。']
for split in ('test100','val80'):
    rows=csv_read(split+'_per_case_WT_TC_ET_0_1_3_5.csv')
    rows.sort(key=lambda r:float(r['macro_delta5_pp']))
    sections.append('### '+split+'：三头均值下降最多的10例（回顾性诊断）')
    sections.append(table(['病例','WT Δpp','TC Δpp','ET Δpp','三头均值 Δpp'],[
        [r['case_id'],*[f'{float(r[k]):+.4f}' for k in ('WT_delta5_pp','TC_delta5_pp','ET_delta5_pp','macro_delta5_pp')]] for r in rows[:10]]))
sections += ['## 4. 自动提示本身哪里出了问题',
'事后用GT检查点的二值含义：正点应满足GT属于该head，负点应满足GT不属于该head。解码器已要求落点当前预测与操作相反；因此这是有限提示的正确性诊断，不是把GT传给原推理器，也不是临床Dice收益的替代指标。',
table(['来源','WT+','WT−','TC+','TC−','ET+','ET−'],[
    ['train教师',*[D['teacher_diagnostics']['action_distribution'].get(a,0) for a in actions]],
    *[[s,*[D['prompt_diagnostics'][s]['action_distribution'].get(a,0) for a in actions]] for s in ('val80','test100')]]),
table(['集合','动作','点数','正确点数','正确率%','平均未校准分数'],[
    [r['split'],r['action'],r['n_prompts'],r['correct_prompts'],f"{100*r['prompt_precision']:.3f}",f"{r['mean_score']:.6f}"]
    for r in D['action_precision_summary'] if r['round']=='ALL']),
'![动作分布与正确率](action_distribution_and_precision.png)',
'动作分布显著偏向ET负点，而教师主要是WT正/负。模型分数是`sigmoid(point)×sigmoid(error)`，不是预计Dice收益或已校准正确概率。GT检查能直接区分“分数高”与“该处真的该删/加”。只在已经选出的点上检查，不能把该统计当成完整模型的ROC/AUPRC。',
'上述正确率只是“对所选二值head的正负含义成立”，并不要求动作与GT原子类别对应的教师转换规则完全一致。例如当前ET而GT是ED，ET负点在二值意义上可以成立，但教师规则应给TC负点，才能直接跨到ED。按与训练教师相同的层级转换动作核对，结果更低：',
table(['集合','二值head含义正确','与教师转换规则一致'],[
    [s,f"{D['prompt_diagnostics'][s]['correct_prompts']}/{D['prompt_diagnostics'][s]['n_prompts']} ({100*D['prompt_diagnostics'][s]['prompt_precision']:.2f}%)",
     f"{D['prompt_diagnostics'][s]['teacher_transition_correct_prompts']}/{D['prompt_diagnostics'][s]['n_prompts']} ({100*D['prompt_diagnostics'][s]['teacher_transition_action_precision']:.2f}%)"] for s in ('val80','test100')]),
'第一轮还没有历史提示，val80也只有3/80个点在二值意义上正确，test100为8/100。因此不能把失败全部归因于第2—5轮状态分布差异；首轮的定位/动作学习和泛化问题已经存在。先做train8小样本过拟合验收，检查动作通道、点/错误监督、粗格与原网格坐标、同一训练样本的落点正确率。该检查只验证能否学会训练样本，不当作泛化成绩；通过后再检验未见患者。',
'第一轮点正确与否的结果分层如下。两组病例不同，这是相关性分析，不是随机化因果对照；正确点也不保证附近三维区域都应修改。',
table(['集合','首点正确?','病例数','WT Δpp','TC Δpp','ET Δpp','NCR Δpp'],[
    [r['split'],r['first_point_correct'],r['n_cases'],*[f"{r[k+'_mean_delta_pp']:+.5f}" if r[k+'_mean_delta_pp'] is not None else '无' for k in ('WT','TC','ET','NCR')]] for r in first_groups]),
'## 5. 改动了哪些正确体素：ET与NCR的连带损伤',
'下表从M0→M5的已保存体素逐一重算。GT只在这个回顾性分析中使用，未用于决定保留或回退任何预测。',
table(['集合','GT-ET真阳性被删','ET假阳性被清除','原正确ET→NCR'],[
    [s,D['prompt_diagnostics'][s]['budget5_GT_ET_TP_removed'],D['prompt_diagnostics'][s]['budget5_GT_ET_FP_removed'],D['prompt_diagnostics'][s]['budget5_gt_ET_changed_to_NCR']] for s in ('val80','test100')]),
'`voxel_edit_audit.csv`逐例列出误改正确体素、修好错误体素、各区域真阳性误删/假阳性删除/真阳性补入/假阳性新增；`voxel_transition_counts.csv`进一步按初始类、最终类、GT类拆分。应结合这两类表评价ET收益与NCR代价。',
'## 6. 教师轨迹是否真的有效，以及监督目标缺了什么',
f"教师数据：{D['teacher_diagnostics']['metadata']['patients']}病例、{D['teacher_diagnostics']['metadata']['states']}状态、每例最多{D['teacher_diagnostics']['metadata']['rounds']}轮；STOP正样本{D['teacher_diagnostics']['metadata']['stop_positive_states']}；非空历史状态{D['teacher_diagnostics']['nonempty_history_states']}。因此17通道输入中的6个历史通道在所有训练样本中均为零，部署第2轮开始却出现历史与已修改mask。",
table(['教师动作','n','WT Δpp','TC Δpp','ET Δpp','ED Δpp','NCR Δpp','三头均值 Δpp'],[
    [r['action'],r['n_states'],*[f"{r[k+'_mean_delta_pp']:+.5f}" if r[k+'_mean_delta_pp'] is not None else '无' for k in ('WT','TC','ET','ED','NCR')],
     f"{r['macro_mean_delta_pp']:+.5f}" if r['macro_mean_delta_pp'] is not None else '无'] for r in D['teacher_diagnostics']['response_summary']]),
'教师的实际before/after/ΔDice已保存在dataset.json的actual_response，但TeacherDataset.__getitem__和supervised_loss没有消费这些收益标签。当前学的是“模仿一个GT教师点/误差图”，没有学习“执行后是否值得改、会不会伤到其他类别”。教师本身的副作用也要保留，不能简单删除所有负收益后宣称部署安全。',
'教师各区域均值只统计before/after的Dice都有定义的配对；各动作/区域的有效分母记录在summary.json的teacher_diagnostics.response_summary中，不把全部状态数当成每一区域的统一分母。',
'执行器也需要并行检查：320个GT教师动作的三头均值总体提高约0.1024pp，但14个正确ET负点中仍有5个造成ET Dice下降。正确的单个提示不保证整个邻域都应改变。本次首点二值正确的少量验证/测试病例ET均值也下降，应做固定提示下的执行范围/过滤器对照；这些不同病例分组不能作为单一机制的因果证明。',
'## 7. 后续调整优先级：先修提示质量和停止，再扩大训练预算',
table(['优先级','调整位置','需要改什么','验收依据'],[
    ['P0','数据/选点诊断','逐head、正负统计提示正确率和跨类副作用；保留M0无动作基线','val80中提示正确率、退步率与区域收益一起达标'],
    ['P1','cli.export_teacher + 数据集','从1轮扩到3—5轮，保留每轮真实pre-state和历史；再加入策略自身轨迹上的GT再标注','训练不再只有空历史，覆盖部署会遇到的状态'],
    ['P1','data.TeacherDataset + training.supervised_loss','加入正确区域难负样本、分动作诊断/损失；使用已记录的实际响应训练候选收益/拒绝能力','ET负动作不能靠高分持续误删GT-ET'],
    ['P1','STOP标签与候选阈值','补停止/低收益状态，训练和验证停止；候选阈值只在val新目录选','区分主动正确停止与阈值过高完全不动'],
    ['P2','policy编码/解码','检查粗格点映射原网格的偏差；尝试局部高分辨率精修或多候选重排','原网格有限点正确率及区域指标改善'],
    ['P2','training.train + pipeline.train','保存候选epoch，接入val验证，按无GT rollout而非训练loss单独选模型','冻结checkpoint及阈值后再进行独立测试'],
    ['P3','冻结后端/局部过滤','若正确提示仍频繁伤邻域，研究8mm半径、执行约束或train-only领域纠错器','同提示下的执行器对照，记录跨类退步']]),
'### 7.1 训练状态与数据分布',
'P0先验收首轮定位，再把多轮状态做完整。自动点目前大多错误，不应通过开启硬点击约束来强制“满足”这些点，否则可能固化错误指令。保留FrozenExecutor的软自动提示语义，把可信度/收益约束作为新设计验证。',
'当前320个状态都是M0，train初始预测还是原LegacyV2见过的in-sample预测。增加epoch不能凭空生成第2—5轮状态，也不能补齐历史通道分布。先生成3—5轮真实教师轨迹；随后可在train320的自动策略轨迹上重新用GT标注候选，降低教师状态与部署状态差异。若资源允许，使用训练折内OOF初始预测/受控错误扰动，避免只学会很容易的in-sample错误。val/test不能用于优化器更新。',
'### 7.2 损失和候选选择',
'balanced_bce已分开全局前景/背景均值，因此不能简单说“完全没处理稀疏点”。但它没有逐动作验证，也没有执行收益头。建议先按六种动作记录每项loss/召回/误报，以真实正确区域和GT-ET等容易误删的区域做难负采样；再尝试多候选的相对排序/收益预测，把WT/TC/ET及NCR副作用纳入训练目标。所有收益监督都只能取train轨迹；部署不能读GT挑候选或回滚。上述为待验证设计，不保证提高Dice。',
'### 7.3 STOP和阈值',
'STOP正样本为0，意味着停止头没有学到“何时该停”的正例。现有180病例全部budget_exhausted。预测文件没有记录每轮stop概率，不能从现有文件计算完整停止校准曲线。后续应保存stop分数/候选分数、动作被拒原因，补终止和低收益状态，并在val选择停止/候选阈值。不建议只调低score-threshold来强行增加动作；目前已经每例五次。提高阈值导致全部不动也只能回到M0，不能算纠错增益。',
'### 7.4 粗网格是需要验证的机制风险，不直接认定为坐标bug',
'提示器把全体积压到96×96×64；对240×240×155、1mm网格，单格约2.5×2.5×2.422mm。误差监督使用max-pooling保留小错误，部署却把一个粗格点映射为一个原网格中心。一个粗格里存在错误，不代表其中心就是错误；原网格检查只确保动作与当前预测相反，并不知道GT是否支持该动作。建议用局部高分辨率修正坐标或候选原网格重排，并用val分析落点偏移，不能只凭Dice下降就认定坐标实现反了。',
'### 7.5 训练10轮不足以选模型，但直接100轮也不是已证实解法',
f"训练loss从{D['training_history'][0]['train_loss']:.6f}降到{D['training_history'][-1]['train_loss']:.6f}；没有验证loss，也没有验证rollout选checkpoint，当前仅使用last_epoch。不能据此认定已收敛或过拟合。建议保留多个epoch并以val无GT纠错后的多区域收益/退步约束选模型。即使传--validation-dataset，目前best只按监督loss选择，仍需独立rollout验收。",
'## 8. 具体改哪里：现有代码入口',
table(['代码','位置与作用'],[
    [str(CODE/'cli.py')+':64','export_teacher：多轮pre-state、实际执行响应；第137行已记录ΔDice'],
    [str(CODE/'data.py')+':176','TeacherDataset：当前只返回误差图、点/框和STOP监督，未取actual_response收益'],
    [str(CODE/'training.py')+':27','supervised_loss：误差BCE+Dice、点BCE、框回归、STOP BCE'],
    [str(CODE/'policy.py')+':85','PromptPolicy3D：六通道错误/点、框、STOP头；需加收益头时在这里扩展'],
    [str(CODE/'policy.py')+':112','propose_from_output：分数乘积、原网格检查、NMS、阈值和停止'],
    [str(CODE/'executor.py')+':10','FrozenExecutor：软历史重放、不硬性确认自动点；后端对照要保持这一差异清晰'],
    [str(HERE/'pipeline.py')+':245','Pipeline.train：当前未把validation_dataset传给train，始终取last checkpoint']]),
'这些是分析建议；本次没有改动以上运行时代码，原run的source SHA256仍一致。修改运行时代码/协议/教师轮数后必须使用新run和新teacher目录，不向原目录强行resume。当前训练未保存优化器恢复入口，不能把predict/export-teacher的--resume理解为从第10个epoch接着训练。',
'## 9. 下一轮可执行的配置对照（只到val，不自动再跑test）',
'以下命令只能检验“多轮教师+训练预算”的影响，不会自动修复STOP正样本、收益监督或粗格精修；也不承诺质量达标。当前脚本已有--until val，应先把验证关卡用起来。',
'```bash\ncd '+str(HERE)+'\n./run_to_test100.sh --gpu 3 --teacher-rounds 5 --epochs 30 --until val --dry-run\n\n# 核对后由用户启动；本次分析未执行下面的训练命令\nnohup ./run_to_test100.sh --gpu 3 --teacher-rounds 5 --epochs 30 --until val \\\n  > retrain_point_e30_r5_val_only.nohup.log 2>&1 < /dev/null &\n```',
'对照应逐项改变：A0=M0无动作；A1=原1轮教师/10epochs；A2=3—5轮教师、其余不变；A3=在A2上修动作/收益监督与STOP；A4=在A3上做原网格精修。阈值、NMS、半径和checkpoint均只在val选。不要同时把kind、网络宽度、所有阈值和教师方案一起改变后无法定位收益来源；自动框/点框需独立训练，目前还没有它们的本次test结果。',
'本次test100结果已经被用于诊断。后续模型选择仍应以val80为主；如果持续根据同一个test100反馈反复改模型，应将该测试集标为探索性使用，并留新的独立/外部数据作最终评价。不能用test的GT选择每病例最佳预算、动作或中间mask。',
'## 10. 验证与文件说明',
json.dumps(D['verification'],ensure_ascii=False,indent=2),
'所有720个保存mask均重新读取并核对SHA256、shape、affine、标签范围；180个GT也核对SHA256；budget0逐体素等于原初始化。3600个区域Dice与原scores逐项一致，两个集合的40个均值/改善退步计数也一致。没有以空GT规则变化或错读取文件制造退步。',
'其余主要文件：`cohort_summary.csv`、`WT_TC_ET_macro_summary.csv`、`per_prompt_diagnostics.csv`、`action_precision_summary.csv`、`teacher_response_summary.csv`、`first_prompt_correctness_vs_outcome.csv`、`voxel_edit_audit.csv`、`voxel_transition_counts.csv`。这份报告区分已观测事实与待验证调整方案。']
(OUT/'SUMMARY_结果与再训练建议_20261112.md').write_text('\n\n'.join(sections)+'\n')

# A local, self-contained, searchable table; no external requests or hosting.
case_data={s:csv_read(s+'_per_case_WT_TC_ET_0_1_3_5.csv') for s in ('val80','test100')}
heading_rows=[]
for s in ('test100','val80'):
    for b in (0,1,3,5):heading_rows.append([s,b,*[pct(group(s,b,r)['mean_dice']) for r in ('WT','TC','ET','NCR')]])
overview='<table><thead><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in ['集合','预算','WT %','TC %','ET %','NCR %'])+'</tr></thead><tbody>'
overview+=''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in heading_rows)+'</tbody></table>'
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>自动提示结果汇总</title>
<style>body{font-family:system-ui,sans-serif;margin:24px;color:#23384b}h1{color:#142b44}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:8px;border-bottom:1px solid #dbe4eb;text-align:right;white-space:nowrap}th{background:#142b44;color:white;position:sticky;top:0}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f2f6f9}.neg{color:#bd6234}.pos{color:#007d85}.scroll{max-height:75vh;overflow:auto}input,select,button{padding:8px;margin:6px}img{max-width:100%}a{color:#007d85}</style>
<h1>自动点提示：val80 / test100 结果汇总</h1><p>2026-11-12；720个保存mask重算，3600个区域Dice与原评分一致。GT仅在事后评分与本次诊断读取。</p>
<p><strong>流程已完成，当前纠错效果为负；先修提示质量、停止与训练状态，再扩大训练预算。</strong></p>
<p><a href="SUMMARY_结果与再训练建议_20261112.md">详细分析与训练调整</a> · <a href="test100_per_case_WT_TC_ET_0_1_3_5.csv">test100逐例CSV</a> · <a href="val80_per_case_WT_TC_ET_0_1_3_5.csv">val80逐例CSV</a></p>
__OVERVIEW__<img src="WT_TC_ET_budget_curves.png" alt="WT TC ET预算曲线">
<h2>逐病例 WT / TC / ET：0、1、3、5次提示</h2><p>每行一个病例；指标为全三维Dice。五轮Δ为百分点；按总体变化排序仅用于回顾性诊断，不选择或回滚预测。</p>
<select id="split"><option>test100</option><option>val80</option></select><input id="query" placeholder="搜索病例号，例如00102"><select id="unit"><option value="percent">Dice %（6位小数）</option><option value="raw">Dice原始精度（0–1）</option></select><select id="order"><option value="worst">五轮三头均值Δ：从低到高</option><option value="id">按病例号</option></select><span id="count"></span><div class="scroll"><table id="cases"></table></div>
<script>const data=__DATA__;const ids=['split','query','unit','order'];function render(){let s=document.getElementById('split').value,q=document.getElementById('query').value.trim(),raw=document.getElementById('unit').value==='raw';let rows=data[s].filter(r=>r.case_id.includes(q));rows.sort((a,b)=>document.getElementById('order').value==='id'?a.case_id.localeCompare(b.case_id):Number(a.macro_delta5_pp)-Number(b.macro_delta5_pp));let keys=['case_id',...['WT','TC','ET'].flatMap(r=>[0,1,3,5].map(b=>r+'_'+b)),'macro_delta5_pp'];let labels=['病例',...['WT','TC','ET'].flatMap(r=>[0,1,3,5].map(b=>r+' @'+b)),'三头均值Δ5 pp'];document.getElementById('cases').innerHTML='<thead><tr>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+keys.map(k=>{if(k==='case_id')return '<td>'+r[k]+'</td>';let n=Number(r[k]);return '<td class="'+(k.includes('delta')?(n<0?'neg':n>0?'pos':''):'')+'">'+(k.includes('delta')?n.toFixed(6):raw?r[k]:(100*n).toFixed(6))+'</td>'}).join('')+'</tr>').join('')+'</tbody>';document.getElementById('count').textContent=rows.length+'病例'}ids.forEach(x=>document.getElementById(x).addEventListener('input',render));render();</script></html>'''
page=page.replace('__OVERVIEW__',overview).replace('__DATA__',json.dumps(case_data,ensure_ascii=False).replace('</',r'<\/'))
(OUT/'summary.html').write_text(page)
D['report_files']=['SUMMARY_结果与再训练建议_20261112.md','summary.html','WT_TC_ET_budget_curves.png','ED_NCR_side_effects.png','action_distribution_and_precision.png','training_loss.png']
D['output_files']=sorted(p.name for p in OUT.iterdir() if p.is_file())
(OUT/'summary.json').write_text(json.dumps(D,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print(json.dumps({'reports':D['report_files'],'summary':str(OUT/'summary.json')},ensure_ascii=False,indent=2))
