from pathlib import Path
import csv,json,hashlib

OUT=Path(__file__).resolve().parents[1]


def rows(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig')))


def table(headers,values):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',
                      *['| '+' | '.join(str(v) for v in row)+' |' for row in values]])


def main():
    selected=rows(OUT.parent/'val_results/selected_cases.csv')
    actions=rows(OUT/'tables/all_targets_round_actions.csv')
    scores=rows(OUT/'tables/all_targets_selected_scores.csv')
    index=['# 五例低Dice病例可视化','',
           '对应原 `val_results/01_低Dice病例结果.md` 的五例患者。筛选为初始WT/TC/ET任一Dice落入[0.7,0.8]，共五例、六个病例—区域组合。',
           '', '每例提供四张图：六列分割总览、区域TP/FP/FN误差图、0–5轮曲线、三种提示各五轮的真实点/框位置。点和框分别5个标注，点＋框为5轮/10个标注；三种实验从同一初始mask独立开始。',
           '', '所有分数是全3D Dice (%)，不是展示切片的Dice。每行按该区域初始错误面积最大的axis2切片选层，三种方法固定同层、同裁剪；原生网格不重采样。误差图可按区域放大，但同一区域所有方法共用裁剪。层面选择明细见 `tables/visualization_slice_selection.csv`。颜色：分割ED黄、NCR蓝、ET粉；误差TP绿、FP粉、FN蓝。',
           '',table(['病例','入选区域','初始WT (%)','初始TC (%)','初始ET (%)'],[[r['case_id'],r['selection_regions'],r['WT_baseline_percent'],r['TC_baseline_percent'],r['ET_baseline_percent']] for r in selected]),'']
    for r in selected:
        c=r['case_id'];index += [f'## {c}','',f'![分割总览](figures/cases/{c}_overview.png)','',f'[区域误差图](figures/cases/{c}_errors.png) · [逐轮曲线](figures/cases/{c}_curves.png) · [五轮实际提示](figures/prompts/{c}_five_rounds.png)','']
        values=[]
        for kind,name in [('point','点'),('box','框'),('point_box','点＋框')]:
            for region in ['WT','TC','ET']:
                ss={int(x['budget']):x for x in scores if x['case_id']==c and x['kind']==kind and x['target']=='joint' and x['region']==region}
                values.append([name,region,*[f'{float(ss[b]["dice_percent"]):.3f}' for b in [0,1,3,5]],f'{float(ss[5]["delta_pp"]):+.3f}'])
        index += [table(['提示','区域','0','1','3','5','Δ5−0 (pp)'],values),'']
        values=[]
        for kind,name in [('point','点'),('box','框'),('point_box','点＋框')]:
            ss=[x for x in actions if x['case_id']==c and x['kind']==kind and x['target']=='joint']
            values.append([name,'；'.join(f'{x["round"]}:{x["transition"]} / {x["head"]}{"+" if x["positive"]=="True" else "−"}' for x in ss)])
        index += [table(['提示方案','五轮真实动作（类别转换 / 操作头）'],values),'']
    index += ['## 复核范围','', '已重新读取60张保存的joint NIfTI（五例×三提示×四预算），WT/TC/ET重算与记录一致。另读取60条四target轨迹，导出300轮动作；不训练、不重新分割。17个显示ΔDice=0的第5轮病例—提示—区域组合，实际二值mask均与初始相同。','',
              '独立说明：[prompt与零提升](02_prompt含义与零提升解释.md)；[模型结构与损失](03_模型结构与损失详解.md)。']
    (OUT/'01_五例可视化索引.md').write_text('\n'.join(index)+'\n')
    competition=rows(OUT/'tables/joint_error_competition_saved_states.csv')
    data=[r for r in competition if r['case_id'].endswith('00432') and r['kind']=='point']
    section='\n## 6. 为什么五轮没有轮到ET——错误块大小的直接证据\n\n'
    section+='用户所指的0是ΔDice=0。以下重新读取00432点实验保存的当前mask，对ED/NCR/ET分别计算最大FN/FP六连通域；下一轮所选块大小与原记录完全一致。这里不是按最低Dice排名，而是按未归一化的错误体素数量排名。\n\n'
    section+=table(['当前已完成轮数','下一轮','ED最大块','NCR最大块','ET最大块','实际选中来源'],[[r['after_budget'],r['next_round'],r['ED_largest_error'],r['NCR_largest_error'],r['ET_largest_error'],r['selected_source']] for r in data])
    section+='\n\n只保存了预算0/1/3/5的mask，因此直接重算对应下一轮1/2/4；轮3/5的选择与块大小可在原逐轮JSON/本目录动作CSV核对，没有伪造未保存的中间mask。00432三种提示和00061三种提示共18个保存状态均已核验，详见 [错误块竞争表](tables/joint_error_competition_saved_states.csv)。\n\n'
    section+='要保证ET能获得提示，可以另行研究按区域配额、轮换、区域归一化错误分数或学习预算分配；这些会改变实验协议。当前ET-only条件已提供专门看ET的独立对照，不能把它事后拼接进joint当作原结果。\n'
    prompt=OUT/'02_prompt含义与零提升解释.md';text=prompt.read_text()
    old_heading='\n## 补充：为什么五轮没有轮到ET'
    if old_heading in text:text=text[:text.index(old_heading)]
    actual_heading='\n## 6. 真正Dice=0：NCR额外失败病例'
    next_heading='\n## 7. 对下一步自动提示的含义'
    if actual_heading in text:
        start=text.index(actual_heading);end=text.index(next_heading,start)
        appendix='# 附录：真正Dice为0的NCR额外病例\n\n此附录与用户澄清的“ΔDice精确为0”不同，不用于解释主表五例；作为审计时发现的额外失败保留。\n'+text[start:end]
        (OUT/'附录_真实Dice为零的NCR病例.md').write_text(appendix)
        text=text[:start]+text[end:]
    new_heading='\n## 6. 为什么五轮没有轮到ET'
    if new_heading in text:
        start=text.index(new_heading);end=text.index(next_heading,start)
        text=text[:start]+text[end:]
    text=text.replace('另在NCR发现真实的Dice=0，详见本文最后一节；两种情况不能混在一起解释。','额外NCR的真实0分另放在[附录](附录_真实Dice为零的NCR病例.md)，与用户澄清的零提升分开。')
    text=text.replace(next_heading,section+next_heading)
    prompt.write_text(text)
    model=OUT/'03_模型结构与损失详解.md';text=model.read_text()
    note='\n源码哈希核验补充：本次重新核对的forward、trainer、loss源文件均与训练记录一致；独立G历史记录中的 `agent_v1/diagnostics.py` 与当前文件哈希不同（Shared一致）。该模块提供detached诊断/日志；本报告不据此推断历史梯度数值，路由图直接读取已保存CSV。差异已保留在 `model_and_selection_verification.json`，未修改源码或训练记录。\n'
    if '源码哈希核验补充：' not in text:model.write_text(text+note)
    readme='''# 五例可视化、prompt解释与模型损失PPT

本目录为独立交付，不覆盖原表格、模型代码、训练结果或自动提示流水线。

- [可编辑PPT](独立小Generalist_vs_SharedJoint_结构损失与提示解释.pptx)
- [同内容PDF预览](独立小Generalist_vs_SharedJoint_预览.pdf)
- [幻灯片总览](slides_preview/contact_sheet.png)
- [五例图片与逐轮结果索引](01_五例可视化索引.md)
- [ED/ET/NCR/joint、五轮选择与ΔDice为0解释](02_prompt含义与零提升解释.md)
- [模型结构、损失精确公式、梯度与训练详解](03_模型结构与损失详解.md)

用户澄清的“0”是提升量为0。00432的ET、00340的TC/ET等确实未获得joint专门预算，二值mask与初始完全相同。joint每轮按最大错误连通域体素数选择，未按低Dice或各区域配额分配；大ED错误因此可连续占用5轮。各区域错误块大小已有保存状态的直接重算证据。没有“下降就撤销、换点重试挑最好结果”的逻辑。

模型部分的核心是参数角色分离：独立G与主干J分开监督、分开参与计算；Shared第五节点就是同一个J。local/fusion/refined分别监督通信前、混合专家和通信后输出。exclusive/hierarchy是双方共有项，不能作为G独有的正则优势。两者当前基础负Dice与refined的1−Dice在相同输入下仅差常数。

`figures/cases/`：五例总览、误差图和逐轮曲线，共15张；`figures/prompts/`：五例各自五轮提示图，共5张。完整15模态路由图另在 `figures/`。

`tables/`包含全target动作/分数、逐体素mask变化、joint与ET-only对照、最大错误块竞争以及模型精确指标。`audit_verification.json`、`model_and_selection_verification.json`、`presentation_verification.json`记录核验与来源哈希。

另保留一个与本次ΔDice澄清不同的附录：真正Dice=0的额外NCR病例00348；它不属于主表五例，不用于解释这五例的0提升。

## 复现

全部图来自已保存的MRI/GT/预测，不调用模型推理。科学图使用现有nninteractive环境的Matplotlib、Nibabel；PPT依赖安装在临时目录，没有修改训练环境。

```bash
cd /data02/chujingyi/brats_dataset_audit/autoprompt_review_20261111/visual_prompt_model_review_20261112
env MPLCONFIGDIR=/tmp/brats_review_mpl /database2/chujingyi_env/nninteractive/bin/python source/audit_and_figures.py
env MPLCONFIGDIR=/tmp/brats_review_mpl /database2/chujingyi_env/nninteractive/bin/python source/make_evidence_tables.py
/database2/chujingyi_env/nninteractive/bin/python source/write_reports.py
env MPLCONFIGDIR=/tmp/brats_review_mpl /database2/chujingyi_env/nninteractive/bin/python source/build_presentation.py
```

临时PPT依赖失效时，重新安装：`/database2/chujingyi_env/nninteractive/bin/python -m pip install --target /tmp/brats_pptx_deps python-pptx==1.0.2`。

PPT正文文本、表格单元格和结构框图可编辑，复杂公式及真实科学图为嵌入图片；精确可复制公式在Markdown。PDF由同一布局生成预览，未调用PowerPoint/LibreOffice排版引擎。已进行包结构重读、边界检查和预览目视检查。
'''
    (OUT/'README.md').write_text(readme)
    print('Reports written.')


if __name__=='__main__':main()
