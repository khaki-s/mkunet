# 五例可视化、prompt解释与模型损失PPT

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
