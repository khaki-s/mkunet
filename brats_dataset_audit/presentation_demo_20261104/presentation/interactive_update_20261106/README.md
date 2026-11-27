# 2026-11-06 汇报更新

已更新用户指定的 `../BraTS_多专家消融与LLM交互分割汇报_20261104.before_protocol_20261105.pptx`，保留原始文件备份 `*.before_interactive_20261106.pptx`。另存日期明确的完整版本 `../BraTS_多专家消融与交互分割汇报_20261106.pptx`。

## 直接使用

- `BraTS_nnInteractive实测与机制详解_20261106.pptx`：27页详细补充章节，对应全稿44—70页，正文与流程图可编辑。
- 同名PDF：27页预览；完整PDF在上一级，70页。
- `逐页讲稿.md`：27页讲稿；`完整汇报逐页讲稿_20261106.md`：全部70页讲稿。
- `输入输出与点框机制详细说明_20261106.md`：按用户问题组织的详细说明。
- `all_pilot_metrics.csv`、`measured_results.json`：全部480条逐例区域预算指标、提取数值与验证。
- `assets/`：由已有原始MRI、GT及预测绘制的图，PNG/PDF可单独使用。

## 章节位置

| 问题 | 完整PPT页码 |
|---|---|
| 实测结果、预算及NCR退步 | 44—50 |
| 旧UNet mask、MRI、API、8通道及输出合并 | 51—57 |
| GT边界、选点、框大小、正负框与真实坐标 | 58—63 |
| 同轮点框、同标注数比较与耗时 | 64—66 |
| 文本LLM、视觉agent与优化实验 | 67—69 |
| 来源与复核入口 | 70 |

## 需要准确讲出的结论

当前是原val80中00020、00022两例开发pilot；三种提示×四种目标共24条轨迹，不是24名患者，也不是完整val80/test100结果。三组均从相同M0独立开始。本轮没有Qwen和权重更新。

joint五轮ED均值提升：点+1.349pp、框+1.331pp、点框+1.610pp。NCR均值分别变化0、−0.888pp、−1.027pp。点框五轮有10个标注，不能和5个点解释为等预算；相同4标注对照未显示全面领先。

输入是旧LegacyV2的全模态hard mask，加原始单通道MRI和有限点/二维框。官方每次接收一个二值目标；本项目负责WT/TC/ET拆分和四类输出合并。GT只用于提示模拟与评分，但提示位置、类别方向和框几何已经包含GT信息，因此不能称无GT自动纠错。

LLM最值得新增的能力是无GT时看图定位、规划提示和复查停止；纯文本解析器在同位置/动作/后端条件下不等于新增分割能力。后续优先减少框的NCR副作用，再扩大val80评价。

## 验证与复现

所有240个分组均值从逐例记录重算；joint预算5保存的三维NIfTI重新算Dice并与记录一致；两例首轮提示的连通域大小、EDT最大点和框坐标已核对。PPT所有XML与内部关系解析通过，新增文本框通过布局边界检查。PDF/PNG按相同布局生成，未经过Office独立渲染。

生成代码在上一级：

```bash
cd /data02/chujingyi/brats_dataset_audit/presentation_demo_20261104/presentation
/database2/chujingyi_env/nninteractive/bin/python analyze_interactive_update_20261106.py
/database2/chujingyi_env/nninteractive/bin/python build_interactive_update_20261106.py
```

只在CPU读取已有记录、影像并绘图，不训练、不启动模型、不修改实验输出。构建从已保留的43页原稿备份生成，重复执行不会重复追加章节。
