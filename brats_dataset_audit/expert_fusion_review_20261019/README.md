# 五专家评估修复与区域融合分析

日期：2026-10-19。

**评估代码已修复；不需要重训。** 当前失败的是旧测试入口的路由统计：四位物理模态 mask 被直接用于五专家权重。旧入口现已支持 4/5 专家，四专家导出保持一致。两次 test100 均在第一个病例的第一个组合退出，没有完整五专家测试指标。

**完整的 val80×15 已可分析。** 相同验证病例、GT、输入指纹、TTA、stage_epoch=299 下，Comm5 的 missing14 三个区域平均 Dice 为 86.5199%，Comm4 为 86.2498%，Local5 为 86.4007%。这是验证集结果，不是 test100。Comm5−Local5 的病例配对区间跨 0，不能宣称通信已有稳定优势。

**当前专家影响主干的主要位置是最终 logits 融合。** 专家特征没有注入 joint UNet 的 encoder/skip/decoder。路由虽按 WT/TC/ET 分头，但在每个 patch 内没有空间变化；这与“某个局部区域该信任哪个专家”是不同的问题。

| 文档 | 内容 |
|---|---|
| [01_EVALUATION_FIX.md](01_EVALUATION_FIX.md) | 错误原因、修复、测试、新输出目录及完整重跑命令 |
| [02_FAILURE_CASES.md](02_FAILURE_CASES.md) | 五模型验证集比较、具体困难病例、标签/几何核查、误差图 |
| [03_CURRENT_FUSION_AND_GRADIENTS.md](03_CURRENT_FUSION_AND_GRADIENTS.md) | 当前融合位置、精确公式、梯度路径、路由含义 |
| [04_EXPERT_PAPERS_AND_CODE.md](04_EXPERT_PAPERS_AND_CODE.md) | 六篇 2025/2026 CVPR/ICCV 论文、作者代码、适配点和源码核查 |
| [05_REGION_FUSION_PLAN.md](05_REGION_FUSION_PLAN.md) | 空间门控、主干特征注入、区域误差对应措施、消融与验收 |

本轮只修改评估兼容代码；没有修改已训练模型的结构、参数、损失或 checkpoint，没有启动训练或重新跑 test100。区域融合部分为下一步实现方案，尚未新增可训练类，也不声称已经带来提升。

`analysis/` 包含逐病例表、病例配对统计、体积/类别混淆、路由统计及可视化；`verification/` 包含修复检查；`before/` 保存修改前评估源码和失败目录 manifest；`literature/` 保存六个作者仓库的固定 commit、源文件及哈希，未执行其训练代码。
