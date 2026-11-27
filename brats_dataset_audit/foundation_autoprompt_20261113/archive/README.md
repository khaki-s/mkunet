# 旧自动提示方案归档（2026-11-13）

按用户要求，随机初始化小 3D UNet 的 `autoprompt_v1` 已退出活动代码和默认训练/测试流程。它的 val80/test100 结果下降，不能继续作为已经有效的后处理方案。

## 保留与停用范围

- `source_paths/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/autoprompt_v1/`：旧提示器原始源码，已移出活动包。
- `source_paths/nnUNet/scripts/brats2021_audit_v2/interactive/auto_prompt.py`、`test_auto_prompt.py`：旧 CLI 与测试原件。
- `source_paths/brats_dataset_audit/autoprompt_review_20261111/execution_pipeline_20261111/`：旧 pipeline、shell 入口与其完整性检查依赖。
- 归档的 `interactive/*.py` 是共享依赖的源码副本；活动目录下的原文件没有移动或修改，人工提示、GT-oracle、其他专家模型仍可使用。
- 活动 `auto_prompt.py`、`pipeline.py`、`run_to_test100.sh` 替换为停止提示，返回 exit code 2。它们不会启动训练、推理或静默跳转到新模型。

新方案入口：`/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_prompt.py`。

## 没有删除的内容

历史输出仍在：

`/data02/chujingyi/brats_dataset_audit/autoprompt_review_20261111/execution_pipeline_20261111/runs/quick_point_e10_r1_09bfbee739`

教师数据、checkpoint、原预测、CSV、逐例 JSON、输入 manifests、LegacyV2/SharedJoint/其他消融训练代码和权重均保留原路径。没有自动重跑任何实验。

## 复现注意

`MANIFEST.json` 逐文件记录原路径、归档路径、SHA256、字节数与 move/copy 操作，可校验未丢失源码。

旧 CLI 的相对目录结构保留，加载的是归档共享源码；如确需复现旧负面消融，可以在独立输出目录通过该归档 CLI 操作。不要直接执行归档的 pipeline：它仍含当时的绝对路径，且本来默认在 val 后继续跑 test。其保留用途首先是审计原运行配置。

旧运行记录的 source SHA256 对应本归档源码，不再对应活动路径的停用 stub。归档不改变历史运行结果的有效性。

失败分析：[旧自动提示失败审计](../research/00_旧自动提示失败审计与退出默认流程建议.md)。
