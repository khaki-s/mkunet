# 实现与验证记录（2026-11-05）

## 已实现

1. ED、ET、NCR 单类条件及三类联合条件；0/1/3/5 顺序预算。
2. 当前预测驱动的 GT 有限点／二维框模拟器；没有错误时提前停止。
3. 基于已有 `CorrectionSession` 与官方 `nnInteractiveInferenceSession` 的局部修正；不使用 Qwen。
4. 逐轮提示记录、预算预测 NIfTI、配对区域指标、改善／退步比例、耗时及失败覆盖率。
5. split 校验、输入 SHA、checkpoint 来源、验证协议冻结与 test 协议核对。
6. 条件级恢复：完成的跳过，失败的重试；改变输入或协议时拒绝混合续跑。
7. shell 执行脚本与完整教程。脚本没有被用于运行真实患者实验。

## 已执行的代码验证

环境：`/database2/chujingyi_env/lightmunet/bin/python`；CPU 合成小体积数据，未加载 nnInteractive 大模型权重。

| 检查 | 结果 |
|---|---|
| `test_prompt_sampling.py` | 8 项通过 |
| `test_interaction_metrics.py` | 8 项通过 |
| 新批量评估 `test_region_evaluation.py` | 最终 9 项通过 |
| 原 `test_demo.py` | 9 项通过 |
| 整个 interactive 测试目录回归 | 当时 60 项全部通过；随后新增的批量恢复检查与修改在上述 9 项集成测试内单独通过 |
| Python AST 语法检查 | 通过 |
| 9 个 shell 文件 `bash -n` | 通过 |
| CLI prepare/run/summarize/freeze/check 参数帮助 | 通过 |
| `git diff --check` | 通过 |

覆盖的关键行为：

- 12 种不同原标签→GT标签的点提示转换；只向二值接口发送一个坐标和目标区域正负语义。
- ET 负点保留 TC/WT，不将负点当全背景。
- 重新选点不会继续点已经消除的错误；提前停止后预算携带最后预测，不虚增实际提示数。
- 纯框轨迹没有隐藏点、没有密集 GT 标签；同 ROI 旧框按规则重放，每个新提示只运行一次预测。
- 各目标条件回到同一个原始自动分割；0 提示保持初始标签。
- GT 空区域、配对 Dice 分母、WT/TC 退步、失败/缺失病例统计。
- split 身份、测试白名单、协议变化、源文件变化的拒绝路径。
- 批量输出恢复跳过已完成条件，重试失败条件；不完整结果不会被标为可做完整队列汇报。

合成测试中的 upstream engine 是测试替身，只验证 API 调用、坐标和流程，不模拟模型的真实分割能力。生产 CLI 没有测试替身或随机模型回退入口。旧回归测试有小型合成梯度/检查点测试，不是患者训练实验。

## 尚未执行，由用户运行

- 新 nnInteractive 环境安装、依赖实际解析与 GPU API 检查。
- 官方下载权重的真实 GPU 前向、实际显存与吞吐验证。
- best-val80 自动初始预测补跑。
- val80 的点／框实验，以及固定协议后的 test100。

因此目前**没有生成新的患者 Dice 提升结果，也没有声称 nnInteractive 已能稳定修复 BraTS 的 ED/ET/NCR**。先运行教程的 2 例 pilot，再运行完整 val80。

## 原有文件保护

未修改五专家结构、训练类、模型权重、原始 MRI/GT、历史预测或已有消融结果。对原有已跟踪代码的本次改动仅为 `interactive/backends.py` 添加默认关闭的历史框重放选项；新增评估器显式开启它。

工作区本来已有其他未提交文件/修改（包括旧 demo、`correct_case.py`、`nohup.out`），本次没有清理或回退它们。
