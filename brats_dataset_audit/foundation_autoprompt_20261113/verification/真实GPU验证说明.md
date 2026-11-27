# 真实 GPU 验证：SAM 3 → 自动点 → 冻结 nnInteractive

日期：2026-11-13。只使用物理 GPU 1（Tesla V100-SXM2-32GB），命令显式设置 `CUDA_VISIBLE_DEVICES=1`。没有占用正在训练的 GPU 0/3/4。

## 1. 隔离环境已经建立

解释器：`/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python`。

此 venv 继承原 nninteractive 环境的 system-site-packages，原 torch、torchvision、nnInteractive 和 nnunetv2 未改变。新增依赖只写入新 venv；环境位置与版本见 `isolated_environment.json`。

最初 `ensurepip` 在 NFS 写入等待，已停止本次创建环境的进程，改用 `venv --without-pip --system-site-packages`，再通过原解释器 `pip --python 新venv解释器` 安装缺包，避免复制大量 pip 文件。没有停止训练任务。

实际使用 Python 3.11.18 / torch 2.7.1+cu118 / NumPy 2.2.6。虽然与 SAM3 README 推荐组合不同，这一次真实权重加载、四 MRI 切片推理与 nnInteractive 调用已经通过；这只是经过实测的当前路径，不是所有 SAM3 功能兼容认证。

## 2. 固定验证病例与无 GT 推理

脚本 `smoke_real_gpu1.py` 使用 val80 清单首例 **BraTS2021_00020**，没有按 Dice 挑病例。读取 MRI 四模态与原始 mask，通过当前 ET 的最大面积切片（z=57）产生候选：

- SAM3 读取本地 `sam3.pt`，完整加载成功，没有 missing-keys 警告；全部参数冻结。
- 四个 MRI 模态分别前向，产生 ET 正／负两个有效候选；context 为 2620 维。
- 固定选择第一个有效槽 ET+，没有利用 GT 决定哪个点“最好”。
- 冻结 nnInteractive 根据该自动点修正；结果保存后才读取 GT 做离线评分。
- 此实验没有训练 router，不能代表已学会效用筛选的最终系统。

自动 ET 正点 `[100,189,57]` 来自 T1ce 的 SAM3 分歧，SAM 自报质量 0.847656；该分数不是 BraTS Dice，也不是此点为真实 ET 的概率。

## 3. 执行与结果

| 指标 | 实测 |
|---|---:|
| SAM3 加载 | 51.752 秒 |
| 四模态候选前向 | 13.397 秒 |
| SAM3 峰值显存分配 | 7.822 GB |
| nnInteractive 加载与执行合计 | 18.916 秒 |
| 一次交互执行 | 2.572 秒 |
| SAM3 / nnInteractive 可训练参数 | 0 / 0 |
| 改动体素 | 1537 |

| Dice (%) | 初始 | 自动 ET 正点后 | 变化（百分点） |
|---|---:|---:|---:|
| WT | 95.017 | 95.017 | 0.000 |
| TC | 97.422 | 95.188 | -2.235 |
| ET | 94.469 | 91.156 | -3.312 |
| ED | 86.837 | 84.021 | -2.816 |
| NCR | 97.188 | 97.188 | 0.000 |

**这次未训练路由器的候选造成下降，不能报告为提升。** 它证明了真实 API 已跑通，同时也说明换成 foundation model 产生提示，并不会使提示自动变成正确标注。选择器必须通过 train320 的实际执行收益学习拒绝有害候选，STOP 必须参与比较。不能因为这种下降改用 test GT 选择提示。

完整结果：`real_gpu1_val00020/result.json`；原始 SAM 证据：`sam3_result.json` 与 `sam3_context.npz`；修正 NIfTI：`after_automatic_point.nii.gz`。测试结束后 GPU1 显存回到约 4 MiB。

## 4. 主管线的后续 smoke

另在固定 train320 前四例执行 `collect --limit-cases 4 --rounds 1`，逐个评估可用的六槽候选，已经成功完成；未开启 pairs，未使用 test100。运行日志为 `collect_train4_gpu1.log`，输出目录为 `real_train4_feedback`。

| 训练病例 | 有效候选数 | 正收益候选数 | GT 评分下最佳宏平均增益（pp） |
|---|---:|---:|---:|
| BraTS2021_00002 | 5 | 1 | 0.078241 |
| BraTS2021_00005 | 5 | 1 | 0.069037 |
| BraTS2021_00006 | 6 | 1 | 0.001943 |
| BraTS2021_00008 | 4 | 1 | 0.077117 |

20 项候选中只有 4 项正收益；都来自 WT 正／负候选。TC 与 ET 候选未出现正收益，ET+ 四项的平均宏 Dice 变化为 −2.037 pp。**这说明这个候选生成器在小样本 smoke 上尚未提供有效 ET 修复证据，不能直接声称大模型解决了小区域问题。** 即使训练时用 GT 挑最佳候选，四例平均增益也只有 +0.056584 pp；这是训练候选覆盖诊断，不是 GT-free 部署结果或测试上限。

随后用这 4 个真实 state 在 CPU 跑了 2 epoch 的 PairRouter 接口测试，loss 0.481212→0.463144，成功写出 `router_smoke/checkpoint_last.pth`。该 checkpoint 只验证数据／loss／优化器连通，不是正式训练模型，不应用于宣称 test100 提升。

下一步应先检查完整训练集候选的正负收益分布。如果 ET 槽继续没有正收益，应改善候选来源或进行独立的领域适配，再收集新反馈；不能仅靠增加 router epoch 修复缺乏有效候选的问题。四个病例不足以估计泛化性能。
