# 配对点＋框是否真正同时进入网络：真实权重检查

**通过：同一次真实网络输入同时包含正点与正框两个非零提示通道。** 本次使用 64³ 合成影像与初始球形 ET mask，没有患者影像、没有 GT、没有训练或 Qwen。此结果验证数据流，不证明 BraTS Dice 提升。

验证路径是本项目实际接口：`register_prompt(point_box)` → 同一个 `StructuredAction` → `CorrectionSession.apply_action()` → `make_backend()` 创建的 `SpatiallyConstrainedNNInteractiveBackend` → 官方 nnInteractive v1.0 权重。未使用假模型，也没有直接跳过项目后端只测官方函数。

在真实网络的 `forward_pre_hook` 中观察到输入 `[1,8,192,192,192]`，dtype 为 float32，未建立梯度。通道编号从 0 开始；语义来自当前官方实例的 `channel_mapping`，不是凭通道位置猜测。

| 输入通道 | 含义 | 非零体素数 | 最大值 |
| ---: | --- | ---: | ---: |
| 0 | MRI | 262144 | 5.502321 |
| 1 | 上一轮二值 mask | 2176 | 1.000000 |
| 2 | 正框 | **121** | 0.979980 |
| 3 | 负框 | 0 | 0 |
| 4 | 正点 | **257** | 1.000000 |
| 5 | 负点 | 0 | 0 |
| 6 | 正画笔 | 0 | 0 |
| 7 | 负画笔 | 0 | 0 |

点被官方编码为具有空间范围的提示，因此 1 个点对应多个非零体素。正框比正点的最大幅度略小，是官方交互衰减的结果：先添加框，后添加点。这不代表框未传入。

实际调用为：

```python
# 同一个 ET include 动作；两者都为正提示。
add_bbox_interaction([[36,47], [28,39], [32,33]],
                     include_interaction=True, run_prediction=False)
add_point_interaction((42,32,32),
                      include_interaction=True, run_prediction=True)
```

预测队列依次为框中心 `[42,34,32]`、点坐标 `[42,32,32]`，实际最后中心是新点。一次预测调用的同一输入中正框、正点同时非零，负提示与画笔通道均为空。

官方仍会打印“同时排队多个 interaction”的提醒。当前 2.6.0 实现只以最后一个提示确定预测中心；本检查明确确认了最后中心与新点相符，同时确认了此前添加的框仍保留在输入通道。该提醒不能解释成“模型丢弃了框”，也不能解释成官方已经验证本配对实验的分割效果。

本次实测 1 次预测调用、1 次底层网络前向。自动缩放／细化在其他数据上可能执行多个前向，不能把两者永远等同。预算意义为 1 轮 = 1 点＋1 框 = 2 个新增标注；历史重放不增加新增标注数。

输出为 64³、uint8、标签 `{0,3}`，logits 有限；相对初始 mask 改变 506 个体素。没有 GT，所以不计算 Dice 或“正确修复”率。局部过滤仍是点球范围与框邻域的并集，框范围未获得点式同源类别保护，因此此检查也不证明配对比单点更安全。

执行约束及实测：

- GPU 4 开始空闲 12987 MiB，要求至少 11264 MiB；进程显存比例上限 0.28。
- 线程 4，关闭 torch compile，构造官方实例后关闭 cudnn benchmark；真实权重加载后显式 `eval()`，整个动作在 `inference_mode()` 中执行。
- 权重加载与预热 5.93 秒；动作及观测 hook 0.84 秒；完整脚本 29.82 秒。
- 峰值 allocated 4093.84 MiB、reserved 6202 MiB；结束后 GPU 4 恢复原占用 19508 MiB。
- 没有生成参数梯度，没有安装、下载、改变训练环境或终止其他进程。

机器记录：[verification_report.json](verification_report.json)。脚本：[check_paired_prompt_input.py](../check_paired_prompt_input.py)。JSON 同时记录模型 SHA、实现 SHA、官方版本、真实导入位置、每次网络输入输出和实际调用顺序。

复现时使用全新输出目录，避免覆盖已有记录；当前已验证，无需重复占卡：

```bash
cd /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105
timeout --signal=TERM --kill-after=10s 180s env PYTHONPATH= PYTHONNOUSERSITE=1 MPLCONFIGDIR=/tmp/brats_mpl_cache CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /database2/chujingyi_env/nninteractive/bin/python check_paired_prompt_input.py --physical-gpu 4 --memory-fraction 0.28 --minimum-free-mib 11264 --timeout-seconds 170 --output verification_paired_prompt_channels_manual_recheck
```
