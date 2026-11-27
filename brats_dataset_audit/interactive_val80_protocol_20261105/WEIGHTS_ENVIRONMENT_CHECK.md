# 已配置环境与本地权重实测

最终复核时间：2026-11-05 12:14:47–12:15:06 UTC（北京时间 20:14–20:15）。

**结论：现有环境已经安装完整的 nnInteractive，可以导入官方推理类并成功加载本地权重；真实权重的正点和二维正框前向均通过。无需重新安装，也不需要为了推理把下载的源码目录再做 editable 安装。**

机器可读记录：[installed_weights_smoke_report_20261105.json](installed_weights_smoke_report_20261105.json)。

## 1. 实际使用的是哪个环境和哪份代码

| 项目 | 已核查结果 |
|---|---|
| Python | `/database2/chujingyi_env/nninteractive/bin/python`，3.11.18 |
| nnInteractive | 2.6.0 |
| nninteractive-client | 2.6.0 |
| 官方 nnunetv2 | 2.8.1 |
| PyTorch | 2.7.1+cu118 |
| dynamic-network-architectures | 0.4.4 |
| acvl-utils | 0.2.7 |
| numpy / scipy / nibabel | 2.2.6 / 1.17.1 / 5.4.2 |
| `pip check` | `No broken requirements found` |

实际导入的推理类文件：

```text
/database2/chujingyi_env/nninteractive/lib/python3.11/site-packages/nnInteractive/inference/inference_session.py
```

实际导入的官方 nnUNet：

```text
/database2/chujingyi_env/nninteractive/lib/python3.11/site-packages/nnunetv2/__init__.py
```

因此本次不是从 `/data02/chujingyi/nnInteractive-master` 导入，也没有误导入原训练仓库 `/data02/chujingyi/nnUNet/nnunetv2`。

本地 [nnInteractive-master/readme.md](/data02/chujingyi/nnInteractive-master/readme.md:118) 的普通安装步骤是 `pip install nnInteractive`；第 124–150 行的 editable 安装是开发源码时的另一条路线。两条路线不要混着重复安装：新版源码方式需要先安装 client 子包再安装主包，命名空间与旧整包混装可能发生遮蔽。当前已正确使用普通安装，无需切换到源码方式。只下载一个源码目录也不会自动改变已安装包的导入位置。

## 2. 应传入哪个权重目录

应传模型子目录：

```text
/data02/chujingyi/model/nnInteractive/nnInteractive_v1.0
```

不是父目录 `/data02/chujingyi/model/nnInteractive`。已核查并读取：

```text
nnInteractive_v1.0/
├── plans.json
├── dataset.json
├── inference_session_class.json
└── fold_0/checkpoint_final.pth
```

checkpoint 大小为 **411,387,150 字节**，SHA256：

```text
b3ac4421f85457bbd1aa0d87f5e67bcb7bc8e2ce6b824b6ac45077cc5d630ea9
```

真实网络为 `ResidualEncoderUNet`，参数量 102,355,818，内部固定预测 patch 为 `192×192×192`。能力记录为 points、bbox2d、scribble、lasso 可用，bbox3d 不支持。

## 3. 本次实际测试了什么

使用官方 checkpoint 和官方 `nnInteractiveInferenceSession`；没有替身网络、随机初始化网络或跳过前向的回退逻辑。

- 输入是 `[1,64,64,64]` 的非恒定浮点合成图像，以及一个合成初始二值 mask。
- 先重新设置图像和初始 mask，发送一个正点并完成真实推理。
- 再重置到同一个合成初始状态，单独发送一个厚度为 1 的二维正框并完成真实推理。
- 注册真实网络 forward hook，核查内部 logits 的 shape 和有限性。
- 没有读取真实 MRI、GT 或 val80，没有训练、安装、下载、Qwen 调用或终止其他 GPU 任务。

| 检查 | 实测结果 |
|---|---|
| 加载 checkpoint＋官方 warmup | 6.054 秒 |
| 正点 API 推理 | 0.614 秒；真实网络 forward 1 次 |
| 二维正框 API 推理 | 0.489 秒；真实网络 forward 1 次 |
| 每次内部 logits | `[1,2,192,192,192]`，float16，全部有限 |
| 每次返回 mask | `[64,64,64]`，uint8，值为 `{0,1}` |
| 点结果相对合成初始 mask 改变体素数 | 1,155 |
| 框结果相对合成初始 mask 改变体素数 | 333 |
| CUDA 峰值 allocated | 4,093.84 MiB |
| CUDA 峰值 reserved | 6,202 MiB |
| 整个检查耗时（含导入/哈希等） | 18.81 秒 |
| 模型状态 | 显式 `network.eval()`，`network_training=false` |
| 参数与梯度 | `parameter_update=false`，`parameter_gradients_created=false` |
| 最终状态 | `passed` |

这些时间仅描述本次合成输入 API 检查，不能当作真实 val80 的平均时延；没有 Dice 质量成绩，也没有由此证明 ED/ET/NCR 能稳定修复。负点/负框的真实病例效果仍应在完整协议中评价。

## 4. 使用 GPU 的限制与结束情况

只使用物理 GPU 4（程序内 `cuda:0`），开始前再次检查空闲显存为 12,987 MiB，超过设置的 11 GiB 门限。该卡当时另有任务，因此限制本进程 PyTorch 显存比例为 0.28；关闭 cuDNN benchmark 的自动调优，关闭 torch.compile，CPU 线程数为 4，外层超时为 180 秒。

官方构造器会打开 `cudnn.benchmark`，检查脚本在构造器之后、checkpoint 初始化之前明确将其关闭，避免 warmup 的自动调优临时工作区占用过多显存。

测试进程退出后 GPU 4 的已用显存恢复为检查前的 **19,508 MiB**。未停止或修改其他进程。

最终脚本在官方初始化结束后明确执行 `session.network.eval()`，然后在 `torch.inference_mode()` 下进行点／框预测，真实输出 `requires_grad=false`，没有 loss、backward、optimizer 或参数梯度。报告同时保留 `network_training_on_official_initialization=true` 这个原始初始化观察，但最终运行状态是 `network_training=false`；默认布尔标志本身不等于执行了参数训练。

第一次仅按官方默认状态调用的检查也已通过，其原始报告保留为 [installed_weights_smoke_report_20261105_official_defaults.json](installed_weights_smoke_report_20261105_official_defaults.json)。为明确冻结评估语义，随后补充显式 eval 并进行了上述同限额复核；最终结论和表格采用复核报告，不混用两次时间。

## 5. 可手动复核的命令

已经通过，不需要为了开始 val80 再重复测试。若以后换环境/权重需要复核，先检查 GPU，再显式执行 Python，避免不清楚 shell 脚本内部做了什么：

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
```

```bash
timeout --signal=TERM --kill-after=10s 180s \
env PYTHONPATH= PYTHONNOUSERSITE=1 \
MPLCONFIGDIR=/tmp/brats_mpl_cache \
CUDA_VISIBLE_DEVICES=4 \
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
/database2/chujingyi_env/nninteractive/bin/python \
/data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/check_installed_weights.py \
  --physical-gpu 4 \
  --model-folder /data02/chujingyi/model/nnInteractive/nnInteractive_v1.0 \
  --memory-fraction 0.28 \
  --minimum-free-mib 11264 \
  --timeout-seconds 170 \
  --output /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/installed_weights_smoke_report_manual.json
```

脚本会拒绝覆盖已有报告；再次执行时换一个输出文件名。未达到显存门限会停止，不会自动寻找或终止其他进程。

不应重新运行旧教程的环境创建步骤；后续手动实验命令直接使用已有 `/database2/chujingyi_env/nninteractive/bin/python`。
