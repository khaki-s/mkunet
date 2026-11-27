# 四方向实现入口（2026-09-13）

两份 plan 的评估、数学推导、文献复用边界、全部 trainer 名称、训练/推理/评价命令和实验约束，统一维护在：

**[四方向完整实施文档](/root/nnUNet/documentation/brats2021_four_directions.md)**

用户确认的四方向：① NCR 采样与监督；② 模态门控与类别条件 MoE；③ 局部高频 skip；④ 深层 Mamba。

三个主代码文件：

- [trainer.py](/root/nnUNet/nnunetv2/utilities/brats2021_audit/trainer.py)
- [blocks.py](/root/nnUNet/nnunetv2/utilities/brats2021_audit/blocks.py)
- [network.py](/root/nnUNet/nnunetv2/utilities/brats2021_audit/network.py)

[可执行实验脚本](/root/nnUNet/scripts/brats2021_audit/run_experiment.sh)每次只启动一个用户指定实验。11 个 trainer 及各项对照已注册。先运行新的 E0 基线，再逐个比较。

```bash
bash /root/nnUNet/scripts/brats2021_audit/run_experiment.sh baseline
```

验证记录：

- [全部结构小 patch、梯度、深监督及重载](/root/nnUNet/documentation/brats2021_preflight.json)
- [真实 batch 2 / 128×160×112 patch 前后向](/root/nnUNet/documentation/brats2021_full_patch_preflight.json)
- [trainer 初始化、真实数据增强及原生滑窗](/root/nnUNet/documentation/brats2021_integration.json)
- [双进程真实数据增强](/root/nnUNet/documentation/brats2021_multiprocess_integration.json)

当前 fold 0 的训练标签索引已准备：`/root/autodl-tmp/data/nnUNet_preprocessed/Dataset137_BraTS2021/brats2021_audit_sampling_fold0/manifest.json`，仅含 320 例训练病例的坐标与标签统计，9 例空 NCR；验证 ID 仅保存作排除校验。

没有启动训练循环或 optimizer.step，没有改动已有 checkpoint。新模型的精度、收敛和实际训练峰值需要用户实验确认。两份 plan 的 80/100 例结果对应不同队列；100 例已有探索性使用历史，完整文档已说明其评估限制。
