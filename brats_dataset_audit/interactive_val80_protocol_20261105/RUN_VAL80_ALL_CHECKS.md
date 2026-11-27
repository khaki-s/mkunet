# 当前总流程检查记录：复用初始预测／无等待／独立配对提示

本报告对应当前 [run_val80_all.sh](run_val80_all.sh)，已替换早期自动导出/等待流程的检查说明。逐条教程见 [逐条执行教程_20261105.md](逐条执行教程_20261105.md)。

## 当前数据与流程状态

主任务已核验80条完成记录、80个预测、80个GT、320个MRI及best checkpoint来源。原mask15-only导出在空移除指标表处未完成汇总的问题已通过CPU修复并合法完成汇总，原contract保留；当前初始manifest为complete。

`manifests/val80.json`已通过真实环境CLI prepare生成成功，不要重复prepare。脚本看到已有清单时跳过创建，再检查其绑定的初始来源。原始预测、GT和模型不删除、不覆盖。

当前总流程只有：

```text
check
→ 验证已保存best-val80来源与80个mask
→ 已有manifest则验证；没有才prepare
→ 2例pilot或完整val80纠错
→ 分实验汇总与预算计数
```

没有自动初始预测、等待循环、训练、安装、Qwen、freeze或test100。初始来源不完整时直接报错，不把80张NIfTI齐全等同于manifest完成。

## 本次已执行的shell检查

| 检查 | 结果 |
|---|---|
| 总sh与逐条TXT的bash语法 | 通过 |
| 默认完整模式dry-run | 只含点/框；初始目录固定复用；没有创建指定的新输出目录 |
| pilot-only dry-run | 只包含2例点与框；没有全80纠错步骤 |
| pilot-only + with-point-box dry-run | 独立point、box、point_box三组pilot |
| 完整模式 + with-point-box dry-run | 完整点/框/配对分别输出，不混合三个实验 |
| 新tag local_v2_pointbox | run/summary/log隔离，初始化继续复用同一固定目录 |
| 当前真实根目录dry-run | 正确显示已有prepare跳过，再验证来源 |
| 已移除的wait/skip参数 | 明确退出2并给新用法，不静默忽略 |
| 报告stdout的合成summary检查 | 从timing_groups取实际点/框/轮/标注均值，正确打印5轮、5点、5框、10标注 |
| GPU3配置 | 总脚本、common.sh及当前教程命令统一为物理GPU3，程序内仍使用cuda:0；四种dry-run均验证通过 |
| 重复启动与锁归属 | 第二个进程退出2，显示原runner的PID/GPU/tag/阶段；不会清空原锁信息 |
| 正常停止清理 | 用模拟任务验证TERM使主脚本退出143，同时停止Python、其子进程及tee，随后可重新获取锁 |
| 阶段失败 | 模拟退出7能穿过日志管道传回主脚本，打印FAILED并释放锁 |
| SIGKILL保护 | 模拟强杀外层后，存活写进程仍持锁；精确停止该阶段进程组后锁释放 |

上述dry-run不运行GPU、病例推理或安装，也不创建目录、锁、日志。合成报告检查只在临时目录写一个小JSON，不是模型结果。所有示例均避免再次调用五专家初始预测。

当前代码另有团队完成的81项交互测试和2项finalizer测试通过；局部过滤模块的9项CPU测试涵盖方向、毫米距离、当前预测源类别、二维框、模态可用性、全图坐标和ROI返回。主任务的真实权重接口探针也验证了配对提示进入官方输入通道，但这些功能检查都不等于已完成val80交互实验，更不证明Dice稳定改善。

## 配对提示的计数

`--with-point-box`是显式增加第三个独立实验，默认不开启。

| kind | 每轮新增标注 | 5轮最多 | 预测调用 |
|---|---|---|---|
| point | 1点 | 5点 | 每轮一次接口调用 |
| box | 1框 | 5框 | 每轮一次接口调用 |
| point_box | 1框+1点 | 5框+5点，共10标注 | 每轮一次接口调用 |

一次接口调用可能因为AutoZoom等机制发生多次网络forward。配对结果必须同时报告`prompt_kind`、`budget_unit`、`actual_points_mean`、`actual_boxes_mean`、`actual_rounds_mean`及`actual_prompts_mean`，不能把5轮配对写成“5个提示”并与5点等预算比较。

## 现在推荐复制的命令

使用显式局部V2协议及新tag，先跑三组2例pilot。新增point_box后的代码SHA与历史local_v2不同，不能覆盖或强行resume旧结果。

```bash
nohup env BRATS_GPU=3 BRATS_RUN_TAG=local_v2_pointbox \
  BRATS_PROTOCOL=/data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/protocol_local_correction_v2.json \
  bash /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/run_val80_all.sh \
  --pilot-only --with-point-box \
  > /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/local_v2_pointbox_pilot2.nohup.log 2>&1 < /dev/null &
```

```bash
tail -n 80 -f /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/local_v2_pointbox_pilot2.nohup.log
```

完成后人工检查分割与配对指标，再决定是否去掉`--pilot-only`运行完整val80。候选保护不保证所有病例或区域改善，不能凭代码运行成功宣布稳定提升。

## 输出与保护

- 初始预测始终只读复用固定的`legacy_best_val80_mask15`，改变结果根目录也不会重新导出。
- 推荐输出为`runs/local_v2_pointbox/pilot2_points`、`pilot2_boxes`、`pilot2_point_box`；完整队列对应`val80_*`。
- 阶段日志在`logs/local_v2_pointbox/`，总stdout另存nohup日志。
- `flock`防止两个本总流程写同根目录；不要另行启动同目录手工run与其并发。
- 失败即停，`--resume`继续核对输入、协议、代码和权重身份，不篡改旧run。
- 原`protocol.json`保留为历史对照；当前推荐命令均显式选`protocol_local_correction_v2.json`。

## kill后重启提示Another run_val80_all的原因与处理

报错发生在GPU检查前：旧总脚本的锁描述符9会被Python、tee等子进程继承。只kill外层shell时，仍在运行的子进程可以继续持锁。锁文件存在本身不表示锁被占用；所有持有者退出后内核自动释放锁，无需删除文件。2026-11-05本次排查时锁已可获取，宿主机未发现残留的run_val80_all或evaluate_regions进程，未执行kill或删除实际锁文件。

新版每个阶段使用独立进程组，正常停止时用启动日志打印的`kill -TERM 实际RunnerPID`，会清理该阶段Python、工作进程和tee。SIGKILL无法触发清理；若强杀后再遇到持锁，用以下命令查看实际占用者并核对其命令行，再停止对应旧任务。不要删除锁文件绕过仍在运行的写进程。

```bash
cat /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/.run_val80_all.lock
fuser -v /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/.run_val80_all.lock
```

锁中的PID是最后记录的主脚本PID，强杀后可能只剩子进程，以`fuser`显示的存活持有者为准。当前`runs/local_v2_pointbox/pilot2_points/run.json`已记录complete；保留同tag和局部V2协议，按上述GPU3命令重启，现有`--resume`继续核验并复用已完成轨迹。此次仅执行shell语法、dry-run和临时目录模拟进程验证，未启动真实病例推理。
