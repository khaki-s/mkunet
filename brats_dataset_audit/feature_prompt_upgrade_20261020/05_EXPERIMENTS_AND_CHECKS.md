# 实验安排与验证范围

## 1. 自动分割：先测特征注入是否有用

保留相同300轮、seed0、原plans、同一train/val/test split和模态采样：

| 组别 | 专家数 | 原Local/Comm | 新专家→joint特征注入 |
|---|---:|---|---|
| 原GeneralistLegacyLocalV2Loss300 | 5 | Local | 无 |
| 原GeneralistLegacyV2Loss300 | 5 | Comm | 无 |
| 新GeneralistFeatureLocal300 | 5 | Local | 有 |
| 新GeneralistFeatureComm300 | 5 | Comm | 有 |

原四专家LocalV2/CommV2、ModDropLoss300、SemanticMoE等均保留，用于历史/专家数量对照。不要同时改变loss与输出门控。本轮新类从头训练；不使用已训练300轮权重再训300轮与原模型作同预算比较。

主比较采用对应的独立val80选择方案，再固定方案评估test100×15。记录full/missing14/all15、k=1/2/3/4、是否缺T1ce；同时统计WT/TC/ET和ED/NCR、FP/FN体积、NCR→ED/ET混淆、小病灶及空GT假阳性。已有测试集已被反复查看，后续显著性与泛化结论需说明这一研究选择过程。

先看新Local与旧Local，再看新Comm与旧Comm。如果两条均提高而Local/Comm仍接近，应归因于特征注入，不能强行称通信改善。对固定checkpoint可用 `disable_feature_injection=True` 作新路径干预；attention平均值不是因果贡献。

## 2. 交互分割：把人工提示和LLM贡献分开

| 对照 | 输入/工具 | 回答的问题 |
|---|---|---|
| 原自动预测 | 无提示 | 自动模型起点 |
| 人工结构化提示＋同一修正器 | 固定点/框预算 | 提示修正器是否改善局部错误 |
| 规则文字＋同一修正器 | 同样ROI/点 | 固定语言模板能否足够 |
| Qwen文字＋同一修正器 | 同样ROI/点与调用预算 | LLM是否提高意图映射成功率 |
| 官方nnInteractive基线 | 明确选中的单MRI＋同样目标提示 | 现成交互模型的参照，报告输入差异 |

先不要把“LLM看图自动生成新点”与“LLM解释用户已有点击”放在同一对照里。本版只实现后者。视觉接口允许提供ROI图，但仍使用已绑定的点/ROI。

逐轮报告Dice、HD95、ROI内改善、ROI外改动（应为0）、退步病例比例、时间与点击次数。点击满足率分为网络预测阶段和硬约束后两项；硬约束后100%不能当作学习能力。使用相同点击预算及提示生成策略；不能让某一方法读取GT而另一方法只用用户输入。

反馈再训练另比较“训练前/后修正器在独立病例上的表现”；此结果不等同原自动五专家模型改进。本轮不自动微调原主干。

## 3. 本轮代码检查

检查脚本：

```bash
python -m nnunetv2.utilities.brats2021_audit_v2.agent_v2.feature_injection.checks \
  --output /tmp/feature_checks.json
python scripts/brats2021_audit_v2/interactive/test_core.py
python scripts/brats2021_audit_v2/interactive/check_controller.py
```

检查输出位于本目录 `verification/`，以最终JSON/log为准。覆盖：

- 新Local/Comm各阶段及15种mask与旧初始输出相等；旧参数初始化一致。
- 缺失专家不执行、缺失输入扰动无影响、注意力屏蔽、单遍joint解码。
- 真实train/validation step、epoch-end指标汇总、checkpoint恢复及新路径梯度。
- CPU合成病例的正式predictor加载、关闭DS、滑窗/TTA、NIfTI导出、五专家路由。
- 真正PlainConvUNet反传和保存/重载、部分监督、ET负点与NCR替换、ROI保护、无效操作原子失败、撤回。
- 实际命令行的概率轴转换→病例准备→修正→重放撤回。
- LLM动作合法性使用确定性替身；nnInteractive调用接口使用替身；不伪称运行了未下载的预训练模型。
- 训练病例白名单、矛盾替换、跨病例/模型版本重放检查。

尚未进行：新架构真实plans GPU显存/AMP/吞吐检查、正式300轮训练、真实病例交互修正器训练、Qwen/nnInteractive真实权重推理与质量评估。这些是随后实验，不包含在CPU通过的结论中。

当前改动没有删除原模型、旧结果或原始数据。旧源码恢复及续训合同注意事项见 [代码保留报告](04_CODE_RETENTION_AND_CLEANUP.md)。
