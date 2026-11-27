# 2025–2026 多智能体／专家协作：15 篇论文、公开代码与 BraTS 迁移判断

## 结论与适用范围

优先阅读 **CoPEFT、GHG、MAGRPO、LVAgent**：分别对应“保留已有模型再适配”“按接收者需求交流”“对协作结果进行优化”“多轮状态更新”。它们更能帮助定位当前 AgentComm 的改进，而不是单纯增加专家规模。具体实施顺序见 [代码计划](03_AGENT_V2_CODE_PLAN.md)。

检索与代码核查日期：**2026-09-29 UTC**。本表收录 **15 篇**：2025 年 11 篇、2026 年 4 篇；覆盖 ICCV、ECCV、TMI、NeurIPS、ICML、AAAI。研究对象包含协同感知、图学习、LLM 写作与代码、多模态视频、胸片推理、具身机器人和多智能体 RL，不局限于脑肿瘤或分割。SimMLM、LoMix 仍是现有工程背景，本次不把它们重复计入这 15 篇“协作机制”论文。

**代码证据口径：**15 个项目都核对了真实公开源码树和下列入口，不是只有 README 或“即将开源”说明；树 SHA、文件数和完整路径保存于 [public_repository_audit.json](public_repository_audit.json)。本次未安装依赖、下载所有权重或复跑论文实验，因此不声称 15 个项目都已验证可完整复现。`HEAD` 是检索时默认分支，固定版本以记录的 tree SHA 为准；Puppeteer 必须看指定分支。

**阅读时区分三件事：**参数联合微调、通信／拓扑策略学习、推理时讨论编排。三者都能启发 agent 协作，但不应统称为“多个 LLM 权重共同微调”。下面每篇的“迁移建议”是针对本项目的推断与待验证方案，不是原论文对 BraTS 的结论。

## 论文总表

| 编号 | 论文／简称 | 正式出处 | 任务 | 实际更新或协作机制 | 优先级 |
|---|---|---|---|---|---|
| R01 | [CoPEFT](https://ojs.aaai.org/index.php/AAAI/article/view/34502) | AAAI 2025 | 多车协同感知、跨域适配 | 协作适配器与 agent prompt 的参数高效微调 | A：优先读与迁移 |
| R02 | [GHG](https://proceedings.neurips.cc/paper_files/paper/2025/hash/558d48c1f08675daa636e09bfe94a89e-Abstract-Conference.html) | NeurIPS 2025 主会 | 异构、变化图上的多智能体学习 | 图模型学习与需求驱动的协作关系 | A：协作需求与专家分工 |
| R03 | [MAGRPO](https://ojs.aaai.org/index.php/AAAI/article/view/40487) | AAAI 2026 | LLM 协作写作与代码生成 | MAGRPO，多 agent、多轮策略微调 | A：协作目标设计 |
| R04 | [LVAgent](https://openaccess.thecvf.com/content/ICCV2025/html/Chen_LVAgent_Long_Video_Understanding_by_Multi-Round_Dynamical_Collaboration_of_MLLM_ICCV_2025_paper.html) | ICCV 2025 | 长视频理解 | 推理时多轮讨论、反思与动态组队 | A：有状态的多轮修正 |
| R05 | [MA-VLA](https://arxiv.org/abs/2608.25864) | ECCV 2026 | 多机械臂协作、未见协作组合泛化 | VLA 训练、原子任务分配与 Arm Shuffle | B：组合泛化实验设计 |
| R06 | [CXRAgent](https://ieeexplore.ieee.org/document/11611226/) | IEEE TMI 2026，Early Access | 胸片问答、报告与多阶段解释 | Director 编排、证据验证与专家角色协作 | B：消息可靠性与验证 |
| R07 | [Puppeteer](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f1320d2e2842169c6fc89dcbd80e94d0-Abstract-Conference.html) | NeurIPS 2025 主会 | LLM 多 agent 任务求解 | 强化学习更新协作编排策略 | B：动态选边和停止 |
| R08 | [MaAS](https://proceedings.mlr.press/v267/zhang25bi.html) | ICML 2025 | 数学推理、代码生成等 LLM 任务 | 查询条件化协作架构与算子搜索 | B：按缺失模式适配协作 |
| R09 | [ARG-Designer](https://ojs.aaai.org/index.php/AAAI/article/view/39481) | AAAI 2026 | LLM 推理与代码任务的团队设计 | 条件自回归图生成与设计器训练 | B：有约束的通信图 |
| R10 | [ECON](https://proceedings.mlr.press/v267/yi25c.html) | ICML 2025 | 多 LLM 协作推理 | 信念建模与层次策略学习 | B：条件信任与协作 |
| R11 | [AgentNet](https://proceedings.neurips.cc/paper_files/paper/2025/hash/9a379c1b05793d1c42dc832269834515-Abstract-Conference.html) | NeurIPS 2025 主会 | 复杂推理与代码任务 | 去中心化路由、协作图与经验更新 | C：长期能力画像 |
| R12 | [SYMPHONY](https://papers.neurips.cc/paper_files/paper/2025/hash/537d89d08145ce0432bdb7e0bc9759e1-Abstract-Conference.html) | NeurIPS 2025 主会 | 问答、交互购物、程序生成 | 异构模型组装与搜索式协同规划 | C：异构互补与反同质化 |
| R13 | [CEC](https://proceedings.mlr.press/v267/jha25b.html) | ICML 2025 | 合作环境中的零样本队友协调 | 多环境合作策略训练 | B：组合分布与泛化评估 |
| R14 | [GauDP](https://papers.neurips.cc/paper_files/paper/2025/hash/0895de150660b6c2aef9b0f098cb1dcd-Abstract-Conference.html) | NeurIPS 2025 主会 | 多机械臂协作操控 | 共享空间表征与扩散策略学习 | B：空间消息保留 |
| R15 | [VIKI-R](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ab16cc8f472cf94b282dbff7b99f5f8e-Abstract-Datasets_and_Benchmarks_Track.html) | NeurIPS 2025 Datasets and Benchmarks Track | 具身多 agent 选择、任务规划与轨迹协作 | 监督微调后进行 GRPO，配合多层级任务反馈 | C：分阶段训练与成本奖励 |

## 逐篇总结与代码入口

### R01 · CoPEFT: Fast Adaptation Framework for Multi-Agent Collaborative Perception with Parameter-Efficient Fine-Tuning

**作者／出处：**Quanmin Wei, Penglin Dai, Wei Li, Bingyi Liu, Xiao Wu；AAAI 2025。[论文原始来源](https://ojs.aaai.org/index.php/AAAI/article/view/34502) · [作者公开实现](https://github.com/fengxueguiren/CoPEFT)。

**论文做了什么：**在已有协同感知模型上加入 Collaboration Adapter 与 Agent Prompt，针对域变化进行少量参数更新，保留预训练模型能力。实验涉及 OPV2V、DAIR-V2X 等协同感知设置。它直接研究“已有专家怎样适配新的协作条件”。

**对当前工程的迁移建议：**最贴合你已有 SemanticMoE 表现较好的现状：显式迁移旧 joint/expert 权重，优先训练通信适配器、路由与融合门，再逐步解冻。必须与同样加载旧权重的无通信模型比较。

**适用边界：**agent prompt 并不等于自然语言 LLM；车端协作与 MRI 模态缺失不是同一问题。额外微调属于“300 轮预训练＋适配”，不能算成纯 300 轮从头训练。

**已核对代码入口：**`opencood/models/point_pillar_baseline_multiscale_copeft.py`；`opencood/tools/train_fine_tuning.py`。源码树包含 158 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

### R02 · Graphs Help Graphs: Multi-Agent Graph Socialized Learning

**作者／出处：**Jialu Li, Yu Wang, Pengfei Zhu, Wanyu Lin, Xinjie Yao, Qinghua Hu；NeurIPS 2025 主会。[论文原始来源](https://proceedings.neurips.cc/paper_files/paper/2025/hash/558d48c1f08675daa636e09bfe94a89e-Abstract-Conference.html) · [作者公开实现](https://github.com/Jillian555/GHG)。

**论文做了什么：**让处理不同图数据的 agents 选择协作对象及协作程度，以适配各自学习需求；通过图形式的知识交流和原型机制保留、共享信息。公开训练入口包含多 agent 的图增量学习实验。

**对当前工程的迁移建议：**消息应由接收方当前难点决定，而非只把其他模态平均一下。保留四个模态专家的局部监督，把“需要什么信息”与“谁能提供该信息”分开建模。

**适用边界：**不是 LLM 对话模型，也没有验证 BraTS 上的缺失模态收益；不能用强制四个专家预测一致代替有选择的知识交换。

**已核对代码入口：**`Baselines/ghg_model.py`；`pipeline.py`；`train.py`。源码树包含 14 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

### R03 · LLM Collaboration with Multi-Agent Reinforcement Learning

**作者／出处：**Shuo Liu, Zeyu Liang, Xueguang Lyu, Christopher Amato；AAAI 2026。[论文原始来源](https://ojs.aaai.org/index.php/AAAI/article/view/40487) · [作者公开实现](https://github.com/OpenMLRL/CoMLRL)。

**论文做了什么：**把协作建模为合作型多智能体强化学习，使用 Multi-Agent Group Relative Policy Optimization 联合优化多轮交互；关注独立训练的 LLM 不一定善于合作的问题。正式出处为 AAAI 2026，预印本发表于 2025 年。

**对当前工程的迁移建议：**损失需要奖励“协作后的团队结果”，并让消息产生可归因的边际收益。先用可微分割损失和修正前后对照实现这一原则；仅在之后引入离散选边或停止动作时考虑 RL。

**适用边界：**MAGRPO 的策略比率、采样奖励不能直接照搬为体素 Dice 的梯度。不要把普通反向传播改名为 MARL。

**已核对代码入口：**`comlrl/trainers/reinforce/magrpo.py`。源码树包含 42 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

作者的任务实验仓库：[LLM_Collab_Code_Generation](https://github.com/OpenMLRL/LLM_Collab_Code_Generation)。不要与同名的无线通信 MAGRPO 项目混淆。

### R04 · LVAgent: Long Video Understanding by Multi-Round Dynamical Collaboration of MLLM Agents

**作者／出处：**Boyu Chen, Zhengrong Yue, Siran Chen, Zikang Wang, Yang Liu, Peng Li, Yali Wang；ICCV 2025。[论文原始来源](https://openaccess.thecvf.com/content/ICCV2025/html/Chen_LVAgent_Long_Video_Understanding_by_Multi-Round_Dynamical_Collaboration_of_MLLM_ICCV_2025_paper.html) · [作者公开实现](https://github.com/64327069/LVAgent)。

**论文做了什么：**根据任务组队，agents 感知视频、形成回答与依据，再经多轮交流和反思调整协作。研究长视频中的多模型互补及动态协同，而不是简单独立答案投票。

**对当前工程的迁移建议：**第二轮必须读取第一轮更新后的局部状态、预测与分歧，再决定向谁求助；最多先比较一轮与两轮，记录每轮增益和耗时。

**适用边界：**主要是 MLLM 推理编排，不等同于端到端联合微调。原样重复运行同一个未更新输入的通信块，不能称为多轮协商。

**已核对代码入口：**`all_model_agent.py`；`discuss_final_lvbench.py`。源码树包含 345 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

### R05 · MA-VLA: Multi-Arm Vision-Language-Action Model for Collaboration and Compositional Generalization

**作者／出处：**Zaibin Zhang et al.；ECCV 2026。[论文原始来源](https://arxiv.org/abs/2608.25864) · [作者公开实现](https://github.com/zhangzaibin/future-robots)。

**论文做了什么：**将协作任务拆成分配给各机械臂的原子动作提示，训练时同步置换每个机械臂的观测、状态与任务提示，减少对固定角色配置的依赖，并评估训练中未出现的协作组合。

**对当前工程的迁移建议：**关注“可用 agent 集合改变后，局部能力如何重新组合”。在基础 15 种已见组合鲁棒性实验之外，可以另设未见组合划分，检验真正的组合泛化。

**适用边界：**T1、T1ce、T2、FLAIR 具有固定语义，不能直接随机交换通道标签。若用置换等变设计，必须连同 modality ID 与对应状态一起处理。

**已核对代码入口：**`scripts/train.py`；`src/openpi/training/config.py`；`server_agent0.py`。源码树包含 101 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

作者论文标注 ECCV 2026，并可在 [ECCV 官方接收列表](https://eccv.ecva.net/Conferences/2026/AcceptedPapers) 按标题检索。公开仓库有训练代码，但 README 存在模板残留；本次未验证其权重、数据与环境能完整复现。

### R06 · CXRAgent: Director-Orchestrated Multi-Stage Reasoning for Chest X-Ray Interpretation

**作者／出处：**Jinhui Lou, Yan Yang, Zhou Yu, Zhenqi Fu, Weidong Han, Qingming Huang, Jun Yu；IEEE TMI 2026，Early Access。[论文原始来源](https://ieeexplore.ieee.org/document/11611226/) · [作者公开实现](https://github.com/laojiahuo2003/CXRAgent)。

**论文做了什么：**使用 Director 编排工具与多阶段推理，通过证据验证和任务相关角色协作形成结果，并维护上下文信息。它提供“先核验证据，再接纳专家建议”的医学多 agent 设计。

**对当前工程的迁移建议：**在通信接收侧加入可校准的质量评估：某个 agent 低熵并不保证正确，应结合区域证据、分歧和训练期修正收益估计消息可靠性。

**适用边界：**胸片语言输出不同于 3D 体素分割；不能据此声称专家权重具有临床因果解释，也不能把全部模块描述成联合梯度微调。

**已核对代码入口：**`medAgent/agent/agent.py`；`chat.py`。源码树包含 45 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

DOI：[10.1109/TMI.2026.3713585](https://doi.org/10.1109/TMI.2026.3713585)，2026-07-15 在线发表；[2025 年预印本](https://arxiv.org/abs/2510.21324) 与正式发表年份分开记录。

### R07 · Multi-Agent Collaboration via Evolving Orchestration

**作者／出处：**Yufan Dang et al.；NeurIPS 2025 主会。[论文原始来源](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f1320d2e2842169c6fc89dcbd80e94d0-Abstract-Conference.html) · [作者公开实现](https://github.com/OpenBMB/ChatDev/tree/puppeteer)。

**论文做了什么：**由可学习的编排器根据任务状态选择下一步参与的 agent，动态形成协作路径，优化质量与协作效率。重点是组织过程随反馈演化，而非固定所有 agent 每轮全连接交流。

**对当前工程的迁移建议：**可在后续版本学习是否继续通信、向谁通信；当前四个模态先用可微的可拒绝消息门，建立收益后再考虑离散策略。

**适用边界：**学习的是编排策略，不能一概表述为所有底层 LLM 都在联合微调。四 agent 的简单任务无需先引入复杂 RL 控制器。

**已核对代码入口：**`puppeteer/inference/policy/REINFORCE_continuous.py`；`puppeteer/inference/graph/agent_graph.py`。源码树包含 46 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

### R08 · Multi-agent Architecture Search via Agentic Supernet

**作者／出处：**Guibin Zhang, Luyang Niu, Junfeng Fang, Kun Wang, Lei Bai, Xiang Wang；ICML 2025。[论文原始来源](https://proceedings.mlr.press/v267/zhang25bi.html) · [作者公开实现](https://github.com/bingreeky/MaAS)。

**论文做了什么：**以 Agentic Supernet 表示多种协作流程，为不同查询选择或采样适合的架构，并根据任务反馈优化流程。与固定一套多 agent 流程处理所有输入形成区别。

**对当前工程的迁移建议：**单模态、双模态、四模态不必共享同样的通信强度；可以按 availability 与质量特征选择少量候选拓扑，并严格限制搜索空间。

**适用边界：**架构/流程优化不等于对所有模型权重做分割式反向传播；不要一开始同时搜索专家数、轮数、损失和全部连边，导致无法消融。

**已核对代码入口：**`examples/maas/optimize.py`；`maas/ext/maas/scripts/optimizer.py`。源码树包含 277 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

### R09 · Assemble Your Crew: Automatic Multi-agent Communication Topology Design via Autoregressive Graph Generation

**作者／出处：**Shiyuan Li, Yixin Liu, Qingsong Wen, Chengqi Zhang, Shirui Pan；AAAI 2026。[论文原始来源](https://ojs.aaai.org/index.php/AAAI/article/view/39481) · [作者公开实现](https://github.com/Shiy-Li/ARG-Designer)。

**论文做了什么：**把团队组成及通信拓扑表示成条件自回归图生成，不局限于修改预定义图模板；联合决定参与者和连边以适应任务。

**对当前工程的迁移建议：**当前四模态身份固定，但可用节点与边应随缺失模式变化。尤其双模态时，应能选择“接纳或拒绝唯一同伴”，而不是被 softmax 强制赋予权重 1。

**适用边界：**本项目只有四个有物理含义的节点，不需要照搬语言图生成器。轻量边门控是本文启发下的工程假设，不是论文已经验证的 MRI 方法。

**已核对代码入口：**`experiment/train_ARGDesigner.py`；`experiment/humaneval/finetune_humaneval.py`。源码树包含 81 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

### R10 · From Debate to Equilibrium: Belief-Driven Multi-Agent LLM Reasoning via Bayesian Nash Equilibrium

**作者／出处：**Xie Yi, Zhanke Zhou, Chentao Cao, Qiyu Niu, Tongliang Liu, Bo Han；ICML 2025。[论文原始来源](https://proceedings.mlr.press/v267/yi25c.html) · [作者公开实现](https://github.com/tmlr-group/ECON)。

**论文做了什么：**显式建模对其他 agents 决策的信念，通过层次强化学习组织分布式推理与最终决策，探索反复显式辩论以外的协调方式。

**对当前工程的迁移建议：**接收者对不同模态的信任应依赖区域和当前证据；可训练一个小型 reliability head，估计消息在当前区域的价值，而非只使用全局均值 token。

**适用边界：**贝叶斯博弈的均衡条件不能直接声称在分割网络成立。置信度、信念概率与真实校准误差需分别记录。

**已核对代码入口：**`scripts/full_train.py`；`src/modules/agents/belief_policy_network.py`；`src/modules/agents/refine_module.py`。源码树包含 34 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

### R11 · AgentNet: Decentralized Evolutionary Coordination for LLM-based Multi-Agent Systems

**作者／出处：**Yingxuan Yang, Huacan Chai, Shuai Shao, Yuanyi Song, Siyuan Qi, Renting Rui, Weinan Zhang；NeurIPS 2025 主会。[论文原始来源](https://proceedings.neurips.cc/paper_files/paper/2025/hash/9a379c1b05793d1c42dc832269834515-Abstract-Conference.html) · [作者公开实现](https://github.com/zoe-yyx/AgentNet)。

**论文做了什么：**通过去中心化协作图与经验积累组织 agents，利用动态路由和已有经验改善任务分配，保留不同 agents 的能力分工。

**对当前工程的迁移建议：**给模态 agent 保留稳定身份，记录其在区域、缺失模式下的能力与通信增益；路由依赖这些可学习描述，而不是强制所有模态平均分工。

**适用边界：**经验/拓扑演化不等同于所有 LLM 权重端到端更新。如果引入病例记忆，只能来自训练数据，不能检索 test 标签或把 test 错例回灌训练。

**已核对代码入口：**`AgentNet_Code/models/agent_dag.py`；`AgentNet_Code/models/experience_pool.py`。源码树包含 30 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

### R12 · SYMPHONY: Synergistic Multi-agent Planning with Heterogeneous Language Model Assembly

**作者／出处：**Wei Zhu, Zhiwen Tang, Kun Yue；NeurIPS 2025 主会。[论文原始来源](https://papers.neurips.cc/paper_files/paper/2025/hash/537d89d08145ce0432bdb7e0bc9759e1-Abstract-Conference.html) · [作者公开实现](https://github.com/ZHUWEI-hub/SYMPHONY)。

**论文做了什么：**利用异构语言模型在规划搜索中的不同能力，以协作搜索组织候选步骤和反馈，评估多类任务中的互补性。

**对当前工程的迁移建议：**专家不应被一致性损失压成同一个预测器。保留 T1ce 对 ET、FLAIR 对广泛病灶证据的不同偏好，用最终协作收益衡量互补。

**适用边界：**主要是规划/推理协作，不是四模态端到端共同微调；不能在三维体素空间直接复制大规模 MCTS。

**已核对代码入口：**`hotpot/run.py`；`webshop/run.py`；`programming/run.py`。源码树包含 49 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

### R13 · Cross-environment Cooperation Enables Zero-shot Multi-agent Coordination

**作者／出处：**Kunal Jha, Wilka Carvalho, Yancheng Liang, Simon Shaolei Du, Max Kleiman-Weiner, Natasha Jaques；ICML 2025。[论文原始来源](https://proceedings.mlr.press/v267/jha25b.html) · [作者公开实现](https://github.com/KJha02/crossEnvCooperation)。

**论文做了什么：**研究跨环境训练是否让 agents 学到更可迁移的协作能力，在变化的合作环境和伙伴条件下评估零样本协调。公开实现包含 JAX 多智能体训练与环境代码。

**对当前工程的迁移建议：**训练不要只学习一个固定缺失模式；同时报告按模态数量及具体组合的表现。另设未见组合实验时，要预先排除相关训练组合。

**适用边界：**若训练阶段已覆盖全部 15 种模式，测试同一 15 种模式叫缺失鲁棒性，不能称为未见组合零样本泛化。

**已核对代码入口：**`baselines/CEC/ippo_general.py`。源码树包含 128 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

### R14 · GauDP: Reinventing Multi-Agent Collaboration through Gaussian-Image Synergy in Diffusion Policies

**作者／出处：**Ziye Wang, Li Kang, Yiran Qin, Jiahua Ma, Zhanglin Peng, Lei Bai, Ruimao Zhang；NeurIPS 2025 主会。[论文原始来源](https://papers.neurips.cc/paper_files/paper/2025/hash/0895de150660b6c2aef9b0f098cb1dcd-Abstract-Conference.html) · [作者公开实现](https://github.com/Ziyeeee/Policy-Lightning)。

**论文做了什么：**将局部视觉观测与一致的三维 Gaussian 表征结合，为多 agent 提供共享空间信息，并保留各自的局部观察用于策略学习。作者项目页指向 Policy-Lightning 实现。

**对当前工程的迁移建议：**四模态已配准，可以在低分辨率公共坐标系交换区域特征，避免只交换三个全局数字；消息仍需根据接收者局部预测调节。

**适用边界：**已配准 MRI 不需要照搬 3D Gaussian 渲染或机器人动作扩散模型；这是“共享空间＋局部视角”的结构启发。

**已核对代码入口：**`policy/gaudp.py`；`model/noposplat/gaussian_cnn.py`。源码树包含 109 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

作者项目：[GauDP](https://ziyeeee.github.io/gaudp.io/)。

### R15 · VIKI-R: Coordinating Embodied Multi-Agent Cooperation via Reinforcement Learning

**作者／出处：**Li Kang, Xiufeng Song, Heng Zhou, Yiran Qin, Jie Yang, Xiaohong Liu, Philip Torr, Lei Bai, Zhenfei Yin；NeurIPS 2025 Datasets and Benchmarks Track。[论文原始来源](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ab16cc8f472cf94b282dbff7b99f5f8e-Abstract-Datasets_and_Benchmarks_Track.html) · [作者公开实现](https://github.com/MARS-EAI/VIKI-R)。

**论文做了什么：**建立分层的具身协作任务和评估，结合监督训练与强化学习改进协调规划，覆盖 agent 选择、计划和感知相关协作环节。

**对当前工程的迁移建议：**分阶段学习：先让局部专家有效，再训练信息交换，最后评估额外一轮是否值得成本。若以后研究 RL，奖励应同时考虑协作收益与计算量。

**适用边界：**这是 NeurIPS Datasets and Benchmarks 轨道，不能写成主会方法论文；中心规划模型协调多个执行者，也不等于每个执行者都联合做 LLM 策略微调。

**已核对代码入口：**`verl/verl/trainer/main_ppo.py`；`eval/VIKI-L2/qwen.py`。源码树包含 356 个 Python 文件；数量只用于确认代码存在，不代表原创代码量或复现完整度。

## 从论文到当前代码：只迁移可检验的机制

| 当前证据或缺口 | 文献线索 | 本项目的最小实验 | 不能据此声称什么 |
|---|---|---|---|
| AgentComm 从头训练，没有继承已经训练好的 MoE 参数 | R01 CoPEFT | 另设旧权重迁移＋适配器微调，与相同预训练预算的 M0 比较 | 微调总成本仍是 300 轮 |
| attention 接近均匀、删除消息的固定 patch Dice 无变化 | R02 GHG、R03 MAGRPO | 修正分支直接监督、记录真实残差与反事实消息增益 | 非零梯度就等于有协作收益 |
| k=2 时唯一同伴的 softmax 权重恒为 1 | R07、R09、R10 | 加 null peer 或独立接收门，允许拒绝有害信息 | 全连接交换必然优于不通信 |
| 全局池化可能稀释小 ET 证据 | R06、R14 | 预测区域加权 token 与低分辨率空间消息 | 高 attention 等于病理因果贡献 |
| 当前只有一轮局部修正 | R04 LVAgent | 显式更新状态后做第二轮，比较增益与时延 | 把同一个静态块运行两遍就是协商 |
| 15 模式下存在组合分布变化 | R05 MA-VLA、R13 CEC | 已见模式鲁棒性与未见组合泛化分开设实验 | 训练覆盖全部模式仍是零样本组合泛化 |
| 专家需要互补而非被压成一样 | R11、R12 | 保留局部损失、分区域可靠性和模态身份 | 均匀权重或预测一致意味着公平分工 |

## 检索与引用边界

筛选围绕 “multi-agent collaboration / coordination / fine-tuning / communication topology / collaborative perception / multi-agent reinforcement learning”，交叉核对正式 proceedings、作者论文和官方代码链接。会议年份以正式接收／出版来源为准：例如 MAGRPO、ARG-Designer 的预印本为 2025 年，正式 AAAI 出处为 2026 年；CXRAgent 标注 TMI Early Access；VIKI-R 单列 Datasets and Benchmarks 轨道。

未把“只有 2025 预印本但正式属于其他会议”“代码链接无法确认”“只有待开源说明”的候选强行写成指定顶会且有完整实现。MALT、ICLR 2025 的 Multiagent Finetuning 等不计入本表，以保持所要求的会议范围。论文性能数字不横向拼接为 BraTS 的预期提升；当前数据能否获益由 [100 test 评估方案](03_AGENT_V2_CODE_PLAN.md) 决定。
