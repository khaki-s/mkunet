"""Render the human-curated review together with verifiable repository status."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
rows=json.loads((ROOT/'literature/miccai_29_verification.json').read_text())
reviews=[
 ('工具编排','模态模型输出结构化证据，再由指南约束协调；适合报告/工作流，不是可微特征通信。'),
 ('轮廓工具，重点','把指南转为3D轮廓操作；可参考文字到执行接口，不证明LLM与UNet特征已经对齐。'),
 ('概念学习','用agent修订概念及权重；可启发语义监督，但REIMS光谱不是MRI体素。'),
 ('工程可复现','产物契约和确定性执行；适合保存每次交互前后mask、参数和坐标。'),
 ('模型选择','根据物理特征选择工具/网络；适合配置辅助，不能直接当分割网络层。'),
 ('长流程控制','计划、产物绑定、局部恢复；适合多轮修正会话的状态管理。'),
 ('诊断辩论','对比仲裁与拒绝无证据结论；不要把多agent投票当可靠的像素GT。'),
 ('缺失模态，重点','诊断agent与质控agent协作、人工反馈；可借鉴不确定性触发复核，非分割模型。'),
 ('标注流程，重点','候选框、跟踪、视觉核验与人工审查；适合交互训练数据构建。'),
 ('表型发现','分析/提出/验证的统计循环；可借鉴消融验证，不直接提供特征融合模块。'),
 ('校准与拒绝','校准后验及拒答机制；可参考拒绝不可靠修正，但QA保证不能迁移为Dice保证。'),
 ('工具与检索','Plan-Execute-Reflect及确定性审查；适合指令/结果审计，不是UNet特征对齐。'),
 ('偏差审计','拆分工具选择、流转和推理偏差；可审计不同缺失组合的失败分布。'),
 ('检索决策','针对稀有疾病动态改进证据检索；可借鉴难例检索，不能用test标签回灌。'),
 ('视觉专家工具，重点','统一调度分割/测量/诊断工具；可参考独立工具封装而非重训所有专家。'),
 ('具身动作','指南解释到扫描动作；可参考可执行动作与反馈，不建议先移植机器人RL。'),
 ('人类偏好','结构化拒绝反馈与contextual bandit；可参考交互反馈，分割奖励需另行定义。'),
 ('长会话评估','历史记忆与时间顺序评估；可参考多轮提示上下文，不提供mask decoder。'),
 ('影像合成，重点','检索指南加多角色critic修正合成结果；可参考错误反馈，不当作缺失模态真实信息。'),
 ('测试时适配，重点','预测、监测、选择、更新四角色；先区分推理纠错与改变权重的TTA实验。'),
 ('牙科工具','空间层级工具+共识协调；可参考冲突解决和可追踪工具输出。'),
 ('局部证据','按用户检查清单定位WSI证据并反思；适合局部ROI复核与修正日志。'),
 ('证据收集','量化证据、补充缺项、核对结论；适合决定是否继续请求交互提示。'),
 ('规则约束','显式诊断规则与校准；可参考一致性检查，勿当作体素级路由训练公式。'),
 ('模态获取，重点','根据收益/成本决定是否获取下一模态；可启发推荐补充检查，区别于固定缺失分割。'),
 ('层次RL','放疗种子布局的层次动作规划；已有真实序列动作，非静态MRI专家注意力。'),
 ('LLM纠错分割，最高','LLM输出空间约束，多个SAM修正并按可靠性自训练；最接近文字/框纠错路线。'),
 ('代码agent','按请求生成可执行组织分析流程；适合离线分析，不能自动成为分割特征学习。'),
 ('几何视觉语言，重点','多视角渲染+SAM候选+几何/VLM识别；可参考空间绑定，网格方法不能原样用于MRI。'),
]
assert len(rows)==len(reviews)==29
overrides={5:'https://github.com/ChiZai123456/AutoLand',19:'https://github.com/exsinger-hub/MedRAD-SCA'}
lines=['# MICCAI 2026：用户清单中29篇agent论文的核查与取舍','',
 '核查日期：2026-10-14。范围为你提供的`reference/论文清单.csv`中的29条，并不声称会议全部agent论文恰好29篇。29个官方页面均已读取；与本任务较近的9篇另下载全文并核对CSV的SHA256。没有把网页“Code”链接存在当作完整代码已经发布。','',
 '## 1. 全部29篇：任务类型、实际公开代码、可借鉴部分','',
 '“源码存在”表示在固定commit的文件树发现Python源文件并抽查README/部分实现；没有安装这些论文的完整依赖、下载全部模型或复现其结果。404只表示本次公开访问不可用。','',
 '| 序号 | 论文（官方页面） | 方向 | 作者仓库核查 | 对本任务的启示与限制 |','|---|---|---|---|---|']
ledger=[]
for row,(category,review) in zip(rows,reviews):
 n=int(row['number'])
 links=[u for u in row.get('code_links',[]) if 'github.com/' in u]
 url=overrides.get(n,links[0] if links else None)
 state='官方页面未找到公开库链接'
 if url:
  repo='/'.join(url.split('github.com/')[1].strip('/').split('/')[:2]).removesuffix('.git')
  metadata_path=ROOT/'literature/repositories'/repo.replace('/','__')/'verification.json'
  if metadata_path.exists():
   d=json.loads(metadata_path.read_text())
   if d.get('error'):state=f'[库链接]({url})：本次访问失败（{d["error"]}）'
   elif d.get('python_files',0)==0:state=f'[库链接]({url})：当前未发现Python实现，不能称完整开源'
   else:state=f'[源码]({url}/tree/{d["commit"]})；{d["python_files"]}个.py，已固定版本'
  else:state=f'[库链接]({url})：实现未核实'
 lines.append(f'| {n} | [{row["title"]}]({row["info_url"]}) | {category} | {state} | {review} |')
 entry={'number':n,'title':row['title'],'official_url':row['info_url'],'repo_url':url,'code_status':state,
        'fulltext_reviewed':(ROOT/f'literature/miccai_{n:02d}_full.txt').exists()}
 pdf=ROOT/f'literature/miccai_{n:02d}.pdf'
 if pdf.exists():entry['pdf_sha256_matches_user_csv']=hashlib.sha256(pdf.read_bytes()).hexdigest()==row['sha256']
 ledger.append(entry)
lines.extend(['','## 2. 优先阅读与真正的代码连接点','',
 '**RaMA（27）最接近“指出分割不好，再修正”。** 原任务是心脏分割的无源域适配。`src/llm/score.py`把原图与预测叠加图给MLLM，获得分器官评分、FP/FN点；`src/refinement/`调用不同SAM；`src/finetune_target.py`用修正伪标签和评分更新分割模型。这是通过图像、坐标和结果传递信息，不是直接把UNet中间张量送入LLM。其2D、器官定义、评分提示和目标域训练设定均需适配。我们第一阶段只做冻结权重的交互推理，避免把TTA收益混入自动分割结果。',
 '',
 '**OncoAgent（2）支持“语言→执行规则→3D轮廓”路线。** 可借鉴指南解析、结构化空间操作；本次作者库公开访问返回404，不能作为可直接运行的复现依赖。论文不证明LLM能凭一句“这里不好”直接优化任意UNet特征。',
 '',
 '**FetalAgents（15）支持“调度已有视觉专家”路线。** 仓库含多类视觉工具和外部模型封装，可参考工具输入输出与任务路由。对当前工程更适合把分割、ROI检查、体积测量做成工具，不必把所有专用模型变成语言模型。',
 '',
 '**TSegAgent（29）支持“语言必须绑定可靠几何”。** 已检查`mesh_renderer.py`、`predictor.py`、`fdi_classifier.py`：利用多视角与像素—网格关系产生牙齿候选、结合VLM识别。MRI需换成体素世界坐标和切片变换，不能套用牙弓/网格先验。',
 '',
 '**ClinLoop（8）、SAGEAgent（25）提供不同缺失模态方向。** 前者区分诊断与质控、用人工确认反馈处理不完整数据；后者主动决策是否获取下一诊断模态。它们可启发“何时请求人工/补充模态”，但不是证明当前四个MRI专家需要相互QKV通信。ClinLoop本次未找到公开仓库；SAGEAgent有实际源代码。',
 '',
 '**Multi-Agent TTA（20）与MedRAG-SCA（19）适合纠错闭环研究。** 前者有实际预测/监测/适配代码；后者本次库只发现文档，没有Python实现。两者均不应直接成为当前300轮控制实验的新训练loss。',
 '',
 '上述每篇的正式出处见表中官方页面。详细本地证据见[literature](literature/)及[最终核查清单](literature/miccai_review_ledger.json)；早期抓取记录中的pdftotext缺失已用临时目录中的pypdf完成文本提取，原PDF未改动。',
 '',
 '## 3. 这29篇不能替代的部分','',
 '工具调用型agent论文多数不训练UNet特征到LLM token的映射。如果研究目标是端到端语义对齐，还需Sa2VA/STAMP等自然图像视觉语言分割的代码依据，见[交互与对齐计划](05_LLM_UNET_INTERACTIVE_PLAN.md)。如果目标仍然是自动缺失模态分割，应先做五专家2×2消融，LLM不是前置条件。',
 '',
 '不要把LLM自报confidence直接当校准概率，不要让模型声称“缺失的T1ce显示了某征象”，不要用test100人工纠正标签继续训练后仍报告原测试集的泛化提升。交互式推理可以使用测试时用户提示，但须单列交互次数、提示来源与是否更新权重。'])
(ROOT/'04_MICCAI2026_29_AGENT_REVIEW.md').write_text('\n'.join(lines)+'\n')
(ROOT/'literature/miccai_review_ledger.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+'\n')
