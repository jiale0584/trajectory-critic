# 简历量化成果草稿（来源与对照基线）

以下可按岗位选用2–3条。数字只对应指定历史实验，不能合并为单次实验或改写为显著算法提升。

## Adaptive Rollout Engine

**可用条目：**

> 实现Coding Agent状态化Checkpoint与独立Continuation、预算记账和Pristine Regrade闭环；在3个SWE-bench Pro任务、3个Seed、162次终点动作的正式对照中，Adaptive获30/54次成功（55.56%），对比Root 9/54（16.67%），每次成功摊销模型调用减少70.19%、记录模型费用减少64.87%。

> 相比Fixed Branching，Adaptive多获2次成功（30/54 vs 28/54），每次成功摊销调用减少7.67%；模型USD/成功略增1.01%，如实保留效果与成本权衡。通过9个共享前缀复用，相对两策略分别准备节省108次物理调用及记录模型消耗USD 0.085038408。

**来源：** 项目一`evidence/agentic-rl-three-strategy-v1/summary.json`、`docs/formal-three-strategy-results.md`。Root/Fixed/Adaptive总调用645/648/641，协议模型USD 0.552901242/0.598286040/0.647527098。摊销指标包含失败尝试；共享前缀节省为物理执行口径，不与策略收益重复相加。

**面试应同时说明：** 三任务小样本、动作相关，未证明统计优势；结果来自`7bcf44a`调度修复前，不能声称在线后验更新已产生正式收益；费用是记录的模型API消耗，不是完整云账单。

## Trajectory Critic：数据与质量工程

**可用条目：**

> 构建并审计855条真实Coding Agent Continuation（308成功、547有效失败），保留Checkpoint/上下文/补丁与独立终局评分链路，形成82组严格同决策状态、不同首动作及后缀收益的偏好对照；采用每状态一对与共享前缀分组，避免笛卡尔积扩张及数据泄漏。

> 完成1,111条既有轨迹记录的离线质量诊断与可追溯规则筛选：区分855条历史Continuation与256条正式A/B调度记录，将115条未评分与93条有效失败明确隔离；非空补丁规则保留历史352/855条及全部308条成功，同时量化其仅保留5/82组原偏好对照的覆盖损失。

**来源：** `data/CURRENT.json`、`data/0b543e15ef46e1a5/{continuations,preferences}.jsonl`、`COUNTERFACTUAL_002_REPORT.md`；本次`reports/portfolio-offline-20261031/{metrics.json,trajectory-quality.csv,source-manifest.json}`。

**基线：** 规则前原始855条历史快照/256条正式调度记录；筛选规则不按成功/失败标签值决定保留。1,111是本地分析记录数，不是1,111个独立任务；筛选后成功比例是数据构成变化，不是模型提升。82组是已观察完整后缀偏好，不是已证明首动作因果价值。

## Trajectory Critic：真实Agentic RL工程（可选）

**可用条目：**

> 完成4B Coding Agent的CISPO与CISPO+GiGPO双臂历史实验闭环，各4轮、各3次有效参数更新；对256条训练调度记录建立评分覆盖与故障审计，识别141条有效评分及115条未评分，分离推理链路、准入、Verifier超时与混合工具超时，并定位5个完成补丁的独立补评分候选。

> 对最终独立评估进行任务对齐与缺失敏感性分析：A/B在10个共同有效任务上分别成功1项/2项，精确双侧McNemar p=1；输出有限/不确定结论及局部优势覆盖诊断，未将参数更新或样本筛选包装为能力提升。

**来源与基线：** `reports/mini-coder-agentic-rl-004/OFFLINE_ANALYSIS.zh-CN.md`及对应`offline-*`证据。A=CISPO，B=CISPO+GiGPO，共同初始化；Base/A/B三方共同有效9项为1/9、1/9、2/9。最终冻结12项中两项共同缺失，B−A极值界[−8.33,+25.00]个百分点。

**不宜使用的改写：** “GiGPO显著提升成功率”“轨迹清洗提升模型性能”“已验证完整同状态局部信用分配”“855条数据可直接用于on-policy RL”“每次成功总云成本下降64.87%”。
