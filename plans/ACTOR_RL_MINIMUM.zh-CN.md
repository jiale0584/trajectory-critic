# 下一阶段：可训练 Coding Actor 的 CISPO + GiGPO 最小闭环

> 实施进展（2026-10-22）：M1概率/step协议与M2 CISPO核心已实现于 `actor/`，真实1.5B CPU/FP32的数值及单轮Coding reward更新已完成；见 [`验收报告`](../reports/ACTOR_CISPO_001.zh-CN.md)。M1的真实2任务×2步工具交互、CUDA/BF16和显存仍未验收。M3完整GiGPO及后续模块未实施。本文件下文保留原工程路线，实际运行入口以 `actor/README.zh-CN.md` 为准。

日期：2026-10-22。本文件取代旧研究方向中“有限候选策略优化即可作为终点”的定位；旧文件作为历史设计保留。

## 1. 唯一主问题与本轮边界

项目二研究 **Coding Agent 多步强化学习和局部信用分配**。核心比较：

| 组别 | 参数更新 | 优势信号 |
|---|---|---|
| A | CISPO | 常规轨迹级 group-relative advantage |
| B | CISPO | GiGPO 轨迹级 + 状态锚点级 advantage |
| C | CISPO | 与 B 相同的 GiGPO，加动作条件 Critic 对局部估计的增量 |

最终判据是 C 相对 B 的 **未见任务成功率／样本效率**，同时报告 Critic 额外总成本。S0、Q 预测、AUROC、Selector 或搜索调度均不是终点。Critic 允许无效甚至有害。

本轮真实完成的是恢复／动作干预／预算终局／独立评分。没有完成 Actor 参数更新，也没有启动新 GPU。16 次结果见 `reports/S0_CONTROLLED_001.zh-CN.md`；这些 DeepSeek 轨迹不能冒充下述开源 Actor 的 on-policy batch。

## 2. 固定 Actor 与硬件方案

- 首选 `Qwen/Qwen2.5-Coder-1.5B-Instruct`，revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`，已有本地基础权重可复用。使用 **AutoModelForCausalLM**，不能把现有 SequenceClassification Critic 的 scalar head 当 Actor。
- 固定 tokenizer/chat template/tool schema 的文件 SHA；支持 bash 工具，生成原始 reasoning/content/工具 JSON。执行器只解析与分派，不重写被计概率的文本。
- BF16 冻结基础权重 + LoRA rank16/alpha32/dropout0，目标层 q/k/v/o/gate/up/down；AdamW lr `1e-5`、betas `.9/.95`、eps `1e-8`，gradient clip 1。这是起始工程配置，不是已经验证的最优超参。
- **最小 smoke：1×RTX4090 24GB、64GB RAM、100GB SSD**；训练与采样串行，共享单份 frozen backbone，old adapter 快照先评分后切换 train adapter。microbatch1、梯度累积8、gradient checkpointing、分块 LM log-softmax，8K context / 1K response 起步；8K→16K 必须先实测显存与吞吐。不要沿用 Critic 的 NF4 量化概率作为 Actor BF16 行为概率。
- 充裕方案 1×A100 80GB；再需要吞吐时才拆 rollout GPU。首版不用 vLLM、Ray 或分布式重构，避免引入采样／训练 kernel 差异。以后扩展时检查逐 token logprob parity。
- 每个决策用确定性、action-independent 的上下文裁剪；原文和实际输入 token IDs 都保留。训练按决策重放输入，不把整个长 episode 强塞进一个 8K 窗口。
- 初始采样 temperature1、top_p1（全支持），不额外 top-k；保存生成时的分布定义。若以后用 temperature .7，则 old/new 概率都必须按同一温度定义，不能混用 raw-softmax 与采样分布。

## 3. 按依赖顺序实现的工程模块与验收

以下模块是 **待实现** 的明确交付，不是已有可运行 CLI。第一优先是 M1/M2，而不是再采 64/120 条 Critic 数据。

### M1 — `actor/transport.py` + `actor/schema.py`：可训练概率接口（最高优先）

提供 `generate(input_ids, policy_version, seed)`、`log_probs(input_ids, response_ids, adapter_version)`、`save/load_adapter()`。Agent 从 sandbox 调用私有 Actor endpoint，训练进程保存原始 token 对齐信息；复用现有 ARE 工具与 pristine verifier，项目一代码只读。

每步最小 schema：

```text
task_id, split, root_seed, episode_id, step_id, policy_sha, tokenizer_sha,
prompt_token_ids, generated_token_ids, behavior_token_logprobs,
generated_token_mask, tool_json_span, assistant_reasoning_span,
raw_assistant_message, actual_tool_arguments, tool_output_evidence,
environment_anchor, agent_context_hash, budget_before/after,
reward_source, termination_kind, execution_cost
```

Observation/prompt/padding/人为注入动作的 loss mask 必须为0；每个新生成 token 在每步只算一次梯度，不能把后续 prompt 中重复的历史 assistant 再训练一遍。格式错误的实际生成也保留行为概率，不能只留下可执行成功样本。

**验收：** 两个真实 coding 环境各走至少2步；生成 logprob 与 frozen-old teacher forcing 逐 token 对齐（FP32 tiny fixture误差≤1e-5，GPU BF16容差先测定并冻结）；工具确实执行；old adapter/optimizer/RNG 保存恢复后一致。历史 DeepSeek 数据缺少 immutable weights/behavior logprobs，禁止用“当前 Actor 重评分”伪造旧策略概率。

### M2 — `actor/cispo.py` + `actor/train_step.py`：真实参数更新

根据 MiniMax-M1 §3.1 Eq.(4–5) 实现 token 级 CISPO：

\[
r_u=\exp(\log\pi_\theta(y_u|h_u)-\log\pi_{old}(y_u|h_u)),\quad
L=-\frac{\sum_u m_u\,\operatorname{sg}(\operatorname{clip}(r_u,0,1+\epsilon^{IS}_{high}))\,
\operatorname{sg}(A_u)\log\pi_\theta(y_u|h_u)}{\sum_u m_u}.
\]

起始 `epsilon_IS_high=.2`、不设有效下截断、无 KL penalty；A/B/C 完全相同。**clip 的是 detached importance weight，不是 PPO min-surrogate，不会把超上界的 token 梯度置零。** 首版每个 rollout batch 1 epoch、1–2 minibatch 更新，old logprob 不随 optimizer 改变；之后增加复用需报告 ratio/ESS。

真实流程：冻结 old Actor → 同任务多轨迹 → 独立 reward → 构造 advantage → teacher-force 当前 Actor → backward → optimizer.step → 新 policy SHA → 新采样。checkpoint 包括 optimizer、RNG、old/new adapter SHA、任务游标、费用账本。无 reward variance 时梯度为0是正确结果，不能偷偷换奖励。

**验收：** 解析梯度 fixture 验证超过 clip 上限仍有梯度、old/adv 无梯度、mask 正确；小型随机模型做正负 advantage 的真实更新，正样本 logprob 上升负样本下降；再用 M1 两任务 batch 更新并确认权重 SHA 改变。达到这里才称“CISPO 更新链已打通”。

### M3 — `actor/anchors.py` + `actor/advantages.py`：GiGPO 最强可复现基线

原论文 §4.1–4.3：episode group 同任务同初态，`A_E=(R-mean R)/F_E`；锚点组内 `G_t=sum_{k>=t} gamma^(k-t) r_k`，`A_S=(G_t-mean_group G)/F_S`；`A_B=A_E+omega*A_S`，同一步所有 generated token 使用对应优势。首版主设置 gamma1、omega1、F=1（论文明确允许的无 std 变体）；标准差归一化与 gamma.95 作为预注册敏感性检查，不混入主比较。

实现必须保留两种锚点统计，避免将 Coding 的部分观测环境误当 WebShop 页面：

1. **环境锚点**：task/base/image + tracked/index/untracked 内容 hash + 当前 observation + tool config + 剩余逻辑预算。不能只按文件名、`git status` 或相同测试输出分组。ignored caches/process/network 并非 checkpoint 可恢复对象，记录 fresh-image 限制。
2. **策略条件严格锚点**：环境锚点 + 实际 Actor 可见 context token hash + policy version。在记忆不同的 recurrent/full-history Actor 下，即使环境工作区相同，动作分布仍可能不同；不能假装严格同一 s。

原始 GiGPO 的 env-anchor grouping 单独标名、复现并报告条件异质性；主严格比较中 A/B/C 使用同一 state/input contract。若采用 step-independent 固定观察／历史窗口以提高匹配，则三组同时采用、视为 scaffold 变化，不能只优化 C。singleton 的 A_S=0；重复出现／不同历史／同轨迹 loop 分别统计，不能重复计算同一个历史执行。

每 batch 报告总决策数、重复 anchor 个数、决策/token 加权覆盖率、**非初始状态**覆盖率、不同动作覆盖率、非零 return variance覆盖率、组大小分布、严格 vs env-only 差异。16次先导的 pooled 历史数量不是这些 on-policy 覆盖率。

**自然分组优先**。初态一定共享，但只在第一步有覆盖不能证明多步局部 credit 有效。自然非初态组不足时，允许主动恢复构造局部对照，但命名为“GiGPO + controlled-anchor augmentation”，额外采样/restore/regrade计费；相同对照采样骨架同时提供给 A/B/C 或另列等总预算子实验，不能将额外分支当原始 GiGPO 的免费能力。

### M4 — `actor/action_critic.py`：受控 Q 的增量接入

目标 `Q_phi(s,a,b,pi_version)=E[R_terminal | do(a), suffix pi, b]`。复用 S0 frozen action、共享 state6144/action2048 表示；超长动作拒绝，state-only/full-action对照共享 state tokens。初期用新 Actor 的 on-policy候选；记录候选生成概率和成本，旧作者候选 q=.5 的数据只作开发机制测试，不能把其候选均值说成自由生成 Actor 的 V。

用 task/parent/state 隔离且交叉拟合的 terminal BCE（或回报 MSE）训练；同动作重复保留所有结果，不将某次成功当确定性动作标签。固定 Actor版本/预算或显式输入，策略变化后重新测漂移。16次中同状态两动作全平局，不能单凭这批训练出可信局部判别器；历史首训 scalar head 不能自动成为合格 Q。

**最小 C 接口**：对同一严格 anchor 组的动作，交叉拟合 Critic 预测 q_i，组内中心化 `A_Q=(q_i-mean_group q)/F_S`，以预注册 shrinkage 替换 GiGPO 局部项：

\[
A_C=A_E+\omega[(1-\lambda)A_S+\lambda A_Q],\quad 0\leq\lambda\leq1.
\]

先固定小 lambda（例如.25，仅验证集决定）并保留 lambda0 **逐 token 完全等于 B** 的验收。singleton 暂不添加 Q 项，避免把“稀疏分组 + Critic 外推”变成另一算法；覆盖扩展另注册。gamma1时 Q 与 G 同单位；gamma<1时 Critic 必须预测同一定义的 discounted return。

这是待检验的 **有偏 shrinkage 优势估计器**，不宣称无偏控制变量；减去 action-dependent Q 会改变梯度，不能把它称为普通 state-only baseline。参数更新中 stop-gradient Q，不把 q 或预测成功概率加进环境 reward，不联合训练来拟合当前 batch 的结果后再自我评价。主要离线诊断为同状态 delta、校准、梯度方差/方向、Q漂移；最终仍看 C vs B 的真实 Actor 效果。

### M5 — `actor/ablate.py` + `actor/evaluate.py`：公平 A/B/C

- 使用现有 task/repository split 作为开发起点；S0 四任务均已结果暴露，不能作为新确认集。历史 test 中 qutebrowser 已用于此次机制观察，正式结论需另冻结未参与设计的 task清单和repository留出。先明确不可变划分，不能用本轮 reward 挑测试任务。
- 三组从 **同一 Actor base/adapter 初始字节** 出发，固定任务顺序、prompt、tools、budget、optimizer、batch/group size和种子集；组间策略会分化，不强求生成相同 token。建议机制 smoke 2任务×4轨迹×1更新；小型训练先导8训练任务×4轨迹/迭代×10迭代，3种子是下一阶段预算提案，先完成 M1–M3 才启动。
- A: A_E；B: A_E+omega A_S；C: 上式。三个组别只改优势估计器。先用同一 batch 做单更新一致性测试，再分开 on-policy训练；仅共享固定离线batch不能代表独立 on-policy RL效果。
- 主报告两条曲线：(i) 等 Actor rollout tokens / tool interactions / updates 的成功率；(ii) **等总成本预算**成功率，计入 C 的候选生成、受控分支、Q训练/推理、GPU小时、sandbox/regrade。C 用更多预算时给 B 对应额度（更多正常rollouts或更新）补充对照。离线数据预训练成本单列，不称免费。
- 每固定迭代间隔，冻结权重，未见任务 **单路径 pass@1**；无 Critic rerank、无树搜索、无 verifier后挑答案；同推理token/工具/墙钟预算。报告各任务均值、按 task 聚类置信区间、跨seed波动、成功率 vs 累积 rollout tokens/environment calls/GPU小时、预算停止率与无效环境率。
- API/restore/轨迹损坏为 invalid/null，预算内未解出为0，两者分别计数；无效样本按预定相同恢复规则处理，费用仍计入总成本。不能只删 C 失败环境样本。
- 如果自然 anchor覆盖低、B≈A 或 C无提升，保留负结果。扩大 Critic/AUROC不是自动下一步。

## 4. 参考与实施顺序

- CISPO：MiniMax-M1 技术报告 [§3.1 Eq.(4–5)](https://arxiv.org/html/2506.13585v1)。
- GiGPO：[原论文 §4](https://arxiv.org/html/2505.10978v1)、[verl-agent](https://github.com/langfengQ/verl-agent/tree/master)。注意其 README 说明后续实现与原论文版本有区别；移植时冻结 commit 和单测预期，不能混称原始结果。
- 本轮只读复用了代码/论文，不安装、更换仓库依赖或启动 GPU。

**下个工程提交只做 M1→M2→M3 的真实小batch闭环。** 验收后再决定 M4 和三组先导规模。优先消除 Actor行为概率与参数更新缺口，而不是无限扩大 S0。
