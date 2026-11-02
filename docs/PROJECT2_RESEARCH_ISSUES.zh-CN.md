# 项目二研究问题台账

更新：2026-10-25。主问题：在相同 7B Coding Actor、任务、预算和评分环境下，受控动作价值 Critic 能否在 CISPO + GiGPO 上增加真实样本效率与成功率。下列问题尚不能由工程链路正常运行回答。

| 问题 | 实际证据 | 尚未解决 / 下一步 | 理论学习关键词 |
|---|---|---|---|
| 1. 工具协议与行为策略分布的一致性 | 历史 25 次失败仅 1 条可无推断适配。7B 最终仍 24/56 解析失败；两批概率误差 .10205/.12198 被拒绝，控制 BF16 归约及固定库栈后全新数据 max=.04620，通过原 .1 门槛；控制项已绑定策略身份。 | 普通文本/多动作/import 格式仍有问题；长上下文数值一致性待测。未来约束解码须在采样及 current/old 重评分中使用同一合法集与归一化。 | pushforward policy；importance sampling；support mismatch；constrained decoding normalizer；floating-point error |
| 2. 动作预算与长程任务难度 | 旧 6×256 不足。7B 的 16×1024/累计8192下，失败可耗尽16次解析重试，也可4—11次提前结束；窄任务成功仅需4次。最终训练最长实际 prompt4540，非16K验收。 | 预算不是单一瓶颈；按有效操作与终止原因选择难度，再冻结共同预算。24GB实际短轨迹更新通过，真正16K训练仍未测。 | horizon；effective horizon；credit assignment；budgeted MDP；context-limited policy |
| 3. 行为探索能力和成功概率 | 原始7B复杂任务0/5；独立开发合同最终zero为2/4、negative为4/4。两条zero失败主要是格式/重复读取，不是两个合法修复方案的语义差异。 | 从格式探索推进到有效编辑多样性和可辨识的成功/失败；窄任务结果不能当原始任务或未见任务能力。 | exploration；success probability；curriculum；on-policy distribution；pass@k |
| 4. 稀疏终局奖励与组相对优势坍塌 | 历史全0导致零优势。新zero组自然混合，40决策/1378Token有非零A_E，已完成一次真实更新；negative组全1仍优势为0。没有过程奖励或旧奖励改写。 | 稳定维持可训练分布及多轮学习信号；不能把任务全成功当作组相对训练信号，或靠人为优势救批次。 | sparse reward；group-relative baseline；zero-variance collapse；Bernoulli reward；variance reduction |
| 5. GiGPO 环境重复与有效局部信用的区别 | 7B最终5个环境匹配组仅1组有信号：36决策/1368Token的A_S全部来自初态重访；B−A实测梯度L2=.01278。非初态3个匹配组/12决策的A_S仍0。 | 额外梯度不抵消已验证，但非初态信用和学习收益未验证；不能把极小浮点分解残差当非初态信号。 | state aggregation；return variance；trajectory vs step advantage；gradient cancellation；aliasing |
| 6. Critic 动作价值可辨识性、跨任务偏差与分布泛化 | 7B有6条真实READ/EDIT/TEST/FINISH成功，但失败以协议错误为主；尚无同状态合法修复动作的受控价值对照。两个开发合同共享同一函数与缺陷来源，目标/回报却不同。 | Q必须条件化任务目标；正式划分按仓库/修复族隔离，不能仅靠不同task ID。先获可信A/B学习曲线，再冻结C的数据、校准、泄漏边界与额外计算。 | Q(s,a) identifiability；counterfactual evaluation；confounding；task leakage；distribution shift；calibration；generalization |

证据入口：[7B真实更新报告](../reports/7B_CISPO_GIGPO_001.zh-CN.md)、[历史多文件报告](../reports/MULTIFILE_GIGPO_001.zh-CN.md)、[25条审计](../reports/project2-protocol-audit-001.json)。本轮未训练Critic、未重放历史batch；单次真实更新不证明样本效率或成功率提升。
