# 下一阶段：最小多步 Coding Agent RL 集成

本计划在本地实现；不延长本轮 GPU 租用。研究目标仍为在 7B 上公平比较 A=CISPO+轨迹优势、B=CISPO+GiGPO、C=B+Action-Conditioned Trajectory Critic。1.5B 只用于工程验证；不采用 14B 或更大模型。

## 1. 动作与工具闭环

- 为现有 `Actor.generate()` 增加最小工具执行适配器，采用固定 bash 工具 schema；解析实际生成文本中的工具名和参数，记录原始 token IDs、完整原文和精确 action span。
- 只有模型实际生成并成功解析的调用才 dispatch；不得将预写动作冒充 Actor 决策。格式错误作为显式环境反馈，占用决策预算。
- 在隔离、可重置的 Python 小仓库中执行工具。保存实际命令、exit code、stdout/stderr、执行时限、工作目录、文件快照和成本。工具反馈进入下一步可见 messages。
- 每个 episode 至少两步**独立采样决策**：第二步必须看到第一步真实反馈。不能把一次长输出切成两步，也不能用两个预写工具调用通过验收。

## 2. 轨迹、终局奖励与一次更新

- 初次有界协议：2 个固定任务，每任务 4 个 episode，每 episode 最多 3 次决策、每步固定 token/工具时间预算；无成功方差则如实 skip，不无限补采样。
- 所有 episode 从同一个 `snapshot_behavior()` 出发；整个 batch 采集结束、终局独立测试完成后才允许更新一次。
- 终局 evaluator 使用 pristine 测试环境。将同一个 terminal reward 和对应测试证据回填该 episode 所有 step；基础设施错误为 null，中止训练，不伪装成任务失败。
- 通过 `episode_advantages()` 按 task group 每 episode 计一次中心化回报，再将 episode 优势用于该 episode 的每步生成 token。历史 assistant/tool 输出属于下一步 prompt，不重复训练。
- 在同一个 on-policy batch 上执行 `update()`：microbatch 1，按整个 optimizer window 的生成 token 总数归一化。保留不可变 behavior logprob、mask、参数 delta、冻结 old hash、更新前后概率和 checkpoint。

## 3. 同状态锚点与 GiGPO 自然分组

每次决策前保存锚点 payload，而非只保存一个不可解释的 hash：

- task/repository/初始 commit、完整工作树及未跟踪文件内容 hash；
- 容器/执行器版本、cwd、相关环境变量的脱敏 identity、未结束进程/工具状态；
- Actor 实际可见 prompt 的 token IDs、工具 schema；
- 剩余决策、token、时间预算与已消费预算；
- batch ID、behavior version、episode ID、step ID。

strict anchor 对完整环境 identity + 可见 prompt + 剩余预算 + policy identity 求 hash；另列 env-only 匹配，不能把二者合并为严格同状态。不得用 Critic embedding 的近邻匹配代替真实锚点相同。

只在**同一个新采样 on-policy batch**内分组。统计非初态有效组时：

1. 明确排除 `step_id == 0`，并同时排除只是初态重放的锚点；初态身份单独标记。
2. 每组至少来自两个不同 episode；同时报告组内不同原始动作 token 序列数。
3. 以 episode 终局 return 计算组内方差；定义有效局部信用组为多 episode、不同动作且 return 方差大于 0。
4. 报告全部组大小分布、singleton 数量、组内 episode/动作多样性、return 方差，以及有效组数量。
5. 分别报告非初态决策覆盖率和 token 覆盖率：有效组所覆盖的唯一决策/动作 token 数除以全部非初态决策/动作 token 数。
6. singleton 或零方差组的局部优势为 0；保留轨迹优势。零有效组本身是重要测量结果，不借用历史受控对照补成自然组。

首次多步验收仅实现 A 和上述分组统计；之后冻结 GiGPO 的组内归一化与 `A_E + omega*A_S` 协议，再引入 B。C 的 Critic 训练、校准和受控动作对照须有独立计划。

## 4. 最小验收证据

- 至少一条完整轨迹包含两个独立 Actor 决策、两次实际工具 dispatch 和中间反馈；同时报告整个固定 roster 是否全部达到要求。
- 原始 tokens/mask 对齐，终局回报在 episode 内一致，同一 batch 仅一个 behavior version。
- 有真实测试奖励方差时，非零优势驱动实际参数与概率变化，old 不变；无方差时零更新。
- 重载 adapter、optimizer、Python/NumPy/Torch/CUDA RNG 和游标；不重复消费旧 batch。
- 自然非初态 GiGPO 统计完整，即使有效覆盖为 0。

这些证据只证明多步 RL 链路可用，不证明 Critic 提升。正式 7B A/B/C 需要相同采样预算、工具预算、token 归一化、任务划分、多种子和预注册的成功率/样本效率评估。
