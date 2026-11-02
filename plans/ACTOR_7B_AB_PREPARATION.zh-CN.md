# 下一阶段：正式7B硬件与公平A/B协议准备

2026-10-25 实测更新：[RTX4090 上已完成独立开发任务的真实 CISPO/GiGPO 单步更新及精确恢复](../reports/7B_CISPO_GIGPO_001.zh-CN.md)。原始复杂任务仍失败，局部优势只来自初态及重访；正式 A/B/C 与 Critic 增益尚未验证。下一步应冻结可训练分布、数值栈和独立测试划分后推进多轮真实 A/B。

2026-10-25 P0 更新：已有可执行的 [Linux/7B 开发摸底协议与命令](../docs/PROJECT2_P0_7B.zh-CN.md)、`actor/config-7b.json` 和 `actor/pilot_7b.py`。初始开发候选预算为 16 决策/1024 Token、累计 8192 Token/16K context，不再沿用历史 6×256；正式 A/B/C 仍须在开发摸底后统一冻结。六类开放问题见[研究台账](../docs/PROJECT2_RESEARCH_ISSUES.zh-CN.md)。不新增 1.5B 复杂任务验收。

本文件仅准备协议，不授权本轮租GPU或启动7B训练，不实现/训练Trajectory Critic。研究主线保持：A=CISPO+episode advantage，B=CISPO+原论文式GiGPO，C=B+Action-Conditioned Trajectory Critic。

## 1. 硬件与固定Actor

- 首选单卡48GB、支持BF16的GPU，足够CPU RAM与持久盘；24GB是否足够不能由1.5B显存比例推断。正式上机前确认价格、账单、固定自动结束和归档条件。
- Actor候选固定为同系列 `Qwen/Qwen2.5-Coder-7B-Instruct`，首次运行前冻结revision、原始权重与tokenizer SHA、LoRA模块/rank、数值recipe与库版本；不得把1.5B概率/权重当7B行为概率。
- 复用已验收BF16 matmul + FP32 residual/head/LoRA、microbatch1、decoder checkpoint、分块LM head；先做一次有界真实token概率重评分和目标context内存/计算验收。报告实际allocated/reserved/RAM峰值，不声称已经实测7B。
- 完成模型/数据/环境离线准备再计费，禁止先开长租实例再排查基础依赖；当前Mac产物先备份，不改写历史checkpoint。
- 当前真实多文件执行器使用Mac Seatbelt。Linux GPU主机须先准备等价的网络关闭/只写工作区容器后端，用同一冻结公开/私有harness验证缺陷版失败、参考版通过；缺少隔离后端时中止，不能悄悄改为无隔离执行。执行器版本变化须记录，不跨不同执行器batch混合锚点。

## 2. 在学习效果实验前冻结工具协议

- 先检查7B是否能自主完成真实READ/EDIT/TEST和跨文件反馈循环。工具格式、每决策最大动作数、函数/patch格式、可见反馈投影和截断策略对A/B/C完全相同。
- 协议能力不足与Reward无差异是可记录结果。若需要更换动作schema或增加单步token上限，必须在下一批采样前统一版本化，不针对A/B结果事后修补输出或重解释旧轨迹。
- 若使用语法约束生成，实际约束分布下的behavior logprob和teacher-force归一化必须一致，不能沿用未约束完整支持分布的概率。不得用强制工具动作序列代替模型选择。
- 所有允许工具都在隔离工作区运行，私有测试只在独立终局执行环境中，不进入公开TEST进程。基线任务可见测试通过不等于成功Reward。

## 3. 单批次机制门槛与正式A/B学习分开

- 最小机制批次仍使用固定2任务×4条自然rollout、固定决策/token/工具预算，无按Reward或局部信号追加采样。
- 同一初始快照独立恢复A/B，比较**裁剪前**实际梯度范数、差范数、cosine及按task×状态类型的分解；区分非零优势、非零额外聚合梯度和策略收益。
- 相同条件和动作下的局部优势可能抵消；全部零奖励时A_E=A_S=0，禁止通过Adam momentum制造step。必须保留跳过和失败记录。
- 正式学习实验让A/B各自采集其当前策略的新on-policy batch。不能在策略分化后仍把A历史轨迹给B训练，或用同一已消费batch反复制造更新。

## 4. 公平A/B预注册表

采样前填好并冻结：

1. 相同7B初始Actor/LoRA/optimizer、任务训练/验证划分、依赖/执行器、工具预算、token预算和独立终局测试。
2. 相同每update episode组大小、loss token归一化、AdamW参数、clip和训练update/总生成token上限，至少3个独立随机种子；A/B可共用初始种子表，但策略更新后轨迹自然不同。
3. A优势为episode中心化；B为`A_E + A_S`，`F_norm=1,gamma=1,omega=1`，环境所有出现次数分组。初态/非初态环境/strict三种口径独立报告，不以strict低覆盖率关掉B。
4. 数据质量：成功/失败/infra-null比例、工具解析失败、有效跨文件读取/修改、重复状态与动作多样性、真实behavior概率误差、所有梯度/参数/恢复检查。
5. 效果指标：独立验证成功率及置信区间、每成功任务生成tokens/工具调用/墙钟/费用、学习曲线与样本效率；单批梯度差异不能代替这些指标。
6. 固定预算耗尽、基础设施异常、数值不一致或资源上限触发即停止，归档完整证据，不根据方法排名更换任务、seed或状态定义。

## 5. C组前置条件

先建立真实7B A/B可复核结果，明确GiGPO非初态信号和动作可比性限制，再另行冻结受控动作价值Critic的训练数据、校准、动作输入、泄漏边界与公平额外计算预算。C的研究问题是能否在GiGPO已有局部信用能力之上进一步改善真实Coding策略学习，不是用Critic替换掉B的正确基线。本阶段不提前训练Critic。
