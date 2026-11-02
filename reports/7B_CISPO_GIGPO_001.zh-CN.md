# 7B 真实开发摸底与第一次 CISPO + GiGPO 更新

**RTX 4090 上完成了一次真实 on-policy CISPO + GiGPO 参数更新及精确恢复。成功仅限独立命名的较窄开发任务；原始复杂任务仍全部失败。本轮没有正式 A/B/C 学习效果对照，没有 Critic 训练或收益结论。实例已关闭，完整证据已同步到 Mac 并校验。**

## 1. 实例、源码与实际费用

- 实例 `gpu-instance-dcf5d7fd`，通过已有控制台登录会话和 Mac 现有 SSH 公钥连接，没有要求用户在对话中提供密码/密钥。
- 远端 `/workspace` 初始为空。从本地 bundle 部署后核对 HEAD=`520f62861c87aea1e937c503bfdf5542cfe6853c`、工作区干净，之后才应用必要修改；没有覆盖远端用户未提交文件。每阶段保存实际源码 SHA、配置、任务和 behavior 身份。
- 实测 RTX 4090：`nvidia-smi` total=24564 MiB、初始 free=24109 MiB；CUDA 可见 total=25280839680 bytes（23.5446 GiB）。驱动 610.57.04；64 GiB RAM；150G 系统盘，初始约 148G 可用。
- 镜像原环境为 Python 3.12.11 / torch 2.13.0+cu132。最终有效更新使用 **torch 2.6.0+cu124 / CUDA 12.4 / transformers 4.48.3 / PEFT 0.14.0**，其余版本见[环境记录](7b-cispo-gigpo-001/environment.json)。原版本失败保留。
- 官方订单的实例计费区间：北京时间 **2026-10-25 04:58:39—06:27:19，1 小时 28 分 40 秒**。已完成订单：计算费 `0.04+2.15+0.98=3.17` 元；已结算系统盘 `0.01+0.05=0.06` 元；**已扣合计 3.23 元**。这是已支付订单金额，不是墙钟估算；磁盘后续账单仍会发生。见[账单](7b-cispo-gigpo-001/billing-confirmation.json)。
- 06:27:19 手动关机，控制台报告成功 1 / 失败 0；刷新后确认“关机”、实例费 **0/小时**。保留的 150GB 系统盘仍 **0.05 元/小时**。见[关机确认](7b-cispo-gigpo-001/shutdown-confirmation.json)。

## 2. 固定模型、隔离与评分

模型为 `Qwen/Qwen2.5-Coder-7B-Instruct`，revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`。实际下载后，每次加载均核验四个分片 SHA256、index 引用集合和 config/Tokenizer 元数据 Git blob，见 [`config-7b.json`](../actor/config-7b.json)。分片映射的 canonical digest 为 `2857c8acb12b73b37b291a7465f1ebfbae80f2bb99196188be9147dd1f325284`，不是单一权重文件的字节 SHA；实际 Tokenizer 身份为 `3473d45a20201f221a8b8851cc34b1aef9a8a537824488d49f8f6f392883699f`。

**bubblewrap 实测失败**：宿主 seccomp 禁止创建 user/mount/network namespace。经用户确认，增加显式 `chroot_seccomp` 后端，没有无隔离降级：

- 独立 stdlib-only chroot，候选 uid/gid=65534，`no_new_privs`，运行库只读；jail 内 `/tmp` 和 `/dev/null` 为必要写入例外，不映射宿主可写目录。
- 追加 seccomp 禁网络、派生进程、跨进程访问等系统调用；不挂载宿主 `/proc`，不放入项目、模型、源码 cache 或私有 harness 文件。
- 实际探针 8 项通过：宿主文件不可读、工作区外不可写、网络不可用、工作区可写、非 root、无宿主 proc、运行库只读、fork 被拒绝。
- 原始任务缺陷版 public=1/private=0、上游参考版 public=1/private=1；新开发任务也独立验证同样条件。原始公开/私有 harness 未修改。最终证据见[freeze-005](7b-cispo-gigpo-001/7b-linux-freeze-005/freeze.json)及对应 preflight JSON。

评分始终是任务合同内**全部终局私有测试通过=1，否则=0**；基础设施异常为 null 并停止。无工具、编辑、过程、测试比例奖励或人工优势；公开 TEST 仅为环境反馈。

## 3. 实际采样与失败，全部保留

全程预训练 Actor 真实采样 **149 次决策、18739 个生成 Token**，完成 **21 条独立评分轨迹**，另有 1 条只执行一次 READ 的未评分中断轨迹。诊断 forced replay 不计为采样、不参与更新。

| 阶段 | 开发任务 / 库环境 | 完成轨迹 | 决策（含未评分） | 生成 Token | 真实回报 | 更新 |
|---|---|---:|---:|---:|---|---|
| `7b-capability-001` | 原始多文件 / torch 2.13 | 1，另 1 条中断 | 17 | 4985 | 0 成功 / 1 失败 | 否 |
| `7b-train-attempt-001` | 原始两任务各 2 条 / torch 2.13 | 4 | 29 | 3385 | 0 成功 / 4 失败 | 否，数值门槛失败 |
| `7b-boundary-train-001` | 独立窄开发任务各 4 条 / torch 2.13 | 8 | 47 | 7647 | 6 成功 / 2 失败 | 否，数值门槛失败 |
| `7b-boundary-reference-001` | 同一窄开发合同，新鲜轨迹 / torch 2.6 + 数值控制 | 8 | 56 | 2722 | 6 成功 / 2 失败 | **B 一次；A 只求梯度** |

逐条解析、执行、回报、耗时、显存和失败栈见[汇总](7b-cispo-gigpo-001/summary.json)、各目录 `decision-summary.jsonl` 和完整归档。不同任务合同/数值栈之间的成功率不能当作策略提升。

原始首条成功读取 boltons 两份实现，随后连续输出两个 EDIT，14 次编辑失败、16 决策耗尽。完成其终局评分后按资源测量停止原计划 8 条采集，保留边界后额外生成的一次 READ，不补终局奖励。增加明确的“一次 EDIT、一个完整函数”错误反馈后，新批能执行真实编辑/测试，但仍遗漏链表一致性、空迭代器或零长度行为。原始任务多在 4—11 决策主动结束，**修复能力及反馈利用也是瓶颈，不能只增加预算**。

经用户授权新增独立开发合同 `more-itertools-zero-dev`、`more-itertools-negative-dev`：分别要求修复一个边界，同时保持正数分块和乱序读取。使用新 task ID、manifest、独立私有 suite，采样前冻结；**不是给旧完整任务做分级评分，没有重评或修改旧奖励**。两者共享上游缺陷来源，不能跨合同拆成独立正式训练/测试集。

## 4. 数值阻塞与实际修复

保持 BF16 matmul + FP32 residual/head/LoRA、全支持 categorical，temperature=1/top_p=1/top_k=0，无约束解码或概率替换。

1. 首条 16 决策只读审计通过，max error=0.02134198。
2. 后两批 max error 分别 **0.10205007、0.12198257 > 原定 0.1**，程序在更新前停止。后者虽已有自然混合奖励，也未用于更新。
3. 最差 step 的算术诊断：保持既有 Token，关闭 `allow_bf16_reduced_precision_reduction`、保持 TF32 关闭，forced cached/full-prefix 差降至 **0.03102207**。该结果标为“不同算术下的诊断参考”，**没有替换实际 old logprob**。
4. 最终回到 torch 2.6/CUDA 12.4，并将两项数值控制及实际 torch/CUDA 版本绑定进 `base_identity`；采样/重评分检查控制项没有静默变化。**全新采集 8 条**，不训练旧数据，不提高容差。
5. 最终 2722 个实采 Token 的 max/mean error = **0.04619515 / 0.00030345**，max ratio deviation = **4.51444%**，0.1 门槛通过。全部 56 决策的 prompt 重建、历史/工具反馈、action Token mask 对齐通过。

诊断支持低精度归约是误差来源之一；最终也更换了库栈，不能将全部变化单独归因于某一个设置。见[诊断](7b-cispo-gigpo-001/7b-live-001/numerical-diagnosis.json)、[最终审计](7b-cispo-gigpo-001/7b-boundary-reference-001/round-000/audit.json)。

## 5. 最终八条轨迹与资源

预算保持 **16 决策、1024 Token/动作、8192 累计生成 Token、16K context**；工具 8 秒、episode 900 秒、会话 2400 秒。预先限定最多两轮新采样，首次真实 optimizer step 后停止；实际只用了第一轮。

| episode | 任务 | 决策 | 生成 Token | 成功读 / 写 / 测试 | 终局 Reward | 耗时秒 |
|---|---|---:|---:|---|---:|---:|
| e000 | zero | 16 | 552 | 0 / 0 / 0 | 0 | 40.33 |
| e001 | zero | 16 | 176 | 8 / 0 / 0 | 0 | 23.14 |
| e002 | zero | 4 | 325 | 1 / 1 / 1 | 1 | 20.67 |
| e003 | zero | 4 | 325 | 1 / 1 / 1 | 1 | 20.69 |
| e004 | negative | 4 | 334 | 1 / 1 / 1 | 1 | 21.41 |
| e005 | negative | 4 | 334 | 1 / 1 / 1 | 1 | 21.25 |
| e006 | negative | 4 | 338 | 1 / 1 / 1 | 1 | 21.41 |
| e007 | negative | 4 | 338 | 1 / 1 / 1 | 1 | 21.37 |

六条成功轨迹均 READ → EDIT → TEST → FINISH，修改实际包文件 `more_itertools/more.py` 并通过独立终局测试。失败为格式不匹配/重复读取，不是基础设施 null。共 24 次解析失败、0 次 dispatch 后 tool_error；32 次 dispatch 包含 14 READ（其中 8 次为失败轨迹重复读取）、6 EDIT、6 TEST、6 FINISH。协议可靠性仍未完全解决。

最终 Actor 程序 **364.43 秒**，含加载、8 条采样、概率审计、A/B backward、一次 B step、保存和恢复；进程计算费估算 0.21764 元，已包含在实际实例订单总额中，不能重复计费。采样吞吐 **15.09 Token/秒**。首次环境/源码/模型准备 1142.41 秒，锁定依赖重建另耗 197.86 秒，这些准备及归档也计入实例费用。

- CUDA peak allocated = **21736998400 bytes = 20.24 GiB**；reserved = **22062039040 bytes = 20.55 GiB**；Host peak RSS 约 7.89 GiB。逐轨迹显存原始值见 `summary.json`。
- **没有推理或 backward OOM，没有使用量化、CPU offload 或大规模重构。** 24GB 已完成本轮真实更新。
- 最终更新批次最长实际 prompt 为 **4540 Token**；全会话最长为 6068 Token。这不是实际 16K 压力验收，**不能推断 24GB 能训练实际 16K 长序列**。短轨迹开发可继续用 24GB；正式长程/实际 16K 训练优先 48GB，或先实测后冻结共同上下文上限。

## 6. CISPO、GiGPO 与恢复

复用原 Actor、rank16/alpha32/dropout0 七类投影 LoRA、microbatch1、decoder checkpoint 和分块 LM head；原 CISPO loss/optimizer 未改。终局回报按 episode 中心化，GiGPO 仍为论文式 `F_norm=1,gamma=1,omega=1`。

- `A_E` 非零 **40 决策 / 1378 Token**；negative 组全 1，优势自然为 0。
- 全环境 **5 个匹配组，只有 1 个有非零局部优势**；`A_S` 非零 **36 决策 / 1368 Token**，全部来自 zero 初态及重访。
- 非初态有 **3 个匹配组、12 决策 / 30 Token，非零局部信号为 0**。strict 诊断是 56 singleton、0 匹配组，不作为 B 的门槛。
- A 在本轮 `before/` 状态上只求梯度、不更新，核对 Actor 版本和 Optimizer SHA 不变；B 随后从同一参数/Optimizer 状态求梯度并更新。不是已分化策略的 A/B 学习对照。

| 实测指标 | 数值 |
|---|---:|
| A 未裁剪梯度 L2 | 0.0184079905 |
| B 未裁剪梯度 L2 | 0.0287078996 |
| B−A 梯度 L2 | **0.0127815113** |
| A/B 梯度 cosine | 0.9458052894 |
| B optimizer step | **1** |
| B LoRA 参数 delta L2 / max | **0.0456547119 / 9.99994e−6** |
| 非零优势 backward microbatch | 40 |

额外梯度主要来自初态重访，不能把非初态分解中的约 `9e−7` 浮点累计差异当新局部信用。`A_S` 非零及梯度不抵消不能代替学习曲线或成功率收益。

Checkpoint 实际释放并重载，**Optimizer、全部 RNG、游标、current/behavior 版本和首步 logprob 六项精确核对通过**。old adapter 不变；恢复后的旧策略首步审计通过，current/old 概率真实不同。见[更新结果](7b-cispo-gigpo-001/7b-boundary-reference-001/round-000/result.json)、[梯度对照](7b-cispo-gigpo-001/7b-boundary-reference-001/round-000/gradient-comparison.json)、[恢复](7b-cispo-gigpo-001/7b-boundary-reference-001/round-000/recovery.json)。

## 7. 持久化与下一步

完整归档：`training/artifacts/project2-7b-archive-001.tar.gz`，**1209108402 bytes**，SHA256 **`cf5e731aac1881f307e715ad191d4bb5e6055c42dd3f99cfba20e71ed3f23ba6`**。含原始轨迹、日志、状态 blobs、A/B 梯度向量、before/after Checkpoint、RNG/Optimizer 和源码快照；665 个产物逐一哈希校验通过后才关机。基础权重未重复下载到 Mac；固定公共 revision/分片身份可重建，远端系统盘仍保留模型。见[归档校验](7b-cispo-gigpo-001/local-archive-verification.json)。

有效恢复点位于归档内 `training/artifacts/7b-boundary-reference-001/round-000/checkpoint/`，`batch_consumed=true`、`next_rollout_round=1`。恢复只采新轨迹，不重放本轮数据；Git 留存小证据，大 payload 不进入 Git。

[最终离线核对](7b-cispo-gigpo-001/final-verification.json)确认当前 Actor 全部 Python 源码、模型配置和任务 manifest 与实际运行的 freeze-005 字节一致；原始公开/私有 harness 与基线 `520f628` 一致。全会话 149 个决策的上下文和 Mask 核对通过。

下一步 Todo：

1. 固定已通过审计的数值栈/控制项/隔离，改善普通文本、多动作和模块级 import 等协议失败，保持真实分布记账。
2. 从“格式失败 vs 修复成功”推进到**合法但语义不同的修复动作**的自然成功/失败，建立适中难度训练分布；全成功任务也没有组相对优势。
3. 按仓库/上游修复族隔离正式测试集，避免开发边界合同共享源码泄漏；冻结共同任务、预算、评分和种子，再开始多轮真实 A/B。
4. 单独验证 GiGPO 非初态局部信用；本轮没有验收到它。
5. 有可信 A/B 学习曲线后，再冻结受控动作价值 Critic 的数据、校准和计算预算，检验 C 相对 B 的样本效率及成功率。

本轮未加载/采样预训练 1.5B、未重训 Critic、未重复消费历史 Batch。五项针对性 tiny/执行器回归通过；隔离、任务预检、7B 实采/梯度/恢复为真实运行证据，没有以零优势 skip 代替更新。
