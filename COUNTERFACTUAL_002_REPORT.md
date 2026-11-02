# counterfactual-002：第二轮真实反事实采集结果

## 1. 完成结论

**原冻结126个候选已全部完成真实Continuation → Pristine Regrade并通过落盘核验。** 执行未修改项目一源码、模型、temperature、每条调用预算、环境资源或Reward标准。

| 验收项目 | 实际结果 |
|---|---:|
| 完整且严格状态对齐的Continuation | **126/126** |
| 新成功 / 有效评测失败 | **71 / 55** |
| 历史失败状态恢复成功 | **71** |
| 新增严格同状态、不同首动作、不同Reward对照 | **70组** |
| 当前基础设施失败 / 未领取 / 在途 | **0 / 0 / 0** |
| 已归档并恢复的模型执行前网络故障 | **55次** |
| 记录的实际模型增量费用 | **USD 1.449716976** |
| 记录的模型API调用 | **1,254次** |
| 实测Rollout执行重叠峰值 | **60** |
| 实测Pristine Regrade重叠峰值 | **27** |
| 覆盖任务 / 父前缀 | **9 / 42** |
| 结束原因 | `stopped_candidates_exhausted` |

Collector已退出，云端清理复核剩余Sandbox=0。配置并发60没有被当作完成证据：并发数由实际Harbor Agent/工具/验证执行时间区间重叠计算，不代表同时进行的模型HTTP请求数。

## 2. 执行策略与历史证据

上一阶段 `8a5b598` 的first_task_coverage强制9条复核边界已按用户本轮指令取消：`admission_review=null`，任务覆盖仅统计。原配置、离线验收、空Ledger和采集前729条数据指针归档在：

- `plans/counterfactual-002/history/first-task-coverage.json`
- `runs/counterfactual-002/history/first-task-coverage.json`

`execution_policy.py`在持有原Collector锁的情况下执行这一迁移，原126条队列未重建，digest始终为：

`771857ab3b033b80a515dce7db97adb29c20c1b5c72b9b475dc17a0ca90d7b9a`

采用原ThreadPool与60路基线，完成即补位。仍为DeepSeek Flash、temperature=0.7、max_tokens=8192；每Continuation保留原10次模型调用、0.025美元soft action envelope和1500秒单动作wall envelope。未增加批次总时间、样本或美元停止线，未做重复的低并发付费预实验。

## 3. 实际故障、恢复与幂等

首次60路运行遇到系统性网络故障，按原停止机制退出：61条已准入中6条完整完成，55条失败，65条尚未领取。失败的Harbor类型为：

| 类型 | 次数 |
|---|---:|
| ConnectError（主要是DNS解析失败） | 32 |
| WriteTimeout | 10 |
| ReadTimeout | 7 |
| AgentSetupTimeoutError | 5 |
| ConnectTimeout | 1 |

逐条检查55条终止trial：明确的agent_execution=null、agent_result=null、verifier=null，已知CheckpointHarborAgent尚未进入run阶段，Agent目录没有模型轨迹或phase产物；其中53条已经进入setup，2条仍在环境创建阶段。**不是凭空费用字段就认定没有付费。** 审计保留于 `runs/counterfactual-002/audit-infrastructure-before-recovery.json`。

网络恢复后只读检查确认DNS可解析、模板API返回200。复用原Ledger恢复意图与归档机制，只重领这55条确定未执行模型的任务，原6条完成结果直接复用；不修改全局并发。`safe_setup_failure()`只接受明确的setup/transport错误及上述正向阶段证据；一旦已进入模型执行就拒绝重领。持续网络错误仍返回原系统性停止机制，不在worker中无限网络重试。

恢复后6条保留结果 + 55条安全重领 + 65条原未领取 = **126条有效结果**。最终核验有126份canonical模型Rollout、126份有效Pristine Regrade；55份故障归档中没有额外模型phase或trajectory。没有重复已完成模型调用，也没有把基础设施null reward当作失败训练样本。

真实最小验收 `runs/counterfactual-002/live-acceptance.json`：`cf-006`历史失败 → 新Continuation → Pristine Regrade reward=1，恢复前缀、state_id、patch hash和结果落盘均通过。此后继续原队列，没有恢复9条强制复核线。8项恢复回归测试及1项新执行策略/原边界归档检查通过。

## 4. 71个成功为何只增加70个严格对照

**70个状态同时满足相同严格state_id、不同工具调用参数身份、相反终局Reward。** 另1个恢复成功状态是 `cf-076`：

- task：`element-hq__element-web-44b98896a79ede48f5ad7ff22619a39d5f6ff03c-vnan`
- Checkpoint：r3 v0.7-b09 / trace_contrastive-seed-20261011 / root-action-005 / step-0004
- state_id：`190a13e4f75ffc0130246610b8b3ac9a98100064f9096d4986cc6154dab7e4b0`
- 历史Reward=0、新Reward=1，但两边首动作完全相同：`cd /app && cat src/components/views/settings/tabs/user/SecurityUserSettingsTab.tsx`。
- 新后缀写出了不同patch，最终成功，但**不满足“不同首动作”**，所以没有计为第71个新严格对照。

这条本身说明后续动作/实现与随机性很重要。同一首动作可以通向不同完整后缀结果。全轮124条首动作身份不同、83条patch hash不同；命令的字节差异不等于语义决策差异，整段后缀收益不同不等于首动作的确定因果效应。

## 5. 继续失败的55条：代码证据与预算边界

| 主要可观察失败类型 | 数量 | 解释 |
|---|---:|---|
| 没有导出patch | **45** | canonical model.patch为空，未形成可评分修复；不要简单归咎于首个阅读动作 |
| 有patch但测试失败 | **8** | 实现不完整或回归；未做单行消融，不能全部断言为同一种回归 |
| 有patch但编译失败 | **2** | cf-097、cf-102，Navidrome测试编译报 `undefined: lastFMAPIKey`，是代码/API兼容性问题，不是网络故障 |

55条失败全部耗尽10次调用。预算耗尽与失败并存，但没有观察“给更多调用一定成功”的反事实，故不能把55条全部归因于预算不足，也没有在中途延长预算。

这里的55条有效reward=0与前文55次setup网络故障是两个不同维度，数量相同并不表示同一类失败；网络故障已恢复，不计入失败收益。

全126条中121条以LimitsExceeded结束，其中**66条仍然成功**；另5条Submitted全部成功。终止类型不能替代Pristine Regrade Reward。逐条失败测试名、patch大小、调用数及费用在 `runs/counterfactual-002/final-verification.json` 的records中保存。

## 6. 任务、位置和父前缀差异

下表任务名用仓库及任务commit前缀简写；完整task_id在机器报告中保留。

| 任务 | 完成 | 成功 | 失败 | 新严格对照 |
|---|---:|---:|---:|---:|
| Ansible 106909 | 6 | 4 | 2 | 4 |
| Ansible cd473d | 22 | 10 | 12 | 10 |
| Element 44b988 | 23 | 17 | 6 | 16 |
| Element ec0f94 | 1 | 0 | 1 | 0 |
| Flipt 6fe76d | 19 | 12 | 7 | 12 |
| Vuls cc63a0 | 22 | 6 | 16 | 6 |
| OpenLibrary fdbc0d | 14 | 13 | 1 | 13 |
| Navidrome b39805 | 17 | 7 | 10 | 7 |
| Qutebrowser 85b867 | 2 | 2 | 0 | 2 |
| 合计 | **126** | **71** | **55** | **70** |

新对照来自8个任务，收益并非只由单个任务贡献；但126条仍不是126个独立任务。Qutebrowser 2/2与Element ec0f94 0/1样本很少，不能外推为确定难易度。

| Checkpoint step | 完成 | 成功 | 新严格对照 |
|---:|---:|---:|---:|
| 1 | 38 | 25 | 25 |
| 2 | 33 | 17 | 17 |
| 3 | 29 | 14 | 14 |
| 4 | 26 | 15 | 14 |

42个父前缀中，15个本轮全成功、8个全失败、19个混合。任务、父前缀及位置相互关联，不能把这张位置表解释为step的因果效应。每个task/parent_run_id的详细计数和资源消耗已写入 `reports/counterfactual-002-results.json`，评估划分需隔离共享父前缀及task/repository。

## 7. 两轮真实结果与资源比较

| 指标 | night-001 | counterfactual-002 |
|---|---:|---:|
| 有效新增Continuation | 93 | 126 |
| 成功 / 失败 | 88 / 5 | 71 / 55 |
| 与所采状态历史出现相反Reward | 5 | 71 |
| 新严格对照组 | 5 | 70 |
| 严格对照 / 有效Continuation | 5.38% | 55.56% |
| task / parent覆盖 | 10 / 37 | 9 / 42 |
| 不同首动作身份 | 92 | 124 |
| 不同patch hash | 92 | 83 |
| 记录模型调用 | 773 | 1,254 |
| 模型费用USD | 0.700458195 | **1.449716976** |
| 平均模型USD / 调用 | 0.0009061555 | **0.0011560741** |
| 平均模型USD / 有效Continuation | 0.0075318085 | **0.0115056903** |
| 模型USD / 新严格对照 | 0.140091639 | **0.0207102425** |
| 模型调用 / 新严格对照 | 154.6 | **17.9143** |
| 有效Rollout+Regrade累计Harbor墙钟秒 | 15,226.6631 | **21,717.0647** |
| 上述秒 / 新严格对照 | 3,045.3326 | **310.2438** |
| 历史基础设施故障累计墙钟秒 | 1,513.3797 | **20,052.6870** |
| 含上述故障的累计记录墙钟秒 | 16,740.0427 | **41,769.7517** |
| 按墙钟及参考费率估计Sandbox CNY（含故障） | 1.0881 | **2.7150** |
| 实测Rollout执行峰值 | 46 | **60** |
| 实测Pristine Regrade峰值 | 36 | **27** |

模型USD来自既有runner/phase的实际增量记录，**不是0.025预算相加**；平均单次费用是总费用除以记录调用数，不冒充逐请求账单。没有取得供应商账单，Sandbox CNY按原0.234 CNY/小时及Harbor墙钟估计，含网络等待和overhead，**不是实际云端账单/精确CPU计费时间**。并行区间累计相加不是用户等待时长。故障的模型增量为0已有正向阶段证据；其Sandbox开销不能伪造为0。

night-001的故障资源包含原12次模板409、36次目录初始化Regrade故障和更早cf-006的一次Regrade超时；本轮是55次网络/setup故障。两轮当前都无未解决环境失败。完整原始费用及时间证据保留，未用有效评测失败充当基础设施错误，也未把基础设施错误计入失败收益。

**分布差异不能忽略**：night-001全为单次成功历史状态，本轮全为失败历史但有同task成功证据的状态，任务组成也不同。这是两组已选择候选的描述性结果，不是随机A/B；不能把55.56%对5.38%或每对照费用下降直接解释为策略的因果提升。API模型也没有保存不可变权重版本。

## 8. 数据快照与后续建议

最新快照：`data/0b543e15ef46e1a5`，`data/CURRENT.json`指向它；原729条快照及night-001证据继续保留。当前：

- **855条有效Continuation：308成功、547失败**；无验证拒绝记录。
- **82个严格不同动作/不同结果对照组**，由原12组加本轮70组组成；仍按每state一组，不做笛卡尔积膨胀。
- 564个Checkpoint、565个严格状态；没有因本轮需要而放松状态对齐或更改Reward。

**建议下一阶段优先用已有数据做离线训练基线与隔离评估，而不是立即整池扩采。** 本轮证明在已经观察的这类历史失败状态中，确实能恢复71次成功、产生70个严格对照，支持继续把它作为重要的数据来源；但未证明对所有失败状态或全失败task同样有效。

如训练/评估暴露具体覆盖缺口，再定向混合补充历史失败缺口、同首动作异收益歧义及缺少任务覆盖的状态。45条空patch失败提示需要研究同一预算下探索与写码推进，而不是为凑成功修改预算；已有多个失败分支的区域应依据真实边际价值决定，不机械重复。成功历史数据仍有SFT/稳定性用途，不能因本轮对照产率较低就废弃。

训练与评估应按task/repository及父前缀分组，明确学的是已观察后缀收益/偏好，而不是首动作因果信用。本阶段没有新增训练框架或采样算法，未自动启动任何下一批。历史缺少token IDs、行为logprobs及不可变模型版本，不能直接视为on-policy CISPO数据。

## 9. 可复核文件

- `reports/counterfactual-002-results.json`：两轮统计、task/位置/父前缀资源分层及验收摘要。
- `runs/counterfactual-002/final-verification.json`：126条逐项结果、hash、历史结果、对照判定及故障恢复证据。
- `runs/counterfactual-002/live-acceptance.json`：真实成功链路最小验收。
- `runs/counterfactual-002/status.json`、`ledger.json`、`cleanup-last.json`：最终126/126、无在途、云端剩余0。
- `report_batch.py --final`：只读重算验收与统计，不触发模型；`--details`只读已落盘审计的重点案例。
