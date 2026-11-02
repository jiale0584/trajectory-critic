# Failure-Aware SFT v2-001：真实最小对照，未观察到改善

**已完成 Qwen2.5-Coder-7B-Instruct 的两组真实 NF4 LoRA SFT：A/B 各 16,384 个监督 Token、8 次 optimizer.step。原始 7B、A、B 在冻结的同一批 4 个仓库留出任务上，独立终局补丁评分均为 0/4。未观察到恢复监督相对 Success-only 的改善。**

这不是“恢复轨迹无效”的可靠泛化结论：9 条恢复仅覆盖 5 个任务，选中监督中的修复动作很少；评价还包含 3 条传输超时。9 条正常结束的评价均因连续动作格式错误终止，没有执行工具。排除受基础设施影响的任务后，三组完整配对仅剩 Flipt，均为 **0/1**。

研究分支：`research/failure-aware-sft-v2`，基于 `ff9570b`。上一阶段 `research/failure-aware-recovery-v2` 及其冻结实验保留。本轮不修改恢复定位规则。

## 1. 数据确认与仓库留出

先写入 [`freeze.json`](failure-aware-sft-v2-001/freeze.json)，再选择训练样本。评价仓库为 **NodeBB、Flipt、OpenLibrary、Qutebrowser**，每仓库按 task_id 字典序选择一个现有任务。四个仓库的所有历史轨迹和恢复记录均排除于训练候选；参考补丁不进入模型输入。这是对本轮 SFT 的仓库留出，不声称排除了基础模型预训练污染或研究者此前对任务的了解。

训练必需检查结果：

- **9/9 条恢复后缀完整可转换**：具有 Actor 输入、合法 bash 动作、匹配的工具响应、可构造的监督目标，并再次读取既有独立 pristine Regrade 验证成功。覆盖 **5 个独立任务、5 个仓库**，不是 9 个任务。
- 历史成功记录确为 **76 条 Submitted、232 条 LimitsExceeded 后补丁评分成功**。后者单独登记于 [`budget-success-excluded.json`](failure-aware-sft-v2-001/budget-success-excluded.json)，未混入 A/B。
- 76 条自然成功集中于 Teleport 47、Qutebrowser 24、OpenLibrary 4、Navidrome 1。仓库隔离后只剩 **48 条、2 个任务/2 个仓库**作为普通成功来源。
- 合法性检查和目标去重后，普通成功候选动作 254 个、恢复候选动作 160 个。只检查所需成功来源与 9 条恢复的消息/评分证据，没有重新审计 855 条历史 Checkpoint。

完整历史直接进入 8K 窗口时，恢复只剩 17 个动作、1,538 个监督 Token，且没有命中编辑命令。训练前据此登记了上下文转换修订：保留任务全文、所有历史 Actor 动作及返回码；过长工具正文保留首 **48**、尾 **80** 个 tokenizer Token，另附省略标记。仍超长则拒绝，训练与评价采用相同转换。512 Token 正文保留方案的 CPU 尝试及最终 128 Token 正文方案均有独立登记，未修改原 freeze 或根据评价结果调整。

最终窗口准入：普通成功 254 个动作、恢复 127 个动作；按任务轮转、任务内固定 Seed 顺序取样，不重复微量恢复样本填预算。详见 [`cpu-data-checks.json`](failure-aware-sft-v2-001/cpu-data-checks.json)、[`dataset-summary.json`](failure-aware-sft-v2-001/dataset-summary.json)。

## 2. 实际训练数据与监督

| 实际数据 | A：Success-only | B：Recovery SFT |
|---|---:|---:|
| 监督动作样本 | 55 | 85 |
| 来源轨迹 | 34 | 27 |
| 独立任务 | 2 | 7 |
| 仓库 | 2 | 5 |
| 普通成功动作 / 监督 Token | 55 / 16,384 | 29 / 8,192 |
| 恢复动作 / 监督 Token | 0 / 0 | 56 / 8,192 |
| 真实 optimizer.step | 8 | 8 |

B 的恢复部分来自全部 **9 条后缀、5 个任务/5 个仓库**；其中旧 Random 来源 25 个动作/3,519 Token，旧 Failure-Aware 来源 31 个动作/4,673 Token。本轮检验恢复轨迹作为监督来源，不把这些数据重新解释为定位规则优于 Random 的证据。

- 生成模型标签保留为 `deepseek/deepseek-flash`，恢复来源保留旧实验 B/C；这些元数据不拼入模型聊天输入。
- 将原工具调用映射为 Qwen 原生 `<tool_call>` JSON 与现有 mini-SWE bash 协议，未重写工具执行系统。
- 每个样本只对当前目标 Actor 响应计算 causal-LM 交叉熵；全部历史消息、历史失败动作和工具反馈仅作为条件，没有正向模仿损失。后缀中有非零工具返回的动作不作为目标，仍保留在后续输入历史中。
- 输入不含 `extra`、费用、终局评分、参考补丁或未发生的后续消息；不把原失败轨迹中已被放弃的“未来”追加到恢复点。
- 每组恰好 16,384 个损失 Token，每 2,048 个损失 Token 执行一次更新；预算边界分别有 A 1 个、B 2 个目标仅部分计损失，完整动作文本仍保留。

**监督局限是实际存在的。** B 的 56 个恢复目标中，16 个之前有非零工具反馈；仅 4 个命中编辑命令启发式，其中 1 个只是修改临时验证脚本，另 3 个修改仓库文件。只有 2 个编辑目标之前有非零工具反馈。终局成功认证的是整个恢复结果，不是对每个中间动作的因果正确性认证。现有 76 条自然成功中，**没有任何一条与这 5 个恢复任务同 task_id**，因此任务覆盖差异也是处理的一部分。见 [`supervision-diagnostics.json`](failure-aware-sft-v2-001/supervision-diagnostics.json) 和各组 `selected-examples.json`。

## 3. 真实 7B 训练与 Checkpoint

固定基础模型 `Qwen/Qwen2.5-Coder-7B-Instruct`，revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`。两组均从同一校验过的基础权重开始，Seed `20261028`，NF4/double quant/BF16 compute，LoRA rank 16/alpha 32/dropout 0，七类投影；AdamW、lr `1e-4`、betas `(.9,.95)`、weight decay 0、clip norm 1，无学习率调度。

复用原 `gpu-instance-f7cfb46e` RTX4090 24GB、模型与环境。实际 torch `2.6.0+cu124`、transformers `4.48.3`、PEFT `0.14.0`；补装既有锁定版本 bitsandbytes `0.45.2`。

| 真实训练测量 | A | B |
|---|---:|---:|
| optimizer.step | 8 | 8 |
| optimizer 参数状态计数 | 392，step 均为 8 | 392，step 均为 8 |
| 损失 Token | 16,384 | 16,384 |
| 加载、训练、保存耗时 | 356.939 s | 591.746 s |
| 峰值 CUDA allocated | 13.881 GiB | 15.616 GiB |
| 按 ¥2.15/h 的阶段估计 | ¥0.213172 | ¥0.353404 |
| 训练 Token 加权 loss，仅诊断 | 0.7463 | 1.0161 |

监督 Token 与更新次数一致；**不是 FLOPs/耗时严格匹配**，B 的上下文与样本数量使训练耗时约为 A 的 1.66 倍。不同数据上的 loss 不用于声称性能优劣。

两组最终 Checkpoint 均成功重载用于真实评价；归档时独立读取 optimizer 状态确认 step，而非仅相信打印日志：[`checkpoint-acceptance.json`](failure-aware-sft-v2-001/checkpoint-acceptance.json)。

本地可用 LoRA：

- A：`runs/failure-aware-sft-v2-001/A/checkpoint/`，`adapter_model.safetensors` SHA256：`0415c81cd750c6bdd46c07f149a96d2510788aef4e9fbe45554d74c7aab8a334`。
- B：`runs/failure-aware-sft-v2-001/B/checkpoint/`，SHA256：`c9dd007e01894929aaff7d2a50adcbb54070bbb1431b7f9ba2880aaeb2bcf240`。

完整 optimizer 状态也保留在下述校验过的原始包中；Git 记录结果、日志、选样清单及权重 hash。

## 4. 同批独立评价：完整分母

原始 7B 是同一 NF4 基础模型、禁用 LoRA；A/B 使用对应最终 adapter。共享原 Sandbox、CheckpointHarborAgent、mini-SWE bash 执行及独立 pristine Patch Replay/Regrade。每条上限 20 次模型调用、每次生成 2,048 Token，greedy；Actor 1500s/总动作1800s。四任务并行，共享一张 GPU，请求在模型锁内串行执行；各任务轮转三组顺序。

| 留出任务 | 原始 7B | A | B |
|---|---:|---:|---:|
| NodeBB `1ea9481a` | 0 | 0† | 0 |
| Flipt `524f2773` | 0 | 0 | 0 |
| OpenLibrary `798a5825` | 0 | 0 | 0† |
| Qutebrowser `0fc6d110` | 0† | 0 | 0 |
| **独立评分成功 / 冻结任务** | **0/4** | **0/4** | **0/4** |
| 有效独立终局补丁评分 | 4 | 4 | 4 |
| 未知 / 未执行 | 0 | 0 | 0 |
| 实际工具调用 | 0 | 0 | 0 |

**† 含传输超时，不能归为纯 Actor 能力失败。** 初始串行 HTTP 桥接在共享 GPU 排队时触发 Cloudflare 120 秒超时和连接积压。传输层改为线程接入、JSON 空白块保活、GPU 单锁；权重、生成设置和 Actor 动作解析保持同一版本语义，未重跑任何 Actor rollout。GPU 重启服务时至少一条未完成生成的 Token 数不可恢复。

这 3 条的原 phase 缺失预算计数，原阻塞结果与原 phase 均保留；但其 **退出后 live repository 的完整 `model.patch` 导出已完成**，文件长度和 SHA 与 provenance 一致，均为 0 bytes。因此单独将实际导出补丁送入新的 pristine PatchReplayAgent，读取真实 verifier 结果，得到各自 reward=0。没有补造 phase 的 API/cost 字段，也没有把未知评分直接改为 0。见 `incidents/exported-timeouts/`、逐任务 `evidence/` 和 [`transport-repair.json`](failure-aware-sft-v2-001/transport-repair.json)。

其余 **9 条**均在 **3 次连续格式错误**后按既有 Agent 规则结束，未达调用上限，也没有修改文件。例：Actor 输出 `[Bash tool call with {"command": "ls -la /app"} as arguments]` 或普通 Markdown 命令，而不是可执行的原生工具调用。全部独立评分的补丁为空。

完整 4 任务表给出的是**包含运行基础设施影响的终局补丁结果**。三组均不含基础设施中断的完整配对任务仅 Flipt，结果也是 **0/1、0/1、0/1**。既不能隐去原 4 任务分母，也不能把这 1 个干净配对任务包装为可靠泛化评价。

Flipt 的既有结构化 `output.json` 为 `tests: []`；原始 Go stdout 实际运行了 `TestExport`、`TestImport`、`TestDBTestSuite` 并出现断言失败，故本次 reward=0 有真实失败证据。原始运行/汇总日志一并保留，不把空数组误报为测试未执行，也未修改评分 Parser。

## 5. 推理与总成本

| 实际观测，含传输重试 | 原始 7B | A | B |
|---|---:|---:|---:|
| 桥接完成的生成请求 | 13 | 15 | 20 |
| 输入 Token | 24,478 | 26,430 | 38,478 |
| 输出 Token | 6,232 | 7,638 | 25,114 |
| 桥接记录的生成耗时 | 223.396 s | 443.664 s | 1,446.470 s |
| 原轨迹中保留的完成响应 | 9 | 9 | 9 |
| Sandbox 参考估计 CNY | .169267 | .157908 | .261567 |

桥接共记录 48 次完成生成，均未解析出合法工具调用；其中只有 27 次完成响应保留于终局 Actor 轨迹，其他包含重试/未交付响应。上表 Token 是已完成请求的观测量，**不包含重启时未知的在途生成，不是完整 Token 账单**；也不能把 B 更高的重试消耗因果归于 SFT。逐次原始响应保留在 [`inference-ledger.jsonl`](failure-aware-sft-v2-001/inference-ledger.jsonl)。

- 平台 StartTime 至 StopTime：**3,862 秒**，按实例报价 ¥2.15/h 估算 **¥2.306472**，包含加载、训练、评价、传输故障、归档和回取。
- 其中两组训练阶段估计 **¥0.566576**，已包含在上述 GPU 总额，不重复相加。
- Sandbox 按既有 ¥.234/h 和实测 rollout/regrade wall 估算合计 **¥0.588742**。
- 本轮参考合计 **¥2.895214**；均为报价 × 观测时间，不冒充供应商 invoice。自托管推理返回的模型 API 费用 0 不表示 GPU 推理免费。平台 `UsageSeconds` 为累计使用量，不拿来计算本次窗口。

## 6. 观察、推测与下一步

**观察：** 本次 B-A 成功差为 0/4；9 条正常评价全部是动作格式失败，3 条另外受到传输超时影响；实际没有进入工具执行或修复阶段。两组真实更新与 Checkpoint 可用，并未转化为本轮可执行 Agent 能力。损失值不改变这个结果。

**不能据此分解的原因：** 5 个恢复任务和极少修复动作不足以覆盖协议及跨任务行为；恢复目标中大量是调查，可能稀释修复监督；mini-SWE 提示中的伪工具调用示例可能诱导文本模仿；8 次更新可能不足以让该 Actor 掌握协议。这些是有数据支持的候选解释，未做因果消融。没有执行工具，因而也不能断言 Qwen 本身不会修复这些代码。

**下一步选择：先优化监督构造，当前配方不原样扩量。** 优先从已有 9 条完整后缀中，让真正的仓库修改动作及紧随的验证进入固定窗口和损失预算，并对齐训练目标与既有原生动作格式；保留必要失败反馈，而非增加调查动作的重复拟合。随后才从现有真实失败任务定向补充新的独立任务，构建同任务的普通自然成功/成功恢复对照。

最小数据缺口很明确：现有 **5 个恢复任务全部缺同任务自然 Submitted 成功对照**，本轮无法分离恢复来源与新增任务覆盖；B 的选中监督也缺少 Ansible、Teleport 的实际仓库修改目标。前者需定向补数据，后者首先可从已有轨迹优化选样/窗口。继续复制同 5 个任务的分支不会补独立任务覆盖。本轮没有增加 Seed、扩大模型或因单个失败修改 Parser；结果不支持直接大规模采集，也不足以对恢复监督方向作整体 No-go。

## 7. 归档、资源关闭与复算

- 完整 GPU 原始包：`runs/failure-aware-sft-v2-001/gpu-artifacts.tar.gz`，**908,964,401 bytes**，SHA256 **`19d73d5a828fda3d295860f16e4cf48d42e75b234d83034c97b455782e3be603`**。51 个 payload 的 hash 与 gzip CRC 在远端和 Mac 通过校验，包含两组权重、optimizer 状态、输入、日志和源码快照。
- 平台于 **2026-10-28 00:39:18 +08:00** 接受关机请求，**00:39:26** 确认 **Stopped**。当前实验运行中 Sandbox=0，本地 SSH/HTTPS 隧道已停止。见 [`shutdown-confirmation.json`](failure-aware-sft-v2-001/shutdown-confirmation.json)、[`resource-closeout.json`](failure-aware-sft-v2-001/resource-closeout.json)。
- 评价前的本地 dotenv 解释器问题和 symlink 并发问题均发生在对应 Actor admission 前，原错误日志保留；没有由此产生额外 Actor rollout。传输修复及 3 次仅评分补记均单独留痕。
- 机器汇总：[`summary.json`](failure-aware-sft-v2-001/summary.json)；逐任务原始轨迹、phase、补丁和 pristine verifier 证据：`failure-aware-sft-v2-001/evidence/`；证据索引：[`evidence-manifest.json`](failure-aware-sft-v2-001/evidence-manifest.json)。

本地复算，不调用模型：

```sh
.venv-prep/bin/python -B -m training.recovery_sft_summary
```

实现入口为 `training/recovery_sft.py`（冻结/转换/训练）、`recovery_sft_serve.py`（原生动作桥接）、`recovery_sft_eval.py`（既有执行与独立评分）、`recovery_sft_summary.py`（只读汇总）。训练准入仅做所需 CPU 数据检查、真实有限梯度/更新和 Checkpoint 重载，没有重复上一项目的复杂数值审计。
