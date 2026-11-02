# local-v3.1 证据索引与交接边界

日期：2026-10-27；研究结果提交 `4ddb095`。主入口：[阶段性 A/B 记录](../LOCAL_V3_1_STAGE_CLOSEOUT.zh-CN.md)。本索引不替代原始文件或重写已有凭证。

## 1. 路径约定与证据层级

- 以下未特别说明的路径相对项目根目录 `/Users/Apple/Projects/trajectory-critic`。
- 原始包：`training/artifacts/project2-local-v3.1-gpu-001.tar.gz`，4,900,422,902 bytes；SHA256=`046075f5155497842104f15f2e4a8b8fb7416f776708b4889ce22bcbfae41565`。
- `R` 代表**包内成员前缀** `training/artifacts/local-v31-001-recovery-2`；`F`=`training/artifacts/local-v3.1-001-paired`；`X`=`training/artifacts/local-v31-001-recovery-1`。这些不是新增目录。
- 已有 partial export 根为 `training/artifacts/local-v3.1-gpu-001-export/`，包内路径拼接到该根可读取已导出文件；部分 steps、权重或梯度张量可能未导出，完整存在性以归档清单和核验记录为准。
- 完整原始包/逐文件清单 → 机器分析 JSON → 人类研究记录。若摘要不一致，先回溯有效 freeze、原 result、步骤文件和核验清单；不覆盖历史记录。

## 2. 结论到原始证据的映射

| 要复核的内容 | 已纳入 Git 的入口 | 原始成员或配置位置 |
|---|---|---|
| 96 train、48 dev、A/B 各两次 step | [learning-analysis.json](learning-analysis.json) 的 training_episodes/dev_episodes/optimizer_steps_per_arm/rounds | `R/results.json`、`R/{A,B}/result.json`、`R/{A,B}/round-{000,001}/result.json` |
| 每任务全部成功与失败、逐条奖励 | 同文件 rounds[].reward_counts/task_results/diagnostics | 四轮 `episodes.json`、`steps.jsonl`、`rollout-diagnostics.json`；保留全部 24 条/轮 |
| dev0/dev2，无 dev1/test | [执行报告 §3](../LOCAL_REPAIR_V3_1_GPU_001.zh-CN.md)、learning-analysis.json | `R/{A,B}/dev-{000,002}/episodes.json`、`steps.jsonl`，每目录 12 条 |
| 真梯度、LoRA delta、Actor 前后身份 | learning-analysis.json 的 rounds[] | 四轮 `result.json` 与 `checkpoint/manifest.json`；checkpoint 内 Actor/behavior/optimizer/RNG 实体由 manifest 索引 |
| 相同 raw common、独立恢复 | [local-archive-verification.json](local-archive-verification.json) 的 same_raw_common_independent_restores/reused_batch_bytes_identical | `R/common/checkpoint/manifest.json`、`R/{A,B}/initial-state.json`、`R/recovery.json` |
| 优势覆盖、初态/非初态、分组 | learning-analysis.json 的 rounds[].advantages/local_advantage_sources | 四轮 `gigpo-audit.json` 和 `steps.jsonl`；状态/文件内容由步骤引用及 artifact-manifest 定位 |
| B 同批同策略梯度差、最终 mask 可比性 | learning-analysis.json 的梯度对照部分 | `R/B/round-{000,001}/gradient-A-counterfactual.json`、`gradient-B-actual.json`、`gradient-comparison.json` |
| 类别/逐决策梯度与差向量原件 | 同上，含 category_differences/per_step/闭合残差 | 每 B 轮 `gradient-A-counterfactual.pt`、`gradient-B-actual.pt`，共四份张量 |
| 执行前定义与有效 7168 的区别 | [definition.json](definition.json)（执行前）、[恢复说明](MEMORY_RECOVERY.zh-CN.md) | `R/freeze.json`、`R/original-budget-freeze.json`；`F/effective-protocol.json` |
| 模型 revision/权重 hash/LoRA/optimizer | `actor/config-7b.json`、definition.json 的配置 hash | `R/freeze.json` 的 config、`R/common/checkpoint/manifest.json`；原始权重不在归档中重复存储 |
| GiGPO 分组数学与状态身份 | `actor/gigpo.json`、`actor/gigpo.py`、`actor/gigpo_scopes.py`、`actor/anchors.py`（按对应 freeze 解释） | `R/freeze.json` 的源文件 hash；四轮 `gigpo-audit.json` |
| 8192 OOM、7168 探针、更新图生命周期修复 | [MEMORY_RECOVERY.zh-CN.md](MEMORY_RECOVERY.zh-CN.md)、[执行报告 §1](../LOCAL_REPAIR_V3_1_GPU_001.zh-CN.md) | `F` 的原始失败记录与预算 freeze；`X` 首次恢复失败；`R/recovery.json`、`R/freeze.json`、原日志 |
| 执行完成和进程退出 | [执行报告](../LOCAL_REPAIR_V3_1_GPU_001.zh-CN.md) | `R/results.json`、`R/session-exit.json`、各臂日志 |
| 时间/显存/公平耗时限制 | [resource-summary.json](resource-summary.json) | 四轮 `resources.json`，原 launch、恢复记录与平台订单 |
| 实际账单/最终关机 | [billing-confirmation.json](billing-confirmation.json)、[shutdown-confirmation.json](shutdown-confirmation.json) | 原平台读取凭证；不由进程时长替代账单 |
| 原始包完整性、成员/Checkpoint/张量 hash | [remote-archive.json](remote-archive.json)、[local-archive-verification.json](local-archive-verification.json) | `training/artifacts/local-v31-001-whole-manifest.json`，以及 `F/X/R` 各自 `artifact-manifest.json` |

`actor/` 当前源码只是定位入口；研究身份由归档 freeze 及相关提交锁定，不因将来源码变化而自动更新。

## 3. 可直接逐项核对的关键 hash

以下为 `R/artifact-manifest.json` 记录的**文件 SHA256**，与 Actor 内容版本的语义 hash 区分：

| `R/` 下成员 | SHA256 |
|---|---|
| `A/initial-state.json` 和 `B/initial-state.json` | `147665e700dc7bcb9878daf6d62d6247091356ff7d8839e4237bc30148cf9649` |
| `A/round-000/checkpoint/manifest.json` | `1c5df05fc41b97ba04a3ea8d55f50a9c6437d24bc8af42c4127a898918d5869e` |
| `A/round-001/checkpoint/manifest.json` | `dda465a6f2ff434fa216668d7c0ffa316a31d4d7137f17fde8fb53f41d076ed7` |
| `B/round-000/checkpoint/manifest.json` | `930445f9ffcf840cc99d66fd25f97aab0fcad5e636cd2168bb249ff2db006071` |
| `B/round-001/checkpoint/manifest.json` | `165e96ecbf0d06408fd0b0b910c7e46031120f00247ef6aee45c4c013b05b964` |
| `B/round-000/gradient-A-counterfactual.pt` | `9ebe6407283cd70caf0702c4f71a962a2759fb86d8bebf8e69ee061d84b4f52d` |
| `B/round-000/gradient-B-actual.pt` | `7db545b19c89ed625338a62284515a63207eb52c2d5cf4ce2b83d17480199045` |
| `B/round-001/gradient-A-counterfactual.pt` | `5278562adc992496111291fc6c514f45c6d4f5b91c32dc9868700bea2ca4f06d` |
| `B/round-001/gradient-B-actual.pt` | `8ebae78aac093d52f133e1ec0a6b278358e2232eaccc466e7ff958dfb4c9b64a` |

完整 3,464 payload hash 不复制到新文档，原整体清单和三个内部清单是完整索引。既有流式核验已检查 gzip EOF/CRC/ISIZE、成员大小/SHA 及内部清单；本次只整理并核对既存证据，没有重新执行整包核验。原报告 §6 保留可复现的流式核验/分析命令。

## 4. 交接给后续存储整理任务

本阶段研究记录已闭合，后续存储整理可以独立开始。必须保留的研究依赖为：完整归档及 hash 凭证、上述 Git 文档/JSON、对应代码提交和模型 revision。失败目录、旧 common、恢复 common、四轮 checkpoint、全部成功/失败轨迹、梯度张量均已列入归档证据链。partial export 不是完整备份。

本次未移动或删除训练数据、未重打包、未创建大型重复副本。存储清理的具体取舍属于下一任务，本索引不授予删除任何现有数据的指令。
