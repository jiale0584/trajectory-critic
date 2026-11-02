# Failure-Aware Recovery for Coding Agent Post-training — v2 首批对照

**已实际执行 8 任务 × A/B/C 共 24 条新轨迹；23 条具有独立有效评分，7 个任务三臂完整可比。完整配对任务上 A=3/7、B=4/7、C=4/7：未观察到本版 Failure-Aware 优于 Random。新增 9 条真实成功恢复后缀，覆盖 5 任务/5 仓库。**

## 1. 实际修改

- 研究分支：`research/failure-aware-recovery-v2`，从当前主线快进到原 No-go 提交 `8f52969` 后开展研究。另建 `archive/critic-no-go-8f52969` 保护引用；原报告及历史数据保持原字节。
- 新入口：`failure_recovery.py`。只添加历史状态审计、固定规则定位、A/B/C 薄调度和结果汇总；原 ARE 源代码只读。
- 直接复用 `adaptive_rollout.runner.run_root_rollout`、`run_checkpoint_continuation`、`checkpoint.load_checkpoint`、`restore.restore_repository`、CheckpointHarborAgent、原 mini-SWE Bash 协议、`template_ready.ReadyAlibabaEnvironment`、独立 pristine Patch Replay/Regrade。
- 原 No-go 为 Critic 动作价值监督/增量研究结论。本次研究对象是失败后的恢复位置选择，没有执行训练。

## 2. 可用数据与审计范围

- 直接读取规范快照 `data/0b543e15ef46e1a5/continuations.jsonl` 全部 **855** 条，核对其与原始轨迹索引的 855 个 sample_id 完全一致；规范文件 SHA256 为 `25dd3c45a4befebcc497ff9574a33527846dc85259179647d27e004f3697f474`。
- **547 条评分失败**覆盖 **24 个独立任务、10 个仓库**；381 条失败记录引用的历史 Checkpoint 六个必需文件在本地齐全且 payload 校验通过。全 855 条引用的 564 个 Checkpoint 中，385 个本地可校验，其余 179 个缺少部分或全部 payload。
- 381 条失败记录按 Checkpoint 去重后为 **323 个**，并非 381 个独立状态；首批 21 个合法位置中，B/C 实际选中 **15 个不同位置**，对应 16 次恢复执行。
- 必需文件为 `manifest.json`、`agent_state.json`、`staged.patch`、`unstaged.patch`、`untracked.tar.gz`、`git_status.txt`；逐路径缺失清单已写入审计结果。
- 547 条均保留工具反馈；固定正则识别到工具失败 155 条、EDIT 命令 46 条、TEST 命令 39 条，三者并集 186 条。这些是保守启发式计数，不是人工认证的失败类型标签。17 条失败记录的本地起点包含非空修改/未跟踪文件。
- 60 条失败的 Harbor 原始 trajectory 文件仍在原路径，487 条原路径缺失；规范 JSONL 内保留完整决策上下文/后缀，可重建消息。没有下载冷存，也未将原日志缺失解释为任务失败。
- 24 个任务都至少存在一个本地状态与任务定义，属于**潜在可运行覆盖**，不等于 24 个任务已通过云端恢复。按原失败轨迹的完整消息前缀检查后，21 个任务具有至少两个本地合法位置及过程证据；找到足够任务后停止扩大审计。
- 首批按仓库轮转选择 **8 个独立任务、8 个仓库、21 个合法恢复点**。所有位置来自同一原轨迹的精确历史前缀。仓库为 NodeBB、Ansible、Element Web、Flipt、Vuls、Teleport、OpenLibrary、Navidrome。
- 逐失败记录/任务/parent 分组、缺失文件名：[`failure-recovery-v2-001/audit.json`](failure-recovery-v2-001/audit.json)。逐位置实际历史命令及代码状态：[`selected-state-evidence.json`](failure-recovery-v2-001/selected-state-evidence.json)。首批位置都是只读调查后的 pristine 工作树，无需恢复额外进程或外部写入；已恢复历史消息和序列化运行计数。此范围不验证“撤销错误补丁”的效果。

## 3. 冻结规则与真实实验

执行前冻结文件：[`freeze.json`](failure-recovery-v2-001/freeze.json)。任务、规则、随机方式和预算均在首次模型调用前固定，不根据结果换任务或追加 Seed。

- **A Restart**：同一任务初始环境重新运行。
- **B Random Recovery**：用 `random.Random(int(sha256("20261027:"+task_id)[:16],16)).choice(pool)`，在按消息数/路径排序的合法位置中均匀抽取一次。
- **C Failure-Aware Recovery**：选择首次工具失败对应动作前最近的合法位置；无工具失败则选择首次编辑前最近位置；均无则选最新位置；不存在更早位置时选最早位置。仅使用原轨迹过程证据，不读取参考补丁、成功兄弟分支或终局评分内容来定位。评分为零仅用于定义原失败队列。
- 统一 Actor：`deepseek/deepseek-flash`，原 mini-SWE 工具协议、temperature=.7、max output=8192；追加上限 **20 API calls、USD .10、Agent 1500s、总动作1800s**。原环境配置及评价标准沿用。任务并行、任务内轮转 A/B/C 顺序。
- 这是现有 API Actor 的恢复策略实验，不是 7B 策略效果实验；服务端不可变 revision/采样 RNG 不可得。相同调用/费用/时间上限不保证实际 Token 或信息预算相同，历史上下文的额外信息是恢复处理的一部分。
- 追加成本只计新运行；端到端成本对每一臂均加上**整个原失败轨迹的 prefix + failed suffix**，不把原失败探索成本隐藏或仅计所选恢复前缀。模型费用为原运行器记录的 API 估计，Sandbox 以 ¥.234/h 估算，非供应商账单；历史 Sandbox 成本不可精确恢复。

实际计数、逐任务结果和 Token/成本由 `failure_recovery.py summarize` 写入 [`summary.json`](failure-recovery-v2-001/summary.json)，证据 hash 见 [`evidence-manifest.json`](failure-recovery-v2-001/evidence-manifest.json)。运行中的缺失/基础设施 null 不计作 reward=0。

### 相同 7 个完整配对任务：主要恢复策略比较

| 组 | 成功/任务 | 成功率 | 新模型调用 / 工具调用 | 追加输入 / 输出 Token | 追加模型 USD | 端到端模型 USD |
|---|---:|---:|---:|---:|---:|---:|
| A Restart | 3/7 | 42.86% | 136 / 155 | 3,516,481 / 60,690 | .084887238 | .135521208 |
| B Random | 4/7 | 57.14% | 135 / 166 | 3,722,805 / 64,465 | .087919974 | .138553944 |
| C Failure-Aware | 4/7 | 57.14% | 140 / 202 | 4,492,954 / 80,414 | .101000076 | .151634046 |

这 7 个任务 C 与 B 的逐任务成功/失败标签也完全相同；恢复相对 Restart 的唯一新增成功任务为 Navidrome。本批没有可归于 Failure-Aware 定位的增量成功。C 的实际模型调用、Token、工具次数及 API 估计成本均更高，追加模型成本比 B 约高 14.9%；相同上限不是相同消耗，不把恢复相对 Restart 的单任务差异解释为定位策略因果优势。

端到端输入/输出 Token：A=4,713,794/86,254，B=4,920,118/90,029，C=5,690,267/105,978；历史失败的完整输入/输出及费用均按各任务实际记录加入。

### 全部冻结 8 个任务：保留完整执行分母与费用

| 组 | 已确认成功 | 有效独立评分 | 无有效评分 | 已确认成功/冻结任务 | 全部追加输入 / 输出 Token | 全部追加模型 USD | 全部端到端模型 USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 4 | 8 | 0 | 4/8=50.00% | 3,968,049 / 69,900 | .095961558 | .158345850 |
| B | 4 | 7 | 1 | 4/8=50.00% | 4,331,676 / 75,251 | .101050224 | .163434516 |
| C | 5 | 8 | 0 | 5/8=62.50% | 5,183,938 / 92,202 | .114667548 | .177051840 |

**B 的 4/8 是已确认成功/全部 admission，不是把 null 评分改为 reward=0；已评分任务成功率为 4/7。** Element 的 A/C 成功、B 因导出失败未知，不能利用此缺失声称 C 优于 B。完整配对分析是必要的补充视图，不替代冻结 8 任务分母；缺失可能与具体 Actor 执行路径有关。

全部新调用 A/B/C=156/152/160，共 **468**；工具调用=178/190/227，共 **595**。全部追加模型 API 估计 **USD .311679330**，已包括导出失败 B 的 17 次已观测调用、USD .013130250。三臂参考 Sandbox 估计分别为 ¥.163759/.224182/.153852，合计约 **¥.541792**；按 host wall 计算，含模板/控制开销，非供应商账单。三臂端到端列分别加历史成本，是政策口径，不能把三列相加当作一次实际账单。

### 最后一条 B 的真实资源/产物阻塞

Element B 的 TypeScript 检查触发进程堆限制并生成约 **2.25 GB `core`**，自动逐步 Checkpoint 花费大量时间。最后 step 19 保存了完整响应历史，但缺 `manifest.json`，`untracked.tar.gz` 被截断；最终 `model.patch` 只有不完整的 `core` 二进制 patch 头，phase 明确 `artifact_provenance.status=failed`。实际尝试现有 `snapshot.export_checkpoint_patch` 后因缺 manifest 失败；`tar -tvzf` 独立显示归档截断。

step 18 虽有完整 Checkpoint，但 step 19 真实执行了新测试文件写入，不能把 step 18 当成终局，也不能删掉 `core`、手工补 manifest 或重跑模型来制造原实验的完整结果。此条保留 `reward=null`，费用来自 step 19 中已观测响应记录，不把不完整快照称为有效终局。具体路径和错误见 [`incidents/t02-b-export-resource-blocker.json`](failure-recovery-v2-001/incidents/t02-b-export-resource-blocker.json)。

如果能从原始环境取得完整终局 payload，下一条只读/导出命令如下；当前执行会明确报缺失文件，**不会调用模型**。没有完整原始产物时，不能补原实验评分；本次交付按 7 个完整任务收口，不追加替代任务。

```bash
PYTHONPATH=/Users/Apple/Projects/adaptive-rollout-engine/src \
../adaptive-rollout-engine/.venv/bin/python -c 'from pathlib import Path; from adaptive_rollout.snapshot import export_checkpoint_patch; export_checkpoint_patch(Path("runs/failure-recovery-v2-001/harbor/jobs/tc-failure-recovery-v2-001-t02-b/instance_element-hq__element-web__6G2SeVP/agent/checkpoints/step-0019"), Path("runs/failure-recovery-v2-001/export-recovery/t02-b-final.patch"))'
```

**执行修复披露：** 初始串行协调器与并行单任务 worker 缺少共同任务锁，使 Ansible Restart 的同一条已付费轨迹被重复 Regrade。模型 rollout 仍只有一份、18 次调用；两次 Regrade 中一份缺少下载的 replay 产物，另一份有完整 pristine normalize/apply/reward 证据。保留原 null 故障及两份试验，按“最早完整 replay + scored trial”补记结果，不按奖励挑选；补记新增模型/评分调用均为 0，两次评分的已观测运行时间均计入参考成本。修复后默认入口获取与 worker 相同的任务锁，已在真实运行状态下确认只输出 `SKIP active worker`。并行 worker 没有因该本地汇总故障全局停止后续 admission，这与冻结 `stop_rule` 的宽泛文字有偏差；未改任务、定位、预算或按结果扩样，本次作为有调度修复的探索运行报告。见 [`incidents/duplicate-regrade-reconciliation.json`](failure-recovery-v2-001/incidents/duplicate-regrade-reconciliation.json)。

## 4. 失败分析

**C 的 3 个失败均未发现状态恢复错误，直接终止机制都是 Actor 调查耗尽追加 20 次调用且没有产生补丁。** 逐消息及评分证据见 [`failure-analysis.json`](failure-recovery-v2-001/failure-analysis.json)。

| 任务 | 恢复点 | 追加运行观察 | 独立评分 | 归因边界 |
|---|---:|---|---|---|
| NodeBB `1ea9481a` | step 4 | 最后仍在阅读 HTTP 测试启动/辅助代码；patch=0 bytes；上下文匹配，restore≈1.138s | 252/255 个 required tests 通过，reward=0 | Actor 未进入修复；最早非零工具返回只是调查命令，不是已定位的错误补丁 |
| Flipt `524f2773` | step 3 | 最后仍在阅读生成的 RPC 类型、校验与 interceptor；patch=0 bytes；上下文匹配，restore≈.326s | 0/3 个 required tests 通过，reward=0 | Actor 调查耗尽；规则没有把恢复点定位到有判别力的实现决策 |
| OpenLibrary `798a5825` | step 2 | 最后说要查看待删除的 `List` 代码块，仍未写文件；patch=0 bytes；上下文匹配，restore≈.886s | 12/14 个 required tests 通过，reward=0 | Actor 在预算内未落实修改；粗粒度早期位置没有解决调查过长问题 |

这三个任务 A/B/C 都未成功，因此本批没有“B 成功但 C 失败”可作为明显选点损害的观察证据。**不能把“Actor 在本次预算内未修复”升级为“任何恢复位置都无法修复”**，也不能单凭前缀一致证明定位最优。首次工具失败可能只是 grep 未匹配等弱信号，且合法位置多集中在早期调查阶段；定位规则噪声与 Actor 调查倾向的贡献尚不能因果分解。本次可排除已检查的 Git/消息恢复失败，没有检验错误 EDIT 回滚或被覆盖补丁恢复。

## 5. 下一步判断与复现入口

**判断：恢复作为真实成功轨迹的数据来源值得有限继续；当前简单定位规则没有相对 Random 的增益，不值得直接大规模扩量。** 本批不是 Failure-Aware 提升成功率的正面结论，亦不构成对其他定位规则的 No-go。

已产生 **9 条成功恢复**（B=4、C=5），覆盖 **5 个独立任务、5 个仓库**，包括 Ansible、Element、Vuls、Teleport、Navidrome。各后缀都由真实 Actor 自然生成，未注入 reference，具有匹配的历史上下文、补丁及独立成功 Regrade。已导出为 `runs/failure-recovery-v2-001/successful-recoveries.json`，内容 hash 写入证据清单，可作为后续同工具协议 7B SFT 的真实成功示例；9 条不是 9 个独立任务，后续按 task/repository 分组。没有执行 SFT、Critic 或 RL 训练。

所有有效失败、预算耗尽、无补丁及唯一 null 轨迹均保留；未覆盖旧快照及 `data/CURRENT.json`，未下载冷存。没有租用 GPU；结束后只读云端查询确认本实验 **0 个运行中 Sandbox**，无需等待上传。

```bash
# 在本项目目录运行；需要现有 secrets.env，不把密钥写入产物。
set -a; source /Users/Apple/secrets.env; set +a
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:/Users/Apple/Projects/adaptive-rollout-engine/src:/Users/Apple/Projects/SWE-bench_Pro-os/v2/tooling"
../adaptive-rollout-engine/.venv/bin/python failure_recovery.py summarize
# 新运行入口（冻结批次幂等；有未完成 admission 时先检查证据）
../adaptive-rollout-engine/.venv/bin/python failure_recovery.py run
```
