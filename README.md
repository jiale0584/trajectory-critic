# Trajectory Critic / Coding Agent RL

**面向真实 Coding Agent 环境的强化学习训练、轨迹评价与信用分配分析系统。**

将 Coding Agent 的多步 Bash 交互、代码修改、独立测试评分与真实模型参数更新连接起来，并回答两个工程问题：哪些轨迹有可用的训练证据？终局回报能在多大程度上支持局部动作信用分配？

项目基于 `mini-coder-4B`、`mini-SWE-agent` 与 SWE-bench Verified，完成了真实双 GPU A/B 训练，以及 Trajectory Wash、Test-in-Loop、Rollout-Tree Monte Carlo（RTMC）的实现和分层验证。

## 核心成果

| 模块 | 已完成的工作 | 可核验结果 |
|---|---|---|
| **真实 Agentic RL** | 环境交互 → Bash 工具 → 独立评分 → CISPO / GiGPO 优势 → LoRA + AdamW 更新 → Checkpoint 恢复 | 两张独立 48GB GPU，A/B 各四轮；正式训练 **256 条调度记录、141 条有效评分、6 次有效参数更新** |
| **Trajectory Evaluation & Wash** | 轨迹解析、Failure Onset、时序证据、可解释过程评分、偏好对照保护与分组筛选 | 分析 **1,111 条记录**；同样保留 352 条时，完整历史对照组 **5/82 → 26/82**，任务覆盖 **15/25 → 25/25** |
| **Test-in-Loop** | 修改检测、相关测试、失败反馈注入、有界恢复、共享预算与 Checkpoint 状态持久化 | **13/13 本地确定性场景验收**，包含 2 次“测试失败 → 修复 → 复测通过”闭环 |
| **RTMC 离线分析** | 状态/动作签名、前缀树、First-Visit Monte Carlo、Q/V 估计、稀疏平滑与多粒度匹配 | **141 条有效评分轨迹、5,599 个决策**，五种匹配模式与 CISPO/GiGPO 对照 |

这些数字分别表示真实训练、数据筛选或工程验收；没有将离线机制验收计为模型性能提升。各模块的结论与来源见下文。

## 系统如何工作

```text
冻结任务 / 策略身份 / Seed / 预算
                 │
                 ▼
mini-coder-4B + mini-SWE-agent ── Bash ──► Sandbox 中读写代码
                 ▲                            │
                 └──── 工具观察 / 测试反馈 ◄───┘
                                              │ 终态补丁
                                              ▼
                                      独立干净环境评分
                                              │
完整决策 Prefix + Token IDs + 行为 Logprob + 有效 Reward
                 │
                 ▼
     Episode 优势 / GiGPO 仓库投影分组优势
                 │
                 ▼
       CISPO → LoRA + AdamW → Checkpoint
                 │                │
                 └── 下一轮策略 ◄─┘ Actor / Optimizer / RNG

既有轨迹与账本 ──► Trajectory Wash / RTMC 离线诊断与报告
```

- **训练与推理**：PyTorch、Transformers、PEFT/LoRA、vLLM；每张卡交替执行推理与训练，保留完整决策上下文，采用逐决策微批累积。
- **执行与评分隔离**：Actor 使用公开任务字段；终态补丁在独立环境评分，私有测试和参考补丁不进入 Actor 训练输入。
- **可恢复性**：保存 Actor、AdamW、随机状态及阶段收据；恢复时核对权重、Optimizer SHA 与 Logprob，避免重复执行已提交的更新。
- **数据语义**：有效失败为 `reward=0`；未获得独立评分为 `null`，不填成负样本。历史后缀偏好与正式 on-policy 数据分开使用。

详见[架构与源码索引](docs/ARCHITECTURE.zh-CN.md)。

## 真实训练：CISPO vs. CISPO + GiGPO

模型为 `ricdomolm/mini-coder-4b`，固定 revision；冻结 **32 个训练任务、12 个仓库隔离评估任务**。A=CISPO，B=CISPO+GiGPO，两臂从相同的原始 LoRA / Optimizer / RNG Checkpoint 独立开始；定向机制验收 M 的权重和成绩不混入正式 A/B。

| 正式训练 | A：CISPO | B：CISPO + GiGPO |
|---|---:|---:|
| 轮次 | 4 | 4 |
| Rollout 调度记录 | 128 | 128 |
| 有效独立评分 | 72 | 69 |
| 未评分 | 56 | 59 |
| 有效参数更新 | 3 | 3 |
| 最终共同有效评估任务上的成功数 | 1/10 | 2/10 |

**工程结论**：真实 on-policy 采样、优势计算、非零梯度与 LoRA 更新、模型/Optimizer 恢复一致性均有留存证据；首轮两臂零优势跳过，没有把跳过记为更新。

**算法效果**：最终共同有效 10 个评估任务为 1 vs. 2，精确双侧 McNemar `p=1`，尚未证明稳定的 GiGPO 泛化增益。冻结的 12 个评估任务并非全部有效评分；正式训练的 115 条未评分也保留在分母和故障账本中。GiGPO 实际加入了局部系数重加权，但仓库投影相同不代表完整 Agent 状态相同。

证据：[正式离线报告](reports/mini-coder-agentic-rl-004/OFFLINE_ANALYSIS.zh-CN.md) · [冻结协议](reports/mini-coder-agentic-rl-004/protocol.json) · [训练曲线](reports/mini-coder-agentic-rl-004/offline-training-curves.csv) · [配对评估](reports/mini-coder-agentic-rl-004/offline-paired-evaluation.json)。

## 轨迹评价与信用分配

### Trajectory Evaluation & Wash

对 855 条历史 Continuation 与 256 条正式训练调度记录进行统一解析，分离模型动作、工具反馈和独立标签。实现首个可观察失败点（Failure Onset）、动作发生前的证据检查、反馈利用诊断、未知值传播、原子配对保留和任务/仓库配额。

在相同 **352 条保留预算**下，相比“有可靠标签且补丁非空”基线，完整历史偏好对照从 **5 组提升到 26 组**，任务覆盖从 **15 个提升到 25 个**。这是对照保留与覆盖的改善；该选集成功样本数为 114，基线为 308，适用目标与成功 SFT 不同。过程分是可观察证据代理，尚未验证为语义质量或成功概率。

[实现](analysis/trajectory_wash.py) · [CLI](analysis/trajectory_wash_cli.py) · [结果与公平性对照](reports/trajectory-wash/REPORT.zh-CN.md) · [案例](reports/trajectory-wash/CASES.zh-CN.md)

### Test-in-Loop

在原环境 `execute` 周围添加透明代理：检测源内容实质变化，依据公开配置执行相关测试，再将真实失败反馈注入同一个 Actor 的下一轮观察。测试次数、单次耗时、总耗时与工具预算有界；已测指纹与剩余预算随原 Checkpoint 保存恢复。

已完成 **13 个真实本地执行场景**，覆盖正确/错误修改、反馈修复、超时、不可用命令、预算耗尽、开关对照与 Checkpoint 恢复。验收使用真实 mini-SWE-agent、Shell、unittest 和 Git，Actor 为确定性本地程序。真实 4B 的 Test-in-Loop 对照目前仅完成冻结准备，未声称大模型修复率提升。

[核心实现](training/test_in_loop.py) · [验收入口](training/test_in_loop_acceptance.py) · [报告](reports/test-in-loop/REPORT.zh-CN.md) · [配置示例](reports/test-in-loop/config.example.json)

### Rollout-Tree Monte Carlo（RTMC）

从正式 A/B 的 **141 条有效评分轨迹、5,599 个决策**提取状态与动作签名，构建签名前缀树，以每条 Episode 的 First Visit 估计 MC Q/V 和优势；比较严格可见观察量、仓库投影与抽象签名等五种匹配模式。

该模块已完成离线实现和分析，未接入 Actor 更新。分析区分原始经验优势与先验平滑产生的非零值；当前数据没有提供新增的严格同观察量中间状态信用证据，也没有执行 RTMC / Critic 的 C 组训练。

[MC 与签名实现](analysis/rtmc.py) · [离线入口](analysis/rtmc_offline.py) · [报告](reports/rtmc-offline/REPORT.zh-CN.md) · [案例](reports/rtmc-offline/CASES.zh-CN.md)

## 阅读代码

| 路径 | 阅读重点 |
|---|---|
| [`actor/`](actor/) | CISPO loss、Episode/GiGPO 优势、采样概率、数值过滤、LoRA 与 Checkpoint |
| [`training/agentic_rl_rollout.py`](training/agentic_rl_rollout.py) | mini-SWE-agent 原生工具交互、行为轨迹与终态评分 |
| [`training/agentic_rl_gpu.py`](training/agentic_rl_gpu.py) | 真实 GPU 更新、梯度观测及恢复一致性 |
| [`training/agentic_rl_manual_parallel.py`](training/agentic_rl_manual_parallel.py) | 实际双卡 A/B 调度与相同初始化交接 |
| [`training/aliyun_verified_backend.py`](training/aliyun_verified_backend.py) | Sandbox Bash 执行、仓库 Checkpoint 与独立验证 |
| [`s0/verified_continuation.py`](s0/verified_continuation.py) | 受控动作注入/恢复、配对预算与来源证明；正式新续跑尚未执行 |
| [`analysis/`](analysis/) | Wash、RTMC 与求职指标离线分析 |
| [`training/analysis/rl004_offline.py`](training/analysis/rl004_offline.py) | 正式 A/B 的只读输入分析与证据聚合 |
| [`reports/`](reports/) | 正式结果、逐条审计、失败与历史研究记录 |

历史研究与失败实验保留在仓库中；[报告索引](docs/RESULTS_INDEX.zh-CN.md)区分真实训练、机制验收、离线分析与准备阶段。旧 runbook 和 `PROGRESS.md` 是各阶段的历史记录，当前交付状态以本 README 和正式收尾报告为准。

## 离线复核与复现

### 仅克隆仓库即可运行

Python **3.10+**，以下命令使用标准库与仓库内纯数据模块，不需要模型、GPU、密钥或原始轨迹：

```bash
python3 -B -m unittest analysis.test_trajectory_wash analysis.test_rtmc training.test_test_in_loop -v
python3 -B -m analysis.trajectory_wash_cli --help
python3 -B -m analysis.rtmc_offline --help
```

这些测试验证解析、时序、配对选择、MC 计算与有界测试控制；不代替真实模型效果评估。留存的 JSON/CSV 汇总可直接阅读，[发布后离线复核说明](docs/OFFLINE_REPRODUCTION.zh-CN.md)提供无需原始数据的计数核对命令。

### 持有原始实验数据时

完整 Wash / RTMC 重算需要本地 `data/`、`runs/` 中的历史快照、原始轨迹与 Token 文件；GitHub 保留报告、配置、统计表和输入哈希清单，不分发大型原始数据或权重。各模块已有[Wash 复现说明](reports/trajectory-wash/README.zh-CN.md)、[RTMC 复现说明](reports/rtmc-offline/README.zh-CN.md)和[指标复现说明](reports/portfolio-offline-20261031/REPRODUCE.zh-CN.md)，重算必须写新目录。

真实执行链还依赖原研究环境中的 Adaptive Rollout Engine / Harbor、mini-SWE-agent、Sandbox 服务与固定模型运行时；它不是一个下载权重即可一键重跑全部云实验的独立包。架构文档列出依赖关系和固定版本。

## 发布与证据边界

- `main` 是从现有工程整理的独立发布快照；本地研究分支与原提交历史完整保留，未将带风险的历史推送到远程。
- 密钥由仓库外的 `secrets.env` 提供。模型权重、Optimizer Checkpoint、大型轨迹、云端原始归档和临时日志保留在原本地/既有冷存位置；详见[发布范围](docs/RELEASE_SCOPE.zh-CN.md)。
- 发布报告中的原始输入哈希用于追溯历史实验，不意味着所有被引用的原始文件都随 GitHub 分发；发布副本的脱敏另有记录。
- 2026-11-11 经授权进一步脱敏了公开历史中的个人邮箱、SSH 地址、临时模型服务域名和 GPU 实例标识；只替换部署定位信息，不改变训练/评分数值或结论。详见[发布范围](docs/RELEASE_SCOPE.zh-CN.md)。
- 本地凭据变量名见 [`.env.example`](.env.example)，真实值保存到仓库外的 `~/secrets.env`。随实验保留的上游测试源码与摘录遵循各自许可证，见[第三方说明](THIRD_PARTY_NOTICES.md)。
