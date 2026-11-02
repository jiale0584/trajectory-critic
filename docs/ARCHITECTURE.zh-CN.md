# 系统架构与源码索引

## 1. 真实 Agentic RL 链路

| 层 | 实现入口 | 职责 |
|---|---|---|
| 冻结协议 | `training/agentic_rl.py`、`reports/mini-coder-agentic-rl-004/protocol.json` | 任务/仓库隔离、采样预算、Seed、两臂共同初始化 |
| 调度 | `training/agentic_rl_session.py`、`training/agentic_rl_manual_parallel.py`、`training/agentic_rl_parallel.py` | 阶段收据、独立 A/B 状态、推理/训练交替、已完成工作复用 |
| Agent 交互 | `training/agentic_rl_rollout.py`、`training/unified_rollout.py` | mini-SWE-agent 原生 Bash 工具循环、模型可见上下文、Token 与行为概率记录 |
| 环境与评分 | `training/aliyun_verified_backend.py` | Sandbox 代码执行、终态补丁、独立干净环境评分 |
| 数据契约 | `actor/schema.py`、`actor/sampling_policy.py` | Prefix/动作 Mask/行为版本/Reward 证据绑定，温度与 Top-k/Top-p 概率语义 |
| 优势 | `actor/train_step.py`、`actor/gigpo_scopes.py` | Episode 终局回报中心化、仓库投影局部分组；B 使用 A_E + A_S |
| 更新 | `actor/cispo.py`、`actor/numeric_filter.py`、`training/agentic_rl_gpu.py` | stop-gradient 的 clipped IS 权重、数值异常隔离、逐决策累积、LoRA + AdamW |
| 恢复 | `actor/checkpoint.py`、`actor/transport.py` | Actor/Optimizer/RNG 保存恢复、dtype 与 SHA 核验、恢复 Logprob 一致性 |

正式实验每臂使用一张独立 48GB GPU，并非双卡 DDP。每卡先释放 vLLM 再进入 Trainer；完整决策 Prefix 最大 65,536 Token。LoRA r16 / alpha32 / dropout0，正式优化器与采样参数以冻结协议为准。

Actor 输入为公开任务字段、模型自身轨迹和工具反馈；独立评分所需测试与参考补丁留在控制/Verifier 侧。只有有效独立评分进入正式回报优势计算，未评分保持 null。正式训练与独立评估的任务仓库隔离。

## 2. 诊断与扩展层

- **Wash**：`analysis/trajectory_wash.py` 与 `trajectory_wash_cli.py` 统一历史/原生消息，区分观察事实与风险推断；按动作当时可见的信息判断证据，按完整偏好连通分量原子筛选。
- **Test-in-Loop**：`training/test_in_loop.py` 复用原 `execute`，添加内容指纹、公开测试匹配、预算与去重；由原 Actor 消费反馈并决定修复。该运行时状态随原 Checkpoint 序列化。
- **RTMC**：`analysis/rtmc.py` 与 `rtmc_offline.py` 使用状态/动作签名和每 Episode First Visit 估计 Q/V。严格观察量匹配、仓库控制和抽象匹配分列；先验平滑不计为新增实证支持。当前仅离线运行。
- **受控 Continuation**：`s0/verified_continuation.py` 保存动作注入、恢复来源与配对预算证明；本地确定性恢复链验收与未来真实模型后缀数据分开。正式付费续跑为 0。

## 3. 运行时与外部依赖

本仓库保存训练/控制/分析代码；真实执行还复用本地相邻研究项目 Adaptive Rollout Engine 的恢复和后端组件，以及 Harbor 任务工具。部分历史入口保留原机器路径。相关实现见 `s0/contract.py`、`training/unified_rollout.py`、`training/aliyun_verified_backend.py`，不是已 vendoring 的完整第三方环境。

RL004 留存的固定 GPU 环境为 PyTorch 2.8.0、vLLM 0.11.0、Transformers 4.56.1、PEFT 0.17.1、Accelerate 1.10.1；Test-in-Loop 本地验收使用 mini-SWE-agent 2.4.6。模型 revision 为 `c87892d046a62415a349a6b3aa244bb630fb7417`，SWE-bench Verified revision 为 `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`。历史阶段的 requirements 文件分别保留，不能用早期依赖文件替代正式运行收据。

无需上述云/模型环境的部分是标准库离线解析、筛选、MC 计算及控制契约测试；具体命令见[离线复核](OFFLINE_REPRODUCTION.zh-CN.md)。原云实验入口保留用于理解与审计，执行它们会操作外部资源。
