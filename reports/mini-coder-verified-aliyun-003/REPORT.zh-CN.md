# 项目二：阿里云 Verified 续跑与 SymPy 多 Seed 研究 003

> **最终覆盖率：24 次真实采集尝试，23 条有效独立评分，1 条基础设施中断（Reward=null）。** 冻结 Verified 12 项为 5/12 成功；两个 SymPy 新组均有混合 Reward。GPU 已在证据回传验证后停止，未自动重启。完整解释、未评分轨迹的 Checkpoint 恢复边界及信用分配结论见 `ANALYSIS.zh-CN.md`；不能将本报告的批次结束理解为 24 条全部有效评分。

- 模板 READY 10/10；官方基线/正对照验收 10/10。
- 复用项目一 AlibabaE2BEnvironment、ReadyAlibabaEnvironment、sandbox_lifecycle、checkpoint.create_checkpoint 与 restore.restore_repository；未修改项目一。
- 模型固定 ricdomolm/mini-coder-4b / c87892d046a62415a349a6b3aa244bb630fb7417，BF16，65,536 上下文，4096 最大生成，temperature .7 / top-p .8 / top-k 20，60 次 Bash，4 Worker。
- 正式 Actor 开始前已完成全部环境准入；GPU 按 gpu-adoption.json 接管用户手动启动实例，Agent 启动接口调用为 0。本地 Docker 只做镜像传输，正式 Bash 与独立评分在阿里云执行。
- 传输修正：杭州 Sandbox 无法连接 Docker Hub，改用可达的本地 pull/tag/push；临时 Docker 配置用插件绝对路径，凭证来自仓库外 secrets.env。
- 官方镜像存在 SWE-bench 包装提交：仅在逐条验证 Git blob ID 相同、差异仅可执行位后，才初始化到冻结 base_commit；否则不准入。历史成功保留，新 Seed 之间都使用同一规范初态；不能将历史 Git 元数据与新初态说成完整决策状态完全相同。
- 评分修正：在 Sandbox 进程内 stderr 重定向 stdout，保留官方 set -x 边界标记与测试结果顺序；官方测试脚本、测试补丁与评分器均不改。旧的分离流验收失败独立留痕，不是模型失败。
- 新增剩余任务有效评分 8/8；完整冻结集有效评分 12/12，成功 5。正式成功率：41.67%。

## 冻结 12 任务

| 任务 | 结果 | 来源 |
|---|---|---|
| django__django-14559 | 失败 | 原002有效结果，不重跑 |
| django__django-16642 | 失败 | 原002有效结果，不重跑 |
| sympy__sympy-12481 | 成功 | 原002有效结果，不重跑 |
| sympy__sympy-23950 | 成功 | 原002有效结果，不重跑 |
| matplotlib__matplotlib-25122 | 成功 | scored |
| matplotlib__matplotlib-14623 | 失败 | scored |
| scikit-learn__scikit-learn-26194 | 失败 | scored |
| scikit-learn__scikit-learn-14894 | 失败 | scored |
| psf__requests-1724 | 成功 | scored |
| psf__requests-6028 | 失败 | scored |
| pytest-dev__pytest-7324 | 失败 | scored |
| pytest-dev__pytest-6202 | 成功 | scored |

## 定向多 Seed：不作为无偏 Verified 成绩

| SymPy 任务 | 新成功 | 新失败 | 新未评分 | 新组混合回报 | 新组非零 A_E 轨迹 |
|---|---:|---:|---:|---|---:|
| sympy__sympy-12481 | 4 | 3 | 1 | True | 7 |
| sympy__sympy-23950 | 6 | 2 | 0 | True | 8 |

## 局部信用分配

- 新组混合回报任务数 2；加入历史选中成功后的描述性混合组数 2。历史不并入新 on-policy batch 的优势。
- CISPO 轨迹优势按既有代码 R − 同任务新批次均值，每 Episode 只计一次；不按 Token 或访问次数重复加权。非零优势只表示轨迹级区分，不等于局部动作因果价值。
- Git 仓库投影重复：{'groups': 124, 'repeat_groups': 107, 'repeat_decisions': 934, 'repeat_decision_fraction': 0.982124079915878, 'cross_rollout_groups': 5, 'different_action_groups': 5, 'different_action_and_return_groups': 3}。
- Agent 可见完整消息/预算/策略上下文重复：{'groups': 938, 'repeat_groups': 2, 'repeat_decisions': 15, 'repeat_decision_fraction': 0.015772870662460567, 'cross_rollout_groups': 2, 'different_action_groups': 2, 'different_action_and_return_groups': 2}。
- 包括采样 RNG 的完整决策指纹重复：{'groups': 951, 'repeat_groups': 0, 'repeat_decisions': 0, 'repeat_decision_fraction': 0.0, 'cross_rollout_groups': 0, 'different_action_groups': 0, 'different_action_and_return_groups': 0}。
- 容易误合并的仓库投影组 107；文件名/命令文本或仓库未改不能证明 Agent 状态相同。
- GiGPO 仓库投影经验诊断：{'decisions': 951, 'nonzero': 255, 'nonzero_fraction': 0.26813880126182965, 'scope': 'observational projection diagnostic only; not certified full-state local action value or controlled supervision'}。非初态投影诊断：{'decisions': 928, 'nonzero': 240, 'nonzero_fraction': 0.25862068965517243, 'scope': 'observational projection diagnostic only; not certified full-state local action value or controlled supervision'}。这些不认证整个 OS/进程状态等价，不冒充严格局部监督。
- 严格完整环境状态等价尚未认证，严格局部非零比例为 null（未认证分母），不是用未知写成零。RTMC 已执行的受控状态—动作分支为 0。
- 受控 Continuation 候选 0 组；详见 continuation-candidates.json。最多 2 状态×2真实动作×2配对后缀 Seed 的未来计划，本轮不执行。
- 下一步：优先最小 LoRA/CISPO 概率重算、单步更新与恢复验收；新轨迹级优势非零，但 GiGPO/RTMC 局部对照仍需后续受控 Continuation。不预设 Critic 有效，不执行 RL/SFT/GiGPO/RTMC/Critic 训练。

## 资源、费用与归档

- 原始模型请求 964；输入/生成 Token 11,296,830/139,356；含排队、Bash 与 Checkpoint 间隔的窗口吞吐 79.29434542898785 Token/s；显存采样峰值 44736.0 MiB。
- GPU 官方开关机窗口 2085 秒，按报价估算 ¥2.2008；已记录 Sandbox 10127.91 秒，Pro 参考估算 ¥1.0128。模板/镜像、Sandbox 与中转实付账单不可见的部分保留 unknown，不冒充实付。
- 含既有 ¥100 中转/未知准备金的前期记账 ¥112.6416；本阶段最高资源及其他预留后累计 ¥179.2416/¥200。
- GPU Stopped 确认：True；GPU 最多启动一次，不自动重启；Sandbox 清理结果见 sandbox-cleanup.json。
- 证据：runs/mini-coder-verified-aliyun-003/rollouts/（完整消息、原 Token/Logprob、Bash、反馈、真实 Checkpoint、终局 Patch 和独立 Verifier）；checkpoint-canary/、quota-canary/ 与 admission/ 保存真实无 GPU 验收。
- 原始载荷包与逐成员 SHA/gzip 校验：local-evidence-verification.json；GPU 回传校验：gpu-export-verification.json（若未启动 GPU 则不应存在）。
- 本报告、experiment-results.json、credit-diagnostics.json 为汇总，未评分不计模型失败。
