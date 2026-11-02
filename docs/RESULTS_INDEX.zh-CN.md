# 实验与报告导航

## 当前求职作品主线

| 模块 / 验证层级 | 主要证据 | 结论 |
|---|---|---|
| RL004：真实模型训练与评估 | [正式报告](../reports/mini-coder-agentic-rl-004/OFFLINE_ANALYSIS.zh-CN.md)、[协议](../reports/mini-coder-agentic-rl-004/protocol.json)、[曲线](../reports/mini-coder-agentic-rl-004/offline-training-curves.csv)、[配对评估](../reports/mini-coder-agentic-rl-004/offline-paired-evaluation.json) | A/B 各四轮、各三次有效更新；最终共同有效十任务 1 vs. 2，算法优势未确证 |
| Wash：真实数据离线评价/筛选 | [报告](../reports/trajectory-wash/REPORT.zh-CN.md)、[案例](../reports/trajectory-wash/CASES.zh-CN.md)、[对照 JSON](../reports/trajectory-wash/benchmark-v1.1/comparison.json) | 1,111 条；同 352 条预算保留 26 vs. 5 组历史对照，不是模型增益 |
| Test-in-Loop：真实本地机制验收 | [报告](../reports/test-in-loop/REPORT.zh-CN.md)、[13 场景汇总](../reports/test-in-loop/acceptance-v3/summary.json)、[配置](../reports/test-in-loop/config.example.json) | 真实 Shell/测试/恢复，确定性 Actor；不等于 4B 模型效果实验 |
| RTMC：真实轨迹离线分析 | [报告](../reports/rtmc-offline/REPORT.zh-CN.md)、[案例](../reports/rtmc-offline/CASES.zh-CN.md)、[覆盖](../reports/rtmc-offline/run-v3/coverage.json)、[对照](../reports/rtmc-offline/run-v3/comparison.json) | 141 条 / 5,599 决策；未接入训练，新增严格中间态信用支持为 0 |
| 受控 Continuation：准备与本地恢复机制 | [报告](../reports/controlled-continuation/REPORT.zh-CN.md)、[说明](../reports/controlled-continuation/README.zh-CN.md) | 4 分支本地恢复链已验收；正式模型续跑 0 条，无 C 组训练 |
| 求职指标整合：离线统计 | [工程指标](../reports/portfolio-offline-20261031/ENGINEERING_METRICS.zh-CN.md)、[质量分析](../reports/portfolio-offline-20261031/TRAJECTORY_QUALITY.zh-CN.md) | 复用既有实验，跨项目重叠数据不合并成独立样本 |

`reports/test-in-loop-real-4b/` 是未来对照的冻结配置和公开测试准备，没有对应已完成模型效果结果。

## 历史研究保留

- [Continuation 采集与偏好对照](../COUNTERFACTUAL_002_REPORT.md)：126 条完成，历史有效快照 855 条、82 组后缀对照。
- [Actor/CISPO 初始工程验收](../reports/ACTOR_CISPO_001.zh-CN.md)、[GPU 阶段](../reports/ACTOR_CISPO_GPU_001.zh-CN.md)：早期机制与数值工作。
- [历史 7B A/B](../reports/7B_AB_002.zh-CN.md)、[v2](../reports/7B_AB_V2_001.zh-CN.md)：协议、数值问题与阶段判断。
- [Local-v3.1 收尾](../reports/LOCAL_V3_1_STAGE_CLOSEOUT.zh-CN.md)、[Critic 阶段判断](../reports/FINAL_ACTION_VALUE_DECISION_003.zh-CN.md)：保留不确定/负面结果。
- [Failure-Aware Recovery](../reports/FAILURE_AWARE_RECOVERY_V2_001.zh-CN.md)、[Failure-Aware SFT 后续](../reports/FAILURE_AWARE_SFT_V2_005.zh-CN.md)：原研究分支的恢复与训练记录。

所有报告按原阶段口径阅读，不能将某阶段的“未执行”套到后续已完成实验，也不能把后续工程验收倒算为早期算法收益。原始大数据和归档的发布范围见[说明](RELEASE_SCOPE.zh-CN.md)。
