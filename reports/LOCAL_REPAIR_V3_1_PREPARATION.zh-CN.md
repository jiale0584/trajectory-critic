# local-v3.1 探索性配对训练：本地实施完成

2026-10-26。基于 `6f53d93`，按照新的研究执行决策，直接准备A/B各两轮训练。**当前GPU实例关机，真实96条训练/48条开发与GPU长序列可行性仍待原实例可用后执行。** 本报告为实现与CPU验证记录，不是学习结果。

## 已实施

- 独立协议 `actor/local_v31_protocol.json`，直接入口 `actor.local_v31 launch`；没有新校准阶段或旧ready判定，也不继承两混合修复族、单轮非零优势或早期B胜出条件。
- 预算统一调整为16决策/1024动作Token/8192累计生成Token，context首选8192；预先声明只因OOM向7168/6144/5120降级。GPU运行先做无任务采样的可丢弃实际Backward/AdamW显存检查，选定后一次冻结，再创建raw common。
- 原9合同和Linux隔离证据从已核验的v3 freeze原样复用，不重跑合同、Checkpoint、模型或隔离基础设施验收。原Actor模型文件身份核验仍在加载中执行。
- 原CISPO/GiGPO/v2.1数学、二元私有奖励、v2.3 Agent及四boltons任务描述均保留。两臂独立恢复同一raw common，原训练器每臂2轮24条/轮，dev0/dev2各12条；共96/48，toolz test为0。
- 只为v3.1绕过外层Episode SIGALRM收紧：使用现有Rollout决策边界上的Episode预算结束，避免单条预算耗尽引发全会话abort。会话本身保留172800秒操作时限；不按研究质量提前停止。
- B每轮新增同批/同策略的A_E梯度-only对照，实际combined仍只更新一次；观测过滤后逐决策梯度并分状态归因。只在明确支持逐决策捕获的observer上增加回调，既有final-only observer行为保留。CPU精确对照确认观测不改变实际参数更新。
- 远端持久进程、阶段日志、退出凭证、逐文件manifest与Mac只读核验入口已准备。原v3报告、freeze、seed表和失败结论没有修改。

## 最小充分CPU验证

`reports/local-v31-cpu-tests.json`：6项通过，全部不加载7B模型、不连接GPU。

1. 按降序选择首个可Backward预算，仅OOM允许回退，非OOM错误不调参。
2. 配对计划无calibration/test，96/48及16/1024/8192预算一致；全失败仅诊断。
3. 真实tiny CPU LoRA/AdamW：梯度捕获不改变参数更新；三个状态分类的梯度差闭合，逐决策标量线性关系一致。
4. 真实tiny CPU训练：零优势批次不改Actor/optimizer，下一新鲜非零批次仍执行更新。
5. 两臂全部skip、dev下降仍完成汇总，不误写有效更新。
6. GPU子进程模拟下，完整驱动经过memory→common→A→B，没有校准插入，A零更新不阻止B；最终写完整manifest与退出记录。

另外4项相关既有数值回归通过：1/2/3%异常真实Backward与更新、独立masked loss梯度一致、poisoned backward先隔离、train_round使用准入mask。没有重做历史轨迹分析或基础设施验收。

复现命令：

```sh
.venv-prep/bin/python -B -m actor.local_v31_tests --output training/artifacts/local-v31-tests-recheck.json
.venv-prep/bin/python -B -m unittest \
  actor.numeric_filter_tests.FilterTests.test_actual_backward_and_optimizer_boundary \
  actor.numeric_filter_tests.FilterTests.test_normal_parameter_gradients_match_selected_loss \
  actor.numeric_filter_tests.FilterTests.test_poisoned_backward_isolated_before_accumulation \
  actor.numeric_filter_tests.FilterTests.test_training_round_uses_admission_mask
.venv-prep/bin/python -B -m actor.local_v31 plan
```

冻结定义绑定当前代码、配置、任务manifest、原Linux freeze、原raw身份和CPU证据。GPU实际选中的context另存不可覆盖的effective freeze；Mac未声称选定预算已通过GPU。

## 下一执行动作

原实例可用并部署提交后，直接执行[Runbook](../docs/LOCAL_REPAIR_V3_1_RUNBOOK.zh-CN.md)中的单次launch命令。该会话自动完成显存检查、冻结和两臂两轮，不在中间索取成功率准入确认。

真实GPU完成后才填报实际更新次数、梯度归因、train/dev变化和扩大分布价值；归档回Mac核验并提交研究报告后关机止费。当前不编造学习曲线或训练完成声明。
