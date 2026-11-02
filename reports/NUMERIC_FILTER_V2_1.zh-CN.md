# v2.1 数值异常隔离协议修改

2026-10-26，基于 `f7e4ac9`。本次仅修改训练计算中的数值异常处理。
协议登记：`actor/ab_v21_protocol.json`，schema `tc-cispo-gigpo-ab-v2.1`。
原 v1/v2 原始轨迹、冻结、日志、奖励及失败结论不变；历史数据只读用于本地验证。

## 规则

- `abs(rescored_logprob - sampled_old_logprob) > .1` 只标记异常。
  不改写 old 概率，不替换原奖励，不改变原始 generated-token mask。
- 对 behavior-eval 和实际可导 current-train 路径分别审计；取异常位置并集，按生成 Token 去重。
  审计输出独立 `training_masks`。更新时再次检查实际可导路径和优势的 finite 性。
- 少量 finite / NaN / Inf 异常先在 CISPO 取值、IS 权重和 Loss 计算之前按 Token 选择剔除。
  记录对齐、完整性或输出 shape 损坏时排除整个决策。
- **异常比例超过 2%：只记录并标记 concentration_review，输出逐决策分布供检查，无自动停止。**
- **异常比例达到 20%：更新前暂停并保存报告。** 分母为当前训练批全部生成 Token，
  分子为多路径并集及完整决策排除造成的实际训练 Token 剔除量；不是 decision-path 条数。
  该工程比例规则也适用于小批次；例如仅一个 Token 的批次坏一个即 100%。
- 即使输出 finite，某决策 backward 仍可能产生非有限梯度。用独立 `autograd.grad`
  检查该决策，整决策剔除后再累加，不让其污染已接受的梯度。
- 无法隔离的模型/计算故障、错误 policy/base 身份、累加梯度或梯度范数无效时暂停；
  不对任意有限的单点误差设置新的全局停止规则。

## 梯度与归一化

每个决策只对有效位置构造 CISPO Loss，先累加有效 Token 的 Loss 和梯度之和，
再按整个批最终有效 Token 数统一归一化，随后检查、裁剪梯度并执行一次 optimizer.step。
这避免后续决策被剔除时分母已经过期，也避免按决策均值偏置变长动作。
零优势的有效 Token 仍计入分母；全零梯度不执行 AdamW，避免动量/weight decay 制造更新。

有限概率异常不会改变 GiGPO/episode 优势估计的奖励或分组。只有无法读取的结构损坏决策
从优势估计输入隔离，保留其原始记录与明确排除记录。

审计/更新记录包含总 Token、异常 Token、占比、过滤前后有效 Token、排除决策数、
有排除决策的 Episode 数、完全排除 Episode 数、受影响 Episode 数、路径/位置和逐决策集中情况，
以及有效 Loss、梯度范数/finite 状态和实际 optimizer.step。
训练阶段暂停信息写 `numeric-update-pause.json`；入场审计先保存证据再暂停。

## 原停止位置与新入口

- `actor/ab_v2_audit.py:probability_audit`：原先任何路径最大误差超过 `.1` 都抛错，
  经 `ab_train.calibrate/train_round` 传播到 `ab_v2_run`。现在 v2.1 分派到 `numeric_filter.py`。
- `actor/smoke.py:parity`：v1 的旧 teacher-force 单点门槛。
- `actor/ab_v2_numerics.py:diagnose`：旧定点诊断的 cached-replay/train-eval 单点门槛。
  新 `--filter-v21` 分支使用相同过滤规则，不继承旧单点门槛，也不跑未过滤的旧 unit backward。
- `actor/train_step.py:update`：原先总有效数来自原 mask，但 Loss 使用全 1 Token mask。
  v2.1 经 `numeric_rule` 分派到 `filtered_update`，实际使用独立过滤 mask。

旧入口仅用于保留历史协议语义；v2.1 不走旧的单点准入分支。
下一次部署必须重新冻结当前代码与新协议，独立产物根目录建议
`training/artifacts/ab-v2.1/`、freeze 目录 `training/artifacts/ab-v2.1-linux-freeze/`。

```sh
# 未来 Linux 冻结入口；使用原未变的隔离/held-out 证据
python -B -m actor.ab_prepare --linux \
  --protocol actor/ab_v21_protocol.json \
  --reuse-freeze <restored-v2-linux-freeze>/freeze.json \
  --output training/artifacts/ab-v2.1-linux-freeze

python -u -B -m actor.ab_v2_run \
  --protocol actor/ab_v21_protocol.json \
  --freeze training/artifacts/ab-v2.1-linux-freeze/freeze.json \
  --model-path <verified-7B-model> \
  --numeric-inputs training/artifacts/ab-v2-numeric-inputs \
  --runs training/artifacts/ab-v2.1 --hourly-cost <actual-price>
```

新 freeze 绑定新代码/协议；旧 v2 common/cursor 因 freeze 身份不同不能续接。
从新 raw-common 开始；以后仅在同一 v2.1 freeze 下已消费批次的 checkpoint 边界恢复。
本次是协议修改登记，未生成 GPU-ready freeze、未采样，也未声称校准通过。

## 本地验证与历史证据

针对性测试：`actor/numeric_filter_tests.py`。机器可读结果：
[`numeric-filter-v2.1-tests.json`](numeric-filter-v2.1-tests.json)。
本次 9 项针对性检查通过；`python -B -m unittest actor.tests actor.gigpo_tests actor.ab_v2_tests`
的 24 项已有 Actor/CISPO/GiGPO/旧 v2 调度回归通过。

真实历史归档 `training/artifacts/project2-7b-ab-v2-001.tar.gz`，SHA256
`e666609dbbbc45856cda1b38b1a678a0b185d89ebf77d1bea119bdfc28de4710`。
测试从 tar 直接只读加载：

1. `ab-v2-numeric-inputs/steps.jsonl` 的 v1 原始两个决策，以及
   `ab-v2/numerics/attempt-000/result.json` 保存的完整 train_logprobs。
   e008/1、e021/3 分别精确识别一个异常，最大差约 `.10131907`、`.13054466`；
   选中正常位置梯度非零，剔除位置梯度严格为零。
2. `ab-v2/calibration/attempt-000/calibration/probability-audit.json` 的 v2 真实最差记录：
   e005/6/296 `+.1224806309`、e008/7/421 `-.1089997292`、e019/4/167 `-.1678702831`。
   两条路径去重后为三个已知异常位置。将真实差值用于显式 CPU fixture，验证识别/过滤/梯度。
   原审计未保存完整重评分向量，**不能精确重建整批异常 Token 数；三个只是已知下界**。
   没有把其余历史 Token 伪造成已通过重评分。
3. CPU tiny-Qwen/真实 PEFT/AdamW fixture 验证 1%、2%、3% 异常可更新，
   正常参数梯度/Loss 等于独立 masked-CISPO 参考；训练 round 接通实际 mask；
   20% 暂停且 optimizer 不执行；NaN/Inf、结构损坏、shape 错误、系统性前向错误和
   finite forward / nonfinite backward 的决策隔离均覆盖。

所有历史原数据只读；没有重新运行 32 条校准。CPU fixture 不是 7B GPU 性能或学习收益证据。

## 下一次 GPU 的必要事项

1. 在固定 7B BF16/CUDA 实际路径做短程固定 Token 检查：验证新 mask、独立决策 backward、
   checkpointing 下实际梯度 finite、归一化和一次合法 optimizer 边界；同时量测内存。
   不要求重新把每个 Token 的误差压回 `.1` 内。
2. v2.1 当前仍沿用原四任务、奖励、工具、预算、全部校准条件。
   旧校准混合回报任务 `1 < 2`，预算耗尽率 `93.75% > 25%` 是**独立未解决阻塞**。
   数值过滤完成不等于任务校准通过；在另行明确实验设计决定之前，不能自动放行正式 A/B。
3. 真正启动新实验时需要新 freeze、新 raw-common、新产物目录及既定新鲜校准；
   本次不花 GPU 重跑校准，不审查 EDIT、不调整任务、不修改任何旧结论。
