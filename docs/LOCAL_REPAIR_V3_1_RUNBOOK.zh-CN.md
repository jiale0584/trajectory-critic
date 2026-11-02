# local-v3.1：直接探索性配对训练

实验：`tc-cispo-gigpo-local-v3.1-001`。这是在已有单修复族奖励差异和真实 GPU 数值证据基础上，直接开展训练的独立版本。原 v3 数据、冻结和未准入结论保留。

## 固定计划

- 原 Qwen2.5-Coder-7B-Instruct revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`，完整 raw common，A/B 独立 LoRA、AdamW 与训练状态。
- 原 v2.3 完整函数 EDIT、4 个 boltons train 合同、3 个 more-itertools dev 视角；toolz test 采样数 **0**。
- 每臂 **2 轮**，每轮 4×6=24 条新鲜 train；合计 **96 train + 48 dev**。dev0/dev2 各每臂12条。
- 每条 **16 决策、1024 单动作 Token、8192 累计生成 Token**；Episode 墙钟预算1800秒，在决策边界检查，保留私测终局评分。两臂统一。
- context 首选 **8192**；只在真实 CUDA OOM 时按预声明的 **7168→6144→5120** 降级；首个通过即冻结。最大单动作仍为1024，累计生成仍为8192；context 达限正常终止单条并评分。训练开始后不再调预算。
- 不采新的16条校准，不读取旧 `ready_for_paired_short`，不要求两修复族、不要求每任务/每轮非零优势、不要求非初态 GiGPO、不要求 B 优于 A 或成功率改善。
- 解析/工具错误、预算耗尽、重复失败、全失败任务均诊断记录。零优势不执行参数更新，消费该轮并前进。原 v2.1 异常隔离保留，`.1` 为异常标记而非单点全局停止；不可隔离的损坏/梯度或不可恢复GPU故障留证处理。

## Mac 当前状态

6项针对性CPU检查、4项相关数值过滤回归已通过；代码及证据绑定在 `reports/local-v3.1-001/definition.json`。这里只冻结候选预算与选择规则，**未声称8192已在GPU通过**。原 v3 Linux freeze 已独立保存到该目录，可直接复用其9合同与隔离证据，无需重跑验收或合同评分。

查看计划（无需模型/GPU）：

```sh
.venv-prep/bin/python -B -m actor.local_v31 plan
```

## 原 RTX4090 实例可用后：一次启动

在原实例 `/workspace/trajectory-critic` 项目根目录部署本次提交后执行。复用已有Python、模型和Runtime，不创建实例。先用 `git status --short` 确认远端工作树，再按正常 Git 流程 fast-forward 到本次提交。

```sh
export PYTHON=/workspace/p2-v2-venv/bin/python
export MODEL_PATH=/workspace/models/Qwen2.5-Coder-7B-Instruct
export TC_REPO_SANDBOX=chroot_seccomp
export TC_JAIL_RUNTIME=/workspace/p2-v2-jail
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

"$PYTHON" -B -m actor.local_v31 launch \
  --model-path "$MODEL_PATH" \
  --hourly-cost 2.15 \
  --output training/artifacts/local-v3.1-001-paired
```

`2.15`按运行时实际报价填写。`launch` 使用远端 `start_new_session=True`、stdin DEVNULL、持久文件日志；返回PID/命令及独立launch凭证后即可断开Mac SSH。不存在SSH常驻依赖。输出目录必须新建；不覆盖失败目录或自动重放。

自动顺序：

1. **显存可行性**：独立子进程加载可丢弃 raw Actor，使用现有完整 context 的 log_probs/gradient checkpoint/chunked head，1024动作位置，实际 `autograd.grad` Backward 和两次 AdamW step；第二次覆盖常驻Adam状态、已有梯度缓冲及更新前参数副本。无任务采样、无奖励，合成step不计入研究更新，整个Actor丢弃。只有OOM尝试下一候选；其他完整性异常保留失败证据。
2. **一次性冻结**：写 `effective-protocol.json`、`freeze.json`、`budget-freeze.json`，绑定选中的context、探针hash、原隔离Runtime与现有合同证据。两臂使用同一冻结。
3. **common**：原 `actor.ab_train init` 创建raw common，核对身份等于历史raw Actor `c98d0aa9…c3f0ecb`，空优化器。
4. **A**：原训练器完成dev0、两轮train、dev2。
5. **B**：独立恢复同一common，完成相同计划；不根据A的回报、更新数或开发分数决定是否开始B。
6. 写两臂结果、会话退出凭证和逐文件SHA256 manifest。无扩展、无toolz test。

查看 `training/artifacts/local-v3.1-001-paired.driver.log`、目录内 `memory-*.log`、`A.log`、`B.log` 和 `session-exit.json`。需要中断恢复时，只用既有 `actor.ab_train train --resume-from`，明确核对arm/seed/freeze/common/已消费cursor；存在后续未消费采样时不另开目录补采。恢复后汇总应明确保留不同尝试目录，不能伪装原完整单次运行。

## 研究输出与解释

- `A|B/round-00*/result.json`：是否真的step、LoRA变化L2、梯度范数、有效Token、回报计数、数值剔除、更新前后策略身份。四个实际训练批次全部报告，不把合成step或gradient-only算学习。
- `rollout-diagnostics.json`：各任务奖励、parse/工具/预算/重复失败率、真实读改测及成功工具链。
- `gigpo-audit.json`：A_E、A_S、combined、初态/重访/非初态匹配和非零信号。
- B每轮 `gradient-A-counterfactual.pt` / `gradient-B-actual.pt` / `gradient-comparison.json`：同一B策略、同一新鲜批次、同一准入mask，先仅计算A_E梯度且验证Actor/optimizer不变，再观测实际combined更新前梯度。按任务与first_action/initial_environment_revisit/noninitial_environment保存贡献，按最终有效Token归一化。若实际隔离mask不一致，明确标记不可归因；不因此中断后续训练。
- 梯度对照不是两条不同策略训练曲线的梯度相减，也不是额外A臂训练；实际B每轮至多一次step。既有CISPO/GiGPO数学和v2.1过滤不改。
- `dev-000|002/metrics.json` 与 `results.json`：训练/开发变化、连续更新与跳过情况。全部零更新也应完整报告，不把完成计算视为学到技能。

GPU完成后的中文研究报告应回答：连续非零参数更新是否出现；GiGPO实测梯度差来自何种状态；train/dev是否随更新改变；是否值得扩大当前分布。即使B较差也交付两轮全部结果，探索性结论与未来正式研究区分。

## 归档、回Mac核验、报告提交与止费

运行退出后先核对 `session-exit.json`、`results.json` 和96/48条计数，再在远端执行：

```sh
"$PYTHON" -B -m actor.local_v31 verify \
  --run-dir training/artifacts/local-v3.1-001-paired \
  --output training/artifacts/local-v3.1-001-remote-verification.json

git bundle create training/artifacts/local-v3.1-001-source.bundle HEAD
tar -czf training/artifacts/project2-local-v3.1-gpu-001.tar.gz \
  actor reports/local-v3.1-001 reports/local-v31-cpu-tests.json \
  reports/local-v3-gpu-001/calibration-raw-actor.json \
  training/artifacts/local-v3.1-001-source.bundle \
  training/artifacts/local-v3.1-001-paired \
  training/artifacts/local-v3.1-001-paired.launch.json \
  training/artifacts/local-v3.1-001-paired.driver.log \
  training/artifacts/local-v3.1-001-remote-verification.json
sha256sum training/artifacts/project2-local-v3.1-gpu-001.tar.gz
gzip -t training/artifacts/project2-local-v3.1-gpu-001.tar.gz
```

通过原SSH/SCP链路把归档及远端SHA回传Mac；解包到新的export目录，Mac使用 `shasum -a 256`核对整体hash、`gzip -t`核验CRC，再运行：

```sh
.venv-prep/bin/python -B -m actor.local_v31 verify \
  --run-dir training/artifacts/local-v3.1-gpu-001-export/training/artifacts/local-v3.1-001-paired \
  --output reports/local-v3.1-001/local-archive-verification.json
```

该命令逐文件复核原manifest，并从每轮/开发指标重新核对最终汇总；不加载GPU或重新评分。模型公共权重不重复回传，其固定分片身份与原已归档Runtime可重建。归档包含全部steps、原响应/Token/logprob、终局奖励、anchors/blobs、mask/优势、梯度、每轮LoRA/Optimizer/RNG/checkpoint、预算冻结及日志。

本地归档确认后提交真实研究报告和hash凭证，再对原实例执行平台关机并刷新确认Stopped/计算费0；记录官方账单。GPU故障时也先归档已有失败证据。Mac当前阶段没有启动实例，不把准备状态记成实验已完成。
