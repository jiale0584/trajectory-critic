# A/B v2：下一次GPU同会话执行与恢复

配套[冻结协议](PROJECT2_7B_AB_V2_PROTOCOL.zh-CN.md)。以下在项目根目录执行；本轮没有租机或运行GPU阶段。

**执行状态补记（2026-10-26）**：`93de390`已在新4090上执行至完整32条校准，数值max`.16787028>.1`且分布条件独立失败，已归档核验/关机。[实测报告](../reports/7B_AB_V2_001.zh-CN.md)。以下保留原冻结运行说明；本次失败校准不能用`--resume`重采或绕过进入训练，后续修改须另开版本。

## 1. 本地已备好的输入与部署内容

- 当前Git提交：完整v2源码、协议、任务、独立public/private、`reports/7b-ab-v2/definition-freeze.json`及`prior-linux-freeze.json`。正常Git bundle/clone部署即可，不再新增安装/服务框架。
- `training/artifacts/ab-v2-numeric-inputs/`：两条原始step（e008/1、e021/3）、原始common checkpoint及其Tokenizer/空Optimizer/RNG/manifest、inputs身份。它是必要数值诊断输入，不用于训练。
- 源码cache复用 `ab-source-boltons`、`multifile-source-boltons`、`multifile-source-more-itertools`、`ab-source-toolz`，各固定revision已在任务manifest中；基础7B权重复用已有固定revision缓存。候选只接缺陷checkout，不能挂载这些cache或私有harness。
- 复用既有合格chroot/seccomp runtime及锁定Python依赖（`actor/requirements-gpu.txt`）。无需再执行模型加载能力、隔离probe、Checkpoint/tiny训练等验收脚本。若新宿主不能复用原runtime身份，应明确环境问题，不声称原证据覆盖一个不同runtime。

若小输入目录遗失，可在Mac从完整归档重新生成（输出必须新目录）：

```sh
.venv-prep/bin/python -B -m actor.ab_v2_numerics prepare \
  --archive training/artifacts/project2-7b-ab-002.tar.gz \
  --output training/artifacts/ab-v2-numeric-inputs-restored
```

无需传基础权重至Mac。输入包及本地检查身份见 `reports/7b-ab-v2/local-checks.json`。

## 2. Linux绑定新合同与已验证runtime（CPU工作）

在已经可用的GPU环境中，设置已有路径/实际报价，勿沿用示例假路径：

```sh
export MODEL_PATH=/workspace/models/Qwen2.5-Coder-7B-Instruct
export TC_REPO_SANDBOX=chroot_seccomp
export TC_JAIL_RUNTIME=/workspace/trajectory-critic/training/artifacts/chroot-runtime
export HOURLY_COST=2.15   # 替换成实际CNY/小时报价
export PYTHON=python
export TOKENIZERS_PARALLELISM=false

"$PYTHON" -B -m actor.ab_prepare \
  --protocol actor/ab_v2_protocol.json --linux \
  --reuse-freeze reports/7b-ab-v2/prior-linux-freeze.json \
  --output training/artifacts/ab-v2-linux-freeze
```

这一步验证部署与Mac定义freeze相同，复用原隔离probe和runtime hash及未改动dev/test合同评分，仅对四个新train合同执行Linux bug/reference评分。**不是再跑模型/隔离/基础训练验收。** 如runtime字节不同会拒绝复用，不会无隔离降级。

## 3. 一条命令顺序推进数值→校准→真实训练→扩展→测试

先可只查看计划，无模型加载或输出目录写入：

```sh
"$PYTHON" -B -m actor.ab_v2_run \
  --freeze training/artifacts/ab-v2-linux-freeze/freeze.json \
  --model-path "$MODEL_PATH" \
  --numeric-inputs training/artifacts/ab-v2-numeric-inputs \
  --runs training/artifacts/ab-v2 --hourly-cost "$HOURLY_COST" --dry-run
```

正式执行（交给现有脱离SSH的进程管理方式；例如）：

```sh
mkdir -p training/artifacts/ab-v2-logs
nohup "$PYTHON" -u -B -m actor.ab_v2_run \
  --freeze training/artifacts/ab-v2-linux-freeze/freeze.json \
  --model-path "$MODEL_PATH" \
  --numeric-inputs training/artifacts/ab-v2-numeric-inputs \
  --runs training/artifacts/ab-v2 --hourly-cost "$HOURLY_COST" \
  > training/artifacts/ab-v2-logs/session.log 2>&1 &
```

runner不会租机/关机，也没有首次更新后停止条件。首配对2轮满足有效更新与费用门槛就**自动**继续到3seed×2臂×8轮，最后独立测试和汇总。各阶段目录下 `completed.json` 是带hash的完成凭证；首两轮属于正式数据。

输出包括 `numerics/attempt-000/result.json`、`calibration/attempt-000/calibration/metrics.json`、各seed/arm first和final的逐轮文件、`continuation-gate/decision.json`，最终 `final-paired-report.json` 包含训练与dev曲线、最终test配对差值。

单独调试必要数值入口（runner已包含，正常不重复执行）：

```sh
"$PYTHON" -B -m actor.ab_v2_numerics check \
  --inputs training/artifacts/ab-v2-numeric-inputs \
  --model-path "$MODEL_PATH" --output training/artifacts/ab-v2-numeric-diagnostic.json
```

它保留全部固定step评分、head chunk对照及unit诊断优势的LoRA梯度敏感性，不采样、不改old、不更新。旧`.13`不是本阶段追认准入的条件；新鲜校准/正式批次仍必须通过原`.1`及新增可导路径审计。

## 4. 恢复入口

计划性阶段边界/外部中断后，保留同一目录、报价、模型与freeze，向第3节runner命令追加 **`--resume`**。已完成stage hash一致则跳过，不再采32条，也不会重复消费完成的轮或dev。

若一个train stage在**已消费边界**中断且尚无后续批次采样，可显式追加：

```sh
"$PYTHON" -B -m actor.ab_v2_run \
  --freeze training/artifacts/ab-v2-linux-freeze/freeze.json \
  --model-path "$MODEL_PATH" --numeric-inputs training/artifacts/ab-v2-numeric-inputs \
  --runs training/artifacts/ab-v2 --hourly-cost "$HOURLY_COST" --resume \
  --resume-boundary 20261101-A-final=training/artifacts/ab-v2/20261101-A-final/attempt-000/round-003/checkpoint
```

示例从已消费第4轮续第5轮，不重放前4轮；跨arm/seed/common/freeze、非consumed边界或已有未消费采样均拒绝。新的attempt保留原证据，汇总按实际已消费轮收集。不要把这个入口用来重采数值失败批次。

原始单臂恢复入口也保留（需全新output）：

```sh
"$PYTHON" -B -m actor.ab_train train \
  --freeze training/artifacts/ab-v2-linux-freeze/freeze.json --model-path "$MODEL_PATH" \
  --common training/artifacts/ab-v2/20261101-common/attempt-000/checkpoint \
  --arm A --seed 20261101 --until-round 8 \
  --resume-from training/artifacts/ab-v2/20261101-A-final/attempt-000/round-003/checkpoint \
  --output training/artifacts/ab-v2-manual-resume --hourly-cost "$HOURLY_COST"
```

手动旁路目录不自动归入runner的完成凭证；常规续跑使用runner的显式边界参数，保持自动汇总完整。

## 5. 哪些情况下停止，哪些不停止

- 停止：数值非finite/准入失败、null基础设施异常、OOM/子进程失败、32条校准明显协议/分布阻塞、首配对任一臂无有效更新、超冻结成本预测/阶段累计预算。保留pending/失败，不能改seed/加采至通过。
- **不因缺少非初态分叉、B没有赢A、完成一项验收或完成一次更新就停止。** 这些都是要完整报告的研究观察。
- 若32条校准促成任务/工具/数值/预算变化，另开v2.1并重新冻结，原校准只作开发数据。若同次租机能完成必要修订与独立新协议验证，可以继续，但不能混合版本曲线或临时改门槛。
- 完成/真正阻塞后沿用现有归档、逐文件hash核对、平台止费流程；本轮不再扩展部署基础设施。
