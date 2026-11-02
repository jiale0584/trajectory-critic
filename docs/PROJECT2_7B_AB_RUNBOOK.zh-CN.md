# 7B A/B v1 Linux/4090 执行命令

本轮只在Mac准备了代码。以下命令在**已由用户开好的** Linux 4090 上、项目根目录执行；脚本不调用租赁API。
先阅读[冻结协议](PROJECT2_7B_AB_PROTOCOL.zh-CN.md)。源码提交须固定到本轮commit，工作区源码干净；本地JSON证据与Linux freeze不同是预期，不能传Mac freeze启动CUDA。

## 1. 一次性部署（已有正确环境可复用）

```bash
python3 -m venv .venv-ab
source .venv-ab/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r actor/requirements-gpu.txt
```

**新实例先检查真实 CUDA 可用性，再下载模型。** 2026-10-26 的实例
`gpu-instance-654f1120` 曾能被 `nvidia-smi` 枚举，但处于 `GPU requires reset`，
锁定栈及原镜像均 `cuInit=100`，无法训练。当前提交附有只读探针（不修改冻结的Actor/任务/协议）：

```bash
python -m training.cuda_health --expected-hostname <本次新实例ID> \
  --output /workspace/cuda-health-001.json
```

仅枚举成功或 `torch.cuda.device_count()==1` 不算通过；须实际完成一个元素的 CUDA 分配。
若实例报告需要reset，应停止并交平台处理，不能以修改训练栈/预算绕过。

固定模型 revision 已在 `actor/config-7b.json`，已有同revision的模型盘可直接设路径；新机下载：

```bash
export MODEL_PATH=/workspace/models/Qwen2.5-Coder-7B-Instruct
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct \
  --revision c03e6d358207e414f1eca0bb1891e29f1db0e242 --local-dir "$MODEL_PATH"
```

初次检索缺陷源码（先确认 `training/artifacts` 存在；已有cache请直接复用，不覆盖）：

```bash
ls training/artifacts
git clone https://github.com/mahmoud/boltons training/artifacts/ab-source-boltons
git clone https://github.com/mahmoud/boltons training/artifacts/multifile-source-boltons
git clone https://github.com/more-itertools/more-itertools training/artifacts/multifile-source-more-itertools
git clone https://github.com/pytoolz/toolz training/artifacts/ab-source-toolz
```

使用已经提交的 `actor/ab_tasks_frozen.json`，**不要在GPU生成另一份任务manifest**。Git archive 的 revision/fix 必须都可解析；若远程历史改变，传Mac已有cache/bundle，不能换任务。
模型加载自动核对四分片SHA及Tokenizer/config元数据；不要改模型配置去绕过核对。

## 2. 复用已验证隔离后端，冻结合同

与上次相同的禁namespace容器用已有 chroot+seccomp（需要root、libseccomp2）；新runtime不能覆盖旧目录：

```bash
export TC_REPO_SANDBOX=chroot_seccomp
export TC_JAIL_RUNTIME=/workspace/tc-ab-jail-v1
python -m actor.chroot_seccomp --prepare "$TC_JAIL_RUNTIME"
python -m actor.ab_prepare --linux --output training/artifacts/ab-linux-freeze-001
```

`ab_prepare` 是必要的部署合同检查：无Actor加载，无GPU采样；检查隔离探针及11任务的bug/ref二元评分，绑定实际运行时代码hash。
若bubblewrap在目标宿主确实可用，可在**冻结前**选择它并对所有arm一致；同次实验不得切后端。
这里不重新做此前完成的GPU梯度链路验收、16K压力测试或7B历史实验。

## 3. 全计划直接执行

填实际报价（示例2.15仅作历史参考，不是当前报价）：

```bash
export HOURLY_COST=2.15
export PYTHON=python
export FREEZE=training/artifacts/ab-linux-freeze-001/freeze.json
export RUNS=training/artifacts/ab-v1
bash actor/ab_run.sh
```

脚本顺序：各seed创建原始common；两臂各4轮→分别从消费边界恢复到8轮；所有seed训练完才开最终独立测试；聚合配对结果。
运行日志应由终端/作业管理器持久化，`steps.jsonl`、pending、tool证据、checkpoint等由Python逐项写入，输出目录拒绝覆盖。
v1没有按成功率自动停止或加采。计划级暂停可用以下显式命令，不以“首次成功optimizer step”结束。

## 4. 分阶段命令（第一个seed示例）

```bash
python -m actor.ab_train init --freeze "$FREEZE" --model-path "$MODEL_PATH" \
  --seed 20261026 --output training/artifacts/ab-v1/20261026-common --hourly-cost "$HOURLY_COST"

python -m actor.ab_train train --freeze "$FREEZE" --model-path "$MODEL_PATH" \
  --seed 20261026 --arm A --common training/artifacts/ab-v1/20261026-common/checkpoint \
  --until-round 4 --output training/artifacts/ab-v1/20261026-A-first --hourly-cost "$HOURLY_COST"
python -m actor.ab_train train --freeze "$FREEZE" --model-path "$MODEL_PATH" \
  --seed 20261026 --arm B --common training/artifacts/ab-v1/20261026-common/checkpoint \
  --until-round 4 --output training/artifacts/ab-v1/20261026-B-first --hourly-cost "$HOURLY_COST"

python -m actor.ab_train train --freeze "$FREEZE" --model-path "$MODEL_PATH" \
  --seed 20261026 --arm A --common training/artifacts/ab-v1/20261026-common/checkpoint \
  --resume-from training/artifacts/ab-v1/20261026-A-first/round-003/checkpoint \
  --until-round 8 --output training/artifacts/ab-v1/20261026-A-final --hourly-cost "$HOURLY_COST"
python -m actor.ab_train train --freeze "$FREEZE" --model-path "$MODEL_PATH" \
  --seed 20261026 --arm B --common training/artifacts/ab-v1/20261026-common/checkpoint \
  --resume-from training/artifacts/ab-v1/20261026-B-first/round-003/checkpoint \
  --until-round 8 --output training/artifacts/ab-v1/20261026-B-final --hourly-cost "$HOURLY_COST"
```

第二seed20261027按B→A，第三20261028按A→B，见脚本。独立test命令（全部训练完成后）：

```bash
python -m actor.ab_train test --freeze "$FREEZE" --model-path "$MODEL_PATH" \
  --seed 20261026 --arm A --common training/artifacts/ab-v1/20261026-common/checkpoint \
  --resume-from training/artifacts/ab-v1/20261026-A-final/round-007/checkpoint \
  --output training/artifacts/ab-v1/20261026-A-test --hourly-cost "$HOURLY_COST"
```

其余seed/arm按脚本；输出字段macro_pass_at_1及task_pass_at_1，最后：

```bash
python -m actor.ab_report --runs training/artifacts/ab-v1 \
  --output training/artifacts/ab-v1/final-paired-report.json
```

### 中断恢复

只从已完整写入manifest的**最后consumed checkpoint**恢复，明确同seed/arm/common/freeze；`--output`指定新目录。
未完成批次只归档、不得加载pending/steps训练或把其当作完整0奖励。重新采样时原中断轨迹仍计入实际总费用/Token账，正式完整批预算与额外中断开销分别报告，不隐藏失败尝试。
手工恢复路径若不同于脚本默认目录，应将最终聚合输入放入一致的命名布局或显式归档其映射，不覆盖旧证据。
到round8后若仅dev8评估中断，可用 `train --resume-from ...round-007/checkpoint --until-round 8 --output <新目录>` 补评估；不会多训练一轮。

每阶段保存并带回Mac：freeze、源代码commit/hash、完整轨迹及blobs、每轮gigpo-audit/audit/result/resources、所有checkpoints、dev/test指标、stdout及供应商订单。Mac核验hash后再关闭实例，明确实例及保留盘计费。

## 5. Mac本地复核命令

```bash
.venv-prep/bin/python -m unittest actor.ab_tests actor.preparation_tests actor.repo_tests actor.gigpo_scope_tests
.venv-prep/bin/python -m actor.ab_prepare --output training/artifacts/ab-mac-preflight-new
.venv-prep/bin/python -m actor.ab_local_verify \
  --preflight training/artifacts/ab-mac-preflight-new --output reports/7b-ab-local-verification-new.json
```

Mac freeze只能证明本地合同可执行，不能冒充Linux/GPU测量。

## 6. 正式概率准入失败的证据入口

2026-10-26健康实例上的正式尝试见[7B A/B 002](../reports/7B_AB_002.zh-CN.md)。
首批24条已采完，max logprob error=.13054466超过冻结.1，发生在update之前。
即使其优势全0，也没有已消费训练轮；不能据此把next_round推进为1。

复核固定Token的只读工具为 `training/analysis/ab_probability_audit.py`（使用真实原始checkpoint），
CPU轨迹分析为 `training/analysis/ab_rejected_batch.py`，Mac归档验证为 `training/analysis/verify_ab002_local.py`。
诊断输出不替换历史old logprob，也不自动准入失败batch。修复数值实现或改变任务／协议须另行冻结版本。
