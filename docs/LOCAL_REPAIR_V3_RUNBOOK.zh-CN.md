# Local repair v3-001：下一次GPU校准与配对短程入口

实验身份：**`tc-cispo-gigpo-local-v3-001`**。任务实现与CPU结果见[交付报告](../reports/LOCAL_REPAIR_V3_001.zh-CN.md)。本版本已冻结，尚未运行GPU。

## 1. 已冻结内容

- `actor/local_v3_tasks_frozen.json`：4个boltons训练合同，旧more-itertools开发3视角及toolz独立测试2合同原样保留。URL后备不在采样表内。
- `actor/local_v3_protocol.json`：每条12决策、768动作Token、4096累计生成、5120 context，温度1/top_p1/top_k0，原Qwen2.5-Coder-7B-Instruct revision不变。
- `reports/local-v3-001/definition-freeze.json`：绑定代码、任务、配置、评分证据、原Runtime证据身份及16条完整调度。
- 现有`tc-repository-actions-v2.3`完整函数EDIT；现有CISPO/GiGPO及v2.1概率隔离实现不变。

CPU可查看计划，不加载模型、不连接云平台：

```sh
.venv-prep/bin/python -B -m actor.local_v3 plan
```

## 2. 未来得到GPU执行授权后：复用部署与Runtime

在部署本次提交的项目根目录执行。下例环境路径来自已有实例，使用前按实际远端路径设置；不包含租机/开机动作。

```sh
export PYTHON=/workspace/p2-v2-venv/bin/python
export MODEL_PATH=/workspace/models/Qwen2.5-Coder-7B-Instruct
export TC_REPO_SANDBOX=chroot_seccomp
export TC_JAIL_RUNTIME=/workspace/p2-v2-jail
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

"$PYTHON" -B -m actor.ab_prepare \
  --protocol actor/local_v3_protocol.json --linux \
  --reuse-freeze reports/7b-ab-v2/prior-linux-freeze.json \
  --output training/artifacts/local-v3-linux-freeze-001
```

这一步只对4个新train合同做Linux bug/reference public/private评分；复用未变的5个held-out评分证据与已验证隔离。没有模型加载、Checkpoint验收、旧32条校准或隔离probe重跑。Runtime身份不同会拒绝复用，不能无隔离降级。

运行时版本仍精确要求torch2.6.0+cu124/CUDA12.4、transformers4.48.3、PEFT0.14.0。保留模型/缓存，不主动下载：Actor加载时原有四分片SHA与元数据Git blob核验仍生效。

## 3. 一次固定16条、新鲜零更新校准

```sh
nohup "$PYTHON" -u -B -m actor.local_v3 calibrate \
  --freeze training/artifacts/local-v3-linux-freeze-001/freeze.json \
  --model-path "$MODEL_PATH" \
  --output training/artifacts/local-v3-001-calibration \
  > training/artifacts/local-v3-001-calibration.log 2>&1 < /dev/null &
```

使用已有脱离SSH方式即可；也可由既有`start_new_session=True`进程管理器调用同一命令。进程stdout逐决策输出，保存完整日志、pending、原steps、anchors/blobs、逐Episode和汇总评分。输出目录必须新建；失败目录不删除重用，不自动重放已完成Episode。

固定顺序：bytes4条→singular4条→split4条→Bits4条。raw初始化seed **20310101**；校准base seed **20310201**。Episode的首步seed为`base+20000000+episode_index*100`，后续决策逐步+1，完整表已在definition中。

同一Actor完整采满16条后，使用这些新鲜Token做：

1. 原v2.1的behavior eval/可导train两路径概率审计、原Mask/异常隔离；保留原logprob和奖励。
2. 现有上下文与GiGPO诊断，分清episode优势、初态重访和非初态局部优势。
3. 首个仍有有效Token的实际决策做一次**单位诊断优势的CISPO backward**，检查有限非零梯度、清空梯度；不创建optimizer、不执行step、不改变raw权重。该单位优势不是任务奖励或训练优势，不把它计为参数学习。

不需要独立租机重做旧固定Token诊断。这里的backward是最小实际数值路径验证，不声称覆盖后续所有长序列训练情况。

## 4. 结果解释与短程衔接

`results.json`保存所有结果，校准普通质量不理想时仍正常完成，不能补采。

- `signal_checks`：完整16条；≥2个独立任务族自然混合回报；≥1条有真实READ/改文件/TEST且所有动作合法、独立私测有明确测试结果的语义失败；至少一条自然成功READ→EDIT→TEST→FINISH。
- `valid_nonzero_episode_advantage_tokens`：原Mask后仍承载非零episode优势的Token。
- `numeric_passed`：原v2.1审计与上述可导路径均有效。原20%大规模数值异常暂停规则保持不变；即使暂停，也保存已完成16条及摘要，禁止进入训练。
- Parser失败、工具错误、公开测试失败、预算结束、重复失败和同状态错误循环**各自统计**。这些率没有全局硬阈值，不因某个解析/预算比例单点判定实验提前退出。
- `ready_for_paired_short`仅表示观察到上述任务信号、保留有效优势且数值路径有效；不表示GiGPO已具备非初态辨别力，不证明策略学习收益。

同一校准的原始目录/manifest、raw身份与freeze SHA必须匹配。校准命令本身**不会启动训练**。

如下一次任务已明确授权“校准成功后继续配对短程”，可在同次租机调用下节命令；否则只交付校准结果并按已有归档/止费流程收尾。不是每个阶段都需额外交互确认。

## 5. 明确授权后的两臂各2轮训练

```sh
nohup "$PYTHON" -u -B -m actor.local_v3 paired \
  --freeze training/artifacts/local-v3-linux-freeze-001/freeze.json \
  --model-path "$MODEL_PATH" \
  --calibration training/artifacts/local-v3-001-calibration \
  --hourly-cost 2.15 \
  --output training/artifacts/local-v3-001-paired \
  > training/artifacts/local-v3-001-paired.log 2>&1 < /dev/null &
```

报价参数使用实际运行报价。入口先校验校准结果及全部文件hash，才调用既有`actor.ab_train`：

1. `init`创建同seed的raw common（空optimizer），核对Actor身份与校准raw一致。
2. A：从common独立开始，episode/CISPO，2轮。
3. B：从同一common独立开始，GiGPO+CISPO，2轮。

每臂每轮4任务×6条=24条，合计 **96条新鲜训练Episode**；dev0/dev2各3视角×4条×2臂，共 **48条开发Episode**。校准16条不参与训练。独立toolz测试 **0条**，不启动Critic、不自动扩展到3seed×8轮。后续扩大训练及最终test终点需另行明确冻结，不能将两轮开发分数当最终测试结果。

调用的现有`train_round`原样使用v2.1 Mask和CISPO/GiGPO；零优势仍记账并消费批次，不补样。每个已消费round有checkpoint/RNG/Optimizer/cursor及资源记录。`results.json`单列每臂实际step数，不把skip或gradient-only当有效更新，不要求B胜过A。

普通网络断开不会杀死nohup进程。若进程真正中断，保留全部证据：新校准入口不提供失败Episode自动重放；训练只使用原`actor.ab_train train --resume-from`的显式、匹配arm/seed/freeze/common的已消费边界。若存在后续未消费采样，不得重新消费它或用新目录伪装新鲜数据。没有新增通用恢复服务。

## 6. 本地CPU复现（按需，不是下次GPU前再全部重跑）

本地已完成这些验证。以下输出路径需全新：

```sh
.venv-prep/bin/python -B -m actor.ab_prepare \
  --protocol actor/local_v3_protocol.json --train-only \
  --reuse-freeze reports/7b-ab-v2/prior-linux-freeze.json \
  --output training/artifacts/local-v3-cpu-recheck

TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.local_v3_verify \
  --preflight training/artifacts/local-v3-cpu-recheck \
  --tokenizer training/artifacts/ab-v2-numeric-inputs/checkpoint/tokenizer \
  --output training/artifacts/local-v3-contracts-recheck.json

.venv-prep/bin/python -B -m actor.local_v3_tests \
  --output training/artifacts/local-v3-runner-tests-recheck.json
```

Tokenizer来自原7B共同checkpoint，identity与既有实测一致；没有加载模型。已冻结definition不应覆盖；若修改任务/评分/seed/代码，须另起实验身份与证据，不能追改本版结果。
