# Actor CISPO GPU 验收 001

## 结论

**真实 1.5B Actor 的 CUDA 混合精度训练、真实 Python 测试奖励驱动的一次 CISPO 更新、保存恢复和 8192-token context 显存验收通过。** 最终运行 `output-004`，机器汇总见 [`summary.json`](actor-cispo-gpu-001/summary.json)。

通过的配置是 **BF16 权重/矩阵计算 + FP32 残差、LM head、log-softmax 和 LoRA 参数**。原始 BF16 残差/输出头路径数值不通过；失败记录和无新采样诊断全部保留，未提高原定 `atol=0.1`。

本轮只验证 A/B/C 共用 Actor 基础：没有训练 Critic、实现 GiGPO、运行完整多步 Agent 或加载 7B。3/8 测试通过只证明存在真实奖励方差，不是强化学习效果评估。

**关机状态：用户确认北京时间 2026-10-23 02:00 控制台自动关机已开启，保留该安排。缺少官方 Stop API 凭证，未调用 `StopCompShareInstance`；尚未独立确认实例实际关机及停止计费。** 最后一次 GPU 查询仍可达、显存占用 1MiB、利用率 0%。全部重要结果已同步 Mac，无需用户守着控制台。

## 1. 实例、环境与模型

| 项目 | 实测/核验结果 |
|---|---|
| 唯一授权实例 | `gpu-instance-e59af4d7`，SSH端口26803；hostname匹配 |
| GPU | NVIDIA GeForce RTX 4090，nvidia-smi报告24564MiB |
| CUDA可见总显存 | 23.5446167GiB（CUDA API与nvidia-smi可见容量口径分别记录） |
| 驱动 | 610.57.04；nvidia-smi显示驱动支持CUDA13.3 |
| 实际PyTorch运行时 | torch2.6.0+cu124，CUDA12.4，BF16 supported=True |
| Python/库 | Python3.11.17、transformers4.48.3、peft0.14.0、numpy2.2.6 |
| 既有环境 | `/usr/local/miniconda3/envs/trajectory-critic-py311`；未重装依赖 |
| 初始磁盘 | 50GB系统盘，约18GB已用、33GB可用 |
| 基础模型 | `Qwen/Qwen2.5-Coder-1.5B-Instruct`，已有缓存，无需上传/下载 |
| revision | `2e1fd397ee46e1388853d2af2c993145b0f1098a` |
| 权重SHA256 | `c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8`，每次加载前流式核验 |
| 可训练参数 | 18,464,768，仅current LoRA；backbone/old均冻结 |

新Actor代码上传到独立 `/workspace/trajectory-actor-gpu-001/actor/`，没有覆盖旧Critic训练目录。未连接、关机、释放或删除其他实例。密钥在独立Terminal中由用户输入密码授权现有公钥；未将密码或外部secrets.env上传/提交。

固定配置：rank16/alpha32/dropout0，q/k/v/o/gate/up/down七类投影；microbatch1；non-reentrant decoder gradient checkpointing；LM head/log-softmax按16 tokens分块；AdamW lr1e-5、betas(.9,.95)、eps1e-8、weight_decay0、clip1。冻结old独立Adapter、共享backbone。

## 2. 失败记录与最小数值修复

| 尝试 | 结果 | 修复/处理 |
|---|---|---|
| `output-001` | 13项算法测试通过，但精简上传目录缺少reports，测试报告写入失败 | 测试输出改为可指定`ACTOR_TEST_REPORT`并创建父目录；未加载真实Actor |
| `output-002` | 加载时`old snapshot copy failed` | 发现current LoRA FP32、PEFT新建old BF16；显式对齐old dtype再复制，新增回归测试；未采样/更新 |
| `output-003/numerical` | 人工+1数值更新与恢复通过 | 独立计算图验收，不能算RL成功 |
| `output-003/reward` | 8个真实生成、532 tokens后概率误差0.232259超0.1；**未执行奖励更新** | 保留steps/grading/failure；不覆盖behavior logprob |
| `output-004` | 采用显式混合精度方案，三阶段通过 | 新策略身份、新采样批次，未复用失败批次进行训练 |

冻结失败批次上的只读诊断（无采样、无更新）：

| 数值路径 | max绝对logprob差 | mean绝对差 | max ratio偏差 |
|---|---:|---:|---:|
| 原始BF16，chunk16 | 0.23225904 | 0.00458501 | 26.14465% |
| 原始BF16，chunk1 | 0.23225904 | 0.00458494 | 26.14465% |
| BF16 decoder + FP32 head | 0.13342214 | 0.00305409 | 14.27323% |
| BF16矩阵计算 + FP32 residual/head | 0.05215049 | 0.00213129 | 5.35343% |

来源：[`bf16-residual-diagnosis.json`](actor-cispo-gpu-001/bf16-residual-diagnosis.json)。后两行是不同参考计算下对既有tokens强制重放的诊断，未替换保存的原始采样概率。

最终 `cuda_numerical_recipe=bf16_matmul_fp32_residual_head`：embedding输出提升到FP32以保留残差精度，decoder线性计算使用CUDA BF16 autocast，LM head显式FP32计算。额外一份冻结、非持久的FP32输出头buffer约0.87GiB，current/old共享，重载时从核验基础权重重建。recipe绑定base identity；旧BF16残差/输出头方案与新混合精度不能当exact resume（两者LoRA参数均为FP32）。

该修复降低了本批误差，并不保证任意未来长轨迹都满足0.1；未来batch仍需实测概率一致性。阈值未调高，也未强制ratio为1。

## 3. 真实 CISPO GPU 更新

最终阶段：[`output-004/reward/result.json`](actor-cispo-gpu-001/output-004/reward/result.json)。

- 同一新behavior snapshot下，固定2任务×4个输出；第一轮已有奖励方差即停止，没有补采第二轮。
- 真实Python子进程测试：**3通过、5失败**；`first_index`为1/4，`second_largest`为2/4。
- 8个episode均仅step0，532个实际生成tokens，保留原始IDs、行为logprob、生成mask、测试证据和奖励；不是完整多步Agent。
- 组内episode级中心化优势：`[.75,-.25,-.25,-.25,-.5,-.5,.5,.5]`，全部8步非零。没有人工指定训练优势。
- microbatch1累计8次backward，按整个窗口532个生成tokens归一化，执行一次AdamW step。

| 客观证据 | 实测 |
|---|---:|
| cached vs frozen-old teacher-force max绝对logprob差 | 0.0521504879 |
| mean绝对logprob差 | 0.0021312851 |
| max ratio偏差 | 0.0535342693（5.35343%） |
| 更新前current vs recorded最大绝对差 | 0.0521504879 |
| CISPO loss | -0.0186991424 |
| clip前梯度L2 | 0.1772813201 |
| LoRA参数delta L2 | **0.0320282964** |
| LoRA参数最大绝对delta | **9.99999065e-6** |
| 首动作更新前后max绝对logprob变化 | **0.0268630981** |
| 首动作重载后max绝对logprob差 | **0.0** |
| 阶段耗时（含加载/采样/测试/更新/保存恢复） | 55.573566秒 |
| 阶段peak allocated / reserved | 4.244569 / 4.478516GiB |

初始current/behavior版本相同；更新后current版本改变，old版本保持原值。old Adapter SHA256更新前后均为 `8e068599bcfcbcd88ec079cab34be2fcb9169ba0810e64fbc43b10ddbba1c89a`。old重评分误差在更新前后完全一致。

真实更新后current版本：`53d403e656c2ab9784afc62a9d985288a3f17282ed00b8d61cf27d4a170a88b2`。成功判定基于参数、概率、冻结快照及训练状态证据，不依赖loss非零。

## 4. Adapter、优化器、RNG和游标恢复

数值阶段与真实奖励阶段均保存current/old标准PEFT Adapter、tokenizer、AdamW状态、Python/NumPy/Torch/全部CUDA RNG、update index、behavior index、batch消费游标、配置与payload SHA。旧Actor与optimizer释放、清空CUDA缓存后，从基础权重重新构建并重载。

真实奖励阶段全部检查通过：

- current/old adapter字节身份、base/tokenizer/numerical recipe一致；
- optimizer嵌套状态的device-independent SHA完全相同；
- 所有RNG状态SHA一致，恢复后下一组Python/NumPy/CPU Torch/CUDA Torch随机数逐项一致；
- 游标完全一致，`batch_consumed=True`，update index=1；
- 同一动作重载后logprob与保存前逐项相同（max差0）。

本轮未额外做GPU恢复后的第二次更新，不声称后续更新bitwise确定性。CPU tiny测试已验证下一次更新一致。

Mac本地核验最终两套checkpoint，每套12个payload文件、311,768,260字节，所有SHA通过：

- numerical manifest SHA：`b54d0358b16ff19b9610cee614dc817bbe6ef972cb18fbe3a5d41f6b509623a2`
- reward manifest SHA：`1352afe90245fbbe3de0d48aea81dd7474fcc0d7d8d5ffb4c94c196343910c61`

## 5. 8K context 显存压力验收

来源：[`output-004/stress-8k/result.json`](actor-cispo-gpu-001/output-004/stress-8k/result.json)。

| 项目 | 结果 |
|---|---|
| 实际input sequence length | **8192**，attention全部为1，无padding替代 |
| context / action位置 | 8079 / 113 tokens |
| 构造 | Python代码文本前缀 + 原始短任务prompt + 原始真实生成tokens |
| 模型与数值方案 | 相同真实1.5B、BF16 matmul + FP32 residual/head、LoRA16 |
| 训练microbatch | 1 |
| Peak Allocated | **6.6252179GiB** |
| Peak Reserved | **7.3398438GiB** |
| Forward / Backward / optimizer.step | 全部完成 |
| 单次更新计时 | **2.577295秒**，包含old forward、current forward/backward、clip及optimizer.step |
| 全阶段计时 | 8.437710秒，含加载/核验等 |
| OOM / NaN / Inf | 无 |
| decoder gradient checkpointing | 开启；第一层forward调用从1变为backward后的2，观测到重计算 |
| LM head分块 | 16 tokens，非完整8192×vocab logits |
| 梯度L2 | 0.43414217，有限非零 |
| 参数/old | current Adapter改变，冻结old不变 |

压力测试独立初始化；改变上下文后重新计算old概率，只用于内存/计算验收，**不作为8K on-policy RL或真实长任务成功证据**。8192是输入总长度，只有113个动作位置参与loss；未验证8192个全部可训练response tokens、长上下文采样或大并发rollout。

## 6. 时间、费用、结束条件与实例状态

以下按真实远端UTC时间换算北京时间，避免将宿主日期提示混入运行时间：

- 首次成功SSH/GPU探测：2026-10-22 **23:53:54**。
- 首次验收进程开始：2026-10-23 **00:09:06.848**。
- 最终成功进程：**00:19:53.811 → 00:21:35.586**，**101.775568秒**。
- 最终numerical / reward / stress分别16.351473 / 55.573566 / 8.437710秒，其余为算法测试、进程启动退出等。
- 四次有界pipeline总墙钟196.493505秒；不含两次数值诊断、连接、代码修复、归档等，不冒充完整租机时长。
- 首次SSH到全部训练结束：27分41.586秒；随后同步完整产物并完成本地hash复核。
- 最后一次远端GPU查询：北京时间 **00:24:02**，实例仍可达、GPU 1MiB/0%；后续无训练任务。

**费用不能伪造为实际结算账单。** 当前无官方计费API凭证/控制台账单访问，用户未补充新单价；仅沿用历史控制台单价¥2.15/小时估算：

| 口径 | 估算 |
|---|---:|
| 最终成功pipeline，101.775568秒 | ¥0.06078 |
| 四次pipeline进程累计，196.493505秒 | ¥0.11735 |
| 首次SSH至训练结束，包含工程排障 | ¥0.99234 |
| 首次SSH至02:00定时关机（若按时生效且单价不变） | **约¥4.52** |

这些区间存在包含关系，不能相加；最后一项包含训练结束后的等待。实例本次实际开机起点、此前运行费用、最终账单和实际停止计费时间均未取得，不能报告为已知实际费用。

自动结束机制：每次pipeline最多3600秒，超时终止整个训练子进程组；启动前检查必须为授权hostname，且距离用户给定关机时限至少保留timeout+15分钟。最终pipeline正常提前完成。控制台02:00自动关机由用户明确确认，未取消/修改。没有可用官方API凭证，不寻找或生成新凭证、不执行OS shutdown冒充云端停止计费。

最终可核实状态：**训练已结束，结果已可靠本地保存；等待用户既定02:00定时关机，实际关机/停止计费未独立确认。** 用户无需继续盯控制台，本轮不因等待而启动新任务。

## 7. 产物、提交与复现

### 保存位置

- 远端：`/workspace/trajectory-actor-gpu-001/`，`output-004`为最终通过，`output-001/002/003`保留原失败证据。
- Mac完整副本：`training/artifacts/actor-cispo-gpu-001/`，含运行源码、所有阶段日志、最终两套完整checkpoint、旧numerical checkpoint和诊断。
- Git小型证据：[`reports/actor-cispo-gpu-001/`](actor-cispo-gpu-001/)，包含配置、原始生成JSONL、测试评分、优势、结果、checkpoint manifests、失败日志和诊断；大模型/Adapter/optimizer不入Git。
- 本地离线汇总验证了最终24个checkpoint payload及运行源码SHA；导出文件SHA清单在summary中。

运行基于 `7655a9f` 加本次必要工作树修改；运行时逐文件SHA冻结在各`session.json`/`experiment.json`。最终提交包含这些代码及报告，用 `git log -1 --oneline -- reports/ACTOR_CISPO_GPU_001.zh-CN.md` 获取交付提交，避免在自身内容中伪造自引用hash。运行时README是旧版，归档保留原文；本提交更新说明文档，训练代码SHA可核对。

### GPU复现

只在指定实例已启动、关机兜底有效、deadline仍在未来且环境兼容时运行；不需要重新安装已有依赖。以下日期/目录必须替换为未来时间及新路径，不能重放已消费batch：

```sh
export PATH=/usr/local/miniconda3/envs/trajectory-critic-py311/bin:$PATH
BASE=/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct/snapshots/2e1fd397ee46e1388853d2af2c993145b0f1098a
python -B -m actor.gpu_acceptance \
  --instance-id gpu-instance-e59af4d7 \
  --shutdown-at '2026-10-23T02:00:00+08:00' --timeout-seconds 3600 \
  --source-commit "$(git rev-parse HEAD)" \
  --model-path "$BASE" --output /absolute/new/acceptance-output
```

原始失败批次的只读诊断（不采样、不更新）：

```sh
python -B -m actor.audit_numerics \
  --run /workspace/trajectory-actor-gpu-001/output-003/reward \
  --model-path "$BASE" --compare-fp32-head --output /absolute/new/diagnosis.json
```

Mac离线复核（新输出目录）：

```sh
.venv-prep/bin/python -B -m actor.gpu_report \
  --archive training/artifacts/actor-cispo-gpu-001 --session output-004 \
  --output /absolute/new/evidence-directory
ACTOR_TEST_REPORT=training/artifacts/actor-cispo-gpu-local-tests-new.json \
  TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.tests
```

最终本地与远端算法测试均14项通过，包括新增BF16 old / FP32 current快照回归；`git diff --check`通过。

## 8. 7B硬件与下一阶段

**正式7B建议单卡48GB**，支持BF16、足够CPU RAM和持久磁盘。1.5B本轮6.625GiB峰值不能简单按参数倍数外推：7B BF16权重本身约13–15GiB，FP32输出头、LoRA/Adam、8K残差与checkpoint重算、采样KV及分配器预留都增长。24GB可能只有很小余量，本次没有实测，不能承诺；无需现在租用或加载7B。

最小多步集成计划在 [`plans/MULTISTEP_ACTOR_MINIMUM.zh-CN.md`](../plans/MULTISTEP_ACTOR_MINIMUM.zh-CN.md)：

1. 将Actor实际生成的工具参数dispatch到真实隔离执行循环，工具反馈进入下一步可见prompt。
2. 至少两次独立决策及工具反馈；终局独立测试reward回填每步。
3. 同一新on-policy batch内构造episode优势，执行一次CISPO更新；旧batch不重放。
4. 保存可解释的完整状态锚点payload，为GiGPO保留身份。
5. 同batch内排除初态，统计跨episode、不同动作、return非零方差的严格有效组，以及非初态决策/token覆盖率；singleton局部优势0，不引入历史受控样本充数。

这些工作在本地继续规划/实现。本项目最终价值仍需在7B Coding Agent上通过A/B/C公平实验验证Action-Conditioned Trajectory Critic能否改善GiGPO信用分配、成功率和样本效率。
