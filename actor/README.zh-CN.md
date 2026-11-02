# 可训练 Coding Actor + CISPO 最小实现

## 新实验：统一 mini-SWE-agent 执行入口

新 Coding Agent 实验使用 [`training.unified_rollout`](../training/unified_rollout.py)，
复用项目一的 Harbor/mini-SWE-agent、Bash、Checkpoint Restore 和 pristine Regrade。
模型服务复用现有 `training.recovery_sft_serve`，以可选模式保存原始生成 IDs 与实际解码 scores。
配置与 RL 数据边界见 [统一执行接口](../docs/UNIFIED_CODING_AGENT.zh-CN.md)。

`actor.multistep`、`actor.pilot_7b`、`RepositoryEnvironment` 及其 READ/EDIT/TEST/FINISH
执行器标记为 **legacy：仅用于冻结历史实验复现**，不再作为新真实仓库执行环境。
这些历史实现和训练器保留原样；NF4 服务轨迹不能无校验地送入旧 BF16 Actor 训练器。

**最新 7B 实测（2026-10-25）：** [RTX4090 真实采样、非零 CISPO/GiGPO 更新及恢复报告](../reports/7B_CISPO_GIGPO_001.zh-CN.md)。独立窄开发任务 8 条中 6 成功/2 失败，B 更新一次，allocated/reserved 峰值 20.24/20.55 GiB；原始复杂任务仍失败，正式 A/B/C 尚未开始。

**此前 P0 准备：** [25 条失败审计及运行入口](../docs/PROJECT2_P0_7B.zh-CN.md)。当前 `config-7b.json` 还固定 torch/CUDA 及 TF32/BF16 归约控制，绑定到策略身份并在采样/重评分时检查；数值容差仍为 0.1。`pilot-7b-boundary-dev.json` 是独立窄开发任务，不能用于重评分旧完整任务。

### namespace 受限的 Linux 容器

`bubblewrap` 仍为默认后端，失败不自动降级。2026-10-25 新租实例禁止创建 namespace，经用户确认增加显式 `chroot_seccomp` 后端：独立 stdlib-only chroot、nobody 降权、no_new_privs、追加 seccomp 禁网络/派生进程/跨进程访问，无宿主 `/proc`。原公开/私有 harness 和资源限额保持一致。先准备不可变运行库，再验证探针和缺陷/参考评分：

```sh
python -B -m actor.chroot_seccomp --prepare /absolute/new/runtime-template
export TC_REPO_SANDBOX=chroot_seccomp TC_JAIL_RUNTIME=/absolute/new/runtime-template
python -B -m actor.sandbox_probe
python -B -m actor.repo_prepare --pilot actor/pilot-7b.json --output /absolute/new/freeze
```

该后端需要 root 建立 jail，候选实际以 uid/gid 65534 执行。运行库只含解释器、stdlib 和必要动态库，不包含 site-packages、项目、模型或私有测试文件；运行库身份、后端和源码绑定到 freeze/环境锚点。不要把后端切换后的轨迹当作原 bubblewrap 环境的同一状态。`pilot_7b --compare-gradients --mode train --advantage gigpo` 在同一新鲜 batch 上先求不更新的 A 梯度，核验 Actor/Optimizer hash 不变，再求 B 梯度并至多更新一次；`--verify-recovery` 实际释放并重载 7B checkpoint，核对参数版本、optimizer、RNG、游标和第一步 logprob。`--stop-after-update` 在首次真实更新后停止有界信号搜索，平局轮次仍保留。每条轨迹另记耗时和 CUDA 显存峰值。

本模块实现 A=CISPO+轨迹优势、B=CISPO+GiGPO双层优势及共用Actor基础。没有实现C、Critic重训、Selector或树搜索。GiGPO优势估计接入既有CISPO，未改成论文中的PPO目标。

### 历史 1.5B 验收记录

以下“当前/尚未训练”等表述保留当时记录口径，最新 7B 状态以文首实测报告为准。

**当前验收：真实固定1.5B的多步Coding Agent CPU/FP32 CISPO更新通过：2任务×2rollout、16次自主决策、独立Reward为2成功/2失败，394个生成tokens完成16次backward与一次参数更新。** 见 [`多步报告`](../reports/MULTISTEP_ACTOR_CISPO_001.zh-CN.md)。此前单轮 CPU/FP32 与 RTX4090 CUDA 混合精度更新、8192-token context单次更新也已完成；GPU采用BF16矩阵计算、FP32残差/输出头/LoRA，原始BF16路径的数值失败保留。见 [`GPU报告`](../reports/ACTOR_CISPO_GPU_001.zh-CN.md) 及原 [`CPU报告`](../reports/ACTOR_CISPO_001.zh-CN.md)。CPU算法单测另用极小随机Qwen。

**GiGPO口径已校正：** 原2×4条episode的0%是保守strict非初态指标，不能代表论文式GiGPO。对同29个决策离线复算，论文式环境分组在8决策/324tokens上有非零`A_S`，全部来自初态及其重访；非初态新增信号仍为0。此前真实参数更新验证的是旧strict回退路径；修正后的B尚未重新采样/训练。见 [`GiGPO报告§8`](../reports/GIGPO_ANCHOR_BASELINE_001.zh-CN.md#8-gigpo原论文基线口径校正本次交付)。

## 1. 文件与固定模型

| 文件 | 职责 |
|---|---|
| `config.json` | 固定模型revision、权重SHA、LoRA、采样、优化器和有限验收预算 |
| `schema.py` | 每决策JSONL、不可变行为记录hash、target位置对齐的padding/mask |
| `transport.py` | HF CausalLM + PEFT、两份独立LoRA、真实categorical采样、可导logprob |
| `cispo.py` | detached clipped IS-weight token-mean loss |
| `train_step.py` | 常规episode级优势、microbatch1精确累计、一次optimizer更新 |
| `checkpoint.py` | current/old adapters、optimizer、RNG、游标、payload SHA与恢复 |
| `tasks.json` / `rewards.py` | 两个预定义短Python任务及真实子进程测试评分 |
| `smoke.py` / `launch.sh` | 两阶段有限验收；每阶段独立初始Actor与输出目录 |
| `tests.py` | CPU数值、概率对齐、真实PEFT更新、恢复与评分异常测试 |
| `audit_numerics.py` / `report.py` | 无新采样的数值诊断与本轮证据再核验 |
| `stress.py` | 独立8192-token输入的单次forward/backward/optimizer显存验收，不作为RL证据 |
| `gpu_acceptance.py` / `gpu_report.py` | 实例身份/时限约束、阶段日志、离线checkpoint hash验证与小型证据导出 |
| `multistep.py` / `multistep_tests.py` / `multistep_report.py` | 真实隔离多步文件工具闭环、全步骤CISPO、针对性回归和离线终局重评分/证据导出 |
| `anchors.py` / `gigpo.py` / `gigpo.json` / `gigpo_tests.py` | 可解释状态身份、自然严格/环境分组、论文w/o-std双层优势、配置与受控数值回归 |
| `gigpo_scopes.py` / `gigpo_scope_tests.py` / `gigpo-strict-v1.json` | 论文式全部环境分组、非初态环境诊断、strict独立诊断、旧版本复现及三口径离线回归 |

Actor 是 **`AutoModelForCausalLM`**，不是既有Critic scalar head。固定：

- 模型 `Qwen/Qwen2.5-Coder-1.5B-Instruct`。
- revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`。
- `model.safetensors` SHA256 `c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8`，加载前流式核验。
- LoRA rank16/alpha32/dropout0，q/k/v/o/gate/up/down七类投影；实际可训练18,464,768参数。
- GPU目标BF16；明确的CPU验收分支为FP32。拒绝将CPU结果标成GPU、将NF4 Critic概率当Actor概率。
- LoRA为FP32可训练参数（PEFT默认autocast），基础模型按指定BF16/FP32加载。old adapter独立存储、显式匹配current dtype，共享冻结backbone，不复制第二份1.5B模型。
- CUDA固定 `cuda_numerical_recipe=bf16_matmul_fp32_residual_head`：BF16权重/矩阵乘，FP32残差与norm输入，FP32 LM head计算及log-softmax。冻结LM head增加一份非持久FP32派生buffer（约0.87GiB），current/old共享；重载时从已核验基础权重重建。该计算方案绑定策略identity，不能把旧BF16残差/输出头方案的采样当作同一策略恢复。

## 2. 多轮概率接口与保存格式

`Actor.generate(messages, batch_id, episode_id, task_id, step_id, environment_state_id, seed, ...)` 接受任意完整多轮可见消息，可传原生`tools=[BASH_TOOL]`，每一步重新用固定Qwen chat template构造真实输入。`log_probs(...)` / `score_step(...)` 在既有token IDs上teacher force，绝不decode后重tokenize动作来算概率。

当前transport是训练进程内接口。`multistep.py` 已连接本地隔离 Python 文件工具循环；默认 `smoke.py` 仍是纯函数单轮生成，`actual_tool_arguments=null`、`tool_output_evidence=[]`如实标注。

JSONL每行一个完整step，关键字段：

| 范围 | 字段 |
|---|---|
| 分组/时序 | `schema=tc-actor-step-v1`, `origin=actor_sampled`, `batch_id`, `episode_id`, `task_id`, `task_group_id`, `step_id` |
| 策略 | `actor_version`, `behavior_version`, `model_id`, `model_revision`, `base_weight_sha256`, `lora_sha256`, `tokenizer_sha` |
| 真实可见输入 | `context_messages`, `tools`, `context_hash`, `prompt_token_ids` |
| 环境锚点 | `environment_state_id`, `strict_state_anchor`, `budget_before/after` |
| 动作 | `generated_token_ids`, `raw_assistant_text`, `action_token_span=[prompt_len,sequence_len)` |
| 概率/mask | `behavior_token_logprobs`（仅新生成token，含实际采样EOS）, `input_ids`, `attention_mask`, `generated_token_mask` |
| 采样与反馈 | `sampling`, `seed`, `termination_kind`, `actual_tool_arguments`, `tool_output_evidence` |
| Reward/成本 | `terminal_reward`, `reward_source`, `execution_cost` |
| 不可变关联 | `behavior_record_hash`绑定token、old概率、策略、上下文和采样身份；评分不覆盖原概率 |

多步执行器继续使用 `tc-actor-step-v1`，补充 `environment_before/after`（完整文件内容与 hash）、`executor_tools`、`action_protocol`、`action_parsing`、`observation_message`、`context_length`、`truncation` 和 `episode_termination`。`termination_kind` 保留单次生成的 EOS/token-limit 语义，episode 的 finish/decision-limit/context-limit 单独记录。

原始prompt和generated IDs均保留。逐行无padding；`collate()`右padding，attention与generated mask均为0，old概率padding占位0。**mask按被预测的目标token位置对齐**：位置j用hidden[j−1]计算token[j]概率，首token永不计入动作。当前step的prompt（包括历史assistant、工具返回）全部mask0，只训练本步新生成token；不会在后续step重复训练历史动作。

`tokenizer_sha`绑定tokenizer后端、special tokens和chat template；policy版本绑定base文件身份/dtype、tokenizer、adapter参数字节与update序号。`behavior_record_hash`用于检测已保存采样字段的意外修改，不是防恶意伪造的签名。

生成采用逐token cached forward + FP32 log-softmax +带独立seed的`torch.multinomial`，当场保留实际采样logprob；不以更新后概率替换。temperature用于采样与重评分两侧；v1只允许top_p1/top_k0全支持分布。超长prompt+预算直接拒绝，不作依赖候选动作的截断。工具解析和reasoning/tool JSON细粒度span仍由下一步Agent适配器补齐，当前动作span是完整assistant生成段。

### 冻结旧策略与生命周期

1. 加载base/LoRA后 `snapshot_behavior()` 克隆当前adapter到独立`behavior` adapter，冻结base与old。
2. 从该snapshot收集一个batch，全部记录同一behavior版本。
3. 训练只更新`default` LoRA；optimizer中没有old或base参数，old logprob从JSONL读取并detach。
4. `update()`后，`generate()`拒绝继续静默使用旧snapshot；调用`actor.snapshot_behavior()`后开始新batch。旧batch若与新snapshot不符会拒绝更新。
5. 仅允许同一behavior batch内部的明确minibatch复用；v1 smoke只做一次更新，不混用历史DeepSeek数据。

## 3. CISPO目标、归一化与恢复

\[
r_t=\exp(\log\pi_\theta-\log\pi_{old}),\quad
w_t=\mathrm{sg}[\mathrm{clip}(r_t,1-\epsilon_l,1+\epsilon_h)],\quad
L=-\frac{\sum_t m_t A_t w_t\log\pi_\theta}{\sum_t m_t}.
\]

- `epsilon_low=1`（有效下界0）、`epsilon_high=.2`；API可测试其他上下界。实现先在log-space限制上界以防exp溢出，与裁剪ratio等价。
- old概率、advantage、IS权重均stop-gradient。超clip范围token仍有`−A*w/N`梯度；没有PPO的min-surrogate或按优势符号丢token。
- 每步microbatch1，所有step的loss **sum / 当前optimizer窗口总生成token数** 后逐步backward，最后clip梯度、一次AdamW step；不再除以step数或accumulation_steps。可变长度不会因“微批均值再均值”产生额外缩放，但目标本身明确是token加权而非episode等权loss。
- 默认constant lr1e−5，AdamW betas(.9,.95)、eps1e−8、weight_decay0、grad clip1。未来批量训练应冻结window/epoch/minibatch协议，不能让A/B/C各自采用不同token缩放。
- Qwen decoder一次前向，只取需要评分的hidden位置；LM head分块16 tokens，通过non-reentrant checkpoint重计算log-softmax，不保留完整`[prompt+response,vocab]` logits。该路径仅承诺本次固定Qwen2架构，不是通用所有CausalLM的抽象。
- 全平局/零优势/无生成token直接skip，不执行optimizer，防止Adam momentum/weight decay制造参数漂移。有效梯度、参数delta和策略版本变化逐次记录。
- 当前A基础优势是同task group内**每episode只计一次**终局回报中心化，整条episode的每步可使用同一标量。多步episode不会因step多而在reward均值中重复计票。完整GiGPO未实现。

Checkpoint是exclusive目录：`adapters/`（current标准PEFT）、`adapters/behavior/`、`tokenizer/`、`training.pt`（AdamW、Python/NumPy/Torch/全部CUDA RNG）、`manifest.json`（配置、两策略版本、update index、游标、payload SHA）。manifest最后出现；损坏或不完整状态拒绝加载，不覆盖旧目录。恢复示例：

```python
from actor.checkpoint import restore
actor, optimizer, cursor = restore(checkpoint_path, model_path=pinned_base_path,
                                   device="cuda", dtype="bfloat16")
# cursor标记旧batch是否已消费。新采样前显式snapshot，不重放已消费batch。
actor.snapshot_behavior()
```

支持同dtype/base/tokenizer/数值方案恢复；CPU/FP32到GPU/BF16不是同一个策略字节身份，不能悄悄当exact resume。`training.pt`只加载可信本地训练状态。CPU tiny验收中optimizer/RNG恢复后的下一次更新bitwise一致；本轮GPU验证了adapter概率、optimizer状态、全部RNG及下一组随机数、游标精确恢复，未验证GPU恢复后的下一次更新bitwise一致。

## 4. 运行与验收

### 真实多步本地采样与 CISPO

```sh
BASE=training/artifacts/gpu-execution-gpu-instance-e59af4d7/base-model-2e1fd397ee46e1388853d2af2c993145b0f1098a
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.multistep \
  --model-path "$BASE" --output training/artifacts/multistep-new \
  --max-steps 4 --samples-per-task 2 --max-rounds 2 --max-new-tokens 256
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.multistep_tests
# 无模型生成：校验 checkpoint payload SHA，重新独立评分并导出小证据
.venv-prep/bin/python -B -m actor.multistep_report \
  --run training/artifacts/multistep-new --regrade --export reports/multistep-new
```

每轮两个固定任务各两条独立 rollout，最多两轮；完整一轮出现真实 episode 优势差异才停止扩采。所有决策同一个冻结 behavior，采完再更新一次。工具接口仅允许 `solution.py` 的读写、可见测试与 finish，无任意 shell、网络或宿主文件接口。Actor 输出显式 READ/WRITE/RUN_TESTS/FINISH 动作；WRITE 支持描述性首行及单个代码围栏的语法提取，不修复代码或推断缺失动作。完整原始输出仍参与策略评分。格式错误返回真实解析错误并消耗决策预算。

每步生成前检查 context+token 预算，不截断历史；前一步 stdout/stderr/exit code 作为下一步真实条件输入，审计时重建 prompt IDs。每次工具执行后立即写 `decisions.pending.jsonl`；独立终局评分后才写可训练 `steps.jsonl`。两个 JSONL 不可合并重复训练。评分仅复制最终源文件字节到新目录，在受限独立 Python 子进程中执行冻结测试：1 CPU 秒、3 秒 wall timeout、1MiB 文件限制，Linux 另有256MiB地址空间上限；Mac 不声称具备 Linux 的地址空间硬限制。文件上限16KiB，固定决策/token预算。测试/代码格式失败为0；基础设施失败为null并禁止更新。

`before/` 与 `checkpoint/` 复用原 checkpoint 格式，保存更新前后 LoRA、冻结 behavior、optimizer、RNG、batch 游标。checkpoint 恢复后实际比较参数版本、optimizer/RNG/cursor 和相同动作 logprob。输出目录必须是新的；更新 admission 落盘后不自动重放该 batch。小型实验的真实结论见 [`多步报告`](../reports/MULTISTEP_ACTOR_CISPO_001.zh-CN.md)。

### 当前Mac：CPU算法测试

```sh
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.tests
```

14项测试：causal shift／真实采样logprob／padding与多轮工具历史mask；ratio1；clip上下界与极大ratio；正负优势；无token/全平局skip；真实LoRA数值更新；old不可变与stale拒绝；可变长度累计；optimizer/RNG保存恢复；真实函数评分／CPU限时与环境异常区分；BF16 old adapter与FP32 current的快照dtype修复。可用 `ACTOR_TEST_REPORT` 指定报告位置，避免覆盖历史证据。

### 已完成的真实1.5B CPU验收

下面命令要求**新输出目录**。固定基础权重位于已有归档，不重新下载，也不修改Critic权重。`--cpu-real`显式区分随机小模型CPU单测：

```sh
BASE=training/artifacts/gpu-execution-gpu-instance-e59af4d7/base-model-2e1fd397ee46e1388853d2af2c993145b0f1098a
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.smoke \
  --stage numerical --device cpu --cpu-real --model-path "$BASE" \
  --output training/artifacts/actor-cispo-new-cpu-numerical
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.smoke \
  --stage reward --device cpu --cpu-real --model-path "$BASE" \
  --output training/artifacts/actor-cispo-new-cpu-reward
```

第一阶段使用真实模型生成4 tokens和**人工+1优势**，只验计算图。第二阶段独立从相同初始权重/LoRA出发，固定2任务×4输出/轮×最多2轮；整个batch更新前保持同一behavior snapshot。第一轮已有variance即停，最多16输出，不挑选或改写正负样本。Code fence/EOS清理仅用于评分，训练仍用原始生成tokens。候选语法错误/格式不符/测试失败/明确评分CPU超限为0，基础设施异常为null并停止。

本次曾因CPU超限分类与FP32概率容差停止，原失败证据保留；`--recover-from FAILED_DIR`仅复用已经保存的生成并继续原有限队列，不重新采这些token。仅允许经记录的CPU数值校验容差变化，不能更改模型/采样/训练预算。已经存在checkpoint的目录不可作为失败采集恢复源，避免重复参数更新。

### 已完成：单RTX4090 CUDA混合精度与8K压力验收

本轮复用既有 Python 3.11.17 / torch2.6.0+cu124 / transformers4.48.3 / peft0.14.0 环境，未安装依赖。先检查 `actor/requirements-gpu.txt`，只补缺失或不兼容项。以下在已获授权GPU主机、项目根目录执行；输出必须为新目录：

```sh
# 使用已有同revision模型目录；传第二参数才执行额外8K压力阶段。
bash actor/launch.sh /absolute/new/actor-cispo-gpu-001 /absolute/pinned-base-model
```

每阶段记录GPU型号、CUDA/torch/PEFT版本、源码SHA、完整配置、实际tokens/种子、loss/gradient/parameter delta、old/current版本、reload结果、wall time与CUDA peak allocated/reserved GiB。阶段间独立初始化，人工优势训练不污染真实reward阶段。

真实奖励8输出、532个动作tokens：最大logprob误差0.0521505、mean0.00213129、最大ratio偏差5.35343%，原定atol0.1未改。3个测试通过、5个失败，LoRA delta L2=0.0320283，首动作最大logprob变化0.0268631，old不变，reload误差0。

实际RTX4090 24564MiB、CUDA可见23.5446GiB：8192个全attention有效tokens（8079 context + 113 action），allocated峰值6.62522GiB、reserved7.33984GiB，单次更新2.57730秒，无OOM/NaN/Inf，decoder重计算已观测。该压力输入增加了Python文本前缀，old概率重新计算，只验证内存/计算，不冒充8K on-policy RL。没有验收8192个全部可训练动作tokens或长上下文采样质量。

收费GPU须另用带时限的入口，并先确认控制台自动关机。`gpu_acceptance.py` 核对hostname，仅在剩余时间大于进程时限+15分钟归档预留时启动；超时终止整个训练进程组，**进程终止不代表实例停止计费**。本轮用户确认02:00北京时间定时关机，缺少官方Stop API凭证，保留定时关机，不声称API已关机。

```sh
python -B -m actor.gpu_acceptance --instance-id AUTHORIZED_INSTANCE_ID \
  --shutdown-at 'FUTURE_DATE_T02:00:00+08:00' --timeout-seconds 3600 \
  --source-commit BASE_COMMIT --model-path /absolute/pinned-base-model \
  --output /absolute/new/acceptance-output
# 同步完整远端目录后，Mac离线校验、导出小证据；不启动新模型调用：
.venv-prep/bin/python -B -m actor.gpu_report \
  --archive training/artifacts/actor-cispo-gpu-001 --session output-004 \
  --output /absolute/new/evidence-directory
```

### 概率数值校准与证据复核

CPU tiny的token概率误差≤1e−5；真实1.5B长输出在原1e−4判据下失败（max2.46048e−4），诊断将LM head块16改为1仍有2.37286e−4，表明不能简单归因于chunk边界。CPU cached与full-prefix不同形状浮点计算存在差异，mean绝对误差2.30354e−5，max ratio偏差0.0246%。**保留这次失败**，显式校准CPU阈值为1e−3，再复用原8输出更新；没有将old概率改写为teacher-force值或强制ratio1。该校准是开发校准，不是独立测试结论。

无新模型调用的再核验（输出目录文件须不存在）：

```sh
.venv-prep/bin/python -B -m actor.report \
  --output training/artifacts/actor-cispo-recheck.json \
  --steps-output training/artifacts/actor-cispo-recheck-steps.jsonl
```

历史证据在 `training/artifacts/actor-cispo-001-cpu-*`。Git中保留9条唯一真实生成step（1人工优势 + 8真实奖励）、完整小型数值报告和所有checkpoint payload hash，见 `reports/actor-cispo-001-steps.jsonl` 与 `reports/actor-cispo-001.json`。原adapter/optimizer等大文件保留本地忽略目录。

## 5. GiGPO 双层优势与自然非初态覆盖率

GiGPO实现和口径校正见 [`GiGPO报告§8`](../reports/GIGPO_ANCHOR_BASELINE_001.zh-CN.md)。按论文[arXiv:2505.10978v3式(4)–(8)](https://arxiv.org/html/2505.10978v3#S4.E7)采用 `F_norm=1`（w/o std）、terminal-only `gamma=1`；`A_E`复用每episode中心化，`A_S`为环境状态组内终局return减出现次数加权均值，`A=A_E+omega*A_S`。默认v2包含初态和同episode重访，不以完整Prompt、预算、动作多样性或跨episode作为资格门槛。`omega`写入manifest、优势证据、checkpoint游标和结果。Singleton/零方差组自然为0；所有局部优势为0时B退化为A。

每次生成前写 `anchor-e*-*.json`，生成后与实际prompt IDs再次核对。`decision_anchor_payload`包含任务/初始树身份、完整当前工作树、执行器/评分器源码与Python/平台身份、实际可见messages/token IDs、behavior/采样分布和剩余决策/token/工具预算。`decision_anchor_sha256`为完整strict可比性诊断；旧`strict_state_anchor`保留v1兼容语义。论文式B按同task/初态组内的`environment_only_sha256`分组。随机临时路径、episode/step ID和采样seed不进入匹配键。

三种口径独立报告：①论文式全部环境状态；②排除初始环境及其重访的非初态环境状态，用于衡量新增信号；③完整Prompt/环境/预算/策略一致的strict诊断，含完整状态及旧非初态子集。各自保留分母、全部key组、size≥2匹配组和非零优势数量，不把旧0%套用到论文式B。`gigpo-strict-v1.json`和原strict估计器用于复现旧结果，不作默认B。原始动作多样性、同/跨episode计数是诊断，不裁掉论文式信号。

```sh
# 只读最新8条轨迹；三种口径同时输出，不训练历史tokens
.venv-prep/bin/python -B -m actor.gigpo \
  --run reports/gigpo-anchor-baseline-001/final --output /absolute/new/offline-audit.json
# 如需原strict历史数值，在上述命令添加 --legacy-strict
# 未来新采样时使用；本轮校正未运行此训练命令
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.multistep \
  --model-path "$BASE" --resume-from training/artifacts/multistep-actor-cispo-004/checkpoint \
  --output training/artifacts/gigpo-new --advantage gigpo --omega 1 --seed 20261023 \
  --samples-per-task 4 --max-rounds 1 --max-steps 4 --max-new-tokens 256
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.gigpo_tests
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m unittest actor.gigpo_scope_tests
```

`gigpo-audit.json`同时保存三种`scopes`、A/B数值、初态/非初态贡献、纯单episode/混合跨episode组贡献和旧strict结果。`--advantage episode`继续走A路径；B只将论文式组合优势传给原`update()`，没有另一套优化器。可见测试仅返回真实stdout/stderr，耗时/hash等元数据保存在带外证据；历史输入不做事后清洗。离线CLI校验旧证据SHA和源文件未变化，旧数据运行身份不全时只读重建并标记局限。

本次成功只是共用研究基础设施验收。最终仍需 A=CISPO+轨迹优势、B=CISPO+GiGPO、C=B+Action-Conditioned Critic 的公平策略学习对照。

下一阶段按 [`真实多文件GiGPO最小实验`](../plans/MULTIFILE_GIGPO_MINIMUM.zh-CN.md)分别测量论文式、非初态和strict口径；旧 [`多步集成计划`](../plans/MULTISTEP_ACTOR_MINIMUM.zh-CN.md)的严格资格只能视作研究诊断，不能当论文B定义。正式7B硬件建议为单卡48GB；未加载7B，24GB不能仅由1.5B显存比例推定足够。
