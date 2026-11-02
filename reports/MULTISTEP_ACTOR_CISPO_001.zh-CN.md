# 真实多步 Coding Actor + CISPO 验收 001

**核心验收通过：真实1.5B Actor自主产生多步文件工具轨迹，独立终局Reward产生非零episode优势，全部多步生成tokens正确进入原CISPO并驱动实际LoRA更新。** 本地CPU/FP32完成，不是仅随机小模型smoke。最终 [机器结果](multistep-actor-cispo-001/final/result.json)、[完整轨迹](multistep-actor-cispo-001/final/steps.jsonl)、[上下文/概率审计](multistep-actor-cispo-001/final/audit.json) 和 [离线独立重评分](multistep-actor-cispo-001/final/offline-regrade.json) 可复核。

## 1. 范围与实现

基于 `e98c095`，固定 `Qwen/Qwen2.5-Coder-1.5B-Instruct` revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`，加载前核验基础权重 SHA256。沿用 rank16/alpha32/dropout0、七类 projection、18,464,768 可训练参数，以及既有 AdamW/CISPO/Checkpoint。实际设备为 **Mac 本地 CPU/FP32，4 threads**。

| 文件 | 实际修改 |
|---|---|
| `actor/multistep.py` | 冻结 behavior 下逐步 Actor 采样、解析、真实文件工具执行、反馈条件输入、独立终局评分、episode 优势、原 CISPO 更新与保存恢复 |
| `actor/rewards.py` | 增加 exact-file 评分模式；保留真实解释器 stdout/stderr；Linux 添加256MiB地址空间限制，原单轮接口兼容 |
| `actor/multistep_tests.py` | 3项针对性测试：显式动作与路径边界、真实工具/隔离评分、所有决策进入更新且历史观察不受梯度 |
| `actor/multistep_report.py` | 原始决策查看、checkpoint payload SHA核验、小证据导出、无模型调用的全终局独立重评分 |
| `actor/README.zh-CN.md` | 真实运行、数据字段、恢复边界与下一阶段说明 |
| `reports/multistep-actor-cispo-001/` | 全部最终轨迹及开发失败尝试、评分、优势、数值审计、训练结果、checkpoint清单 |

没有另写优化器：直接调用 `episode_advantages()`、`update()`、`make_optimizer()`、`checkpoint.save/restore()`。沿用 `tc-actor-step-v1`，补充环境前后完整文件快照、真实工具参数/返回、可见观察、上下文长度、无截断声明、剩余预算和 episode 终止原因。

### 与历史计划的差异

- `plans/MULTISTEP_ACTOR_MINIMUM.zh-CN.md` 的通用 bash 改为受限 `read_file/write_file/run_tests/finish` 文件 RPC。S0 pristine regrade 依赖外部沙箱；本轮复用已验证的本地受限 Python 评分器，在新干净目录独立重放最终文件。未修改 S0。
- 1.5B 的原生 JSON 工具调用在开发中出现围栏、转义与元数据复制错误。最终采用 Actor 自主生成的显式 READ/WRITE/RUN_TESTS/FINISH 文本动作。WRITE 允许描述性首行及一个完整代码围栏的**语法提取**；不推断裸函数为工具动作、不修复代码、不补动作。原始 tokens/logprob 不变。
- 每任务2条/轮、最多2轮，每条最多4次决策、每次256新 tokens；完整一轮已有真实优势方差即停。预算在最终批次采样前冻结。
- 历史计划中的 GiGPO 自然分组统计按本次用户范围延后；本轮没有实现 GiGPO、训练 Critic 或扩展 S0。

## 2. 最终真实轨迹

最终运行：`training/artifacts/multistep-actor-cispo-004/`。两个真实 Python 文件修复任务，**一轮共4条独立 rollout，16次独立 Actor 生成**；每条均4次决策。初始 prompt 不含函数名/实现细节，具体规格与签名必须从真实 READ 观察获知。任务完整测试保存在冻结 manifest，Actor 只能调用前2个可见测试；终局独立执行6个用例。

| episode | 任务 | 决策数 | 实际 dispatch | 终止 | 终局 Reward |
|---|---|---:|---|---|---:|
| e000 | first_index | 4 | READ → WRITE → WRITE → WRITE | decision_limit | 0 |
| e001 | first_index | 4 | READ → WRITE → RUN_TESTS → FINISH | actor_finish | 1 |
| e002 | second_largest | 4 | READ → WRITE → WRITE；step3格式错误，未dispatch | decision_limit | 0 |
| e003 | second_largest | 4 | READ → WRITE → WRITE → WRITE | decision_limit | 1 |

**15次真实工具 dispatch：4 READ、9 WRITE、1 RUN_TESTS、1 FINISH；另1次真实解析失败。** e001 可见测试2/2通过，随后独立终局6/6通过。e003第一次写入含多余围栏/文字的坏文件，后两次 Actor 独立生成完整正确函数，最后独立终局6/6通过。没有因达到预算强制判失败；评分取真实最终文件。

e000/e002 的失败是 Actor 把 `RUN_TESTS\nFINISH` 当作 WRITE payload，最终文件不含所需函数，真实源文件验证失败，Reward=0。没有把文件中的这些单词 dispatch 成额外工具调用。该奖励差异主要反映工具协议/代码产物有效性，**不能推论 RL 提升、算法成功率或复杂 SWE 能力**。

两任务各有成功轨迹：READ 的真实 stdout 包含函数签名与规格；下一次输入保存该 stdout 的完整可见消息和 token IDs，随后 Actor 新生成相应函数的 WRITE。e001 还根据实际写入反馈自主选择测试，再看到真实测试反馈自主 finish。原始 tokens、每次单独生成的 seed、上下文与工具观察均可复核；没有预置动作执行序列。

## 3. Reward、优势与 Token/概率一致性

- episode级 Reward：**2成功、2失败**；每个任务均 `[0,1]`。
- 按 task group 每 episode 只计一次，中心化终局回报为 `[-0.5,+0.5]`；分别回填各自4个决策，**4条episode、16个step优势均非零**。未人工设置优势。
- **394个实际生成tokens全部参与本次策略更新；其中378个来自非首步。** 包含模型实际生成的格式错误、工具动作、围栏/解释和 EOS，而非只训练最后回答。
- 重建16个实际 prompt 的 chat-template token IDs 均完全相等；所有 `input_ids=prompt+generated`、attention全1、action span/mask验证通过。当前 step 的系统/任务/历史assistant/工具观察全部 mask0；不存在 padding计入本轮loss。
- 实际采样是 temperature=1、top_p=1、top_k=0 的完整支持 categorical；记录当场 cached sampling logprob，old/current teacher-force评分使用同一温度、原始IDs和mask，没有替换行为概率。

| 更新前数值检查 | 实测 |
|---|---:|
| frozen-old vs sampled logprob最大绝对差 | 0.0001977682114 |
| 平均绝对差 | 0.0000169820978 |
| 最大 importance-ratio 偏差 | 0.0001977682114（约0.01978%） |
| 原定CPU容差 | 0.001，未放宽 |
| current vs sampled最大绝对差 | 0.0001977682114 |

### 实际 CISPO 更新

| 项目 | 实测 |
|---|---:|
| microbatch / backward 次数 | 16个决策各一次 |
| optimizer.step 次数 | 1 |
| 全窗口生成token分母 | 394 |
| CISPO loss | 0.0172448240146 |
| clip前梯度L2 | 0.212098672986 |
| LoRA参数delta L2 | **0.0320289463894** |
| LoRA最大绝对delta | **0.000009999986105** |
| 首动作更新前后最大logprob变化 | 0.00237274169922 |
| 16个microbatch实际clip fraction | 全部0，ratio接近1，未强制置1 |
| 更新后frozen-old vs sampled最大差 | 仍为0.0001977682114 |
| 更新后current vs sampled最大差 | 0.476373285055 |

使用既有 detached clipped importance weight CISPO，epsilon_low=1、epsilon_high=0.2；所有步骤按整个394-token窗口归一化，不以最后一步替代整条episode，不按step数再次平均。真实ratio未触及裁剪边界；上下界裁剪行为由已有算法测试验证。

更新前 Actor/Behavior 版本均为 `2259b5f7c971ce99ba4627656659bc0648a71d4e949aa7ab6f6d9c9df5c439f7`；更新后 Actor 为 `b948d83a32c615ff6aed5be9a733b12c19ab5355d191d505a91e592f243e73c4`，Behavior保持原值。冻结behavior Adapter字节SHA更新前后均为 `2de2e679fc9a4b1cb3c874a23e9ea87f52be291bd45ac302d80eab7dc2231ca6`。参数和概率证据证明是真实RL更新，不只依据loss非零。

## 4. 隔离、终局评分与恢复

每条 rollout 使用新建临时目录，只有执行器能写 `solution.py`；不提供任意 shell、网络或宿主文件工具。每个工具保留参数、退出状态、stdout/stderr、前后状态hash与 changed_files；完整文件内容也保存，避免只有不可解释hash。

终局只把最终 `solution.py` 的实际内容复制到另一个全新评分目录，使用冻结测试和 `source_is_file=True` 精确源文件模式。代码围栏不会在评分时替文件修复。候选函数在进一步独立的 `python -I` 临时目录内运行，AST/内建函数白名单阻断 imports、dunder/私有属性等；1 CPU秒、3秒wall timeout、1MiB文件限制，Linux另有256MiB地址空间硬限。Mac不声称具备该Linux内存硬限。工具/文件/决策/token预算均有界。基础设施异常为null并停止更新；本最终batch无null。

更新前 `before/` 和更新后 `checkpoint/` 均复用原格式，保存current/behavior标准PEFT权重、tokenizer、optimizer、Python/NumPy/Torch RNG及batch游标。更新 admission 记录后不自动重放批次。

实际释放Actor/optimizer后，从固定基础模型重新构建并恢复：optimizer、RNG、cursor、Actor版本、Behavior版本和同一动作logprob **6项全部精确一致**；消费游标 `batch_consumed=true`。导出时另核验更新前后全部checkpoint payload SHA；两个manifest保存在 `final/before-manifest.json` 和 `final/checkpoint-manifest.json`。随后不加载Actor，按4条最终文件重新启动干净评分器，Reward全部复现为 `[0,1,0,1]`。

## 5. 开发失败记录

三次开发尝试都在更新前中止，原始决策和真实已有评分保留，**没有复用其tokens训练**：

| 尝试 | 已落盘决策 | 原因 |
|---|---:|---|
| development-001 | 8 | 单JSON围栏被拒绝，文件内还有单轮“仅返回代码”提示冲突 |
| development-002 | 7 | Actor复制冗长工具元数据，WRITE JSON转义/格式失败 |
| development-003 | 22 | Actor明确输出WRITE但复述描述性首行/代码围栏，被过严首行解析拒绝 |

最终batch在协议冻结后从新隔离环境重新采集；未重评分旧tokens后直接混入新batch。开发中另发现Darwin不支持本机尝试的RLIMIT_AS/DATA设置，针对性测试先报基础设施失败；最终仅在Linux设置地址空间限制，未将该失败伪装为任务Reward=0。

开发尝试共启动12条rollout，其中9条完成终局评分、3条随进程中止；37个完整决策已落盘。加最终验收，合计16条启动、13条完成、**53次完整决策**。开发过程不计入最终4条on-policy训练样本，也不隐去开发开销。中止时正在生成但未完成的输出不算完整决策。

## 6. 实际命令与产物

项目根目录运行：

```sh
BASE=training/artifacts/gpu-execution-gpu-instance-e59af4d7/base-model-2e1fd397ee46e1388853d2af2c993145b0f1098a
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.multistep \
  --model-path "$BASE" --output training/artifacts/multistep-actor-cispo-004 \
  --max-steps 4
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.multistep_tests
ACTOR_TEST_REPORT=training/artifacts/multistep-algorithm-tests-final.json \
  TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.tests
.venv-prep/bin/python -B -m actor.multistep_report \
  --run training/artifacts/multistep-actor-cispo-004 --regrade \
  --export reports/multistep-actor-cispo-001/final
```

最终命令未显式覆盖的冻结默认值：CPU、samples-per-task=2、max-rounds=2、max-new-tokens=256。前三次命令相同，输出目录后缀分别001/002/003；001用默认max-steps=3，002/003为4。中止均只终止本次开发进程，理由保存在各目录 `interruption.json`。

14项既有测试、3项新增针对性测试通过。大权重留在本地忽略目录，Git保留完整小轨迹/测试/数值/训练证据及checkpoint SHA清单。未租用/连接收费GPU，无API调用，**新增付费计算费用为0**；不把本地电费声称为已知。

最终成功阶段耗时 **357.485834秒（5分57.49秒）**，包含模型加载/权重校验、更新前保存、真实采样/工具/评分、前后概率审计、16次backward、一次step、更新后保存、释放重载和恢复验证。不包含此前3次开发尝试、随后离线重评分和文档/Git操作；没有测量完整工程会话墙钟，不能把5分57秒声称为全部开发时间。各次生成耗时均保留在原始JSONL/run.log。

## 7. 验收与 Todo

| 验收项 | 状态 |
|---|---|
| 两任务、每任务至少两条独立rollout | **通过**，2×2 |
| 每任务至少一条有效多步轨迹；后续生成实际接收前步观察 | **通过**，两任务均有4决策成功轨迹，16个prompt重建/反馈审计通过 |
| 真实工具执行、rollout隔离、独立终局Reward | **通过**，15次dispatch、独立评分与离线重评分一致 |
| 同一冻结行为策略、真实采样概率、mask/attention/logprob对齐 | **通过** |
| 非零优势驱动多步tokens的真实CISPO参数更新 | **通过**，16步/394tokens，16次backward+1次step，LoRA delta>0 |
| 更新前后权重、optimizer/RNG/游标保存恢复 | **通过** |
| CUDA多步、复杂仓库/任意shell工具、大规模效果评估 | 未执行，非本轮CPU最小验收结论 |
| GiGPO双层优势、自然非初态锚点覆盖率 | **未开展，按要求留到下一项** |

- **已完成 / P0：** 真实多步闭环、全步骤策略数据、独立终局奖励、原CISPO更新、保存恢复、报告与Git交付。
- **未完成 / 下一步最高优先级：** 实现GiGPO双层优势估计，并在新鲜真实on-policy Coding轨迹中测量自然非初态有效锚点的决策/token覆盖率。
- **后续研究：** 冻结GiGPO协议之后再考虑Critic实验；本次未训练Critic。

## 8. 提交标识

基线 `e98c095`。本报告和实现共同提交，最终交付hash见交付回复；仓库内用以下命令获得该报告交付提交的完整hash，避免在Git对象内部伪造自身hash：

```sh
git log -1 --format=%H -- reports/MULTISTEP_ACTOR_CISPO_001.zh-CN.md
```
