# 第一次 GPU 训练准备报告

日期：2026-10-21。范围：项目二 `trajectory-critic` 的离线数据与训练工程。

## 1. 结论与下一次操作

**第一次真实参数训练的工程、正式数据、固定模型和评估协议已经准备完成。推荐租用一张 RTX 4090 24GB，
配32GB CPU内存、6 vCPU、50GB可用SSD，预留2–8小时。**
显存租赁下限为24GB；更充裕方案为A100 80GB，预设microbatch=2、累积8，保持有效batch=16。
这些是基于具体模型、实际分词长度和实现路径的资源规划，**不是GPU实测**。

已生成正式便携数据：

```
training/artifacts/critic-v1/8702da81749d0851/
training/artifacts/critic-v1-8702da81749d0851.tar.gz
```

数据包SHA256：`2028eea1b106cbf4b76c9d63fb926c8f153eb57d9ce807df26e97c6fbe7083e5`。
完整安装、权重下载、GPU smoke、恢复和评估命令见 [`training/README.md`](training/README.md)。
环境与数据准备后，正式入口就是：

```bash
bash training/launch.sh \
  --dataset training/artifacts/critic-v1/8702da81749d0851 \
  --output training/outputs/critic-first-001
```

本阶段无新Rollout、无GPU租赁、无1.5B模型权重下载、无大规模CPU训练。
历史快照和原始证据均保留，项目一源代码与基础设施未被修改。

## 2. 真实数据及独立性审计

输入是冻结快照 `data/0b543e15ef46e1a5` 的855条Continuation和82组preferences，
并重新读取对应Checkpoint、实际Agent轨迹、patch和Pristine Regrade证据。

| 实际覆盖单位 | 数量 |
|---|---:|
| 有效Continuation | 855 |
| 成功 / 失败 | 308 / 547 |
| 不同任务 | **25** |
| 不同仓库 | **10** |
| 不同父前缀 `parent_run_id` | **150** |
| 不同Checkpoint fingerprint | 564 |
| 严格决策状态 `state_id` | 565 |
| 同状态、不同首动作、相反终局Reward | **82个状态，各取1对** |
| 拥有严格对照的任务 | **11** |
| 重新核对哈希的独立证据文件 | **7,113** |

`state_id` 复用既有定义：Checkpoint fingerprint＋实际恢复的决策上下文＋行为模型配置＋预算。
Checkpoint数量不等于严格状态数，因为同一Checkpoint还可能有不同的比较条件。
重新核对了全部855份原始轨迹与reward.txt，以及564个Checkpoint状态；没有用空缺评测当作reward=0。
patch文件经原证据SHA核验；patch内容不额外插入主模型输入。

### 任务与对照分布

完整task_id、父前缀数、状态数、分配见 `training/split-manifest.json` 和
`reports/training-data-summary.json`。下表使用commit前缀简写：

| 仓库 / task commit | 条数 | 成功 | 严格对照 | split |
|---|---:|---:|---:|---|
| NodeBB 1ea948 | 24 | 0 | 0 | train |
| NodeBB be43cd | 24 | 0 | 0 | train |
| Ansible 106909 | 48 | 38 | 6 | train |
| Ansible 526052 | 37 | 31 | 1 | train |
| Ansible 9a21e2 | 24 | 0 | 0 | train |
| Ansible cd473d | 48 | 14 | 10 | train |
| Element 44b988 | 48 | 19 | 16 | train |
| Element cf3c89 | 24 | 0 | 0 | train |
| Element dae13a | 24 | 0 | 0 | train |
| Element ec0f94 | 35 | 24 | 4 | train |
| Flipt 524f27 | 24 | 0 | 0 | train |
| Flipt 6fe76d | 48 | 21 | 13 | train |
| Vuls cc63a0 | 48 | 9 | 7 | validation |
| Teleport af5e25 | 24 | 0 | 0 | train |
| Teleport b8fbb2 | 39 | 5 | 2 | train |
| Teleport fb0ab2 | 48 | 48 | 0 | train |
| OpenLibrary 798a58 | 24 | 0 | 0 | validation |
| OpenLibrary fdbc0d | 48 | 32 | 14 | validation |
| Navidrome 3982ba | 24 | 0 | 0 | test |
| Navidrome 557305 | 24 | 0 | 0 | test |
| Navidrome b39805 | 48 | 21 | 7 | test |
| Qutebrowser 0fc6d1 | 24 | 0 | 0 | test |
| Qutebrowser 85b867 | 48 | 46 | 2 | test |
| Qutebrowser 8cd067 | 24 | 0 | 0 | test |
| Tutanota 518182 | 24 | 0 | 0 | train |

### 隔离与统计边界

固定仓库级划分，不随机按轨迹分割，也不把同一任务的不同前缀拆开：

| split | 仓库 | 任务 | 条数 | 成功 / 失败 | 对照 |
|---|---:|---:|---:|---:|---:|
| train | 6 | 16 | 543 | 200 / 343 | 52 |
| validation | 2 | 3 | 120 | 41 / 79 | 21 |
| test | 2 | 6 | 192 | 67 / 125 | 9 |

仓库列表在 `training/config.json` 中显式冻结。审计任务、仓库、父前缀、Checkpoint、严格状态、
规范化完整轨迹、完全相同任务prompt及非空patch hash，**跨split重叠均为0**。
空patch不是有意义的重复代码，不作为连接不同任务的依据。
发现1组完全相同的首动作可见输入，没有相反标签；在每个任务内部按相同输入组反向计数加权，
避免重复记录增加该输入的总训练权重。state视图的重复状态同样按组加权，保留观察到的收益分布。
近似相同轨迹没有被假装成独立试验；它们由任务/仓库/父前缀隔离与任务宏指标控制。

这足以进行第一次真正的未见任务/未见仓库**探索性测试**，但不是高精度泛化结论：

- 192条测试轨迹只有6个任务、2个仓库；4个任务全失败。
- 9个排序对照只来自Navidrome和Qutebrowser各一个任务，不能按9个独立任务计算置信度。
- validation也只有3个任务；仅用它从预先固定的3个epoch选最佳，不做无限超参搜索。
- 两轮补采的选择条件不同于原始采样；预测的是已选择数据/行为策略/预算下的收益，不是所有代码Agent的普遍成功率。
- 仓库级隔离不能消除基础模型预训练中可能见过开源代码的污染；没有把它声称为全新代码基准。

## 3. 正式数据格式与时间边界

新目录含12份 `split.view.jsonl`、3份 `split.pairs.jsonl`、config、manifest、summary。
全部约165.8MiB，Git忽略。manifest含逐文件SHA256与全部sample→split映射。
代码与构建配置参与版本摘要；相同版本目录不覆盖。`data/CURRENT.json`及历史原始快照不改动。

每条训练记录包含：

- sample/task/repository/parent/state/Checkpoint/action身份、视图类型；这些顶层身份不直接串入模型文本。
- `input`：Checkpoint初始预算、实际可见消息、截至预测点的Continuation动作/反馈。
- `label`：独立终局Reward，仅用于监督。
- `sample_weight`：任务等权、相同可见输入组去重复权重；归一化均值为1，不按类别重加权。
- `source`：原始快照、来源记录、patch hash及“完整Continuation收益非动作因果信用”的作用域。
- `diagnostics_only`：最终patch是否存在、最终调用数、终止类型；仅供显式后验诊断基线使用。
- `tokenization`：原长度、保留长度、任务/动作截断标记。

可执行动作来自实际assistant tool_calls；没有记录未采样候选动作集合，因此不伪造“可用候选池”。
保留工具名/参数、消息正文和实际已生成的reasoning，去掉provider extra、usage、时间戳、随机tool ID和exit消息。
不额外加入Checkpoint工作区中Agent尚未读到的文件；Critic只拿Agent当时已经看到的上下文。

| 视图 | 可见边界 | 用途 |
|---|---|---|
| `state` | 恢复完成、尚未选择新动作 | 状态价值对照；同状态不同结局是正常标签不确定性 |
| **`first_action`** | 状态＋首个assistant动作，未执行首动作、无首动作工具返回 | **第一次正式训练主目标** |
| `prefix3` | 前两轮实际动作和返回＋第三动作，未见第三动作返回 | 执行中评价扩展，另开实验，不与主视图混合扩增 |
| `full_suffix` | 完整Agent后缀，去exit和独立评测元数据 | 后验信息对照，不能替代早期决策Critic |

prefix3训练集542条，另1条不足三个assistant动作，被明确排除；不以终止后的较短后缀冒充第三步。
validation/test该视图各120/192条。其它视图均保留原543/120/192条。
预算字段明确是Checkpoint时的原始continuation envelope；prefix3不拿最终用量推算当时剩余预算，
已观察动作数可从消息计算。未知的实时剩余wall time没有补造。

只有 `training/data.py:sections()` 的字段白名单构造模型输入，Trainer不序列化整行。
最终Reward、Pristine Regrade反馈、patch hash、终止、最终调用/花费、源文件路径都不进入主输入。
修改855条记录的终局信息及首动作之后的反馈不会改变state/first_action输入，已通过回归测试。
真实执行过程中已观察到的测试失败允许保留；独立重评测试输出一律不插入消息。
full_suffix天然可能包含Agent自己看到的最终测试/提交线索，因此其成绩单独解释为后验对照。

## 4. 首版Critic的确定方案

### 模型与训练方式

首选 **`Qwen/Qwen2.5-Coder-1.5B-Instruct`**，Apache-2.0开放权重，
固定revision **`2e1fd397ee46e1388853d2af2c993145b0f1098a`**。
1,543,714,304参数；28层，hidden1536，12个Q头/2个KV头，原生上下文32,768。

选择依据：代码专用预训练和指令微调适合源代码、修复命令与工具消息，Qwen tokenizer/Transformers/PEFT路径成熟；
1.5B可在24GB单卡进行8K QLoRA。真正独立训练任务仅16个，3B/7B增加成本和拟合空间，
现阶段收益依据不足；0.5B更便宜但代码/长工具输出理解容量更有限。
这是对第一版的工程选择，不把模型卡中的代码能力宣传当作Critic能力实测。

必要的模型备选仅为 **Qwen2.5-Coder-0.5B-Instruct**（494,032,768参数，
revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`），限实际训练证明1.5B成本/延迟不合需求时另建版本。
**本次可直接启动的正式配置固定为1.5B**；没有默默切换为0.5B或传统分类器。
显存问题优先使用已提供的充裕GPU档，而不是自动修改模型或实验定义。

架构采用 `AutoModelForSequenceClassification(num_labels=1)`，复用decoder backbone，
在最后一个非padding token的隐状态上使用1536→1标量score head，sigmoid输出成功概率。
没有生成“成功/失败”文本，也没有计算每个token的全词表LM logits。
输入为任务说明、时间点和初始预算＋按顺序的可见工具历史＋单独保留的当前动作，使用确定性JSON文本封装。

**训练方式为NF4 double-quant QLoRA**：

- base线性权重4bit冻结，BF16计算；embedding/norm按PEFT准备路径保持FP32。
- q/k/v/o、gate/up/down七类投影LoRA，rank8、alpha16、dropout0.05。
- 约9,232,384个LoRA参数，score head另1536参数，显式保留非量化且随adapter保存。
- AdamW FP32优化器状态，LR=1e-4、weight decay0.01、10% warmup、cosine、梯度裁剪1。
- seed=20261021，有效batch16，3epochs / 102更新，验证宏Brier选最佳。

全参数训练会更新约15亿参数，而训练只有16个任务，不合理增加优化器显存和过拟合风险。
普通BF16 LoRA也能用于此规模，但本次固定QLoRA以给8K激活和24GB租赁留出更稳定空间。

### 监督目标与损失

训练 **P(终局成功 | 可见状态、首动作、固定预算、已采样Continuation策略)**：

```
z = score(last_visible_hidden_state)
p = sigmoid(z)
L = mean(sample_weight * BCEWithLogits(z, terminal_reward))
```

任务总权重相等，重复可见输入的总权重不膨胀。microbatch=1也保留权重缩放，
不会因在单样本内除以sum(weights)导致任务权重失效。梯度累积由Trainer正确缩放，已有小网络契约验收。
不做类别权重重平衡，以免改变成功概率估计目标。

**第一轮不加pairwise训练损失**。全局82对只有11个任务，训练可用52对，且来源经过选择；
复用这些轨迹制造更多pair或把它们笛卡尔展开不增加独立信息。
它们已经以各自终局标签参与BCE，单独保留pair索引用于冻结评估。
同状态相反结局提供相对价值的观察性证据，不能证明首动作有确定因果作用。
历史cf-076同首动作也能产生相反结局，这一事实进一步支持概率监督而非因果归因。

未来Agent可将候选动作附到同一个可见状态上，用p值进行探索性排序；随着真实工具反馈到达可再次估值。
同状态差值和连续状态价值变化可作为后续信用分配的候选信号，但本轮不保证动作因果贡献、
未采样动作泛化、跨策略校准、reward shaping改善或在线Agent成功率提升，也未实现CISPO/GiGPO。

## 5. 实际Token分布与截断

使用上述固定revision的真实tokenizer统计，是**本地实测分词长度**而非字符近似。
主训练视图未截断长度：

| 分位 | tokens |
|---|---:|
| min | 2,543 |
| P25 | 4,512 |
| P50 | 7,984 |
| P75 | 12,630.5 |
| P90 | 23,432.2 |
| P95 | 30,716.7 |
| max | 55,379 |

8K接近中位数，保留大部分短前缀而使第一次单卡训练可控；追到P90需约24K，
会明显增加激活/注意力成本，且不能解决任务仅16个的监督限制。
固定cap8192：任务/说明最多2048tokens（首75%、尾25%），当前动作最多2048（首尾各半），
剩余空间留给历史（首20%、尾80%）；被省略部分插入明确marker，末尾预测指令始终保留。
不按Reward、成功或终止类型决定截断位置。

- train.first_action：298/543条发生某部分截断，任务说明87条、当前动作31条被截断。
- 截断可能丢失任务中段约束、早期/中段文件读取和长写码命令中段，确实限制可学信息；
  动作被截断不被包装为“完整理解了动作”。
- 原始可见输入保留在JSONL，未来可用另一个冻结长度实验重新分词，不需要恢复原始云端任务。
- 主训练每epoch实际保留3,560,162tokens，3epoch约10,680,486tokens。
- prefix3更长；full_suffix训练中位30,752tokens，543条全部需要截断。
  其结果不能与首动作评价混报为同一个任务。

## 6. 评估协议与已完成简单基线

工程输出覆盖：pooled Brier/log loss、AUROC、AP、10-bin ECE、固定0.5阈值准确率，
逐任务所有指标、macro-task Brier/log loss、同状态pair排序准确率（相等计0.5）与概率margin。
主选择指标为validation macro-task Brier，不用训练accuracy选择模型。
置信区间以task-cluster bootstrap给出，仅做描述性参考；不按轨迹IID推算显著性。
逐任务单类别时AUROC/AP按定义返回null，不伪造可比较的AUROC。

已实际训练轻量逻辑基线（不是替代Trajectory Critic）：

- constant prior：训练任务等权成功率。
- visible_shallow：输入长度、上下文/动作/工具数量、可见patch/test命令信号和初始调用预算；没有最终信息。
- POSTERIOR_ORACLE：再加入最终patch存在、最终调用数、Submitted；仅作为后验捷径诊断，**不可部署/不可当主基线**。

| 基线 | validation macro Brier | test macro Brier | test AUROC | test pair |
|---|---:|---:|---:|---:|
| constant prior | 0.203656 | 0.181315 | 0.5000 | 0.5000 |
| visible_shallow | 0.178501 | 0.176257 | 0.7214 | 0.5556（5/9） |
| 后验oracle（违规输入，仅诊断） | 0.057928 | 0.032506 | 0.9885 | 1.0000 |

这解释为何必须禁止最终patch/预算耗尽捷径，也说明整体AUROC不错仍可能不能排序同状态动作。
完整指标、基线参数、逐任务结果、聚类区间见 `reports/training-baselines.json`。
这些基线已固定；没有据测试结果进行特征搜索或调整模型配置。

**预先确定成功标准：**

1. 工程通过：真实1.5B NF4在8K输入完成GPU反向传播、有限loss、保存/恢复，正式训练102步结束，
   最佳adapter可重载并输出完整逐条验证/测试预测与真实GPU显存/时间记录。
2. 探索性结果预测信号：冻结测试macro-task Brier同时优于constant prior与visible_shallow；
   同时报告log loss/ECE和所有任务，不能只选pooled AUROC漂亮的图。
3. 探索性决策排序信号：测试pair准确率>0.5，并逐任务展示margin/排序；9对、2任务不足以声称已证明信用分配能力。
4. 如果只工程成功或只超过constant而未超过shallow，结论写“尚未证明语义Critic增益”；
   如果只有full_suffix强，不能写成执行中Critic成功。

第一次只训练first_action。state/prefix3/full_suffix的原始可训练导出和同一加载接口已提供；
这些是另建固定配置版本的辅助实验，不在第一轮自动混入或重复扩增数据。

## 7. 显存、磁盘、时长与费用核算

所有显存数字为GiB量级规划，不是实测峰值。`training/resources.py`可重算
`reports/training-resource-estimate.json`。

### 默认microbatch1、8192tokens

| 项目 | 估算与依据 |
|---|---|
| 原始BF16全权重 | 约2.88GiB；磁盘约3.1GB |
| NF4线性权重payload | 非embedding约13.10亿参数×0.5byte，约0.610GiB |
| double quant scales | 约0.020GiB，另留模块元数据余量 |
| 冻结embedding | 233,373,696参数×4bytes，约0.869GiB；PEFT准备后并非全部权重都是4bit |
| norms、score和量化元数据 | 少量额外，base驻留合计约1.5–1.8GiB |
| LoRA/head参数、梯度、Adam一二阶状态 | 约0.138GiB（FP32各4bytes，合计16bytes/参数） |
| checkpoint边界激活 | 28×8192×1536×4bytes，约1.313GiB，仅为激活的一部分 |
| 全部激活/重计算/MLP/SDPA/临时dequant workspace | 规划4–10GiB，**包括**上述边界激活；不是仅算一张hidden tensor |
| CUDA/context/allocator/碎片余量 | 另留3–5GiB |
| 稳态总规划 | **约9–18GiB；租赁规格仍要求24GB** |

必须使用SDPA及gradient checkpointing，禁用KV cache。没有eager attention的全层S²矩阵持久保存，
没有逐token词表logits。若框架或硬件导致退回不同attention kernel，峰值会变，必须以真实smoke为准。
累积16不等于同时保留16个样本激活；microbatch2充裕档的激活约随batch增大，
不将经济档9–18GiB估计套到该档。A10080提供足够余量和更大microbatch以提高利用率，
实际加速比依赖NF4/SDPA内核，未验证。

| 配置 | 经济型（首选） | 充裕型 |
|---|---|---|
| GPU | RTX4090 单卡 | A100 单卡 |
| 显存下限 / 推荐 | 24GB / 24GB独占 | A10040GB可作为容量下限；推荐80GB |
| microbatch / accumulation | 1 / 16 | 2 / 8 |
| 配方 | `--profile economy`（默认） | `--profile roomy` |
| CPU | 最少4核，推荐6核 | 推荐8核 |
| RAM | 最少16GB，推荐32GB | 最少32GB，推荐64GB |
| 可用磁盘 | 最少30GB，推荐50GB | 推荐50GB |
| 软件 | Linux x86_64、Python3.11、driver>=550、torch2.6.0 cu124、bnb0.45.2、Transformers4.48.3、PEFT0.14.0 | 相同 |

102次optimizer更新，约1629次训练microbatch（经济档），验证每epoch120条，终评validation/test共312条。
具体loader将每epoch543条真实记录补入1个单token零loss sentinel到544，因此实际为1632次microbatch，
另有3个padding tokens。它不重复采样轨迹或增加标签，真实样本权重等比例校正；
完整累积窗口使Transformers4.48的epoch/恢复步数算术一致，避免不完整尾窗口导致恢复时跳错样本。
保留最多2个完整恢复checkpoint；每份估约121MiB，加最终adapter约35–40MiB。
预留1GiB运行输出足够首轮通常开销；50GB磁盘主要留给CUDA/PyTorch依赖、基础权重缓存、数据和安装临时空间，
不是误把4bit驻留大小当作模型下载磁盘需求。数据约166MiB，不需要上传所有历史jobs。

### 时间与费用：规划，非实测

用4090有效训练吞吐**假设**500–2000 tokens/s，则10.68M训练tokens约1.5–5.9小时；
叠加分词、安装/下载、smoke、验证和终评，预算 **2–8小时**。
该吞吐区间不是供应商保证或本项目benchmark；短smoke有启动偏差，应结合正式训练前几步重新估算剩余时间。
A10080 roomy预算1.5–6小时，同样未经实测，不保证一定比4090便宜。

2026-10-21读取Runpod公开pricing页面（页面更新2026-10-08），其结构化报价：

- RTX4090 Community USD0.34/h、Secure USD0.89/h：2–8小时GPU费USD0.68–7.12。
- A10080 PCIe Community USD1.19/h、Secure USD1.79/h：1.5–6小时GPU费USD1.79–10.74。
- 不含存储/传输/税，库存、区域和实际CPU/RAM配额要以租机页面为准；未购买或创建实例。

推荐先以**4090 24GB、8小时、约USD8–10总预算余量**准备首轮，而不是为1.5B任务默认租H100。
这里的总预算余量不是硬性收费上限或账单；实际计时与费用在GPU训练后补报。

## 8. 本地验收与GPU待验收

本地已实际完成：

- 855条真实证据审计、82对状态/动作/标签关系校验；版本化导出与8项跨集合重叠检查。
- 全855条主输入再加载/分词核对，16份便携文件hash检查；JSONL标签与collator顺序一致。
- 5项自动测试全部通过：未来信息变更不影响主输入、prefix3时间边界、真实分词/批处理/截断、
  ties及任务宏指标、极小随机Qwen的LoRA/head/梯度累积/Trainer完整保存恢复与adapter重载。
- 简单基线实际拟合及评估，资源估算脚本执行；训练/评估CLI可加载，shell入口语法通过。
- 独立训练数据包已实际打包，可单独迁移到GPU机器。

机器记录：`reports/training-local-acceptance.json`、`reports/training-preflight.json`。
本机只下载了固定分词器和轻量验收所需的软件包，没有基础模型权重；
测试的随机约4K参数网络只验证工程契约，**不代表1.5B训练成功**。

租机后的必验项目已写成可执行命令：CUDA/BF16/NF4内核检查 → 实际1.5B满8K的2步smoke →
checkpoint-1恢复 → 正式102步 → 最佳adapter重载 → 冻结独立任务测试。
smoke输出真实peak allocated/reserved和耗时；在本阶段这些数值均标记为未测量，没有虚构GPU成功。

## 9. 交付清单与参考依据

- 数据构建/格式/时间边界：`training/build_dataset.py`、`training/data.py`。
- 固定模型、profile和依赖：`training/config.json`、`training/profiles.json`、`training/requirements-gpu.txt`。
- 模型/训练/评估/轻验收：`training/model.py`、`train.py`、`evaluate.py`、`metrics.py`、`preflight.py`、`tests.py`。
- 基线/资源/便携包：`training/baselines.py`、`resources.py`、`bundle.py`。
- 冻结划分及统计：`training/split-manifest.json`、`reports/training-*.json`。
- GPU完整操作：`training/README.md`、`training/launch.sh`。
- 大型训练输入、bundle、weights/cache/outputs通过Gitignore排除；敏感信息继续留在仓库外。

核对过的外部依据：

1. [固定模型卡](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/blob/2e1fd397ee46e1388853d2af2c993145b0f1098a/README.md)
2. [模型配置](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/blob/2e1fd397ee46e1388853d2af2c993145b0f1098a/config.json)
3. [Runpod公开价格](https://www.runpod.io/pricing)，仅作2026-10-21规划参考。
