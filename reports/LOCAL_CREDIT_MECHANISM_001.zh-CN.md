# 非初态 GiGPO 与动作条件 Critic：实际诊断记录

2026-10-27；独立 worktree `trajectory-critic-local-credit`，分支 `research/local-credit-critic`，起点 `7c4e4d7`。本记录随真实执行追加，不把尚未完成的实验写成结果。

> **后续002已完成：** 在四个真实未修复状态上，24/24真实7B续跑10成功/14失败，4/4状态均有动作回报差异；但终局Critic独立开发/测试排序仍失败，未启动B/C、0 Actor更新。含raw common的92MB原始包已安全回Mac并核验，原GPU已关机。详见[独立002报告](UNREPAIRED_TERMINAL_002.zh-CN.md)；以下001结果保留，不与002合并分母。

## 1. v3.1 全四轮离线结果（已实际执行）

程序 `training/analysis/local_credit_diagnosis.py` 单次打开原始归档，读取四轮完整 steps、GiGPO audit、最终 mask/结果、两轮实测梯度对照。所选成员 SHA256 与恢复目录内部 manifest 核对；所有步骤 schema、behavior hash 和完整 anchor 逐条核验。重算整个 environment scope 与原 audit 完全相等，包括全部 A_S；没有新评分、采样或参数更新。

最终分析文件：`reports/local-credit-diagnosis-002.json`。`001` 是未包含实际执行动作字段/预算逐字段分解的先前分析，数字结论相同；不将两份分析视为独立实验。

### 完整非初态分母

轮次0/1对应研究记录的第1/2轮。

| 批次 | 非初态决策/Token | 环境组 | ≥2 occurrence组 | 跨Episode组/决策/成对匹配 | 不同原始动作组 | 不同实际分派参数组 | 混合回报组 | 非零A_S/有效训练Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A/0 | 127 / 19,456 | 37 | 36 | 0 / 0 / 0 | 36 | 36 | 0 | 0 / 0 |
| A/1 | 135 / 21,061 | 40 | 40 | 2 / 9 / 10 | 40 | 40 | 0 | 0 / 0 |
| B/0 | 127 / 19,456 | 37 | 36 | 0 / 0 / 0 | 36 | 36 | 0 | 0 / 0 |
| B/1 | 138 / 21,478 | 37 | 37 | 2 / 9 / 10 | 37 | 37 | 0 | 0 / 0 |

这些非初态 Token 全部通过最终数值 mask，但局部优势为零，所以 **GiGPO 非初态有效信用训练 Token 仍为零**；它们仍可能受到 A_E 的训练信号。A/0 与 B/0 是同一初始策略和配对采样，不能将重复出现的模式视为独立复现。

### 零信号的直接原因

- B/0：36个同Episode重访组包含126决策/19,454Token；另1个单次组为1决策/2Token。γ=1终局回报在同Episode每次访问相同，故组内中心化必为零。
- B/1：35个同Episode组包含129决策/21,447Token；仅2个跨Episode组包含9决策/31Token，回报均为1。这两个组都是Bits已经修好的文件状态：TEST与FINISH，另有一次READ；不是修复决策的成败分叉。
- B/0与B/1分别有221/222个“不同原始动作”成对比较，但不同动作且不同回报的比较均为0。pair数高度依赖同轨迹重访，不是独立动作试验数。
- A/1亦只有两个跨Episode非初态组，9决策全部同回报；无遗漏的非零优势。

**回答主问题：直接瓶颈是有回报差异的跨轨迹状态覆盖不足；已有动作多样性没有配上可识别回报差异。没有发现当前 A_S 的算法计算错误。** 这不证明所有可能非初态动作的真实价值相同，只说明本批观察无法识别。

## 2. 当前分组是否满足研究所需状态一致性

当前GiGPO冻结定义使用同task/初始仓库/behavior batch内的精确环境全部occurrence；完整文件、执行器/runtime身份确实相同，未发现通过近似文件匹配合并不同环境。算法实现与该定义一致。

但 **精确环境不是完整决策状态**：消息历史、可见工具输入、剩余决策/Token/墙钟时间没有进入environment key。四轮所有≥2 occurrence非初态环境组都有可见历史或预算差异；完整 `decision_anchor_sha256` 的匹配对为0，包括初态。初始Episode的剩余墙钟值本身已不同，例如B/1前两条为1799.8904449329711s与1799.898738835007s；后续状态还同时出现消息、剩余决策及生成Token差异。

因此，当前B的分组能复现环境抽象下的GiGPO重加权，**不能直接充当 Q(s,a,b) 的严格同状态受控动作对照**。这里不把环境抽象称为实现bug，也不通过删除budget字段、墙钟取整或近似语义分组制造非零信号。最小修正落在受控数据采集：从同一闭合快照恢复，动作前的文件、消息、工具、预算、runtime和后续策略必须逐值相同。

## 3. 初态/非初态实际梯度贡献

沿用原实测同策略、同批次、同mask梯度，不额外运行GPU：

| B批次 | 总差L2 | 初次动作投影 | 初态重访投影 | 非初态投影 |
|---|---:|---:|---:|---:|
| 0 | 0.002642196 | 3.435% | 96.556% | 微小数值残差，A_S全零 |
| 1 | 0.003249010 | 2.689% | 97.312% | -0.001386%，A_S全零 |

投影为dot(类别差向量,总差向量)/总差范数平方，不是方差解释度。非初态的小残差不能作为GiGPO信用信号。B/0初态非零A_S覆盖80决策、最终有效10,466Token；B/1为53决策、4,728Token；原始生成Token覆盖10,468/4,729与最终mask分母应区分。

## 4. 已实际训练的历史动作条件轻量探针

`training/analysis/action_conditional_probe.py` 复用冻结855条Continuation（543/120/192）和82候选对照（52/21/9），训练三个预定轻量线性探针：state-only、state+action BCE、BCE+pairwise。固定600步、lr=.03、L2=.02、128维动作词hash、pair权重1；无参数搜索。状态及budget特征在同一对照两侧逐值相等，避免动作长度改变状态截断。跨split任务/仓库/父前缀/状态重叠检查为0。

证据：`reports/action-conditional-probe-001.json`，含模型参数、全部任务结果、AUROC/AP/Brier/ECE与描述性任务聚类区间。

| 留出集/模型 | 同状态排序 | AUROC | AP | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| validation state-only | 21/21平局，计0.5 | .5914 | .4710 | .2319 | .1166 |
| validation state+action BCE | 10/21 | .6190 | .3906 | .2817 | .2672 |
| validation BCE+pair | 9/21 | .5437 | .3595 | .3223 | .3035 |
| test state-only | 9/9平局，计0.5 | .6522 | .5234 | .2283 | .1201 |
| test state+action BCE | 6/9 | .6759 | .5358 | .2427 | .1924 |
| test BCE+pair | 6/9 | .6898 | .5444 | .2577 | .2077 |

state+action BCE排序任务聚类95%区间：validation [.3571,.7143]、test [.5,.7143]；pair模型test区间[0,.8571]。validation两任务pair准确率相同导致bootstrap退化为单点，绝不据此声称高置信。每个留出split只有两个有对照任务；这些测试数据此前研究已看过，不是全新盲测。

贡献诊断：test state-only跨状态AUROC=.6524而同状态=.5；BCE+pair跨状态=.6898、同状态=.6667。跨状态比较8366对、同状态仅9对且高度依赖，不能解释成因果贡献百分比。全局预测改进不等于可靠动作价值；验证排序未超过随机平局基线，测试样本也不足。目前历史数据探针**未通过可靠动作区分证据要求**，不能凭6/9给在线C提供“已验证Critic”。历史82组的服务模型revision、种子、runtime及采集时间混淆限制继续有效。

## 5. 真实7B受控续跑（24/24完成）

- 固定输入 `training/artifacts/local-credit-controls-001/controls.json`，共4状态、8个原始真实EDIT干预、3共享续跑Seed=24次；173个去重blob，全部输入约2.5MB。
- 按B/0原顺序取每任务第一个非初态且剩余决策≥2的状态；取该任务原顺序前两个不同实际EDIT，不读取reward挑动作。候选不是该状态新鲜on-policy样本，因此不进入Actor训练，不把干预的Token算成合法GiGPO训练Token。
- `actor/local_credit_controlled.py`：原raw 7B common、原函数EDIT协议、完整快照/消息/预算/runtime严格恢复并核对完整anchor；相同后续策略和逐决策种子。干预消耗一个决策、实际动作Token及墙钟预算；后续Actor真实生成。只执行环境私测终局评分，不使用历史终局标签替代新结果。
- 四份精确文件树恢复、八个动作解析/Token预算和四个完整anchor hash本地检查通过。复用实例`gpu-instance-f7cfb46e`、原runtime/模型/raw common；未租新实例，未重新验收基础设施。
- **24/24真实续跑、215次动作（24次历史干预＋191次新鲜Actor决策）、3/24成功、21/24失败，Actor/optimizer保持不变，0 step。** Token预算消费38,401，其中历史干预7,476、新鲜7B生成30,925；不把干预Token算作本轮新生成。运行耗时1,928.877秒（32分8.877秒）。

| 非初态/任务 | 动作0成功 | 动作1成功 | 经验Q差（动作1−动作0） | 经验平局 |
|---|---:|---:|---:|---|
| s00 / bytes边界 | 3/3 | 0/3 | -1 | 否 |
| s01 / singular双s | 0/3 | 0/3 | 0 | 是 |
| s02 / split零边界 | 0/3 | 0/3 | 0 | 是 |
| s03 / Bits负索引 | 0/3 | 0/3 | 0 | 是 |

bytes给出三个配对Seed下一致的真实动作差异；其他三个状态未出现候选动作的终局回报差异。**有对比信息的是1/4状态、1/4任务，而不是24个独立动作对照。** 两动作的条件Seed二项95%区间分别为[.2924,1]和[0,.7076]；三重复配对sign-flip双侧p=.25，不能把经验差-1当作已精确识别的总体Q差。

### 进一步回溯：为何只有一个有效对照

`reports/controlled-failure-audit-001.json`实际读取24份干预/后缀，`reports/controlled-injection-regrade-001.json`另对4个干预前和8个干预后冻结文件树执行Mac pristine私测（同harness SHA，平台不同，单列为分析评分，未替换Linux终局reward）：

- bytes在干预前**已修好**，动作0保留正确状态，动作1破坏边界/格式，分析私测1→1/0，与真实后缀3/3→0/3一致。因此它验证的是保持修复与回归破坏的差异，**不是本轮学会从未修好状态中选择成功修复**。
- singular/split/Bits干预前为0，两个候选干预后仍为0；没有被掩盖的即时正确修复。singular的6条后缀最终文件均不同于干预后文件、共35次后续EDIT，但仍有词形回归错误；split有5/6最终文件与干预后相同、惰性/返回形状错误仍在。
- Bits一个候选含`Bits.__getitem__`末尾多余反引号，3/3真实返回`tool_error: symbol not found`；另一个候选执行ok却不改变该克隆文件状态。两个候选都未修复私测的bool索引TypeError要求。工具失败完整保留，不能将它们写成两种已应用patch。

所以本轮“前两个历史EDIT”候选策略并不足以提供有效修复动作覆盖；不是仅靠增加相同Seed重复或更大的Critic就能解决。下一版生成器已增加显式`--candidate-policy successful-changing-edit`：只接受原记录中实际执行ok且改变文件的EDIT，不按终局成功率筛选；它是新版本选项，**没有替换本批失败候选或追改分母，尚未执行下一批**，也不保证保留下来的两个动作一定有回报差异。

bytes的6个回报可产生非零“受控组内中心化数值”；这证明受控非初态存在可观测回报分化，**不证明本次已发生非初态GiGPO on-policy梯度更新**。动作是历史干预而非当前状态的新鲜采样，合法Actor训练Token仍为0；本轮没有将它们混入CISPO。

### 已修复的记录层问题，未重跑实验

原runner用`payload.visible.messages`引用可变消息列表：动作前完整anchor断言、`initial-anchor.json`落盘正确，汇总时却在追加后缀之后重算该对象的hash。因此原汇总`initial_anchor_sha256`字段不是初态身份。修复为动作前缓存不可变hash；没有改状态分组、奖励、Actor或训练算法。

`verify_controlled_archive.py`已核对原包全部3,024个payload文件SHA、整体SHA与gzip CRC，逐一读取**24份动作前原始anchor**，全部与冻结输入逐值相等。`local-credit-controlled-results-corrected-001.json`只修正hash元数据，保留`reported_initial_anchor_sha256`和逐文件证据；原包和原结果未覆盖，reward、action、budget均未改。没有为这个元数据问题重新采样或训练。

## 6. 真实受控数据上的Q(s,a,b)训练与独立任务评价

程序`training/analysis/controlled_action_probe.py`，最终结果`reports/controlled-action-probe-003.json`。继承已固定的小型特征、600步/.03/.02，不搜索网络/权重。分别训练state-only、state+action BCE、BCE+pair；每次留出一个完整任务，剩余三个任务训练，四个任务依次留出。状态和budget共同输入，动作侧只用动作本身，不读取干预后反馈/终局信息。

**关键结构性失败**：唯一有动作差异的bytes任务被留出时，训练侧剩余18条重复续跑的reward全部为0，非平局对照数为0。当前数据不能同时提供有信息的动作训练任务和独立动作评价任务。给这18条全失败轨迹增加重复权重，或者把bytes的三个Seed拆成train/test，都不能解决这一点。

| 留一任务交叉评价模型 | 可用非平局状态/全部 | 真正排对 | 数值平局 | ties-half指标 | AUROC | AP | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| state-only | 1/4 | 0/1 | 1/1 | .5 | .3571 | .1667 | .2147 | .3341 |
| state+action BCE | 1/4 | 0/1 | 1/1 | .5 | .0714 | .1250 | .2574 | .3050 |
| BCE+pair | 1/4 | 0/1 | 1/1 | .5 | .0714 | .1250 | .2808 | .3211 |

动作模型在该留出对照的概率margin约2.15e-16，是浮点残差，不是动作区分。按预先固定的1e-8数值平局容差处理；辅助概率指标保留8位小数后计算，原始预测完整保留。`002`为辅助概率尚未统一数值平局处理的中间分析；`003`为最终分析，模型/训练超参不变，不是独立重复实验。`001`记录原NumPy int64序列化失败（当时输出为空），不作为研究结果。

### 辅助指标区间与依赖

按任务整体重采样1000次的描述性95%区间：

| 模型 | AUROC区间 | AP区间 | Brier区间 | ECE区间 |
|---|---|---|---|---|
| state-only | [.0714,.8333] | [.125,.5] | [.0373,.3713] | [.1010,.4821] |
| state+action BCE | [.0714,.3] | [.125,.375] | [.0495,.4653] | [.1098,.5857] |
| BCE+pair | [.0714,.3] | [.125,.375] | [.0595,.5021] | [.1118,.6298] |

AUROC/AP只有671/1000个bootstrap重采样包含正例而可定义；缺正例的329次未伪填0或纳入区间。排序区间退化为[.5,.5]只反映唯一对照上的数值平局，不是动作学习能力已高置信等于随机。重复Seed嵌套于状态/动作，四折训练集重叠；全部任务来自boltons，因此这里只是**任务隔离，未完成仓库隔离**，样本量不足以作普遍有效性结论。

贡献诊断：state+action两模型跨状态positive/negative比较54对、AUROC=0；同状态比较9对、AUROC=.5，但9对仅来自bytes的一对动作的3×3重复，不是9个独立动作组。跨任务概率预测与同状态动作比较分别报告，不用总体分类代替局部排序。

**结果：本轮受控数据没有训练出能在独立任务上可靠区分同状态动作的Critic。** 主要可识别原因是非平局动作标签集中在一个任务；历史855条的弱相关性探针也未提供补足该缺口的可靠证据。此结论限于本轮数据/轻量模型，不能推广成“任何Critic都无效”。

## 7. B/C执行决策与最小修正

**本轮B/C未启动，增量成功率和样本效率未测。** 原v3.1的A/B结果不变，新增Actor step为0。当前没有可靠的独立动作价值信号，执行一个任意优势或只记忆bytes候选的C，会把“确实改变梯度”再误写成“有效局部信用分配”。因此按用户允许的机制失败分支收官，不启动三Seed八轮，也不报告形式化C胜出。

下一最小修正聚焦**状态—候选动作覆盖**，不换Agent协议/模型/奖励，不搜索更大Critic：

1. 已完成候选执行/文件转移及12个冻结文件树的分析性评分：当前两动作未提供即时正确修复，并查出Bits的失败分派/无变化候选。保留原24条；新版本先使用已实现的执行有效性选项，再限定未完成修复的非初态，避免仅比较对已修好状态的破坏。
2. 若继续采集，预先固定一批“未完成修复的非初态＋不同真实修复意图”的候选；复用原任务、Checkpoint与完整预算，先覆盖不同任务的动作对照。不是只在bytes上加重复来膨胀样本，也不是补采到某个成功率门槛。可用冻结参考修复作独立的正控制，但必须单列其来源，不能声称自然Actor覆盖。
3. 在采集前按任务划分Critic训练/开发/留出，保留所有平局/失败。需要解决的是训练侧与留出侧不能同时有动作信息的结构问题，不要求B优胜、Parser错误率低或每任务非零。
4. 只有独立任务动作排序有实际证据后，才固定单一A_C定义/开发权重，执行最小一Seed、每臂两轮的真实7B B/C；配对raw common、独立LoRA/optimizer、相同预算及最终独立任务评价。若仍无可学动作差异，直接保留负面结果，不继续无限校准。

## 8. 归档、止费与可复核入口

- 远端原始包：`/workspace/project2-local-credit-controlled-001.tar.gz`；Mac稳定副本：独立worktree内`training/artifacts/project2-local-credit-controlled-001.tar.gz`。
- **11,458,273 bytes，SHA256 `3048f57143ac701c3887abf3fde33a8fa78cb55f247dcad676447094f934137f`**。含输入、原runner/source freeze、全部干预/7B后缀/初态anchor/文件blob/评分和manifest。所有3,024 payload哈希及gzip核验通过。
- 原common manifest SHA=`51cc6f0ee8de6614a6ae73bc0b6729535c23b8e0e405e171291c91f6a6e1b3b0`，直接复用v3.1归档Checkpoint；没有重建模型或再次训练。
- 原GPU结束后，确认远端持久盘归档成功，于05:13:50.869 UTC请求关机，05:14:00.057确认Stopped、0/小时；没有等Mac下载。为核验上述元数据问题，随后仅启动**0 GPU、2核4GB的无卡模式**回取11MB原始包（确认对话报价¥.15/h），05:17:12.282请求关机，05:17:19.308再次确认Stopped、0/小时，未重跑GPU。GPU按¥2.15/h和运行窗口估算约¥1.27；无卡导出108秒按报价估算约¥.0045，均非官方账单声明。

证据文件（均在独立worktree）：

| 文件 | 用途 |
|---|---|
| `reports/local-credit-diagnosis-002.json` | 四轮全部非初态组、动作、回报、预算差异、原实测梯度 |
| `reports/action-conditional-probe-001.json` | 855条历史数据的固定小模型训练及留出任务指标 |
| `training/artifacts/local-credit-controls-001/controls.json` | 固定4状态/8动作/3Seed，完整原始anchor，无结果筛选 |
| `reports/local-credit-controlled-experiment-001.json` | 原raw common/代码/冻结身份 |
| `reports/local-credit-controlled-results-001.json` | 原24次真实结果，保留错误hash元数据 |
| `reports/local-credit-controlled-results-corrected-001.json` | 只修正初态hash，并保留原值及逐文件修正依据 |
| `reports/local-credit-controlled-local-verification-001.json` | 原始包整体/逐成员hash、24初态精确核验 |
| `reports/controlled-action-probe-003.json` | 最终受控Q训练、逐折模型/预测、排序/辅助指标及区间 |
| `reports/controlled-failure-audit-001.json` | 24次干预分派、文件变化、后续EDIT与最终私测失败详情 |
| `reports/controlled-injection-regrade-001.json` | 12个冻结文件树的独立Mac分析评分，原Linux标签不变 |
| `reports/local-credit-controlled-session-001.json` | 实际执行耗时与0 optimizer step |
| `reports/local-credit-controlled-remote-archive-001.json` | 远端持久保存及原始包SHA凭证 |
| `reports/local-credit-controlled-shutdown-001.json` | GPU及时止费凭证 |
| `reports/local-credit-cpu-export-shutdown-001.json` | 无卡导出后止费凭证，明确0 GPU |

并行存储任务已在主工作树新增`/Users/Apple/Projects/trajectory-critic/COLD_STORAGE.md`：历史文件可能在本轮读取完成后迁入已核验云端。历史v3.1路径缺失时，以`/Users/Apple/Projects/research-storage-audit-20261027/RESTORE.md`、`cold-file-locations.jsonl`和`deleted-local.jsonl`解析原路径/文件SHA/包内成员并恢复；不是丢失或重新采样的理由。本轮新11MB包仍位于上述独立worktree稳定路径，已告知存储Session先完成网盘核验再迁移。

复核/训练分析命令（历史原包如已冷存储须先按上述索引恢复；输出需使用未存在的新文件名）：

```sh
python3 -B -m training.analysis.local_credit_diagnosis \
  --archive /Users/Apple/Projects/trajectory-critic/training/artifacts/project2-local-v3.1-gpu-001.tar.gz \
  --output reports/local-credit-diagnosis-recheck.json

/Users/Apple/Projects/trajectory-critic/.venv-prep/bin/python -B \
  -m training.analysis.controlled_action_probe \
  --controls training/artifacts/local-credit-controls-001/controls.json \
  --results reports/local-credit-controlled-results-corrected-001.json \
  --output reports/controlled-action-probe-recheck.json
```

主工作树未改。并行协调信箱：`/Users/Apple/Projects/research-storage-audit-20261027/ACTIVE_PROJECT2_RESEARCH_KEEP.md`；已明确新活跃worktree、原始数据读取完成边界及远端/本地原始包路径。未删除/移动训练数据，未复制大模型或Checkpoint。
