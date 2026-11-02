# GiGPO 双层优势与自然锚点基线 001

> **原论文口径校正（基于 `ee69c29`，见§8）：此前0%是“保守严格非初态”指标，不是原版GiGPO全部覆盖率。** 同8条轨迹按论文式环境分组，`A_S`在8个决策、324个Token上非零，B不再等于A；信号全部来自初始环境及其重访，改变工作树后的新增局部信号仍为0。当前代码已校正B入口，strict保留为独立诊断。
>
> **§1–§7保留原实验历史描述和结果，旧文中的B应读作 `B_strict_noninitial`，不是校正后的论文式B。** 所有历史轨迹、旧优势、训练结果及checkpoint均未改写；本轮只离线复算，没有重新训练或采样。

**实现和最小真实验收完成。新鲜8条Coding episode中，有效自然非初态严格信用组为0，非零`A_S`决策/Token均为0；B严格退化为A。** 仍由真实终局Reward产生的非零`A_E`完成了一次GiGPO-CISPO回退更新，LoRA delta L2=0.0283133790，Behavior冻结和checkpoint恢复通过。**没有观察到额外局部学习信号，不宣称B优于A。**

证据：[新batch完整审计](gigpo-anchor-baseline-001/final/gigpo-audit.json)、[真实训练结果](gigpo-anchor-baseline-001/final/result.json)、[完整轨迹](gigpo-anchor-baseline-001/final/steps.jsonl)、[独立离线重评分](gigpo-anchor-baseline-001/final/offline-regrade.json)、[新数据只读复核](gigpo-anchor-baseline-001/fresh-readonly-audit.json)。

## 1. 实现、原始算法与冻结协议

基线 `1c2c918`。本轮继续使用固定revision的 `Qwen/Qwen2.5-Coder-1.5B-Instruct`、原LoRA rank16/alpha32/dropout0、七类投影和原CISPO/AdamW/Checkpoint，设备为Mac CPU/FP32、4 threads。

原始算法依据：[GiGPO, arXiv:2505.10978v1, §4.2式(5)/(7)、§4.3式(8)](https://arxiv.org/html/2505.10978v1#S4.SS2)。论文给出 `F_norm=std` 和 `F_norm=1` 两版；本轮选择论文 **GiGPO w/o std**：

\[
A_E=R-\operatorname{mean}_{episode,task}(R),\quad
A_S=R-\operatorname{mean}_{strict\ group}(R),\quad
A_B=A_E+\omega A_S.
\]

`gamma=1`（只有终局Reward，故step return就是终局return）、`F_norm=1`（不除标准差、不添加epsilon、不作RLOO倍数缩放）、`omega=1`。版本 `tc-gigpo-strict-terminal-v1`，完整配置在 `actor/gigpo.json`，CLI权重在采样前写入manifest并进入优势证据、checkpoint游标和结果。局部组均值按决策出现次数计算，与原论文step group一致；`A_E`仍按episode只计一次。无资格/Singleton/相同原始动作/零return方差的组，`A_S=0`。

本轮实现的是**GiGPO优势估计 + 既有CISPO目标**。论文自身的PPO min-surrogate/KL目标未被引入；未实现C或训练Critic。

| 实际代码修改 | 职责 |
|---|---|
| `actor/anchors.py` | 可解释payload、严格/环境key、来源字段分离、payload与真实输入一致性检查 |
| `actor/gigpo.py` | 单batch自然分组、覆盖率/动作/方差统计、`A_E/A_S/A_B`估计及历史只读CLI |
| `actor/gigpo.json` | 归一化版本、gamma、omega、排除/有效组规则 |
| `actor/gigpo_tests.py` | 5项受控数值回归：有效组公式、fallback、mask/梯度、参数传播、匹配边界与参数校验 |
| `actor/multistep.py` | 每次生成前落盘锚点，新增A/B选择、权重、新seed和已消费策略checkpoint续训入口；调用原`update()` |
| `actor/README.zh-CN.md` | 协议与复现说明 |

未新建采样/优化框架。`episode_advantages()`、`update()`、`cispo_loss()`、checkpoint格式及恢复函数均直接复用。

## 2. 状态身份、排除规则与指标分母

### 每决策生成前保存的payload

- **任务/仓库：** task ID、冻结任务完整SHA、初始文件树SHA、fixture版本；本环境为临时单文件Python仓库，无Git commit/index，明确记null；`solution.py`为全部非跟踪源文件。
- **环境：** 当前完整源文件内容和内容hash、无未结束工具进程；执行器与评分器源码SHA、Python版本、平台/架构、隔离解释器契约、逻辑cwd `$ROLLOUT_ROOT`。
- **Actor条件：** 实际可见messages、精确prompt token IDs、工具声明、tokenizer身份、Behavior版本及实际采样分布。
- **预算：** 剩余决策/工具调用数、每决策token上限、上下文剩余token、未来生成token上界、每工具timeout和剩余工具时间上界。本执行器无可跨步转移的token池或episode wall deadline，明确记录，不假造耗时预算。

`anchor-e*-*.json`在Actor生成前落盘，生成后与实际prompt/预算再次核对；相同payload也附在 `tc-actor-step-v1` 数据中。旧字段 `strict_state_anchor`继续原v1兼容校验；本轮使用完整的 `decision_anchor_sha256`，不是把旧hash误称为完整锚点。

**严格锚点**包含环境、完整可见条件、采样策略与预算。**Environment-only**只匹配环境，故不能提供本轮`A_S`。随机临时目录、episode ID、step ID、采样seed只作provenance，不进入匹配键；batch身份用于审计边界，只允许单batch单Behavior，不能跨历史拼组。

主指标保守排除 **step0和工作树仍等于任务初态的后续决策**。READ后的新信息确实已进入模型，但由于工作树未变，主指标也排除这一类；因此本报告零覆盖率不能解释成“READ后条件相同的分叉也不存在”。规则在新采样前冻结，未根据结果变更。

候选非初态按上述排除后得到。每个匹配key报告全部成员、不同episode数、不同**原始生成token序列**数、同/不同动作pair数、跨episode同/不同动作pair数、终局returns和总体方差。有效严格组必须同时满足：至少两个不同episode、至少两种原始动作序列、return方差>0。`A_S`只来自这些组。

- 决策覆盖率：所选组覆盖的唯一候选决策数 / 全部候选非初态决策数。
- Token覆盖率：所选组覆盖的当前生成token数 / 全部候选非初态生成token数。
- 有效组比例同时给出：有效组 / 全部非初态key组，以及有效组 / 跨episode匹配组；空分母记0并同时报告分母数量。
- 组内同episode重复不能单独成为有效组；重复决策记录、混batch/Behavior或同task group初态不一致均拒绝。

## 3. 先行离线审计：旧batch只读

输入 `reports/multistep-actor-cispo-001/final/steps.jsonl`：4条episode、16次决策、394生成tokens。**未重新消费这些tokens训练。** 旧数据缺少完整平台/环境身份，仅按旧manifest与执行器契约统一重建payload副本，限制显式保存在 [offline-baseline.json](gigpo-anchor-baseline-001/offline-baseline.json)；它是历史诊断，不冒充新采样前就已记录完整payload。

| 旧batch审计 | 实测 |
|---|---:|
| step0 / 初态工作树重访排除数 | 4 / 4 |
| 候选非初态决策 / 生成tokens | 8 / 218 |
| Strict key组 / singleton | 8 / 8 |
| Strict跨episode匹配 / 有效局部组 | 0 / 0 |
| Environment-only key组 | 5：2个size1、3个size2 |
| Environment-only跨episode组 | 0；size2组均来自同一episode |
| Strict/Environment跨episode决策与token覆盖率 | 均0 |
| 非零`A_S`决策 / tokens | 0 / 0 |
| A/B优势对照 | `A_B == A_E`，全部16步精确相同 |

旧batch的重复环境不等于跨episode局部信用信号。未引入历史主动环境checkpoint恢复对照；新实验只加载上一轮**策略/optimizer checkpoint**作为起点，不恢复旧环境决策状态。

## 4. 固定预算的新鲜真实实验

从 `training/artifacts/multistep-actor-cispo-004/checkpoint` 的已消费边界恢复上一轮更新后的Actor/optimizer，再将当前Actor复制为新的冻结Behavior。新rollout seed=20261023。继续两个原任务，**每任务4条、仅1轮、每条最多4决策、每决策最多256新tokens**。不依据局部覆盖率扩采、不挑选或剔除成功/失败样本。每条从全新文件环境开始，工具执行、终局干净目录评分及原始tokens/logprob完整保留。

可见测试反馈在本轮改为实际stdout/stderr；耗时、源码hash等审计元数据继续完整保存在带外证据。这样不会把运行时间差异无谓地送给Actor制造状态不匹配。旧轨迹的可见上下文未事后清洗；真正进入模型的不同输入绝不合并。

### 4.1 实际新采样

运行目录 `training/artifacts/gigpo-anchor-baseline-001/`。一轮完整采集 **8条episode、29次独立Actor生成、683个生成tokens、28次真实dispatch、1次解析失败**；未追加采样。

| episode | task | 决策数 | 实际工具序列 | 终局Reward |
|---|---|---:|---|---:|
| e000 | first_index | 3 | READ → WRITE → FINISH | 0 |
| e001 | first_index | 4 | READ → WRITE → RUN_TESTS → WRITE | 0 |
| e002 | first_index | 4 | READ → WRITE → RUN_TESTS → FINISH | 1 |
| e003 | first_index | 4 | READ → WRITE → READ → RUN_TESTS | 0 |
| e004 | second_largest | 4 | READ → 解析失败 → RUN_TESTS → FINISH | 0 |
| e005 | second_largest | 3 | READ → WRITE → FINISH | 0 |
| e006 | second_largest | 3 | READ → WRITE → FINISH | 0 |
| e007 | second_largest | 4 | READ → WRITE → WRITE → WRITE | 0 |

工具计数：9 READ、10 WRITE、4 RUN_TESTS、5 FINISH。所有行为由Actor生成后才dispatch。各rollout与评分目录隔离，终局使用冻结6用例、精确最终源文件字节，不以可见测试结果代替终局Reward。e004未修复源文件，其前2个可见测试可通过，但独立完整测试失败；说明公开工具反馈不等于成功奖励。

Reward分布：first_index为1/4成功，second_largest为0/4成功，总计1成功/7失败；没有基础设施null。失败包括格式无效的真实文件和未修复stub等，不改写输出、Reward或补选成功轨迹。

### 4.2 自然锚点与A/B对照

| 新batch主指标 | Strict | Environment-only |
|---|---:|---:|
| step0排除 | 8 | 8 |
| 初态环境重访排除 | 10 | 10 |
| 候选非初态决策 / tokens | 11 / 163 | 11 / 163 |
| 唯一key组 | 11 | 8 |
| 组大小分布 | 11个size1 | 5个size1、3个size2 |
| 跨episode匹配组 | 0 | 0 |
| 跨episode相同动作 / 不同动作组 | 0 / 0 | 0 / 0 |
| 有效局部组（环境列仅为候选诊断） | **0** | 0 |
| 跨episode决策 / token覆盖率 | 0/11、0/163 | 0/11、0/163 |
| 有效局部决策 / token覆盖率 | **0% / 0%** | 0% / 0% |
| 有效组 / 全部key组 | 0/11 | 0/8 |
| 有效组 / 跨episode组 | 0/0（约定值0） | 0/0（约定值0） |

Environment-only的size2组全部是同一episode内部的重复，不符合跨episode条件，不能把它们包装成局部信用组。严格组没有跨episode自然重访。本次主指标观察到的是**零可信自然局部信号**，没有用环境匹配、历史受控对照或人工优势代替。

新batch环境组内有3对不同原始动作、0对相同原始动作，全部发生在同一episode且回报方差为0；跨episode同/不同动作pair均为0。旧batch环境组内为1对相同、2对不同，也全部是同episode。因此不同动作的环境重复本身仍不构成有效信用组。

| 优势统计（按29个决策统计） | `A_E` | `A_S` | `A_B` |
|---|---:|---:|---:|
| min / max | -0.25 / 0.75 | 0 / 0 | -0.25 / 0.75 |
| 均值 | 0.008620689655 | 0 | 0.008620689655 |
| 非零决策 | 15 | **0** | 15 |
| 非零优势覆盖的当前生成tokens | 384 | **0** | 384 |

first_index四个episode的`A_E`为 `[-0.25,-0.25,+0.75,-0.25]`；second_largest四条均为0。episode等权中心化，但episode决策数不同，所以广播后按决策统计的均值不必为0。**全部29个决策上 `A_B == A_E` 精确成立**，不是近似一致；本次真实更新验证的是GiGPO-CISPO的回退路径，不证明GiGPO提供额外局部梯度或优于A。

### 4.3 CISPO、mask、冻结Behavior和恢复

| 真实更新项目 | 实测 |
|---|---:|
| 实际优势入口 | `--advantage gigpo`，传`A_B`至原`update()` |
| 全窗口生成token归一化分母 | 683 |
| 非零优势决策 / tokens | 15 / 384 |
| backward / optimizer.step | 15 / 1 |
| CISPO loss | -0.0104939176354 |
| clip前梯度L2 | 0.129540577531 |
| LoRA delta L2 | **0.0283133790162** |
| LoRA最大绝对delta | 0.0000100034949355 |
| 首动作更新前后最大logprob变化 | 0.000198364257813 |
| frozen-old vs cached behavior最大绝对logprob差 | 0.000245809555054 |
| 平均绝对logprob差 | 0.0000218220138777 |
| 最大ratio偏差 | 0.000245749950409（约0.024575%） |
| 原CPU容差 | 0.001，未修改 |
| 更新后frozen-old重评分最大误差 | 仍0.000245809555054 |
| 实际clip fraction | 15个microbatch均0，ratio未强制置1 |

29个决策的实际prompt均按chat template原样重建，683个生成tokens的attention、causal shift和logprob对齐通过；其中651个为非首步。系统、任务、历史assistant和工具观察mask为0。局部优势和组合优势只广播到**当前决策新生成tokens**，不会把带入下一步的历史工具动作再训练一遍。second_largest本批14步/299tokens的`A_E=A_S=0`，不执行这些微批的backward；它们仍保留在全窗口683-token分母中，遵循原更新约定，不凭Adam momentum伪造全零优势更新。

本轮Actor起点/Behavior均为上一轮更新后的 `b948d83a32c615ff6aed5be9a733b12c19ab5355d191d505a91e592f243e73c4`；更新后Actor为 `1f929a8d4de9fd8938684bdd3f150afcd2725a91ef846d9f283caa0ea1173b05`。Behavior保持原值，冻结adapter字节SHA更新前后均为 `52e8db30232474ca11766b52f2471ecfc2cfa5310df501fdba3a6bbe4949008c`。update index从1到2，behavior update index保持1。

更新前后分别保存完整PEFT current/behavior、optimizer、tokenizer、Python/NumPy/Torch RNG和batch游标；实际释放模型/optimizer后从基础模型重载。optimizer、RNG、cursor、Actor版本、Behavior版本、同一动作logprob **6项精确恢复检查全部通过**，最终`batch_consumed=true`。导出核验了两套checkpoint全部payload SHA，Git保留两个manifest，大权重留在本地忽略目录。

此外在不调用Actor的情况下，以8个最终文件重新创建干净环境独立评分，复现 `[0,0,1,0,0,0,0,0]`；新轨迹只读重新分组也复现零`A_S`与严格A/B回退。没有再次训练旧batch，也没有为比较A/B重复执行第二次真实更新。

## 5. 实际命令与验证范围

```sh
# 先行只读审计
.venv-prep/bin/python -B -m actor.gigpo \
  --run reports/multistep-actor-cispo-001/final \
  --output reports/gigpo-anchor-baseline-001/offline-baseline.json
# 先完成5+3+14项测试
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.gigpo_tests
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.multistep_tests
ACTOR_TEST_REPORT=training/artifacts/gigpo-algorithm-tests.json \
  TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.tests
# 全新on-policy batch；不是旧batch重放
BASE=training/artifacts/gpu-execution-gpu-instance-e59af4d7/base-model-2e1fd397ee46e1388853d2af2c993145b0f1098a
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.multistep \
  --model-path "$BASE" --resume-from training/artifacts/multistep-actor-cispo-004/checkpoint \
  --output training/artifacts/gigpo-anchor-baseline-001 \
  --advantage gigpo --omega 1 --seed 20261023 --samples-per-task 4 \
  --max-rounds 1 --max-steps 4 --max-new-tokens 256
# 只读新数据复核和独立终局重评分/证据导出
.venv-prep/bin/python -B -m actor.gigpo \
  --run training/artifacts/gigpo-anchor-baseline-001 \
  --output reports/gigpo-anchor-baseline-001/fresh-readonly-audit.json
.venv-prep/bin/python -B -m actor.multistep_report \
  --run training/artifacts/gigpo-anchor-baseline-001 --regrade \
  --export reports/gigpo-anchor-baseline-001/final
```

5项GiGPO测试使用明确标记的受控tiny Qwen数值fixture，验证了非零局部优势公式、当前生成位置的梯度、所有中间步骤进入原更新、冻结behavior不变，以及`A_S=0`时A/B各自更新后的LoRA字节完全一致。**受控非零`A_S`不是自然轨迹局部信号证据。** 3项多步测试、14项原算法/恢复/真实受限解释器测试均通过；`git diff --check`通过。

正式A/B成功率比较、7B、多seed、复杂Coding仓库覆盖率不在本轮验证范围。当前受限单文件工具环境的覆盖率不能代表复杂仓库；严格精确匹配测量也不等于原论文仅环境状态分组的全部潜在信号。没有近邻/embedding分组、树搜索、S0开发或Critic训练。

真实成功阶段耗时 **541.254403秒（9分1.25秒）**，包含基础权重核验/策略恢复、采样、真实工具和终局评分、概率审计、15次backward/一次step、保存及重载；不包含前置离线审计/测试、后续导出/重评分/文档。全部Mac本地运行，新增付费GPU/API成本 **0**，没有租用或连接收费GPU。

## 6. 验收与下一阶段 Todo

- **已完成：** 原始算法归一化版本冻结；旧轨迹只读审计；每决策可解释锚点；新鲜2×4自然采样；strict/env-only/有效组分离报告；同batch A/B数值对照；mask/局部梯度和fallback测试；真实B回退参数更新；Behavior冻结、checkpoint恢复、独立重评分及Git交付。
- **未观察到：** 自然非初态有效局部组与非零`A_S`。这是固定预算测量结果，不是用受控fixture补齐的“通过项”。本轮只验收到真实B回退路径，非零局部信号的真实训练仍未验证。
- **未验证：** B相对A的策略效果增益、复杂仓库覆盖率、7B、多seed、论文标准差归一化版、折扣/中间奖励情形及C。
- **下一步P1：** 在更真实Coding仓库、预先固定任务/采样预算下沿用并公开锚点/初态排除口径，测量自然局部信号来源；区分没有重访、上下文不同、动作无差异和回报无方差，继续允许覆盖率为0。
- **下一步P2：** 以同任务划分、同工具/token预算、多seed制定7B A/B正式效果实验；不把当前零局部信号回退更新当作B的效果证据。C/Critic须另有计划，本轮不开展。

## 7. Git标识

本次基线 `1c2c918`。实现、实验报告和必要证据一起提交；最终完整commit hash在交付回复给出，仓库内可通过以下命令获得本报告交付提交，避免在Git对象中伪造自身hash：

```sh
git log -1 --format=%H -- reports/GIGPO_ANCHOR_BASELINE_001.zh-CN.md
```

## 8. GiGPO原论文基线口径校正（本次交付）

### 8.1 论文复核与偏差定位

用户给出的无版本URL当前指向 [arXiv:2505.10978v3](https://arxiv.org/html/2505.10978v3)，§4.2式(4)/(6)收集同一环境状态在所有episode和所有时间步的出现，式(7)基于这些**出现次数**的return均值计算`A_S`；§4.3式(8)组合`A_E + omega*A_S`。此前引用v1的这些基本分组/优势公式与v3一致。v3额外讨论的相似度分组不在本次实现范围。

论文并未要求排除初态、只允许跨episode、必须出现不同动作，或要求完整Prompt/剩余预算一致。此前把研究用的“非初态严格有效信用组”资格直接用于B，**确实偏离论文式环境分组**；`F_norm=1`、`gamma=1`和组合公式本身无须更改。

本次保持w/o-std：`F_norm=1`，terminal-only `gamma=1`，`omega=1`。新配置版本 `tc-gigpo-environment-terminal-v2`；旧配置按原值存为 `actor/gigpo-strict-v1.json`。`estimate()`默认按环境组的全部出现次数中心化，无动作/跨episode门槛，singleton和零方差组自然得到0。旧strict实现和其结果完整保留，不能替代论文B。

当前受限Coding环境的**环境状态等价关系**：在同任务/同初始仓库组内，完整`solution.py`实际内容和文件状态、执行器/评分器identity、必要环境及进程状态完全一致；用冻结的`environment_only_sha256`精确匹配。工具同步、无驻留进程，测试在独立环境运行，全部rollout可变环境只有该文件。不做AST/语义近似，不忽略真实文件差异。Prompt、历史观察、生成seed、控制器剩余决策预算不进入此环境key；它们属于严格可比性诊断。**物理环境相同不代表Actor条件分布相同**，不能把论文式组解释成严格同条件动作对照。

### 8.2 三种口径的离线复算

固定输入为上轮8条episode、29个决策、683个生成Token，Reward `[0,0,1,0,0,0,0,0]`。仅重新计算优势，未执行新工具、评分、Actor生成、真实backward或optimizer.step。

| 口径 | 数据分母 | 全部key组 / 大小 | 匹配组（size≥2） | 非零`A_S`决策 / Token |
|---|---|---|---|---:|
| **论文式环境状态**，含初态及同episode重访 | 29决策 / 683 tokens | 10组：size1×5、size2×3、size8×1、size10×1 | **5组**：2、2、2、8、10 | **8 / 324** |
| **非初态环境状态**，排除等于任务初始环境的所有出现 | 11 / 163 | 8组：size1×5、size2×3 | 3组，全部size2、同episode | **0 / 0** |
| **Strict全部状态诊断**，完整Prompt/环境/预算/策略一致 | 29 / 683 | 17组：size1×13、size4×4 | 4组，全部size4且跨episode | 仅作诊断；按式(7)中心化为8 / 324 |
| 旧strict非初态子集（历史0%口径） | 11 / 163 | 11组，全部singleton | 0 | 0 / 0 |

论文式非零优势覆盖率为 **8/29=27.5862%决策、324/683=47.4378%生成Token**；有信号组1个（first_index初始环境组），占全部10组的1/10或匹配5组的1/5。非初态环境口径的新增信号覆盖率仍为0/11和0/163。不能混用这些分母。

Strict全部状态匹配的4组分别是两个任务的step0与READ后的step1。first_index两组有return方差，其中step0所有动作都是相同READ，step1是不同WRITE；若额外保留“不同动作+正方差+跨episode”的旧资格门槛，只有READ后的1组、4决策/308 tokens符合，但它又被旧“初始工作树排除”规则排除了。**本批从非零变0的主要直接原因是初态环境排除，不能笼统归咎于长Prompt使所有状态都不匹配。** 新代码不会用这套严格资格门槛裁掉论文B。

完整组成员、大小、出现次数、动作多样性、returns、均值、方差和逐决策优势见 [comparison.json](gigpo-paper-correction-001/comparison.json) 的三个`scopes`；`legacy_strict_noninitial`完整复现原历史审计。

### 8.3 初态、非初态及同/跨episode贡献

| 论文式局部信号分解 | 全部决策 / Token | 非零优势决策 / Token | `sum(abs(A_S))` |
|---|---:|---:|---:|
| step0首动作 | 8 / 32 | **4 / 16** | 1.5 |
| 初始环境的后续重访（含READ后） | 10 / 488 | **4 / 308** | 1.5 |
| 真正不同于初始环境的状态 | 11 / 163 | **0 / 0** | 0 |
| 只属于单episode的环境组 | 11 / 163 | **0 / 0** | 0 |
| 跨episode环境组（可能也含同episode重复） | 18 / 520 | **8 / 324** | 3.0 |

前3行按状态类型互斥分解；后2行按组的episode组成互斥分解，不能跨两套分解再相加。论文式共有2个跨episode初态组（size8、size10）和3个纯同episode匹配组（size2）；同episode pair为16对、跨episode pair为60对。**Pair数不是可加的优势来源**：跨episode组也包含同episode重访，不能将该混合组里的非零优势误称为“同episode内部比较产生”。

当`gamma=1`且只有终局奖励，任意同一episode的每次状态访问都满足`R_t=R_episode`。本数据所有16对同episode重访的return差均为0；纯单episode组必然`A_S=0`。但是，若该状态组还含另一个有不同return的episode，同一episode的多个访问都可相对**全组均值**获得非零优势；“同episode访问return相同”不等于“混合组中这些访问的局部优势必为0”。

还须保留论文的出现次数权重：若一个成功episode访问两次、失败episode访问一次，组均值为2/3，不是episode去重后的1/2；局部优势为成功1/3、失败-2/3。测试覆盖该情形。当前first_index四条episode各访问初始环境两次，所以其初态组均值仍为1/4。`gamma<1`或中间奖励可使同episode不同时间的return不同，但本轮没有切换这些条件来制造信号。

### 8.4 原论文式B与A的数值差异，以及是否只重加权首动作

| 按29决策的统计 | A=`A_E` | 论文式`A_S` | 论文式B（omega=1） |
|---|---:|---:|---:|
| min / max | -0.25 / 0.75 | -0.25 / 0.75 | **-0.5 / 1.5** |
| 均值 | 0.008620689655 | 0 | 0.008620689655 |
| 非零决策 / Token | 15 / 384 | 8 / 324 | 15 / 384 |
| `sum(abs(.))` | 5.75 | 3.0 | 8.75 |

`B−A`在8个决策/324 tokens上非零，最大绝对差0.75，按决策L1差3.0；**论文式B不等于A**。first_index的step0和step1上，`A_S=A_E`，B恰好将这些早期动作的优势乘2；其余步骤B等于A。second_largest所有return为0，整个任务没有局部或轨迹优势。

因此本批额外信号**不是只重加权首动作**：其中16 tokens属于第一次READ，另308 tokens属于READ后生成的第一次WRITE。不过它们全来自同一个初始物理环境及其重访，不是已经改变工作树后的新增局部信用。

另一个重要限制：first_index四条step0的实际prompt IDs、生成READ IDs和behavior logprob完全相同，额外优势和为0。在相同条件/动作/旧概率、CISPO对优势线性的精确算术下，这四次首READ的**额外聚合策略梯度会抵消**。`comparison.json/reweighting`记录该相等性与抵消条件；我们没有对历史batch重新计算模型梯度。第二步WRITE动作不同，不可据此声称其额外梯度也抵消，更不能仅凭离线优势差宣称学习效果改善。

### 8.5 修改、验收、完整性与提交

- `actor/gigpo.json`默认改为论文式v2环境分组；旧配置保存到`gigpo-strict-v1.json`。
- `actor/gigpo.py`保留原strict函数，版本化分发；新增`--legacy-strict`只读复现入口。
- `actor/gigpo_scopes.py`集中计算三种独立口径、分组贡献、A/B差与首动作重加权诊断；不包含优化器或采样逻辑。
- `actor/multistep.py`仍将`estimate()['combined']`传给原CISPO，故未来新batch的B使用论文式优势；额外记录分组版本与论文有信号组数，strict仍作为独立诊断。没有重跑此训练入口。
- `actor/gigpo_scope_tests.py`新增8项必要测试：初/非初态、相同动作也可非零、Prompt差异不拦截环境分组、同episode/混合组、出现次数加权、零方差/omega0、Token mask和梯度、真实8条离线精确回归。旧5项strict测试改为显式使用旧配置，确保历史语义不被静默改变。

实际执行：

```sh
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m unittest \
  actor.gigpo_scope_tests actor.gigpo_tests
.venv-prep/bin/python -B -m actor.gigpo \
  --run reports/gigpo-anchor-baseline-001/final \
  --output reports/gigpo-paper-correction-001/comparison.json
git diff --check
```

**13项算法/回归测试通过**，包括历史strict审计JSON经序列化后与原结果逐项完全相等。新CLI核验历史50个payload SHA，并比较计算前后所有源文件hash，`source_files_unchanged=true`。原轨迹/锚点/奖励/旧训练结果/checkpoint未改变；新证据单独保存。本次新增真实1.5B rollout/决策=0、真实参数更新=0、付费GPU/API成本=0；受控tiny数值测试不计作真实RL训练。

**尚未验证：** 修正后论文式B的真实新batch参数更新、效果增益或多文件仓库覆盖率。§4旧参数更新仍是旧strict非初态回退实验，不能事后改称已经验证了修正后的B。

### 8.6 下一阶段最小实验

见 [`plans/MULTIFILE_GIGPO_MINIMUM.zh-CN.md`](../plans/MULTIFILE_GIGPO_MINIMUM.zh-CN.md)：先在2个固定真实多文件Python仓库缺陷上，以每任务4条、最多6决策的单batch测量三种口径，保持`gamma=1`、`omega=1`、只用独立终局Reward。完整环境等价关系及全部排除项在采样前冻结，不为非零局部信号调定义或补采样。本轮仅交付计划，不运行这批采样。

本轮基线 `ee69c29`；最终校正提交hash见交付回复，或运行 `git log -1 --format=%H -- reports/GIGPO_ANCHOR_BASELINE_001.zh-CN.md`。正式研究主线仍是7B同预算比较A=CISPO、B=CISPO+论文式GiGPO、C=B+Trajectory Critic；strict/非初态覆盖率作为独立诊断，不改写B的定义。
