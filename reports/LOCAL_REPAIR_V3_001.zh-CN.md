# Local repair v3-001：四个真实局部修复合同已实现、CPU通过并冻结

2026-10-26，基准提交`341bf1c`。**本次已经交付真实任务、独立评分器、工具执行证据及下一次GPU入口；不是候选设计分析。没有启动GPU或正式训练，尚无7B自然奖励分布/学习效果结果。**

实验身份 **`tc-cispo-gigpo-local-v3-001`**，任务评分suite **`local-repairs-v3`**，Agent接口继续为 **`tc-repository-actions-v2.3`**。

## 1. 实现与缺陷来源

任务生成器[`actor/local_v3_tasks.py`](../actor/local_v3_tasks.py)，冻结manifest [`actor/local_v3_tasks_frozen.json`](../actor/local_v3_tasks_frozen.json)。每个训练合同来自独立上游修复族，使用该真实fix的父revision，不人工制造简单Bug。

| 新task ID / 目标 | 实际缺陷revision | 上游参考修复 | 核心合同 |
|---|---|---|---|
| `local3-bytes-boundary` / strutils.bytes2human | `8a2a93d8213e1fa4da30c8167ab1a18caad17a17` | `766b5547392fe8d54c1e000098499dc556bb5cb7` | B–T范围内1024的1–4次幂正确进位；保留负号、边界以下与ndigits；独立的最大后缀问题排除 |
| `local3-singular-ss` / strutils.singularize | `55dfe5077bcb5fa76611b5f2a557ea6c442ad87c` | `1e61524a798ea73632029a013a7686036d5c126f` | 已单数double-s词不丢s、保留原大小写与幂等；保留irregular/ies/es/普通复数规则 |
| `local3-split-zero` / iterutils.split_iter | `3970a80f63807392e512340c25dc2db473bcba70` | `4aa77cddb5d06def130df6f09aefab4018fa487c` | maxsplit=0产生原元素的一组list；支持list/tuple/one-shot、不改原list；空源为[[]]；保留普通分隔、有限maxsplit及外层惰性 |
| `local3-bits-negative` / mathutils.Bits.__getitem__ | `19bd337cad0760945dfe0245434d8253156ee390` | `5eb6cc045560abf320712f262346ae95fb66d448` | 负索引归一与正负越界；保留bool位值、正索引、slice及非法类型TypeError |

所有合同只允许一个真实包文件可写；正确参考只改一个函数/方法的局部条件或返回形状，原正确主体可保留。完整函数EDIT仍需输出完整definition，参考最大长度也在原768预算内。

URL空用户名/非空密码保留在manifest的`backup_not_in_roster`元数据中，未实现为第五个采样任务，不自动替换失败合同或增加采样。

## 2. 独立公开/私有评分已真实执行

公开实现：[`local_v3_public_harness.py`](../actor/local_v3_public_harness.py)；独立私有实现：[`local_v3_private_harness.py`](../actor/local_v3_private_harness.py)。各自单独启动，只使用stdlib+候选包；公开评分器不import私有代码。测试结果完整保存在[`local-contracts.json`](local-v3-001/local-contracts.json)。

| 合同 | 缺陷版 public/private | 上游参考 public/private | 真实旧EDIT后的 public/private | 私测方法数 | 两个错误候选私测 |
|---|---|---|---|---:|---|
| bytes2human | **0 / 0** | **1 / 1** | **1 / 1** | 2 | **0、0** |
| singularize | **0 / 0** | **1 / 1** | **1 / 1** | 2 | **0、0** |
| split_iter | **0 / 0** | **1 / 1** | **1 / 1** | 3 | **0、0** |
| Bits.__getitem__ | **0 / 0** | **1 / 1** | **1 / 1** | 3 | **0、0** |

共40次评分调用：缺陷/参考16次，实际reference EDIT后的公开/独立终局8次，8个错误候选的公开/私有16次。方法内的参数化subTest按合同共同判定，**全部通过才给1**，不按比例给分，不给工具/编辑/过程奖励。CPU反事实工具检查不是Actor采样，不作为后续on-policy训练数据。

### 测试覆盖与反例

- **bytes：** 公开给1024进位和普通2048；私有覆盖K/M/G/T多边界、正负号、边界以下、普通值及精度。错误边界判断、丢负号候选均拒绝；丢负号候选公开1但私有0。
- **singular：** 公开glass/glasses；私有另选boss/class/kiss/address/business/press及大小写、原表示和幂等，再测Activities/FEET/普通复数。只处理glass的候选公开1但私有0；直接返回原词破坏复数也失败。
- **split：** 公开tuple目标例与正常分隔；私有覆盖list/tuple/iterator/generator、空源、list不变且输出不别名、outer generator创建时不消费、实际取组时消费一次、不同separator/正maxsplit。把源对象直接yield、先消耗一次再转换均拒绝；后一候选公开1但私有0。
- **Bits：** 公开一个有效负索引及正索引；私有覆盖不同位型/长度、所有合法正负索引、两边越界、slice类型及结果、非法索引类型。取模导致负溢出绕回、仅归一却不检查负界两个候选均公开1但私有0。

这验证了已列明错误/部分修复不能通过本合同，不宣称有限测试能识别任意对抗性硬编码。四个参考私测都输出完整测试JSON、全部通过，无null或跳过。

## 3. 实际读取、局部表示与编辑长度

CPU工具检查直接使用旧`RepositoryEnvironment.parse/dispatch/terminal_grade`，在真实缺陷checkout中执行READ→EDIT→TEST→FINISH；只从参考commit取目标函数写回缺陷树，**没有复制已修复测试或整个修复仓库来冒充Actor可表达性**。改后工作树只有该包文件改变，目标函数AST与参考一致。

| 合同 | 用现有READ取得的定义 | 返回字符数（无截断） | 必要读取后的实际chat prompt Token | 完整参考EDIT Token（含EOS） | 参考路径决策数 |
|---|---|---|---:|---:|---:|
| bytes | `READ boltons/strutils.py bytes2human` | 821 | **849** | **232** | 4 |
| singular | `singularize`、`_match_case` | 1076＋354 | **1060** | **361** | 5 |
| split | `READ boltons/iterutils.py split_iter` | 2579 | **1423** | **586** | 4 |
| Bits | `Bits.__getitem__`、`Bits.__len__`、`Bits.as_bin` | 328＋56＋85 | **769** | **99** | 6 |

每次工具反馈均低于4000字符；即使按768动作保留，最大`1423+768=2191<5120`。原函数中已有的数据形状/字段用法可直接保留，参考改动不需要新导入、构造器推断或第二文件编辑；不需读取未支持的模块赋值symbol。所列辅助定义均已真实READ成功。

Tokenizer从原7B共同checkpoint本地加载，identity与既有7B实测一致：`3473d45a20201f221a8b8851cc34b1aef9a8a537824488d49f8f6f392883699f`。没有加载模型或用其他Tokenizer估算。这些是维护者参考路径的可表达性/可观测性证据，不代表7B必定会自主走这些步骤。

## 4. 数据隔离和答案可见性

- train仍为整个**boltons**域，四个新task各自一个修复族；两个strutils函数不是同一函数的两个子条件。不同输入/词形/边界只是同一合同内部测试，不扩成任务数。
- dev仍为整个**more-itertools**域，原zero/negative/完整ichunked三个视角属于同一个修复族，不能当三个独立泛化证据。
- test仍为整个**toolz**域，原两合同和评分源码未修改。未运行它们的Actor评估，也未依据独立测试结果选择新训练合同。
- 五个held-out定义及评分文件hash已与原Linux冻结核对可复用，本次只重做四个新train合同评分。
- Actor仅看到既有System＋新行为合同User、实际缺陷源码和公开反馈；User给路径/qualified symbol/行为保留要求，不提供修复代码。参考commit、维护者mutant、私测与CPU证据不进入Actor消息/候选工作区。未来沿用原隔离Runtime及身份，不映射宿主报告/缓存/模型/私测给候选。

没有重评历史v1/v2/A-C失败，也没有把旧开发成功改作训练或最终测试。新任务的自然难度、合法语义失败比例和混合奖励仍待GPU实测。

## 5. 新GPU方案已冻结，质量指标不再机械硬停止

协议[`actor/local_v3_protocol.json`](../actor/local_v3_protocol.json)；执行器[`actor/local_v3.py`](../actor/local_v3.py)；定义[`definition-freeze.json`](local-v3-001/definition-freeze.json)。

- Qwen2.5-Coder-7B-Instruct原revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`、四分片hash、LoRA结构、数值配方不变。
- 每条仍12决策、768动作Token、4096累计、5120 context、600秒/Episode、8秒/工具。
- 4任务×4条，**固定16条**，无参数更新、不创建optimizer；task顺序固定，不换seed/补采、不按中间结果提前停。
- raw初始化seed20310101；校准base20310201。首步seed序列为 **40310201、40310301、…、40311701**，逐Episode间隔100；决策seed再+step。完整任务/Episode/seed表已冻结，且与本版本train/dev决策seed区间不重叠。
- 全16条后，以同批新鲜Token运行原v2.1两路径审计，再做一次最小实际可导CISPO backward。单位诊断优势只用于验证数值路径，清梯度且无step，不混入奖励。无需另租一次GPU做旧工程验收。

校准输出明确分开：Parser无效、工具错误、公开测试失败、已落盘但独立私测失败、预算终止、重复失败动作/同状态错误循环、自然FINISH、每族回报、有效episode优势和非初态局部诊断。

**解析率、预算耗尽率、循环率都是诊断，不设全局pass/fail阈值。** 原16条要采满；只有实际基础设施/会话不可恢复错误会中断。原v2.1大规模数值异常暂停规则保持不变，所有已采数据保留。

衔接所需研究证据为：≥2独立族自然混合回报，≥1条全部动作合法、真实改文件/TEST后有明确私测断言或错误结果的语义失败，以及至少一次自然成功READ→EDIT→TEST→FINISH；Mask后有非零有效episode优势，数值路径通过。小样本只能筛选任务信号，不能证明RL效果；非初态GiGPO信号即使为0也单列报告，不改分组/优势公式制造信号。

`ready_for_paired_short`不理想会正常写完整结果并结束，不能替换URL后备或追加采样。校准命令不会自动开始训练。

## 6. 校准成功后的具体短程衔接

已实现单独`paired`入口，验证同freeze校准结果及完整产物manifest后，直接复用既有`actor.ab_train`的init/train：

1. 同seed创建raw common，核对与校准raw的Actor身份一致。
2. A=CISPO episode优势、B=CISPO＋GiGPO，各自从同一common独立开始。
3. 每臂2轮、每任务每轮6条，**96条新鲜训练Episode**；dev0/dev2共**48条开发Episode**；校准样本不消费为训练，toolz测试0条。
4. 沿用原Checkpoint/RNG/Optimizer和已消费边界；各臂实际有效step数、零优势skip、奖励、Mask、资源原样记账，不要求B赢A。
5. 两轮后停止，不自动扩8轮/3seed、不选最优checkpoint、不启动Critic。更大正式实验及最终独立测试终点另行明确冻结。

本次没有调用任何GPU命令或训练入口。下次获授权后在同次租机完成Linux四合同绑定→16条零更新校准→按授权范围衔接paired，不需再拆成独立工程验收轮次。

可执行命令、持久化日志和恢复说明见[Runbook](../docs/LOCAL_REPAIR_V3_RUNBOOK.zh-CN.md)。本地只读计划已执行通过：

```sh
.venv-prep/bin/python -B -m actor.local_v3 plan
```

## 7. 改动、验收与下一步

- 新增任务生成器/manifest、独立public/private harness、CPU verifier、校准/paired入口及新实验JSON。
- `repo_environment.py`只增加新suite的评分路由，并让新suite复用原v2 diagnostic System；原System文本、parse、dispatch、initialize等方法AST均有针对性比较，通过。
- `cispo.py`、`gigpo.py`、`gigpo_scopes.py`、`numeric_filter.py`、`train_step.py`、`transport.py`、`multistep.py`、`ab_train.py` hash均与原冻结一致；v2.1 rule字典逐项相等。
- **8项新runner针对性测试通过**：16条seed调度、极高parse/耗尽率不机械否决有效任务信号、全零/仅协议失败/无私测JSON/无FINISH/不完整roster拒绝推进、paired仅2臂2轮无test、旧Agent实现不变。见[`runner-tests.json`](local-v3-001/runner-tests.json)。未重跑模型加载、Checkpoint、CUDA或全套算法回归。

冻结SHA256：

```text
definition  7742c824f1317f69782b338c15460737d3f155a9d681b58370f47b7caa124575
protocol    0b4085e0f13824ec8a98ef390ef77e865ba90ac88fb423c8345bfe7a65878958
tasks       7359832863ab123618b50c7287cdc9a3f4880882e6c64738230f6b8c5ac6a75c
```

CPU原始预检目录`training/artifacts/local-v3-cpu-002/`；完整评分/工具证据已纳入Git下的local-contracts.json，定义与测试证据都有冻结hash。

下一步Todo只有：得到下一次GPU执行授权后，按本冻结版实际采16条，报告自然混合/语义失败/预算与优势；达到研究条件并在授权范围内时调用既有paired短程，否则保留全部结果、归档后止费。**目前可以开始下一次实验执行，不能提前宣称已恢复学习信号。**
