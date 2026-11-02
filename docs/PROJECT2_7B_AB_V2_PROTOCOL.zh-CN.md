# 7B CISPO / CISPO+GiGPO A/B v2 正式冻结协议

日期：2026-10-26。**任务、算法与分阶段执行规则已在Mac实现/冻结；尚未进行v2 GPU数值检查、32条Actor校准或策略学习。下一次租机在同一会话内按门槛自动推进，不再逐项结束后重新租机。**

机器协议：[ab_v2_protocol.json](../actor/ab_v2_protocol.json)；任务：[ab_v2_tasks_frozen.json](../actor/ab_v2_tasks_frozen.json)；身份：[definition-freeze.json](../reports/7b-ab-v2/definition-freeze.json)。Linux运行freeze必须匹配这份已审查的源码/任务/config，不允许上机静默调整。v1文件、历史reward/概率/拒绝状态全部保留。

## 1. 四个真实上游修复合同

每轮**4合同×6条独立episode=24**，顺序按任务manifest，A/B相同。完整40位缺陷/参考revision、可写路径、任务原文和repair_family在机器manifest。以下为阅读缩写：

| 合同 | 缺陷 → 参考 | 目标 / 必要信息与操作 | public与private边界 |
|---|---|---|---|
| `ab2-replace-observable` | `0a3084e…` → `435774e…` | 空mapping/空pairs身份操作；保留literal/regex、flags和单遍替换。需读取sub、构造器和callback理解实际字段，再真实修改/测试 | public空mapping与非空替换，错误字段能产生真实AttributeError反馈；private额外构造形式、Unicode、字面转义、regex/flags、非递归替换 |
| `ab2-iso-observable` | `eb659013…` → `1f37cce…` | 保留原完整小数秒目标：缩放、前导零、1–6位/超六位截断、整秒与日期字段。读取split及转换路径、修改实际包函数 | public整秒和`.2`；private其他小数/前导零/截断/日期及roundtrip，用独立进程/源码评分 |
| `ab2-indexed-slice` | `979fa9b6…` → **`609cabe…`** | 仅切片：删除后apparent索引、None/负边界/stride；保留历史reversed-stream负step约定。读iter_slice、__getitem__、索引helper再改/测 | public删除后正切片；private删除组合、None、负边界/夹紧、正负步长、空集、合法整数/pop及add回归。**不要求另一个整数越界缺陷**，不称完整IndexedSet修复 |
| `ab2-addlist-two-copy` | `d45cc414…` → `a1ea103…` | 两份真实实现，生成器/空输入、已有值、链表/values/keys一致性及list/tuple回归；需读helper、两个文件，分别完整函数EDIT、真实TEST | public两份实现各一次性迭代器例；private另测空key、多键顺序、重复append、list/tuple/iter/generator及get/getlist/iteritems一致性 |

**重要的合同修复：** urlutils底部的相对import会把vendored `OrderedMultiDict`覆盖成dictutils里的类。v2公开/私有测试用 `runpy.run_path` 单独执行真实完整urlutils源码，触发其原有standalone fallback，确保测试的是第二份实现；私测还检查两类不同。并非AST抽取单函数评分，候选仍是完整真实包。只修dictutils的维护者变体现在明确失败。

首次本地部分修复检查发现上述alias问题，失败证据保存在 [one-copy-validation-failure.json](../reports/7b-ab-v2/one-copy-validation-failure.json)。这也限制了对旧“双实现已测”描述的解释；没有重评或改写旧reward。

完整backoff/JSONL在v2主训练权重为0，原合同和记录保留，不转移到held-out测试域。新任务不是代码填空：初始完整缺陷checkout不包含参考补丁/`.git`，Actor只能通过原READ/EDIT/TEST等环境工具修复；不提供实现模板、参考动作或私测。允许失败与提前FINISH，不以强制READ次数/工具成功发奖励。

### 本地实际评分

[local-contracts.json](../reports/7b-ab-v2/local-contracts.json)保存四合同×bug/reference×public/private的**16次真实独立评分**：bug public/private均0，reference均1。新public包含bug反馈，因此不沿用旧“bug public必须1”的假设。

另17次针对性评分：通过实际READ、单函数EDIT、TEST将上游必要函数移植到缺陷checkout，四合同均通过；错误修复均private=0，其中ISO/切片/addlist错误修复public仍1，证明public没有穷尽私测；addlist只修第一文件仍private=0。维护者变体不算Actor样本，不进入优势或成功率。前一次alias缺陷的预检/失败另保留，不混入最终16＋17的正确性统计。

本轮实际共63次本地评分调用：修正后的33次，另30次是发现alias前的16次预检、13次中断于部分修复检查的工具/变体评分及1次保存误通过证据的定点复现。均为维护者合同检查，无Actor采样；没有把这30次隐藏成零成本，也没有再重复无关工程验收。

最短完整参考动作只用于本地长度检查（现有Tokenizer，无模型权重），均小于768 token；具体值在证据中。它是可行性下界，不保证Actor不输出长docstring。v2统一提示允许精简docstring、保留函数签名/语义；没有新增patch语言或约束解码。

## 2. split、独立性与奖励

- train：boltons四个独立目标修复族，但同仓库已见训练域；不当作跨仓库泛化证据。
- dev：more-itertools三个已有合同，共享**一个**ichunked修复族；全部开发校准，不能算三个独立泛化任务。
- test：toolz原两个修复族，任务/私测不变，Actor至今未用于校准；所有正式训练结束后才开封。此前评分器bug/ref工程验证不算Actor测试。
- repository与repair_family均不得跨split；v2生成器验证旧dev/test任务逐字段不变。校准仅使用四个train合同，另外存档，永不计入独立测试或正式训练奖励曲线。
- 终局独立副本上**全部私测通过=1，否则0**；基础设施异常=null并停止。public仅观察，无过程奖励、部分分数、人工正负优势或择优补采。

## 3. Actor、A/B、公平预算

固定 `Qwen/Qwen2.5-Coder-7B-Instruct`，revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`，四分片/Tokenizer身份沿用 [config-7b.json](../actor/config-7b.json)。不是重新证明加载能力；后续加载只是实际实验所必需。

- seeds **20261101 / 20271101 / 20281101**，每seed各自raw base＋新LoRA＋空AdamW。A/B独立restore同一common，包括RNG；不使用旧已更新B或校准后的新状态作为起点。跨seed采样流也留出间距。
- A=`CISPO(A_E)`；B=`CISPO(A_E+A_S)`；GiGPO论文式环境occurrence分组、含初态与重访，gamma=1、omega=1、不除std。后续C仍是Action-Conditioned Trajectory Critic，当前不训练C。
- 每臂8轮、每批1 epoch/最多1次optimizer step，4×6=24条全新on-policy轨迹；全生成token均保留真实实采old和mask。零优势/零梯度如实skip并消费该轮，不补采。
- rank16/alpha32/dropout0、七类投影、AdamW lr1e−5、betas(.9,.95)、eps1e−8、wd0、grad clip1、CISPO epsilon_low1/high.2；microbatch1 decision，按整批全部生成token归一化。
- 总context5120、12决策、768/action、4096累计生成token；工具8秒/4000字符、episode600秒、文件1MiB。完整动作响应保留；不静默截历史/删除无效token。
- 工具版本v2.3：既有单完整函数EDIT、纯READ批次、完整source fence空行兼容；拒绝混合写动作/缺def，不代写算法。
- torch2.6.0+cu124/CUDA12.4、transformers4.48.3、PEFT0.14；BF16 matmul＋FP32 residual/head/LoRA，TF32及BF16 reduced-precision reduction关闭。数值配方与控制项绑定policy identity。

训练种子仍为 `seed + round0*100000 + episode_index*100 + decision_index`。dev/test沿用固定评价流（+10000000，test再+1000000），同checkpoint/两臂一致；校准用20261030＋20000000＋episode*100＋decision，与正式train/dev/test不重叠。

## 4. 数值准入：不放宽阈值，也不把两个尾部异常等同算法失败

旧20868 token中两点 `r=.8776173/1.1066297`，均未触发CISPO裁剪；旧优势全0，无更新。历史诊断参见 [离线分析](PROJECT2_AB002_OFFLINE_ANALYSIS.zh-CN.md)。这些事实既不证明非零优势下无害，也不证明算法失败。

v2仍保留max `|log p_train−log p_sampled|≤.1` 的保守一致性包络，**不提高数值容差**。新增对实际可导train/checkpoint前向路径的逐token审计，不能只用behavior eval评分替代：

1. behavior eval vs 实采cached；2. current train/differentiable vs 同一实采cached。全部finite且两路径都在`.1`内才准入。完整尾部定位在失败前保存；不改old、删token或补采。
2. 该包络对应首次更新前ratio约`.904837…1.105171…`，限制CISPO权重的数值偏离，但**不是参数梯度误差/学习稳定性的定理**。保留它的依据是维持原一致性控制、不在缺乏实测时扩大误差预算；新增可导路径检查补上此前未测的路径差异。
3. 固定旧两步的GPU入口做forced-cached重算、full-prefix、head chunk1/16、eval/train及非零诊断优势梯度对照；原teacher/cached `.13`只作为已知诊断事实，不重新决定旧批次准入，也不要求它凭空变小。
4. 定点检查通过条件：输入/原行为身份正确、finite、非零诊断梯度、权重/Optimizer/RNG不变，forced-cached对原记录及train对eval差均不超过原`.1`包络。梯度敏感性的L2/相对差/cosine完整报告；尚无依据为其另造“安全相对误差阈值”。此检查只允许进入**新鲜数据校准**，不替代每批`.1`准入。

固定两步复现确实需要GPU；本轮只准备真实输入、可运行入口和针对性逻辑检查，没有在Mac上模拟7B数值。若新鲜校准或正式批次仍超限，保存失败停下；不自动改算术/门槛/模型。若必须改，另开v2.1，从新身份和新鲜数据开始，不能接入v2曲线。

## 5. 同次租机内执行与自动扩展

`actor.ab_v2_run`执行以下冻结阶段：

1. **N定点数值检查**：两条原始决策＋真实原始共同checkpoint；不生成、不执行optimizer。上限30分钟。
2. **C固定32条校准**：第一正式seed raw common，4×8条、0更新，单独种子/目录，最多2小时。全32条计入分母，不选择或追加样本。要求至少2任务有0/1混合、≥1条合法读改测但语义失败；每任务至少一条真实READ→改文件→TEST；parse≤20%，预算耗尽episode≤25%。这些是排除明显阻塞的预注册门槛，不代表精确成功概率估计，也不要求四任务成功率相等。
3. **P首个配对seed各2轮**：正式数据，A/B各48条，不是另做一次算法链路验收。dev在0/2轮评价。各臂至少一次自然真实更新、数值与执行可靠、预测全计划≤40计算小时且≤¥100计算费，即自动继续。不要求B胜A。
4. **同一会话自动扩展**：首seed两臂续到8轮，再执行另两个配对seed（第二seed先B，另两seed先A）；其首两轮同样是正式数据，随后直接续到8轮。每批已消费checkpoint保存，异常才退出；不为写阶段报告主动关机。
5. **全计划训练/dev完成才test**，每臂仅最终8轮checkpoint，两个toolz合同各16条。没有best checkpoint或按dev收益决定继续。

非初态跨episode同状态分叉、混合return、非零局部token、prompt/budget差异仍全量诊断，**不是C/P/全A/B启动的强制条件**。不人为重访、合并补丁、恢复中间态补采或修改奖励。若B只有初态重加权，就如实解释；这不阻止收集A/B学习曲线。

费用预测包含剩余train和dev/test episode，用首4训练轮均时折算并乘1.25余量；只是规划值，不是实付账单/硬上界。每阶段完成后检查累计已记录计算时间/报价费用；平台磁盘费另计。训练子进程每次最多6小时，可以在consumed边界续；不把6小时作为整个租机流程的停止目标。

总正式预算：**1152 train＋288 dev＋192 test=1632 episode**；另32校准，共1664。P的96条train已经包含在1152中。每臂每seed最多8更新，允许skip，不补齐更新次数。校准不进入正式曲线；若校准促成协议修订，必须新ID/版本、独立新校准、披露所有尝试成本，旧32条只能开发分析。

## 6. 产物、恢复、研究结论边界

原有checkpoint/check_cursor/consumed约束复用；runner增加轻量stage receipt，用冻结身份和关键文件hash跳过已完成阶段。`--resume`不重采已完成32条、不重复dev；未完成阶段不会自动retry。显式`--resume-boundary`只接同stage、同arm/seed/common的已消费边界，若存在后续未消费采样则拒绝重放。

每轮保存steps/episodes、独立reward证据、context、两路径概率审计、GiGPO各scope、result/resources/checkpoint；最终 `ab_report --protocol actor/ab_v2_protocol.json` 输出48个训练轮点、dev曲线、三个配对seed最终test B−A与逐任务差值。按episode、实际token与更新次数解释曲线，不将重复episode当独立任务做显著性结论。

本轮10项直接相关检查通过（v2任务/种子、校准、可导路径审计、扩展门槛、模拟完整编排/恢复/篡改拒绝，加原受影响协议/游标检查）。mock编排不算GPU训练证据；没有重复tiny模型梯度、Checkpoint或隔离验收。实际运行命令见 [v2 Runbook](PROJECT2_7B_AB_V2_RUNBOOK.zh-CN.md)。

**下一阶段优先获得真实多轮A/B学习曲线；随后才冻结C的动作条件化Critic数据与额外计算预算，衡量相对GiGPO的增量。**
