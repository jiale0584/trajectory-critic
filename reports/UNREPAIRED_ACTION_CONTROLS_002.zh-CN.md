# 未修复状态动作对照002：离线实质结果与真实7B待执行边界

**最终状态：本轮离线工作结束。** 原RTX4090无库存，用户要求立即收尾，不再等待、轮询、重复检查或扩展准备；真实续跑/终局Critic/B/C由取得原GPU后的新Session继续。本记录以下待执行项均非正在运行的任务。

基线`0be7c7b`；独立工作树`/Users/Apple/Projects/trajectory-critic-local-credit`。本轮没有重新审计GiGPO公式、重复旧动作Seed、换Agent协议、扩大模型或恢复4.9GB历史包。

## 1. 目前直接回答

1. **有效的未修复状态动作对已建立。** 四个真实未修复状态，每个有一个实际执行成功、改变文件、通过冻结完整修复合同的候选，以及两个实际执行成功、改变文件但未修复的候选。共12个实测动作：4修复/8未修复；8个有信息的正确/错误比较，其中4个为等长度比较。但只有4个任务/状态，不是8次独立任务实验。
2. **来源明确。** 正确动作来自冻结上游修复函数；错误动作来自parent缺陷函数及预先声明的单点语义变异。全部标记为离线/参考干预，未伪装成Actor自然采样。
3. **即时修复Critic仍未通过独立排序。** 旧特征确有运算符不可见问题，已修复；修复后的轻量模型开发排序.25，独立测试.5，等长度测试0。不能把这些模型用于C。
4. **真实7B后续策略终局Q、B/C均未执行。** 原实例启动返回226604资源不足，用户随后要求先完成离线工作，由用户启动GPU后再继续。本轮新增7B续跑=0、Actor更新=0。即时私测结果不冒充固定7B后续策略的终局回报。

## 2. 既有失败的直接定位与本轮修正

本轮复用001已保存的24条完整记录（实际3成功/21失败），完整文件树/后缀审计见`controlled-failure-audit-001.json`及`controlled-injection-regrade-001.json`，没有重采旧动作。

| 任务 | 旧动作失败原因 | 本轮正确动作及未修复对照 |
|---|---|---|
| singularize | EDIT真实执行ok，但两个候选即时私测均0；后缀继续修改，最终仍有双s/普通词形回归错误。未发现“即时修好却被后缀破坏”的隐藏成功 | 上游`ss`保护分支，保留原irregular/ies/es规则；parent缺失该分支；等长度变异将`ss`改为`zz` |
| split_iter | 两候选执行ok，即时均0；常见`[src]`把源对象包入列表，破坏容器/一次性迭代/惰性消费；5/6最终文件仍与干预后相同 | 上游`yield list(src)`；parent `yield [src]`；等长度变异`yield list(sep)`（工具成功，函数运行语义失败，不是工具错误） |
| Bits | 一个候选的symbol多余反引号，3/3工具错误；另一个执行ok但不改变克隆文件，仍把bool当int；即时和终局均0 | 上游`type(k) is int`及负索引偏移/范围检查；parent缺少负索引处理；等长度变异把`k += self.len`改为`k -= self.len` |
| bytes | 旧源状态已修好，比较只是保持正确与破坏修复，不适合本轮目标 | 改取001破坏修复后**真实Actor决策边界**，即时合同0；注入上游正确边界/格式实现，与parent及`<`→`>`变异比较 |

这里没有把旧“实际执行过EDIT”误写成“patch已应用”：Bits工具失败及无文件变化被明确区分。也没有把旧全部失败归咎于后续随机策略；即时文件树评分证明另三任务的原候选没有提供即时正确修复。

## 3. 状态一致性、来源与数据划分

- 输入：`training/artifacts/unrepaired-controls-002b/controls.json`，173个去重blob，原source freeze；均从本地11MB001包和既有Git对象提取。
- singular/split/Bits继续使用原真实未修复快照。bytes从`controlled-001/s00-r20311001-a1/continuation.jsonl`的第1个新鲜Actor决策恢复：真实文件、messages、prompt IDs、剩余决策/Token/墙钟预算、工具、runtime、raw policy身份均保留；该前缀含研究干预，未称为自然完整Episode。
- 四个完整anchor的语义hash与冻结文件一致；所有干预均从精确恢复的文件树出发。messages/budget不近似合并，不删墙钟字段。**实际GPU各分支的完整policy/tokenizer/anchor断言仍须在真实续跑时执行，本轮未声称已完成这一步。**
- 正确函数来自各任务原冻结`upstream_fix`，错误parent来自原冻结`revision`；只提取目标函数，AST去文档/注释并统一unparse。源码commit、path、symbol、变异、action hash逐项保留；不把修复解释注释或来源标记喂入Critic。
- 预先固定：train=bytes/singular，dev=Bits，test=split。测试动作定义先冻结，先保存仅由dev选出的模型，再第一次读取本轮test即时修复结果。测试标签没有选择训练候选或模型；split曾在项目历史中被检查，不称全新盲测。

## 4. 实际即时修复验证：12/12工具成功且改变文件

所有状态干预前完整私测均0，所有下列动作均`status=ok`且文件内容改变：

| 任务/划分 | reference | parent | 等长度语义变异 |
|---|---:|---:|---:|
| bytes / train | 1 | 0 | 0 |
| singular / train | 1 | 0 | 0 |
| Bits / dev | 1 | 0 | 0 |
| split / test | 1 | 0 | 0 |

这是Mac隔离环境中对精确文件树的真实pristine私测，不是伪造/重写历史reward；沿用冻结合同和harness。它验证“动作本身是否修复”，**不回答7B后续是否保留修复、是否能从错误动作恢复**。

完整分母：4状态×3动作=12独特动作，4个正确、8个错误。每状态两个正负pair（含一个等长度pair），合计8pair、4个独立任务单位。之后计划每动作两个新配对Seed，共24次续跑；这些24条尚未产生，不能加入当前分母。

首次构建因工具解析对末尾换行的规范化断言失败而退出，未评分/采样；规范化后生成`002b`输入。没有根据回报反复替换候选，失败构建目录不覆盖。

## 5. 轻量Critic：表示修正与独立即时评价

### 5.1 旧特征的实质缺陷

旧128维词级hash忽略标点运算符，使bytes正确/等长错误的`<`与`>`、Bits的`+=`与`-=`变成**完全相同向量**，任何该特征上的模型都不可能区分。新标签揭示前改为Python NAME/OP/NUMBER/STRING Token的128维hash，维持轻量线性模型。四个等长度对的新向量均不同。

表示不再混同只是可学习的必要条件。新的开发任务`+=`/`-=`未在训练任务中获得可迁移价值监督，虽然向量不同，训练后的价值投影仍无法区分；不能将“向量非零”写成“学会动作价值”。

### 5.2 实际训练与选择

训练仅6个唯一动作/2任务，开发3动作/1任务。固定600步、lr=.03、L2=.02，预定state-only、length-only、operator BCE、BCE+pair；不搜索超参。标签为即时修复验证，模型明确标记`immediate_repair_not_terminal_Q`。

两个动作模型dev排序都为.25，按预先固定的dev Brier选择BCE+pair；选择文件在测试评分前落盘。然后独立测试split的三个动作。没有根据测试结果修改模型、候选、特征或lambda。

| 模型 | dev排序（2pair） | test排序（2pair） | test等长度排序（1pair） | test AUROC | AP | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| state-only | .50 | .50 | .50 | .50 | .3333 | .2222 | .0025 |
| length-only | .75 | .75 | .50 | .75 | .50 | .2238 | .0410 |
| operator BCE | .25 | .50 | .00 | .50 | .50 | .3061 | .2910 |
| **dev选定 BCE+pair** | **.25** | **.50** | **.00** | **.50** | **.50** | **.3241** | **.3194** |

选定模型测试1个正负对排对、等长度对排错，没有超过简单长度基线。state-only低ECE只是小样本先验校准，不能区分同状态动作。测试只有一个任务/状态，两个pair共享同一个正确动作；不报告伪精确的任务泛化95%区间，区间字段明确为null并解释依赖限制。结论限于该小型即时修复模型；终局Q尚无新数据。

### 5.3 真实Actor上的接口支持，不是有效性证据

只读001的191个实际7B后缀决策：保留61个测试任务决策不打分；train/dev的130个决策中，48个EDIT在结构上可打分，含13,473个动作Token；另78个非EDIT/解析失败、4个语法不支持。

48个支持决策都有非零即时proxy相对state-only分数，但该proxy独立排序未通过，而且不是终局Q。**这不能作为C准入或正确信用证据。** 没有因此做Actor更新。

## 6. B/C离线接线已完成，但未准入、未执行

新增`actor/action_value_credit.py`与条件驱动`actor/unrepaired_bc.py`，复用原collect、CISPO/GiGPO、checkpoint和v2.1更新代码：

```text
B: A_E + A_S
C: A_E + A_S + stop_gradient(Q_terminal(s,a,b) - V_state(s,b))
lambda = 1（在新终局测试及Actor最终独立评价前固定）
```

仅在冻结目标函数/路径的可解析单函数EDIT支持域内加项，其他动作A_C=0但原优势仍训练；不选择/替换动作，不向RL注入reference。原数值mask/零优势图释放不变，新增协议保留v3.1决策边界Episode deadline处理。

实际离线检查通过：真实即时修复模型被C桥接器拒绝；完整B/C CLI在读取Checkpoint、恢复GPU或创建输出前拒绝该proxy；B+Critic和C无Critic的调用在采样前失败，避免形式化C。**尚未用GPU验证新B/C驱动，不声称真实更新已发生。**

条件性最小规模：1 Seed、每臂2轮×24，96 train/48 dev/16最终独立toolz评价；相同raw common、两臂LoRA/optimizer/RNG独立。没有终局模型或有效性凭证时不会运行。

## 7. GPU边界与用户启动通知

平台启动返回`226604 当前资源不足`；原同盘单卡规格亦显示暂无资源。未成功启动新实验、未创建新实例。用户随后明确要求停止自行开机/重试，先完成离线工作，由用户启动原GPU后再继续；已执行该指示。

**现在确实需要用户启动原实例的GPU，才能完成固定7B后续策略下的24条真实终局续跑。** 这一步不能用即时私测或CPU代理模型代替。启动后执行Session可连续完成终局Critic评价，只有信号成立才继续最小B/C；本轮即时模型不能用于C。

无需重新准备runtime/模型或下载历史包。固定inputs和执行入口已经就绪，见`docs/UNREPAIRED_GPU_RESUME_002.zh-CN.md`。旧定时关机为北京时间2026-10-27 19:00，实际启动时须保证执行窗口足够；完成持久归档/核验后主动提前关机，不等Mac下载。

## 8. 证据及存储

| 路径 | 内容 |
|---|---|
| `training/artifacts/unrepaired-controls-002b/controls.json` | 四个完整状态、12候选、来源/划分、配对Seed |
| `reports/unrepaired-action-validation-002.json` | train/dev九动作真实修复验证，test当时未检查 |
| `reports/unrepaired-test-repair-validation-002.json` | 模型冻结后独立test三动作评分 |
| `reports/operator-repair-probe-002.json` | 表示别名审计、train/dev训练、候选冻结时协议原文及hash |
| `reports/immediate-repair-selection-002.json` | 测试前选择及模型参数，只是即时修复模型 |
| `reports/immediate-repair-test-002.json` | 独立即时评价与样本依赖限制 |
| `reports/actor-critic-support-002.json` | 原实际7B决策的接口覆盖，无新Actor调用 |
| `reports/unrepaired-resource-status-002.json` | 资源不足和等待用户启动的边界 |
| `reports/unrepaired-deploy-receipt-002.json` | 完整小型部署包身份与核验 |
| `plans/UNREPAIRED_ACTION_CONTROLS_002.zh-CN.md` | 候选/划分/终局研究协议 |
| `plans/UNREPAIRED_BC_CREDIT_002.zh-CN.md` | 预先固定信用项及B/C边界 |

部署包：`training/artifacts/unrepaired-deploy-002.tar.gz`，**853,155 bytes**，SHA256 **`d61141bf4dede2412796e2c5cac080af82f156dd69df49afae1305a27a96c3c5`**；273个payload、173个blob，必需源码/JSON/inputs齐全、blob SHA与gzip CRC通过。未包含模型权重或历史大归档，未进行远端/GPU调用来打包。原持久启动器已适配002：控制续跑成功后自动完成终局标签分割、dev模型冻结和test评价，再持久归档；驱动只做了离线语法核验，未部署/启动。

已读取并行存储回复：旧包已在此前授权中冷存储，本轮不自动回取；新的11MB包/固定输入及本地Git对象可用。未调用网盘API、未删除或移动历史数据；新输入和部署包供手动PP流程保留。

## 9. 最小Todo

1. **本Session结束。用户取得原GPU后开启新Session恢复。** 不等待、不轮询、不创建替代实例。
2. 执行固定24条真实续跑；逐项报告即时修复到终局的保留/破坏/恢复，保留失败和所有分母。
3. 用真实终局标签按已固定train/dev/test选择/评价Q；不改测试候选或补采Seed到显著。
4. 若终局Q仍不能独立区分动作，直接形成该学习器的负面结果；若通过且能作用于Actor支持域，则运行最小B/C并报告实际增量/无增量及成本。
5. 每个真实GPU阶段结束先持久归档、核验，再及时关机止费。任何时候都不以即时proxy或非零梯度替代策略收益证据。
