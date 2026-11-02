# 7B 多轮 CISPO / CISPO+GiGPO 正式协议 v1

状态：**Mac 工程准备及任务合同预检完成；尚无本协议的 7B 学习结果**。机器合同为
[`actor/ab_protocol.json`](../actor/ab_protocol.json)，具体仓库、完整 revision、修复族、任务文字和可写路径为
[`actor/ab_tasks_frozen.json`](../actor/ab_tasks_frozen.json)。本提交冻结实验定义；部署后生成的 Linux `freeze.json` 再绑定源码字节、任务初始树、参考合同评分、隔离运行时。修改上述定义必须新开版本，不能把结果接续到 v1 曲线。

## 1. 历史证据与协议修复

只读从 Mac 的 `project2-7b-archive-001.tar.gz` 读取最终批次原始 `steps.jsonl`，未解包覆盖历史文件。
原始 steps SHA256 为 `81760ddd00335304934fdb2bb13040ccc7e33b91ae7a9e75bd6beea094e8f4f9`。
逐条原文、实际操作、终局奖励、分组及新解析器的**离线语法诊断**见
[`reports/7b-ab-archive-audit.json`](../reports/7b-ab-archive-audit.json)。其原始动作中不包含的操作没有被补写。

### 24/56 次失败的真实组成

| 轨迹 | 决策 | 真实原因 | 实际有效操作 | 终局 |
|---|---:|---|---|---:|
| zero/e000 | 16 | 第一次 fenced READ 后接说明；随后 15 次相同道歉文字+fenced READ，被首行解析拒绝，进入反馈循环 | 无 | 0 |
| zero/e001 | 16 | 8 次合法 READ 与 8 次缺少正文的 EDIT 交替；不是 EDIT 执行失败 | 8 READ、0 写、0 测试 | 0 |
| zero/e002,e003 | 各4 | 合法 READ→EDIT→TEST→FINISH | 各1读/写/测 | 各1 |
| negative/e004..e007 | 各4 | 同上 | 各1读/写/测 | 各1 |

32 次 dispatch：14 READ、6 EDIT、6 TEST、6 FINISH；dispatch 后 tool_error=0。实际改变工作树的仅六次 EDIT。
六条成功是各自**独立窄合同**成功；例如 e002 的 `n<=0:return` 不满足完整负数合同，不能将其算成完整 ichunked 修复。
原始复杂合同此前 0/5，已出现合法但遗漏边界/一致性的修复；协议可靠性与修复能力两者均需监测。

v2.2 只增加以下有证据支持的兼容与反馈：

- 完整单个 action fence 可拆除；“说明文字+唯一 fenced READ”仅在 fence 内全是明确 READ 且外部没有另一 action 行时提取只读动作。16 条旧失败在**离线语法检查**中可提取 READ；并未执行或重新评分，不能声称新策略少失败16次。
- header-only EDIT 仍拒绝；错误和 system 明示必须在同一响应提供完整 `def`，不会跨响应拼接或代写函数。
- 保留一次 EDIT 一个函数，多个 READ 可成只读批次；不执行混合计划、不把普通文字变成写操作。新增 import 应写入函数内部，避免现有函数级 EDIT 与模块级 import 冲突。
- 新 rollout 仍保存**完整原始生成 token、全部生成 token 的 mask 和当场 old logprob**。解析兼容不删除梯度 token，不修改历史采样分布、奖励或轨迹。

### GiGPO 分布的解释

zero 的 episode mean=1/2，故其40次决策的 `A_E` 为失败 −1/2、成功 +1/2；negative 全成功，`A_E=0`。

| 环境组 | 次数 / Token | return 分布 | `A_S` |
|---|---|---|---|
| zero 初态（含重访） | 36 / 1368 | 32个0、4个1；按 occurrence 均值=1/9 | 失败 −1/9，成功 +8/9 |
| negative 初态（含 READ 后） | 8 / 1324 | 全1 | 0 |
| zero 两个不同编辑后状态 | 各2 / 各5 | 各自 TEST/FINISH，均1 | 0 |
| negative 编辑后状态 | 8 / 20 | 四条成功轨迹的 TEST/FINISH，均1 | 0 |

非初态三个匹配组、12决策/30 Token，**没有同状态下终局结果不同的后续路径**。
两个 zero 修改文本不同，形成两个不同完整文件状态；各组甚至只有同一 episode 的重访。
negative 是跨 episode 相同修复状态，但后续仍全部成功。不同动作 TEST/FINISH 本身不产生回报方差。
strict 诊断56 singleton；真实 prompt/history/budget 不同是预期现象，不能弱化为强制重放制造匹配。

B 保留论文式环境 occurrence 分组、初态、不归一化标准差、gamma=1、omega=1。
这意味着格式失败反复停留会改变初态均值和额外梯度；**B−A 不自动等于有效的非初态信用**。
必须同时报告初态、初态重访、非初态、跨 episode / 仅单 episode 分组的 coverage、return variance、非零决策/Token。
不排除初态、不人为合并语义相似补丁、不恢复中间状态强迫分叉，不为得到信号重采样。

## 2. 任务分布与隔离

所有任务都取真实上游缺陷版和参考修复版，stdlib-only 独立 unittest，候选只见缺陷 checkout 及 public smoke。
TEST 不提供终局私有测试结果；没有测试比例、编辑数量、工具成功或过程奖励。终局独立副本跑完合同全部私测=1，否则=0；基础设施异常=null 并停止。

| split / 仓库 | 合同 | 难度与目的 |
|---|---|---|
| train / boltons | `ab-replace-empty` | 易：空 MultiReplace 身份操作，保留正常替换 |
| train / boltons | `ab-iso-fraction` | 易：小数位缩放、前导零、超六位截断 |
| train / boltons | `ab-backoff-unit` | 中：factor=1 的推导 count、显式 count、repeat、参数校验 |
| train / boltons | `ab-indexed-dead-slots` | 难：死槽后的切片与整数索引/pop；两个关联上游提交合成同一族、多方法修改 |
| train / boltons | `ab-jsonl-seek` | 难：负 rel_seek 与 EOF 对齐；多方法修复、死循环限制 |
| train / boltons | `boltons-addlist-iterators` | 难：两个文件的生成器及空迭代器、一致性；既有已见任务 |
| dev / more-itertools | zero-dev、negative-dev、原完整 boundaries | 同一上游修复族，全部开发校准，绝不充当三个独立泛化任务 |
| test / toolz | `ab-interpose-empty`、`ab-iterable-protocol` | 未用于 Actor 校准的仓库及两个独立上游修复族；只开最终测试 |

固定均匀训练分布：每轮6合同×4独立 episode=24。易/中/难=8/4/12 episode，顺序按 manifest，所有轮相同；没有按 arm 的自适应课程。
难度是依据已测单边界可修、多约束复杂合同失败制定的工程分级，**不是这些新合同已测的7B成功率**。
12决策允许多次读取、多方法编辑、公开测试和失败后继续修复，不规定 READ→EDIT→TEST 的固定序列。

隔离约束由代码检查 repository 和 repair_family 只能属于一个 split。
曾被开发观察过的 boltons 现在明确属于**已见训练域**，原开发轨迹仍不用于训练；它不再承担 held-out 验证角色。
more-itertools 的窄合同与完整合同不拆分到 train/test；toolz 不包含 ichunked 分块修复族，也不包含训练的 IndexedSet / ISO / JSONL 等修复族。
不同历史 checkout 可能包含本仓库其他训练族的上游修复；这是同一训练域中的共享知识，没有跨 split 泄漏。
训练、dev、test 均不声称排除了基础模型预训练见过公共源码的可能性。

**独立测试仅1仓库/2修复族，足以形成受控小基线，不足以声称广泛仓库泛化或统计显著优势。**
重复16次是估计随机策略 pass@1，不是16个新任务或 pass@16。后续扩容须在看测试结果前注册新版本/新未见仓库；不能用这两个测试合同调参后仍称其独立。

## 3. 公平 A/B 定义

- A：原 CISPO，episode 按任务组中心化终局奖励 `A_E`；B：同一 CISPO，`A_E + A_S`。唯一训练差异是优势输入。
- 每 seed 创建一个 `raw_ab_common` checkpoint：固定原始 Qwen2.5-Coder-7B-Instruct revision、全新 LoRA、空 AdamW，`update_index=0`。A/B **分别 restore 同一 checkpoint**，包括全部 RNG。不加载历史 pilot 的 before/after 或已更新B作为共同起点。
- seeds=`20261026,20261027,20261028`；各 seed 内 A/B 完全相同 Actor/Optimizer/RNG，跨 seed 的 LoRA 初始化可不同。初始化、生成种子及每个 checkpoint 状态均存档。
- 训练随机数：`seed + round(0-based)*100000 + episode_index*100 + decision_index`；配对臂共用规则，分化后各自采当前策略，绝不把 A 的轨迹给 B 重用。
- 每臂8轮，每轮24条，合计192训练 episode；每新批最多1次 optimizer step，microbatch=1 decision、一次完整累加、按全部生成 Token 归一化。无多 epoch、旧样本 replay、择优重采或仅训练成功样本。
- 全平局/零梯度如实记 skip，仍消耗该轮预算、推进游标；**最多8次真实更新，不承诺必有8次**。两臂可有不同实际非零更新次数，该差异是实验结果。不能补采直到次数相同。
- LoRA rank16/alpha32/dropout0、七类投影，lr=1e−5，Adam betas=(.9,.95)，eps=1e−8，grad clip=1，weight decay=0，CISPO epsilon_low=1/epsilon_high=.2；其余同 config-7b。
- torch2.6.0+cu124/CUDA12.4、transformers4.48.3、PEFT.14；BF16 matmul、FP32 residual/head/LoRA，TF32与BF16 reduced-precision reduction关闭。固定现有分块LM head、decoder checkpoint；不更换数值容差（BF16 max abs logprob error≤.1）。
- full-support categorical，temperature=1/top_p=1/top_k=0；无 constrained decoding、概率替换或多臂不同解析器。
- 两臂统一：**总 context 5120**、12决策、768 token/动作、4096累计生成 token、4000字符工具输出、工具8秒、episode600秒。溢出在生成前停止，不截断已采动作/历史。硬定时器打断 generation 时保留部分证据并终止会话，不伪造终局奖励。

5120 是本协议短轨迹**总序列上限**，不是5120 prompt+768输出；相对原报告的16K配置主动收紧。
它接近历史实际训练序列长度，仍须由第一正式训练轮记录显存上界，不能说已经测过该上限。不同两臂不得静默缩预算；若共同预算确实阻塞，两臂停下，保留失败，另注册v2从原始共同起点重来。

## 4. 连续训练、评估、恢复

原 `pilot_7b.py` 已有 round循环→snapshot_behavior→新采样→context/probability audit→update→consumed checkpoint，已有真实更新/精确恢复证据。
本轮复用 Actor / collect_episode / CISPO / GiGPO / checkpoint，只补正式入口 `ab_train.py`：

1. `init` 只允许原始 base+新 LoRA；`train` 验证 common update=0、角色/seed/config/freeze绑定；resume 必须同 arm、同 seed、同 common、consumed boundary。
2. 每轮全新采样，采样前刷新 behavior；先重建上下文并审核全部 old logprob，再实际更新。审计不通过则零更新停止；旧 batch 不进入下一轮。
3. 每轮完成即保存 adapters(default/behavior)、optimizer、RNG、batch hash、next_round、实际是否更新。零优势也记 consumed。原始JSONL、anchor、状态blob与全部reward证据保留。
4. dev 在0/4/8轮各做3合同×4条。评估前快照当前策略，评估期间不反传；Actor/Optimizer hash不变，训练RNG恢复。每个 checkpoint 使用同一评估种子集合，不能替换失败种子。
5. `--until-round 4` 只作操作性暂停；恢复从 round-003/checkpoint 开始第5批，仍累计到8轮，不重放前4批。输出目录必须全新；恢复时核对前阶段dev4的Actor/seed/轮号，已完成则不重复消耗评估预算，若评估中断才另录重试开销。
6. 三个 seed 的两臂训练及 dev 曲线全部完成后才运行 test；每臂只测试固定最终8轮 checkpoint，两合同各16条；不按 dev 挑 checkpoint。

主指标：最终 test 的逐合同 pass@1、macro pass@1；报告3个配对 seed 的 B−A 及其均值、每个任务差值，不将 episode 当独立任务给显著性结论。
次指标：dev宏均值（须声明3个合同共1族）、训练奖励/有效修复率、parse/tool error、终止原因、实际optimizer steps、Token/耗时/费用、GiGPO各scope覆盖率与非零Token。
按训练 episode 和实际生成Token画学习曲线；主公平预算是相同任务/episode/轮数上限，实际tokens与wall clock差异作为样本效率/成本指标，不为了token数相同补采。

若B仍只有初态信用，应报告“GiGPO额外重加权的A/B”，不能称验证了非初态分解；若双方全平局则报告无有效学习信号，不改奖励或临时加采。
为后续 C 留存原始状态/行为概率和独立评估合同；当前不加载、不训练、不选择 Critic。

## 5. GPU 执行方案与预算

首选已验证的单RTX4090 24GB、64GB RAM、150GB盘。历史峰值 allocated20.24GiB/reserved20.55GiB，2722生成Token/8episode总程序364.43秒，采样15.09Token/s。
新任务、多轮预算**尚未测量**：预计短序列 allocated约20–22GiB/reserved约21–23GiB；逐decision microbatch让24条批次主要增加时间/CPU证据，而非同屏batch激活显存。OOM时停止并保留失败，不自动切量化/16K/48GB。

| 项目 | 冻结量 / 规划估算（非实测） |
|---|---|
| 每臂每轮 | 24 episode；预计9.6K–24K生成Token（400–1000/episode）；硬上限98304 |
| 每臂训练 | 8轮=192 episode；最多8步optimizer；约2–5.5小时，不含所有评估，难任务耗尽预算可更久 |
| 每配对 seed | 两臂训练384，dev72，test64，共520 episode；约5–13小时 |
| 三seed全计划 | 1152 train +216 dev +192 test = **1560 episode**；约15–40 GPU小时 |
| 费用示例 | 若报价2.15元/小时：计算约32.25–86元；系统盘若.05元/小时另约.75–2元，保留盘后续另计；实际以供应商订单为准 |
| 准备/归档 | 已有模型盘可复用；新机模型下载/依赖/归档再预留0.5–1小时，不把旧364秒误当整套预算 |
| Checkpoint空间 | 3个common+48个round边界，LoRA+old+Adam/RNG；预计15–35GB，另留20–40GB轨迹/blob空间；预先检查盘余量 |

时间区间用历史吞吐外推，并考虑新增修复更长；不是上界。生成硬上限全耗尽，仅一轮生成就约1.8小时，整套远超规划区间。
第一个seed按 A4轮→B4轮→A剩余4轮→B剩余4轮；第二seed反向，第三seed同第一。
首轮就是正式数据，记录实际Token/s、wall、峰值与更新次数，无额外链路验收/能力重跑；以它更新**剩余成本预测**，不更改冻结任务/预算。单会话6小时硬停止；遇超时/OOM/null/数值失败不自动重试消费半批。
资源不足可以在 consumed boundary 暂停整个配对计划、如实标为未完成；不能只保留有利臂或只报告先跑的seed，不能用独立测试选择是否继续。

完整准备、运行和恢复命令见 [GPU Runbook](PROJECT2_7B_AB_RUNBOOK.zh-CN.md)。

## 6. 本地已验证与 GPU 待测

本地机器证据：[`reports/7b-ab-local-verification.json`](../reports/7b-ab-local-verification.json)。

- Mac Seatbelt 下11合同×缺陷/参考×public/private=44次真实独立评分；全部满足预期二元合同。首次 backoff 合同预检发现上游保留 stop=0 拒绝，已在采样前校正任务文字及测试，首次失败保留在本地ab-mac-preflight-001。
- 25项针对性回归：解析拒绝/兼容、全部16条历史可提取READ、仓库/修复族泄漏、恢复跨臂/seed拒绝、分阶段恢复不重复已完成dev预算；tiny CPU连续三轮真实采样/真实梯度/Adam更新、边界restore、旧batch拒绝、评估RNG不变、独立A从raw恢复并真实更新；shell语法通过。tiny奖励为明确标记的受控单测，不算环境RL效果。
- **待GPU实测**：新任务7B奖励方差、v2.2真实失败率、5120总长度上限显存、新八轮学习曲线、实际非初态信用、吞吐/总账单。原7B验收不重复，本轮无预训练模型加载、无租GPU。
