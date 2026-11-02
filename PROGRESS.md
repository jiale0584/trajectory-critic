# Trajectory Critic — 项目二进度

## 当前 v2：Failure-Aware Recovery 首批真实对照（2026-10-27）

- 独立分支 `research/failure-aware-recovery-v2` 从 `8f52969` 开展，原 No-go 另有 `archive/critic-no-go-8f52969` 保护引用；[首批报告](reports/FAILURE_AWARE_RECOVERY_V2_001.zh-CN.md)。未训练 Critic、CISPO/GiGPO 或 SFT。
- 855 条只读审计：547 条失败中 381 条有本地可校验起点，去重 323 Checkpoint；24 任务/10 仓库具潜在状态覆盖。冻结 8 任务/8 仓库/21 合法位置后立即执行，未下载冷存。
- 24 条新 A/B/C 实际执行、23 条独立有效评分；7 个完整配对任务 A=3/7、Random=4/7、Failure-Aware=4/7，未观察到 C 相对 B 增益。全冻结分母保留 A=4/8、B=4 个成功+3 个失败+1 个 null、C=5/8；Element B 终局因 core/Checkpoint 导出截断无法评分，不换任务、不拿旧状态冒充终局。
- 新 API 调用 468、Token 输入/输出 13,483,663/237,353、模型估计 USD .311679330，包含导出失败的实际模型消耗。追加及原失败+追加两种成本口径均保存。一次重复 Regrade 调度故障保留并仅以已有完整评分补记，未重复模型调用。
- 新成功恢复 9 条，覆盖 5 任务/5 仓库；完整上下文/后缀导出 `runs/failure-recovery-v2-001/successful-recoveries.json`，可供未来 7B SFT 分组使用，当前未训练。未租 GPU，结束时本实验运行中 Sandbox=0。

## 最终路线决策：No-go，结束本阶段Critic增量研究（2026-10-27）

- [一次性监督盘点与决策](reports/FINAL_ACTION_VALUE_DECISION_003.zh-CN.md)：历史855条有565个记录状态、84个标签混合状态；其中82状态提供不同动作的观察性偏好（11任务/8仓库），另外2状态只有同动作结果冲突。82对记录层匹配，但完整固定策略受控证据可认证数为0。
- 001/002按完整anchor去重仅5状态，含1个已修好bytes状态；真正未修复且有受控回报差异的是002的4状态/4任务/1个boltons仓库。002非平局pair为train/dev/test=6/2/2，排除reference后为2/0/0；不能形成仓库隔离且两侧均非空的受控训练—评价集，也没有自然Actor动作的独立受控排序证据链。
- 明确No-go：不执行最后B/C，不追加同任务Seed或重复校准。保留“动作回报分化存在、现有Critic独立泛化失败”的阶段性负面结论。本次仅汇总现有元数据与结果，没有GPU、训练/评价重跑、采集、冷存恢复或协议修改。

## 当前：002真实续跑与终局Critic已完成，GPU已关机（2026-10-27）

- [完整结果](reports/UNREPAIRED_TERMINAL_002.zh-CN.md)：24/24真实7B受控续跑，10/24终局成功；reference8/8、parent0/8、语义变异2/8。即时正确8/8最终保留，另2条由Actor后缀修好，不能将离线参考干预写成Actor自主发现。
- 四个未修复任务/状态均有经验动作回报差异，8个reference−负候选对照差均为正；独立终局Critic仍失败：选中BCE开发排序.25、测试.50、等长度测试0，劣于简单长度基线。不准入/不执行B/C，Actor/optimizer未变、0 step。
- 原实例已有环境/模型/common/runtime直接复用。92,369,128 bytes完整原始包（含common）已安全回Mac并核验3,095文件SHA/gzip；18:30:38北京时间确认原GPU Stopped/0小时，本轮启动至关机窗口26分28秒，估算¥.949。新实例由用户手动关机，未用于正式采样。
- 本地原始包 `training/artifacts/project2-unrepaired-controlled-002-complete.tar.gz`；SHA256 `b69ba46ae304de56cbb474be98dbe31cb597fb90fd76759ff863be73267c47fa`。详细分析/报告/提交在关机后Mac完成；下一步是保留原始结果和独立新假设，不补Seed或继续002训练。

## 历史交接：002离线工作已结束，真实实验留待新Session（2026-10-27）

- [本轮实质结果](reports/UNREPAIRED_ACTION_CONTROLS_002.zh-CN.md)：4个真实未修复状态、12个成功执行且改变文件的参考/parent/语义变异动作，真实即时私测4修复/8未修复；8个正负比较（4个等长度），来源均明确标注非Actor自然采样。
- 预先固定train=bytes/singular、dev=Bits、test=split；模型在测试评分前冻结。旧词级特征不能区分`<`/`>`、`+=`/`-=`的问题已修复，但即时修复Critic开发排序.25、独立测试.5、等长度测试0，尚无可靠动作价值模型。
- 新24条固定7B终局续跑、终局Critic及条件性最小B/C源码/输入已离线准备和核验；即时proxy被C桥接器/CLI拒绝。原CISPO/GiGPO数学、数值mask和图生命周期处理保留，未伪造终局或Actor更新。
- 原实例无库存；按用户最终指示，本Session立即结束，不等待、轮询、扩展准备或启动替代实例。用户取得原GPU后，由**新Session**按[已保存的执行入口](docs/UNREPAIRED_GPU_RESUME_002.zh-CN.md)恢复。本轮新7B轨迹/Actor step均0，B/C未准入/未执行。

## 活跃研究分支：非初态机制诊断及24次真实7B受控续跑（2026-10-27）

- 独立worktree `trajectory-critic-local-credit` / `research/local-credit-critic`，起点`7c4e4d7`。[实际研究结果](reports/LOCAL_CREDIT_MECHANISM_001.zh-CN.md)。主工作树交由并行存储任务，不在此改动。
- 全四轮冻结A_S重算完全一致。B/0非初态跨Episode组0，B/1仅2组9决策，全部已修好的Bits状态且reward=1；动作多样但无回报差异。完整状态/预算匹配对0，环境分组不能直接当严格Q(s,a,b)对照。
- 完成24/24真实7B受控续跑：4闭合非初态×2实际EDIT×3配对Seed，3成功/21失败。bytes为3/3对0/3，另三任务均0/3对0/3；只有1/4状态有非平局动作信息，0 Actor更新，不冒充on-policy GiGPO训练。
- 已实际训练历史855条轻量动作探针和真实受控数据的留一任务Q探针。受控唯一有信息的任务被留出时，训练侧18条全0、0个非平局训练组，动作排序为数值平局；未得到可靠独立动作Critic，故本轮B/C未启动、不宣称增益。
- 新11MB原始包已在远端持久盘与Mac核验全部3024 payload/24初态；仅修正初态hash汇总的可变引用元数据问题，原包/原reward保留。GPU及时停止；随后0 GPU无卡导出已停止，最终实例0/h。下一修正聚焦候选动作/状态信息覆盖，不做协议重构或无限校准。

## 当前阶段：local-v3.1 研究收官与后续路线（2026-10-27）

- 依据结果提交 `4ddb095` 固化[独立阶段性 A/B 记录](reports/LOCAL_V3_1_STAGE_CLOSEOUT.zh-CN.md)及[原始证据索引](reports/local-v3.1-001/EVIDENCE_INDEX.zh-CN.md)：A/B各两轮、96 train、48 dev，各2次真实step及非零梯度/LoRA变化；独立test和Critic采集均0。
- A训练3/24→7/24、dev7/12→8/12；B训练3/24→6/24、dev7/12→7/12。真实参数更新与GiGPO改变梯度已验证；非初态局部信用分配和GiGPO策略收益尚未验证，不宣称B优胜。
- [下一阶段计划与优先级Todo](plans/POST_LOCAL_V3_1_RESEARCH.zh-CN.md)：先离线解释非初态A_S=0，再做多Seed正式A/B及独立任务评价，最后在固定B上检验Critic增量；不预设Critic有效，不重建大量成功率校准门槛。以下待GPU/校准提案为历史状态。
- 本次只整理Markdown研究记录，未启动GPU/训练、未改算法、未移动或删除训练数据、未创建大型副本；原始归档及核验凭证保留，可交接独立存储整理任务。

## 最新：local-v3.1直接探索性配对训练已实现，待原GPU可用（2026-10-26）

- 正式取消旧两混合族准入与完整新校准，新增独立探索协议和远端持久启动入口；直接A/B各两轮、96条新鲜train与48条dev，toolz test为0。历史v3失败结论与冻结不追改。
- 统一16决策/1024动作Token/8192累计Token，context首选8192；仅GPU OOM时按冻结降序候选回退，实际Backward/AdamW后一次冻结，再创建原raw common。Mac未声称GPU显存通过。
- 零优势消费轮次；解析/工具/预算/重复失败、非初态局部信号缺失、早期B不胜均不阻止后续训练。原v2.1异常隔离不改。
- B每轮保存同策略/批次A_E与combined真实梯度对照，按初态/重访/非初态归因；6项新CPU检查及4项相关数值回归通过。没有租机或启动GPU。
- [实施记录](reports/LOCAL_REPAIR_V3_1_PREPARATION.zh-CN.md)、[原4090直接运行与归档命令](docs/LOCAL_REPAIR_V3_1_RUNBOOK.zh-CN.md)。首要待执行为真实两臂两轮学习，不再插入完整任务校准。

## 最新：SEARCH/REPLACE v1已实现，固定16条协议对照待GPU执行（2026-10-26）

- `actor/local_edit.py` 提供有界行区间READ、字面SEARCH和精确SEARCH/REPLACE多文件事务；取消完整函数/同名AST限制，全部块验证后提交，缺失/多重匹配、非法路径、写入失败和可捕获中断不留下部分修改。
- 新环境接入现有on-policy Rollout，保留原Token/logprob/mask，新增结构化错误、预算反馈和完整文件/messages/budget闭合边界；支持恢复到同一状态后执行不同候选动作。原CISPO/GiGPO/v2.1数值机制不改。
- 12项针对性本地测试、21项相关既有回归通过；5个真实历史编辑意图显式转换后可执行，1个截断class案例不推断。转换用例不作为Actor样本或修复成功证据。
- `tc-agent-protocol-ac-001` 冻结原四合同×2新seed×2协议，A=旧函数EDIT、C=新局部编辑；合计16条、0更新，同一raw Actor、12决策/4096累计/768单步。此A/C不是算法A/B/C。
- [实现与GPU命令](docs/SEARCH_REPLACE_PROTOCOL_V1.zh-CN.md)、[冻结及测试证据](reports/local-edit-v1/README.md)。目前无GPU实例，未租机、未采16条；后续依实际接口/编辑/私有成功结果决定是否进入新鲜正式校准，不启动多轮训练或Critic采集。

## 最新：完成 7B Agent 协议与训练环境针对性审查（2026-10-26）

- [完整报告](reports/AGENT_DESIGN_REVIEW_V2_001.zh-CN.md)：追踪项目一 mini-SWE Bash/S0 链路与项目二自定义 JSON→文本→函数级 EDIT 的实际源码和提交；函数级编辑是工程选择，不是 RL 必需。
- 全量核算117次EDIT错误，含23次明确混合动作、16次函数后附TEST、15次模块import、17次多余围栏及其他定位/类目标/包装/残缺错误。349次Parser、167次EDIT本地重放均与原记录一致。
- 41个唯一保存状态分析性私有重评分，32条原终局奖励全部复现。30条耗尽中19条无实际文件修改、11条有修改但未过完整合同，0条是“修好但没FINISH”。仅3次动作达到768，累计4096不是直接阻塞。
- 推荐下一独立协议采用轻量SEARCH/REPLACE事务及行区间/搜索读取，先做固定16条旧/新协议GPU设计小比较；尚未迁移、未租GPU、未修改任务/评分/预算或v2.1数值机制。语义理解与自然训练信号不足仍需独立验证。
- [分析器](training/analysis/agent_design_review.py)与[全量机器证据](reports/agent-design-review-v2-001.json)可复核，原归档及冻结记录保持不变。

## 最新：v2.1 数值异常过滤落地（2026-10-26）

- 新协议 `actor/ab_v21_protocol.json`：`.1` 只标记异常，训练 mask 按路径取并集；超过2%仅记录集中情况，达到20%才在更新前暂停；不可隔离的系统性计算错误保留暂停能力。
- 实际可导路径再次过滤，损坏决策/非finite backward独立剔除；有效梯度按最终有效 Token 数归一化后继续 CISPO/AdamW。1%/2%/3%异常真实CPU更新通过，异常Token梯度为0，正常参数梯度匹配独立masked Loss。
- 9项针对性检查及24项已有Actor/GiGPO/v2回归通过；直接只读使用v2归档内保存的v1完整重评分向量及v2三个真实最差位置。v2完整异常Token总数无法由原最差摘要精确恢复，未声称只有3个。
- [协议修改、验证及后续阻塞](reports/NUMERIC_FILTER_V2_1.zh-CN.md)。v1/v2原实验身份/失败结论不变；未重跑32校准、未审查EDIT或修改任务分布。新GPU仍需短程计算验证、新freeze；混合回报任务不足及93.75%预算耗尽仍为独立阻塞。

## 最新：7B A/B v2完成32条校准，数值及分布硬停止（2026-10-26）

- 按`93de390`接管新实例`gpu-instance-f7cfb46e`，实际4090/24564MiB、50GB盘健康；锁定torch2.6/cu124，模型revision/四分片SHA、原隔离runtime身份、四新合同Linux绑定通过。远端持久进程直接执行`actor.ab_v2_run`。
- 原两异常决策数值诊断通过，forced-cached精确重放、train/eval差0、非零unit梯度；未更新或追认v1。新鲜32校准/349决策/43159token在概率审计max`.16787028>.1`停止，3个决策两路径越线，0真实训练更新。
- 离线冻结分布核算另失败：replace/ISO/slice/addlist为0/1/0/0成功（每合同8条）；仅1个混合合同、预算耗尽30/32。解析失败55/349=15.76%及每合同读改测条件通过；不能因解析通过忽略117次EDIT工具错误。
- GiGPO非零局部优势46决策/10448token均在初态/重访；非初态95决策无局部信号。本批B−A梯度未测，三个seed两臂均0轮/0正式Episode/0更新，dev/test未执行；没有策略效果结论。
- 原始233194899字节包及1626文件hash/gzip CRC在Mac核验后关机，Stopped/计算0/h；官方计算5033秒、¥3.00，当前50GB盘¥0/h。归档另包含原隔离runtime实体。未重采、未改阈值/奖励/任务、未启动C。
- [完整报告及v2.1候选/最小恢复](reports/7B_AB_V2_001.zh-CN.md)、[机器证据](reports/7b-ab-v2-001/README.md)。原v2没有合法续训练边界；后续需显式新版本解决数值与分布两问题。本次仅新增只读归档分析，不修改冻结Actor代码。

## 最新：7B A/B v2四合同落地、冻结与同次租机续跑（2026-10-26）

- 新ID四合同replace/ISO/限定切片/addlist，4×6条/轮；backoff/JSONL移出主分布，v1/历史记录保留。16次bug/ref×public/private评分及17次真实工具/部分错误修复评分通过，未加载预训练模型。
- 发现urlutils包内导入会alias到dictutils，旧导入方式不能证明vendored副本独立通过；v2 public/private改为真实完整文件standalone加载，只修一份仍失败。发现前的部分修复误通过留证，不重评旧reward。
- [正式v2协议](docs/PROJECT2_7B_AB_V2_PROTOCOL.zh-CN.md)、[运行与恢复](docs/PROJECT2_7B_AB_V2_RUNBOOK.zh-CN.md)、[冻结证据](reports/7b-ab-v2/README.md)。A/B定义/模型/optimizer/二元奖励/on-policy原则不变；3seed×8轮，dev0/2/4/8与最终独立test。
- 新定点数值入口准备两条原始step＋真实common；保留`.1`并增加实际可导train路径审计，GPU梯度敏感性待测。32条零更新校准、首配对每臂2轮、有效更新/成本门槛后同会话自动扩展；非初态分叉只诊断、不作为启动门槛。
- 10项直接相关检查通过，含mock完整48轮调度与不重采恢复；不算GPU学习证据。当前可部署冻结计划，GPU数值/自然奖励方差/真实多轮学习仍未执行，本轮未租GPU、未重复加载/隔离/Checkpoint/基础训练验收。

## 最新：AB002 离线诊断与下一版研究门槛（2026-10-26）

- 基于 `d369e72` 只读完整归档，核对208决策/20868 token及两个异常；比率为0.8776173/1.1066297，均未触发CISPO上裁剪。本批优势全零，实际无梯度/更新；保留原`.1`阈值及历史拒绝，不追认旧批。
- [逐合同与数值分析](docs/PROJECT2_AB002_OFFLINE_ANALYSIS.zh-CN.md)、[机器证据](reports/7b-ab-002-offline.json)包含24条原文/终局证据、两个跨episode非初态组（均零方差）及数值路径局限。
- 仅修复EDIT完整source fence前空行，离线语法确认dev21例/train0例；不执行旧动作、不改历史reward。3项针对性检查通过；未重复模型/隔离/checkpoint验收。
- [独立实验决策复盘](docs/PROJECT2_EXPERIMENT_DECISION_POSTMORTEM.zh-CN.md)记录可预判风险、门槛遗漏和重复实验成本；[v2提案](docs/PROJECT2_7B_AB_V2_PROPOSAL.zh-CN.md)提出4合同×6、可观测public反馈及L→N→C→P启动门槛。
- 本轮未租GPU、未采样/重评分/更新。v2仅提案、尚未冻结；数值算子定位/可导路径、32条自然方差与非初态分叉、小配对训练仍待验证，不可直接启动完整正式训练。

## 最新：健康4090完成首批正式采样，数值准入失败（2026-10-26）
- 新实例 `gpu-instance-1ca20d11` 的原镜像及锁定torch2.6/cu124均健康，四分片SHA、隔离及11合同评分冻结通过，按d171bcf持久启动完整A/B脚本。
- 实采dev0 12条（5成功）＋A首批24条（全0），共284决策/29484Token。首批20868Token中2个cached/teacher-force误差超0.1，max=.13054466，原始common只读复核复现；更新前自动停止，0已消费训练轮/0更新，B和独立测试未运行。
- 原始action/old概率/reward未改。A_E/A_S全零，真实非初态89决策/5165Token也无回报方差；不能冒充A/B学习曲线或GiGPO收益。开发另发现21次空行+单函数fence兼容错误，本轮未修改冻结协议。
- 全量95,875,094-byte归档回Mac，694文件哈希及gzip CRC通过，含原始LoRA/Optimizer/RNG共同checkpoint。之后平台关机复核Stopped/计算0/h；实际计算¥3.69、已观测盘¥.01，保留100GB盘仍¥.02/h。
- [报告](reports/7B_AB_002.zh-CN.md)及[机器证据](reports/7b-ab-002/README.md)。正式三seed八轮目标仍未完成；下一前置为数值一致性与真实7B任务方差校准，Critic收益尚无结论。

## 最新：正式A/B新实例CUDA阻塞，已归档关机（2026-10-26）
- 仅连接新ID `gpu-instance-654f1120`，部署 `0b31e91`；实测4090/64GB/100GB。锁定torch2.6+cu124和原镜像torch2.13+cu132均cuInit=100，实际CUDA分配失败，`nvidia-smi -q`明确`GPU requires reset`。
- 未加载预训练模型，正式轨迹/更新/评估全部0；未改协议或伪造零奖励。停止部署，不在故障GPU上循环重试。
- Mac阻塞归档3,190,077 bytes，压缩包SHA及38个payload哈希/gzip CRC全通过后，平台关机并刷新确认Stopped、计算0/h。实际订单01:01:11—01:31:37、30分26秒、¥1.09；保留100GB盘仍¥.02/h。
- [阻塞报告](reports/7B_AB_001.zh-CN.md)及证据；正式多轮结果仍未取得。新增只读CUDA健康探针，供平台修复后在下载模型前识别此类故障，不修改冻结Actor/训练口径。

## 最新：7B 多轮公平 A/B 协议与本地准备（2026-10-25）
- 只读审计最终56原始决策：24失败=16带说明的fenced READ+8无正文EDIT；非初态12决策全部成功后TEST/FINISH，局部优势为0有数据依据。v2.2仅兼容明确只读包装并改善错误反馈，不重写旧动作/概率/奖励。
- 冻结11个真实上游合同：boltons训练6、more-itertools开发3（同1族）、toolz独立测试2。仓库及修复族隔离，旧开发任务不进入独立测试；44次Mac独立评分验证bug/ref合同。
- 新正式入口从raw 7B Actor+空Optimizer共同checkpoint分别启动A/B；8轮×24条/arm、3配对seed、固定dev0/4/8与最终test。5120总context、768/action、4096/episode，复用24GB短轨迹配置及现有CISPO/GiGPO/恢复代码。
- tiny CPU真实三轮更新、restore/旧batch拒绝、评估RNG恢复及独立A更新通过；新任务7B奖励方差/非初态信号/真实学习曲线/显存费用仍待GPU测量。本轮没有租GPU或重跑既有7B。
- [正式协议](docs/PROJECT2_7B_AB_PROTOCOL.zh-CN.md)、[可执行命令](docs/PROJECT2_7B_AB_RUNBOOK.zh-CN.md)、[本地证据](reports/7b-ab-local-verification.json)。

## 最新：7B 真实混合奖励、一次 CISPO/GiGPO 更新及精确恢复（2026-10-25）
- 单 RTX4090 24GB：全程 149 决策/18739 生成 Token、21 条完成评分轨迹及 1 条未评分中断；原始复杂任务 0/5 成功。独立窄开发任务在最终新鲜批次 6/8 成功，真实 B optimizer step=1，LoRA delta L2=.0456547。
- 两批曾因 cached/full-prefix 最大误差 .10205/.12198 停止，旧样本未训练；关闭 BF16 低精度归约并回到锁定 torch2.6/CUDA12.4，控制项绑定策略身份，全新 8 条 max error=.0461951 通过原 0.1 门槛。
- 同一初始 Actor/Optimizer 上 A 只求梯度并核对未改，B 更新一次；实测额外梯度 L2=.0127815。非零 A_S 36 决策/1368 Token，均来自初态及重访；非初态信号仍为 0。恢复六项全精确。
- allocated/reserved 峰值20.24/20.55GiB，未 OOM；实际最长训练 prompt4540，不是实际16K验收。新增明确选择的 chroot/seccomp/nobody 后端解决容器 namespace 禁止问题，隔离及原/新任务预检通过。
- 完整1.21GB归档与665文件哈希已在Mac核验；06:27:19关机并复核实例费0/h。实际计算订单3.17元，已结算磁盘.06元；磁盘保留仍.05元/h。[实测报告](reports/7B_CISPO_GIGPO_001.zh-CN.md)。这是开发机制基线，未开始正式A/B/C或训练Critic。

## 最新：P0 失败审计与 Linux/7B 运行准备（2026-10-25）
- 离线逐条审计历史 25 次解析失败：0 完整合法单动作误拒、10 多动作计划、12 路径/参数错误、0 纯普通文本、3 其他协议不匹配。只读批次 v2 可确定性提取其中 1 条，不改旧 Token/logprob/Reward，不重放 batch。
- 7B revision/四分片 SHA/tokenizer 元数据固定；复用 Actor/CISPO/GiGPO/checkpoint，新增 Linux bubblewrap 隔离探针、任务预检及 capability/多轮训练入口。初始开发预算 16 决策、1024 Token/动作、8192 累计 Token、16K context，带工具/episode/会话超时。
- 18 项不同的针对性回归通过，Mac 缺陷/参考独立评分预检通过；尚未进行目标 Linux 隔离、7B 显存/数值/能力/真实学习验证。没有 Critic 重训或新的预训练 Actor 采样。
- [本轮说明与运行命令](docs/PROJECT2_P0_7B.zh-CN.md)；[六类研究问题台账](docs/PROJECT2_RESEARCH_ISSUES.zh-CN.md)。下一步直接在 GPU 摸清可训练开发分布，再冻结公平 A/B/C；零优势 skip 不算 RL 研究成果。

## 当前阶段：Actor + CISPO真实CPU最小更新完成（2026-10-22）
- 新增 `actor/`：固定Qwen2.5-Coder-1.5B-Instruct revision + CausalLM/LoRA，真实逐token采样与old logprob、完整step JSONL、多轮上下文mask、独立冻结behavior adapter、可导重评分、CISPO和optimizer/RNG恢复。
- 真实1.5B **CPU/FP32** 数值验收：4个生成token、人工+1优势，实际backward/step，LoRA delta L2=.0320716773，版本变化、old不变、保存重载logprob完全一致。这不计环境奖励RL。
- 真实单轮Coding奖励验收：固定2任务各4样本，reward分别[0,0,0,1]、[1,0,1,0]；574个生成token，真实优势驱动一次CISPO更新，LoRA delta L2=.0320358193、梯度有限、保存恢复通过。无新DeepSeek/API调用，无GPU租赁。
- 两次更新前停止保留：评分SIGXCPU初版误分invalid，修正后复用token；8条长输出FP32 parity max2.46e-4未过原1e-4判据，数值诊断后明确校准为1e-3，原失败不覆盖。恢复沿用原8输出，无新增采样或改写old概率。
- 最终13项CPU测试通过，包括CISPO clip仍有梯度、token归一化、正负优势、全平局skip、old/stale保护与下一次更新恢复bitwise一致。机器证据 `reports/actor-cispo-001.json`，9条唯一真实生成 `reports/actor-cispo-001-steps.jsonl`。
- **未完成CUDA/BF16、24GB显存或多步Agent RL验收；GiGPO/Critic增量未实施。** 当前真reward轨迹全部step0，不能冒充GiGPO非初态分组或策略成功率提升。
- 操作入口 `actor/README.zh-CN.md`，结果 `reports/ACTOR_CISPO_001.zh-CN.md`。下一P0为用户提供GPU后的BF16 smoke/8K压力验证，以及真实多步工具适配→终局reward回填→CISPO更新；然后测自然anchor覆盖实现GiGPO。

## 当前阶段：S0真实闭环及16次受控实验完成（2026-10-22）
- 核心目标固定为Coding Agent多步RL与局部信用分配：A=CISPO+轨迹优势、B=CISPO+GiGPO、C=B+Trajectory Critic；最终看C相对B的任务成功率／样本效率与总成本。
- 新增项目二薄适配层，复用ARE真实restore/execute_actions/resume/pristine regrade。16/16通过动作实际分派/反馈、完整预算后缀、原前缀/仓库/策略一致性和独立评分复核；项目一只读。
- 4任务×2动作×2重复：4组完整2×2、8个state-repeat配对、0组状态内reward差异；12个reward0、4个reward1。9条input guard-stop、3条LimitsExceeded、4条Submitted，预算截断不冒充自然结束。一次零调用Harbor schema拒绝已留痕修复；付费rollout未重跑。剩余sandbox0。
- 85次实际请求；模型usage参考估算USD .085385688，含1.10保护系数结算USD .0939242568；Agent原费用增量另列，均非供应商账单。Sandbox参考估计CNY .1512088211。无新GPU训练/推理。
- 历史855条有565起点严格状态、245重复起点、241不同动作起点、82混合回报对照；这些多为主动恢复，不是自然on-policy GiGPO覆盖率。原数据可直接用于CISPO的on-policy batch为0。
- 结果没有证实首动作价值差异或Critic增益；新候选冻结Critic评分未执行，平局实验也无判别指标分母。报告 `reports/S0_CONTROLLED_001.zh-CN.md`、机器证据 `reports/s0-controlled-001.json`。
- **下一最高优先：可训练Coding Actor token概率/版本/mask接口→一次真实CISPO更新→GiGPO状态锚点与优势。** 具体模块及A/B/C预算协议见 `plans/ACTOR_RL_MINIMUM.zh-CN.md`。不自动扩大Critic采集。

## 当前阶段：S0零付费动作执行契约验收（2026-10-22）
- `s0/` 独立适配层已实现：直接注入冻结动作，无query/resume；真实ARE恢复函数在合成本地Git上验证；动作原文/hash、消息/反馈、逻辑动作/工具/API账本和中断至多一次语义已测试。
- 17项测试通过；冻结4任务、8个动作前状态、8父前缀和16候选，覆盖信息获取与编辑后验证。历史候选仅做32次mock尝试，未执行历史shell，无真实Reward。
- Full-action/State-only共享固定6144 state token及mask，action预留2048；候选不改变state截断，超长动作拒绝。
- 结论：S0本地/mock核心契约通过；原任务镜像恢复、真实工具/Agent后续衔接、请求预算与pristine评分尚未验收，不能直接进入16次真实受控Continuation。
- 入口 `s0/README.zh-CN.md`，报告 `training/analysis/S0_CONTRACT_ACCEPTANCE.zh-CN.md`，机器证据 `training/analysis/s0-acceptance.json`。本轮零付费、无GPU/训练，项目一与历史实验严格只读。

## 当前阶段：研究目标与下一阶段设计复核（2026-10-22）
- 第一次真实 GPU 训练已完成；工程通过，主要概率指标未超过 Visible Shallow，未证实可靠局部动作增益。既定 checkpoint 与历史评价保持不变；GPU 已由用户关闭。
- 首次离线诊断及 82 组严格对照审计已完成。研究方向见 `training/analysis/PROJECT_TWO_RESEARCH_DIRECTION.zh-CN.md`，相应历史证据和复现脚本纳入版本管理。
- 项目二独立主问题收敛为固定后续策略下的动作条件价值及局部优势；只改善分支/Checkpoint 调度属于项目一扩展，不作为独立信用分配证据。
- 主推荐下一步先做零付费的动作规范化与固定共享状态表示契约验证，再决定是否进入分阶段受控重复；原 120 次计划改为条件备选，不自动执行。
- 本轮仅本地研究分析及文档整理，无 GPU、训练、新付费 Rollout；项目一严格只读。以下“训练准备完成”等段落为历史记录。

## 最新执行：第一次GPU训练准备完成（2026-10-21）
- 先读 `TRAINING_READINESS_REPORT.md` 和 `training/README.md`。本阶段已完成真实数据构造、固定模型、GPU训练/评估/恢复工程及轻量验收；下一步是租GPU执行真实1.5B满8K smoke和正式训练。
- 855条实际覆盖25任务、10仓库、150父前缀、564Checkpoint、565严格状态；82对照来自11任务。重新核验7,113份证据文件hash、855份原始轨迹/Reward、564个Checkpoint。
- 正式训练数据版本 `8702da81749d0851`，位于 `training/artifacts/critic-v1/`；四种时间视图已导出。任务/仓库/父前缀/状态/重复轨迹等跨split重叠0；train/validation/test=543/120/192条、16/3/6任务、52/21/9对照。测试仅2仓库，排序对照仅2任务，不能把192轨迹当192独立样本。
- 固定首版：Qwen2.5-Coder-1.5B-Instruct（revision见config）＋NF4 QLoRA rank8＋scalar head；状态＋首动作预测终局成功概率，任务等权BCE，pair仅评估，不作逐动作因果标签。8192tokens来自真实长度统计；训练3epoch/102更新。
- 推荐RTX4090 24GB、32GB RAM、50GB SSD，预计全流程2–8小时（未GPU实测）；A10080为充裕档。启动、CUDA依赖、权重准备、smoke、恢复及评估命令均在操作手册。
- 5项轻量测试通过，包括极小随机Qwen的Trainer/LoRA/head保存恢复；全855条主输入与16文件hash preflight通过。简单基线已实际评估，visible_shallow test macro Brier=0.176257、pair=5/9，不能用整体AUROC替代同状态排序证据。
- 便携数据包 `training/artifacts/critic-v1-8702da81749d0851.tar.gz` 已生成，Git忽略；历史data快照及CURRENT保留。无GPU租赁、无新付费Rollout、无基础模型权重下载、未改项目一；真实GPU反向传播/显存/吞吐仍待按手册验收，不声称已经训练成功。

## 最新执行：counterfactual-002（126/126完成，验收通过）
- 已按用户本轮要求取消first_task_coverage强制停止，126个冻结候选全部处理完成才自然结束；仅系统性故障或用户停止提前结束。队列digest保持 `771857ab3b033b80a515dce7db97adb29c20c1b5c72b9b475dc17a0ca90d7b9a`。
- 原配置/离线验收/空Ledger与729条快照指针已归档到 `plans/counterfactual-002/history/first-task-coverage.json`，运行目录也保留副本；`execution_policy.py`记录执行策略v2，不改模型、temperature、动作预算、资源或Reward。
- 首次60路启动遭遇DNS及传输故障：61条准入中6条完整完成、55条在模型执行前的环境/Agent setup失败；其余65条尚未领取。原始审计见 `runs/counterfactual-002/audit-infrastructure-before-recovery.json`。
- 已核对55条均无agent_execution/agent_result/模型产物，网络API读取恢复后按原Ledger归档并重领，原6条完成结果复用。最后Runner PID=81348（已退出），状态stopped_candidates_exhausted，不要重复启动。
- `runs/counterfactual-002/live-acceptance.json`验证cf-006完整成功；最终126条均严格状态对齐，126份模型Rollout与126份有效Regrade，归档中额外模型执行产物0。
- 最终71成功、55有效评测失败，新增70组严格对照；cf-076恢复成功但首动作与历史相同，未计新对照。当前未解决环境失败0、剩余0、在途0，云端剩余Sandbox0。
- 模型增量费用USD 1.449716976、1254次调用；实测Rollout执行重叠峰值60、Pristine Regrade峰值27，非仅配置值。8项恢复测试及1项全队列策略检查通过。
- 最新数据：855条（308成功、547失败）、82组严格对照，`data/0b543e15ef46e1a5`；原快照保留。完整比较见 `COUNTERFACTUAL_002_REPORT.md` 与 `reports/counterfactual-002-results.json`。
- 下一步建议：先用已有数据做task/父前缀隔离的离线训练与评估，按发现的覆盖缺口决定定向混合补采；不自动启动新批次，不把观察到的产率差异解释为策略因果提升。

## 上一阶段：数据质量与采样分析（历史记录）
- 先读 `SAMPLING_ANALYSIS.md` 和 `reports/sampling-v2-summary.json`。确认93个候选全为单次历史成功；92个新首动作、92个不同patch，只有5个相反Reward，因此新增5组；已重点核对cf-007/032/053/078/091。
- `sampling.py`实现evidence-gap-v2；`critic_data.py`未来导出使用新策略与独立快照版本，原729条快照指针保留。本轮未改Reward、未执行模型。
- `counterfactual-002`已离线准备：126状态、9任务；计划在 `plans/counterfactual-002/`，运行副本及空Ledger在 `runs/counterfactual-002/`。另18个推荐状态待模板兼容性验证。126不是采集授权或固定规模目标。
- 全126个Checkpoint严格身份/预算校验通过；12项恢复及采样/隔离测试通过。首个task覆盖轮次由当前9个任务推导，未来显式启动后落盘即退出复核，后117条不自动领取。`collect.py --batch`复用原执行链和60路调度，新批次运行进度只写本批次，不覆盖此文档。
- 离线比较不足以证明新方向产率更高：原636数据上新优先状态缺乏本轮执行覆盖；下一步按task/父前缀覆盖结果判断边际增量，详见报告第7节。

原93个候选已全部完成。后续 Agent 先读 `RECOVERY_REPORT.md`、`runs/night-001/recovery-acceptance.json`、`status.json` 与Ledger，再检查真实进程。不要为已耗尽队列重复启动Runner。

## 已完成
- 只读复用项目一 `/Users/Apple/Projects/adaptive-rollout-engine`；未改动其源代码、实验或已有工作树修改。
- 实际读取并核验历史原始消息、Checkpoint payload hashes、patch hash、Restore 和 Pristine Regrade。
- 当前有效 Continuation：729；成功/失败：{'0.0': 492, '1.0': 237}；严格同状态不同动作结果对照组：12。
- 数据快照：`/Users/Apple/Projects/trajectory-critic/data/de4763f37a03d7a0`；`data/CURRENT.json` 指向最新快照。历史快照保留。

## 真实运行状态
- 状态：stopped_candidates_exhausted；最后Runner PID：72224（已退出）；最近更新 epoch：1792556218.4686432。
- 实际结果：93/93完整完成（88个reward=1、5个reward=0）；当前环境失败0、剩余候选0、在途0，云端剩余Sandbox0。保留12次原模板409及36次恢复过程中Regrade目录初始化故障的完整历史；均已恢复。
- 已准入候选（不等于实际模型执行）：93；完整完成：93；队列状态数：93。实际阶段见 `live-cloud-status.json` / `audit-current.json`，注意快照时间。
- 账本：`runs/night-001/ledger.json`；费用复用 Harbor `checkpoint-phase.json` 与 runner 的实际增量，request_budget 仅在原始记录提供时保留（本次验收为 null）。
- 日志：`runs/night-001/collector.log` 与 `runs/night-001/harbor/jobs/*/job.log`。
- 已因候选耗尽退出，无需再发停止信号。验收与实测并发、数据价值明细见 `RECOVERY_REPORT.md`。

## night-001历史恢复策略（队列已经全部完成）
- night-001原93条已耗尽，不要重新启动；原策略无批次时间截止、固定样本上限或固定美元停止线。
- 并发依据：项目一r3中央账本30个active configs × 每配置2 rollout；1,980条完成动作的起止时间验证实际重叠峰值60。保留原任务CPU/内存/镜像配置（例如Flipt为1 CPU、4096 MiB、10240 MiB storage）。
- 保留原始单动作调用/执行预算以维持历史可比性和防止挂起，不作为批次结束条件；仅有正向证据证明 Agent 未启动的模板409允许自动重领；已付费Rollout只允许复用并补失败Regrade。
- cf-006 旧失败为 Regrade 超时：付费10调用、USD 0.008946192、patch完整；仅允许一次 regrade-only 恢复，历史失败证据归档保留，不重复模型调用。
- 连续两次执行/认证/Sandbox 故障停止，保留 null reward；验收失败则不进入批次。
- 中断状态只有已有 ARE rollout-state 的任务允许 regrade-only 恢复；缺少安全恢复状态则标记 uncertain 并停止，绝不盲目重跑付费调用。
- 模板就绪：`template_ready.py`，每模板跨进程锁，查询实际build状态，等待READY，终态error停止。保留Harbor目录及environment后置初始化。`recovery.py`在移动失败证据前先持久化恢复意图，归档于history。
- 本次恢复证据：`audit-before-recovery.json`保存原12次409与云端模板时间线；`history/*-regrade-provisioning`记录适配层首次恢复漏目录初始化导致的Regrade基础设施故障，仅恢复Regrade，不重跑模型。
- 离线训练语料不等于可直接 on-policy CISPO 数据：未记录 token IDs/logprobs 或不可变模型权重版本；终局奖励不等于动作因果标签。后续按 task/repository 分割避免泄漏。

# 2026-10-26：固定16条Agent协议对照已真实执行

- 执行提交`3ec7088`，优云实例`gpu-instance-f7cfb46e`复用原模型、锁定venv和隔离runtime，完整A8/C8，0 optimizer、0更新。
- A/C Parser 91.49%/54.93%，真实改文件24/2次，私有成功0/8与0/8，均100%预算耗尽；C预登记六项筛选全失败，不直接进入正式A/B或Critic。
- 全量GPU归档回Mac，3066个payload哈希及实验manifest校验通过。SHA256 `7edb7ba753680f7688918790fa5afe5996be65c5de609e431b68a17112ed0b83`。
- 归档/报告提交后已关机，UTC11:39:45确认Stopped、实例0/小时；保留系统盘。当前会话两笔完成计算订单实付合计¥1.42。
- 结果、原始证据、下一步及费用/关机凭证索引：[实测报告](reports/AGENT_PROTOCOL_AC_001.zh-CN.md)。

# 2026-10-26：早期7B成功与boltons失败只读直接差分

- 从`46bcc8f`读取四份原始GPU归档，核对92条Episode/854决策、实际freeze及源码，未启动GPU、重评分或改动算法/原始数据。
- 早期6成功只有3种补丁、1个初始工作树；四条negative最终补丁完全相同。计入task/runtime则2个初始环境。实际pilot seed20261028，非generic freeze中的20261024；全部冻结Actor Python匹配`c47f71c`，远端experiment原HEAD记录为部署底座`520f628`。
- 同次v1窄开发仍5/8，另外完整ichunked0/4才合成5/12；同Actor/预算boltons0/24。六条早期成功实际均能放入后来预算，主要差异为任务合取、状态表示/可观测性、反馈及协议执行负担，而非基座换型或单一预算原因。
- 给出4个独立上游局部缺陷P0合同与1个P1后备，保留旧v2.3接口、二元私测、仓库/修复族split及CISPO/GiGPO/v2.1；候选尚未采样、评分或冻结，不启动下一轮训练。
- 报告及原始证据：[直接差分报告](reports/EARLY_7B_SUCCESS_VS_BOLTONS_DIFF_001.zh-CN.md)；可复现只读代码`training/analysis/early_success_diff.py`。

# 2026-10-26：local repair v3-001四合同已实现、CPU通过并冻结

- 正式采用局部/可观察任务路线：bytes2human边界、singularize双s、split_iter maxsplit=0、Bits负索引四个真实独立上游缺陷；boltons train / more-itertools dev / toolz test划分不变。
- 缺陷版公开/私有均0，参考及真实旧EDIT修复均1；8个部分/错误修复私测均0，8项新runner测试通过。参考完整EDIT含EOS为232/361/586/99 Token。
- 新实验`tc-cispo-gigpo-local-v3-001`冻结16条零更新校准；v2.3完整函数EDIT、原模型/预算、CISPO/GiGPO与v2.1规则不变。parse/预算/循环率仅诊断，不作为任意全局硬门槛。
- 已提供独立calibrate和paired入口：同次租机新鲜概率/可导数值路径与任务校准，成功且在授权范围内可复用原ab_train各2轮；96条训练+48条开发，不自动扩展/开封test。
- 本次没有启动GPU或训练。交付/命令：[实现与冻结报告](reports/LOCAL_REPAIR_V3_001.zh-CN.md)、[Runbook](docs/LOCAL_REPAIR_V3_RUNBOOK.zh-CN.md)。

# 2026-10-26：local-v3 GPU-001已完整校准，单族信号不足以准入paired

- `5747f42`在原4090/锁定栈/Runtime执行完整16条，bytes2human2/4、其余三族0/4；只有1混合族，冻结条件要求≥2，因此未启动A/B。没有用解析率或预算率额外硬停止。
- 148决策/12011生成Token，5条明确合法语义失败；v2.1异常0，真实单位诊断CISPO backward有限非零，参数/optimizer更新0。A_E非零3139 Token，A_S1165 Token均来自初态/重访，非初态局部信号0。
- 全量GPU原始数据回Mac，1344个payload SHA/大小及gzip核验通过。归档SHA `45a2ed0ac2a7e87cee7b22a79e95fa4263ebd22b387272e01f2eb0ca93417c9c`。
- 报告/归档提交后已平台关机，UTC14:52:59确认Stopped、实例0/小时，保留系统盘。当前手动启动会话官方已完成计算订单¥2.65（包含接管前开机时间）。
- 真实结果/下一步、资源及费用止费凭证索引：[GPU实测报告](reports/LOCAL_REPAIR_V3_GPU_001.zh-CN.md)。

# 2026-10-27：local-v3.1两臂两轮完成，原始归档核验及止费完成

- 原`7ddef3c`直接启动；8192 OOM后按冻结规则选7168。真实更新发现零优势决策前向图跨决策持有的显存问题，`7e6544f`仅修复生命周期，`ee1a798`修复恢复common父目录；原失败及两次恢复尝试全部留档。
- 最终`local-v31-001-recovery-2`完成96 train+48 dev，各臂2次真实step；复用原A0未消费24条及dev0 12条，字节核验一致，无重复采样/更新，test/Critic均0。
- A训练3/24→7/24、dev7/12→8/12；B训练3/24→6/24、dev7/12→7/12。两臂非零更新/不同最终Actor得到证实；当前单Seed小样本不支持GiGPO性能更优。
- B同策略/同批/mask梯度差两轮L2=0.002642196/0.003249010，相对82.24%/111.40%；主要来自初态重访，非初态A_S均0，微小类别梯度残差未冒充非初态学习信号。
- 既有4,900,422,902字节tar.gz流式核验：整体SHA `046075f5155497842104f15f2e4a8b8fb7416f776708b4889ce22bcbfae41565`；3464载荷+1清单、gzip、内部manifest/Checkpoint/梯度文件全匹配。未重下或全量解压，仅补22个分析JSON约8.3MB；partial export保留。
- 重新刷新确认实例实际仍Running后，在原始包核验成功后立即关闭；北京时间10:00:31确认Stopped/实例0元每小时，系统盘保留。当前开机会话官方10笔订单合计¥21.21，包含前次收尾中断后的空转；训练窗口3h35m40s按报价约¥7.73，训练结束至关机约6h14m12s按报价约¥13.41，分别披露。
- 完整真实结果、恢复说明、逐轮优势/Backward/LoRA、归档与费用凭证：[local-v3.1 GPU结果报告](reports/LOCAL_REPAIR_V3_1_GPU_001.zh-CN.md)；只读代码`training/analysis/local_v31_archive_stream.py`及`local_v31_results.py`。
