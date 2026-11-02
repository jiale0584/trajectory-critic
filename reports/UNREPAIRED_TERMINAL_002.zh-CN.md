# 未修复非初态：24次真实7B续跑与终局Critic独立评价002

2026-10-27；分支 `research/local-credit-critic`，执行源码基线 `fc1c437`。

## 结论

**24/24完成，10/24终局成功（41.67%）。四个真实未修复状态均出现动作条件终局回报差异，但现有轻量Critic未学到可独立迁移的排序信号。B/C不准入、未执行；Actor/optimizer保持不变，新增optimizer.step为0。**

这次解决了001“有信息对照只集中于一个已修好任务”的数据覆盖问题；没有解决把该信号泛化到独立任务和用于Actor更新的问题。参考动作是上游离线正控制，不能把参考干预后的成功写成Actor自主发现修复，41.67%也不是从原始任务自然起步的成功率。

## 1. 实际执行身份与范围

- 用户先启动独立新实例 `gpu-instance-38e4d58d`，随后手动关闭新实例并切回原实例 `gpu-instance-f7cfb46e`；收到切换指令后停止本地冷恢复进程，后续实验全部在原实例完成。新实例没有产生本研究7B轨迹或参数更新。
- 原实例实际RTX4090 / 24,564MiB，50GB系统盘约70%已用、约16GiB可用。原venv、模型、raw common和隔离Sandbox全部复用，没有在原实例重新安装依赖、下载模型或恢复历史实验包。
- Torch `2.6.0+cu124`、Transformers `4.48.3`、PEFT `0.14.0`。Qwen2.5-Coder-7B-Instruct精确revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`，原加载器核验固定四分片SHA及Tokenizer元数据。
- common manifest SHA256：`51cc6f0ee8de6614a6ae73bc0b6729535c23b8e0e405e171291c91f6a6e1b3b0`；全部payload核验通过。Actor/behavior身份 `c98d0aa90931f39d73961893863aef21a42c98e5e08c0e994d9dad608c3f0ecb`；context保持7168、LoRA和数值路径不变。
- Sandbox runtime SHA256 `45ac82215e81553d5dcd213f7eb8a1a310665b9e242624a57dbf1d19a2a5961f`，原chroot+seccomp+nobody隔离；任务、工具协议、二元奖励和预算不变。
- inputs SHA256 `969d6e5dfd4f9b7d4d99a82e535c67f2f7e7186d2f10b8ae8db304056746894a`；source freeze SHA256 `c02f721bbc41b841e05872f04b9fb4fe09c366b2e519ee43ef0fb9acaf2bf9a4`。
- 固定4状态×3动作×2个配对续跑Seed（20312001、20312002）。train=bytes/singular，dev=Bits，test=split；未重新构造候选、改任务、补Seed或重跑旧GPU实验。
- 独立远端目录 `/workspace/trajectory-critic-unrepaired-002`；原模型、Checkpoint和历史研究目录保留。

## 2. 24次续跑的完整分母

| 任务 / 划分 | reference终局成功 | parent终局成功 | 等长度语义变异终局成功 | reference−parent经验Q | reference−变异经验Q |
|---|---:|---:|---:|---:|---:|
| bytes / train | 2/2 | 0/2 | 1/2 | +1.0 | +0.5 |
| singular / train | 2/2 | 0/2 | 1/2 | +1.0 | +0.5 |
| split / test | 2/2 | 0/2 | 0/2 | +1.0 | +1.0 |
| Bits / dev | 2/2 | 0/2 | 0/2 | +1.0 | +1.0 |
| 合计 | **8/8** | **0/8** | **2/8** | — | — |

- 总成功10/24，总失败14/24；24个干预均真实分派成功并改变文件。12个独立候选的即时验证为4正确/8错误，各执行两个续跑，故即时正确为8/24个分支。
- 四个未修复状态的干预前私测均失败；全部24份动作前完整anchor与冻结输入逐值一致。文件、消息、Tokenizer、策略、剩余决策/Token及初始剩余墙钟均受原runner断言约束；本地再核对逐步文件连续性与Token/决策账本。
- **4/4任务/状态有非平局经验动作回报，8/8预定reference−负候选对照差为正，其中4个为等长度。** 若比较每状态所有三种动作，共10个非平局、2个经验平局；train有6个非平局，dev/test各2个。
- 每动作仅两个续跑Seed；同状态比较共享动作和后缀Seed。8个对照不是8个独立任务，24条也不是24个独立状态；只有4任务/4状态，且都来自boltons。这些是条件策略下的经验Q差，不是精确总体Q或显著泛化结论。

### 即时修复、后续保留和终局成功分别计数

| 即时状态 → 终局 | 分支数 | 含义 |
|---|---:|---|
| 正确 → 成功 | 8/8即时正确分支 | 参考修复在真实Actor后缀后仍通过完整私测 |
| 正确 → 失败 | 0/8 | 本批没有观察到破坏参考修复后导致终局失败 |
| 错误 → 成功 | 2/16即时错误分支 | bytes / seed20312002、singular / seed20312001；真实Actor后缀修好 |
| 错误 → 失败 | 14/16 | 保留全部失败，不替换候选或补样本 |

文件树是否完全等于注入后文件树另行记录（8/24），与语义上保留正确修复不是同一个指标。8次reference干预成功不能算8次Actor自主发现；另2次是外部负候选干预后的真实Actor修复，也不是完整自然起步策略的无干预评价。

### 真实生成与工具执行

- 共177次决策：24次外部动作干预，153次7B Actor新生成。
- 15,331个预算消费Token：干预3,668，新生成11,663；不把干预Token算作新鲜on-policy训练Token。
- Actor后缀工具记录149次ok、4次tool_error；全部原文保留。16条Actor主动FINISH，8条耗尽决策；没有将失败排出分母。
- Actor与optimizer状态前后相同；没有backward或optimizer.step，合法新增GiGPO信用训练Token仍为0。受控回报分化与真实策略梯度更新分开报告。

## 3. 终局Critic：按冻结划分训练和独立评价

仅使用本轮真实终局标签训练，12条train、6条dev、6条test；固定600步、lr=.03、L2=.02、128维Python NAME/OP/NUMBER/STRING hash，未扩大模型或搜索超参。state-only、length-only、state+action BCE、BCE+pair均按原方案比较。

`terminal-selection-002.json`在读取test文件前以不可覆盖写出；在两个动作模型间按dev排序、Brier、固定顺序选择BCE。dev同得.25，BCE的Brier较低；没有根据test改选。test任务split在历史研究中已检查过，因此这里是**本轮新终局标签留出**，不是首次盲测。

| 模型 | dev排序（ties-half） | test排序 | dev等长度 | test等长度 | dev Brier | test Brier |
|---|---:|---:|---:|---:|---:|---:|
| state-only | .50（2平局） | .50（2平局） | .50 | .50 | .25000 | .25000 |
| length-only | .75（1正确1平局） | .75（1正确1平局） | .50 | .50 | .22173 | .27445 |
| **state+action BCE（固定选中）** | **.25（1错误1平局）** | **.50（1正确1错误）** | **.50** | **.00** | **.46398** | **.28669** |
| BCE+pair | .25（1错误1平局） | .50（1正确1错误） | .50 | .00 | .54072 | .32198 |

每个留出任务只有一个状态、两个可比较动作对，共享reference动作，不将两个pair当成两个独立任务。state-only同状态只能打平；本轮train两个任务各3/6成功，state-only在dev/test均输出.5。动作模型未超过平局/简单长度基线，概率误差也劣于state-only。

### 机制性补充诊断（关机后Mac只读分析）

- Bits的reference和变异**输入向量不同**，区别是两个特征维度；这两个维度在train中方差均0、拟合系数均0，故logit差严格为0。这不是旧词级特征丢失操作符的问题，而是当前训练任务没有学到这两个区分方向。
- split的reference与等长度变异也有不同特征，但固定BCE给reference的概率低约.0238893，logit差约−.2887524，属于真实排错，不是数值平局。
- 此诊断只解释固定模型，没有改特征、重训练或利用测试回报挑选候选。证据 `unrepaired-terminal-feature-diagnosis-002.json`，可由版本化脚本复现。

## 4. Actor支持域与B/C决策

在153次真实Actor后缀决策中，56次/10,848个Token满足已冻结的目标路径/函数、单个完整可解析EDIT支持域；56次的固定Q−V均非零。**这只证明结构可评分，不证明评分正确、信用有效或策略改进。** 这些仍是外部干预前缀后的Actor后缀，不是用于训练的新鲜完整on-policy rollout；没有最终训练mask、有效信用梯度或样本效率测量。

独立动作排序已经失败，因此 `admitted_for_exploratory_BC=false`，未创建C准入凭证，**B、C两臂都未执行**。新增参数更新、梯度对照、局部优势有效覆盖、成功率增量与样本效率增量均未测，不能报告C胜出或将历史v3.1 A/B结果充作本轮B/C。

研究结论限于本批冻结数据和轻量线性Critic：受控未修复状态确实提供了跨轨迹动作回报信息，但尚未形成能够迁移到独立任务、可用于真实Actor更新的已验证价值信号。不是“任何Trajectory Critic均无效”。

## 5. 原始归档、核验、费用与止费

**完整原始包（含原raw common Checkpoint）：**

`training/artifacts/project2-unrepaired-controlled-002-complete.tar.gz`

- Mac绝对路径：`/Users/Apple/Projects/trajectory-critic-local-credit/training/artifacts/project2-unrepaired-controlled-002-complete.tar.gz`。
- 远端保留：`/workspace/project2-unrepaired-controlled-002-complete.tar.gz`。
- 大小：**92,369,128 bytes**。
- SHA256：**`b69ba46ae304de56cbb474be98dbe31cb597fb90fd76759ff863be73267c47fa`**。
- 3,095个payload逐文件SHA256、gzip CRC、整包SHA及大小均在Mac核验通过，之后立即关机。内容包括固定输入、完整初态anchor、干预与后缀JSONL、文件blob、即时/终局私测、模型参数与选择、B/C拒绝理由、日志、raw common全部权重/optimizer/RNG/Tokenizer和runtime身份；不重复打包14GB公开base权重。
- 原11,075,623 bytes中间原始包也在远端保留，SHA `128c5325c8d414119d685a75516533b45721494b828ef8b7c96294ca5995d0e5`；完整包覆盖其全部payload并补齐日志和common。
- 衍生补充包 `training/artifacts/project2-unrepaired-controlled-002-analysis.tar.gz`包含48份逐分支干预/Actor后缀patch、Mac分析、报告与对应源码；其独立SHA见 `reports/unrepaired-analysis-archive-002.json`。不覆盖原始包。

### 原实例本轮时间和费用

- 平台记录本轮启动：**18:04:10 北京时间**；原环境接管后正式session约**900.849秒（15分0.849秒）**，含加载和终局Critic评价。
- 原始结果取回并完整核验后，**18:30:27.075请求关机，18:30:38.317确认Stopped、实例0/小时**。未因本地解压、分析、报告、网盘或Git延迟止费。
- 启动到Stopped确认窗口：**1,588.317秒（26分28.317秒）**；按¥2.15/h估算约 **¥0.949**，为包含用户启动至接管等待的窗口估算，不是官方账单。平台UsageSeconds为历史累计，未冒充本轮用量。
- 新实例由用户手动关闭，控制台确认Stopped/0小时；其实际账单未推算。没有删除实例、系统盘或历史资料，没有网盘上传。

关键证据：`unrepaired-controlled-results-002.json`、`unrepaired-terminal-{selection,critic}-002.json`、`unrepaired-terminal-audit-002.json`、`unrepaired-bc-decision-002.json`、`unrepaired-complete-archive-receipt-002.json`、`unrepaired-local-archive-verification-002.json`、`unrepaired-controlled-shutdown-002.json`、`unrepaired-billing-002.json`（均在`reports/`）。

## 6. 最小后续Todo

1. 保留当前机制性负面结论及唯一Mac原始包；按用户后续手动备份流程保存92MB包和SHA清单，不启动GPU等待上传。
2. 若继续研究，先为“可泛化的动作语义信号”提出一个独立预注册假设；当前留出已揭示，不能在相同test上改表示后再声称独立验证。不增加本轮Seed，不扩大Critic追求正面结果。
3. 只有新的独立证据支持动作价值与真实Actor覆盖，才考虑下一次最小B/C。当前没有待运行的002 B/C或继续训练任务。

### 本地复核命令

完整包已解压到 `training/artifacts/unrepaired-controlled-002-export/`。复核使用新输出路径，不覆盖原始结果：

```sh
/Users/Apple/Projects/trajectory-critic/.venv-prep/bin/python -B \
  -m training.analysis.unrepaired_terminal_audit \
  --root training/artifacts/unrepaired-controlled-002-export/experiment \
  --patches training/artifacts/unrepaired-controlled-002-patches-newcheck \
  --output training/artifacts/unrepaired-terminal-newcheck.json

/Users/Apple/Projects/trajectory-critic/.venv-prep/bin/python -B \
  -m training.analysis.unrepaired_feature_diagnosis \
  --controls training/artifacts/unrepaired-controls-002b/controls.json \
  --selection reports/unrepaired-terminal-selection-002.json \
  --output training/artifacts/unrepaired-features-newcheck.json
```

本地实际数据复核通过：24份完整anchor、逐步文件连续性、Token/决策账本、12候选各2个Seed、48份patch及Critic特征诊断；无新采样、私测或模型拟合。
