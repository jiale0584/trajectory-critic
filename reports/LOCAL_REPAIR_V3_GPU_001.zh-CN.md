# local-v3 GPU-001：完整16条，恢复单族信号，未达到配对训练准入

2026-10-26 UTC。执行提交 **`5747f42`**，实验 **`tc-cispo-gigpo-local-v3-001`**。

**全部16条新鲜校准已完成，2/16独立私测成功；仅bytes2human一个修复族混合回报，未达到冻结的≥2族要求，因此按授权条件没有启动paired。** 数值审计与真实GPU可导梯度均通过，5条明确合法语义失败，非零episode优势已出现。未准入的唯一研究检查失败项为混合族数量；不是因为35.14%解析失败或75%预算耗尽触发额外硬门槛。

## 1. 执行、版本与连续性

- 唯一实例`gpu-instance-f7cfb46e`，Running后SSH核对hostname、RTX4090/24564MiB、CUDA真实张量分配成功。原torch2.6.0+cu124/CUDA12.4、transformers4.48.3、PEFT0.14.0完整复用；未下载模型、重建环境或启动其他实例。未发现残留自动启动监控。
- 原干净远端从`3ec7088` fast-forward至`5747f42`，Mac定义SHA `7742c824f1317f69782b338c15460737d3f155a9d681b58370f47b7caa124575`及全部冻结代码/任务/seed核验通过；执行无代码修补。
- 原隔离Runtime SHA `45ac82215e81553d5dcd213f7eb8a1a310665b9e242624a57dbf1d19a2a5961f`匹配。仅按Runbook绑定四个新Linux train合同，5个held-out合同复用旧证据；无CPU测试/旧32条/隔离probe重跑。
- Linux freeze SHA **`9e04e876553549d2b6bcc5855219bc7c9f427fe77b656bb776fdb4522d586806`**。模型原revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`，加载时原四分片/元数据身份核验；raw Actor/behavior均为`c98d0aa90931f39d73961893863aef21a42c98e5e08c0e994d9dad608c3f0ecb`，采样和梯度诊断前后未变。
- 原v2.3完整函数EDIT，12决策/768单动作/4096累计/5120 context、原二元独立私有评分；严格执行冻结16条seed顺序，无补采、换seed、改奖或后备替换。
- 外层持久进程`start_new_session=True`、stdin DEVNULL、分阶段文件日志，自动读取冻结`ready_for_paired_short`决定是否衔接paired。一次SSH连接关闭后正常重连，未重启或重放实验。

环境和命令证据：[environment](local-v3-gpu-001/environment.json)、[launch](local-v3-gpu-001/launch.json)、[校准退出](local-v3-gpu-001/calibration-exit.json)、[条件衔接](local-v3-gpu-001/conditional-continuation.json)。

## 2. 校准成功率与真实工具执行

| 修复族 | 四条私有reward（原顺序） | 成功率 | 自然混合 | 有READ→改文件→TEST的Episode | 无协议/工具错误的明确语义失败 |
|---|---|---:|---|---|---|
| bytes2human | 1、1、0、0 | **2/4，50%** | **是** | e000、e001、e002、e003 | e002、e003 |
| singularize | 0、0、0、0 | 0/4 | 否 | e005 | e005 |
| split_iter | 0、0、0、0 | 0/4 | 否 | e009 | e009 |
| Bits.__getitem__ | 0、0、0、0 | 0/4 | 否 | e013、e015 | e015 |
| **合计** | 2成功、14失败 | **12.5%** | **1族** | **8条** | **5条** |

- 148个真实决策、12011生成Token，全部16条有独立评分，无null。
- Parser合法 **96/148=64.86%**；52次无效响应。
- READ成功16/19；EDIT应用34/42，其中**25次真正改文件、9次原样重写**；8次EDIT工具错误。
- TEST真实执行31次，公开通过5次/失败26次；TEST正常执行且测试不通过不等于tool_error。FINISH执行4次。
- 结束原因：10条decision_limit、2条context_limit、4条actor_finish。耗尽12/16=75%；精确重复失败动作41次，同状态error→error **52/56=92.86%**。这些仅用于诊断。
- e001自然完成READ→EDIT→TEST→FINISH并私测1；e000虽然最终文件私测1，但到12决策上限仍未FINISH，照冻结规则保存1，不额外改奖。

本地只读程序重新从原steps/episodes计算所有`signal_metrics`字段，与GPU结果逐项相等。见[GPU结果](local-v3-gpu-001/calibration-results.json)及[只读证据](local-v3-gpu-001/readonly-review.json)。

## 3. 主要原始证据与具体阻塞

原始成员根：`trajectory-critic/training/artifacts/local-v3-001-calibration/calibration/`，包括`steps.jsonl`、逐episode、anchors、blobs和独立评分。以下step从0计；只读review为每个动作保留原JSONL行号、raw响应与状态hash。

1. **bytes出现了目标类型的真实信号。** e001/1保留原函数主体，仅把`abs_bytes <= next_size`改为`abs_bytes < next_size`，公开与独立私测均通过。e002/1则重写symbols/缩放循环，只通过公开K单位例，M/G/T及普通大值私测失败；e003把现有range-pair表示误解成标量，触发`int`与`tuple`比较TypeError。这两条均有合法落盘/TEST，是语义失败，不是格式失败奖励。
2. **singular有一条接近完整修复，但冻结私测仍为0。** e005/1在double-s分支设置`singular = word`再走`_match_case`，公开测试通过；私测唯一失败为带前后空白的`' Class '`变成`'Class'`。四条中其余主要陷入格式/读取循环，未完成目标修复。此处必须忠实暴露**任务描述未明确点出空白保留、而冻结私测检查原输入表示**的可观测性问题；不能删除该用例、重评e005或追认第二个混合族。
3. **split的目标调用与函数默认值被混淆。** e008/1将签名改为`maxsplit=0`并重写正常分隔主体，目标分组可工作，默认正常分隔却被破坏。e009多次保留相同错误默认值，后续引入`cur_group`未定义；e010/e011仍有空源形状及消费行为失败。User中的`split_iter(src, sep=None, maxsplit=0)`是要修复的调用情形，确实可能被模型当作应采用的新签名；下一版应明确保持原`maxsplit=None`默认语义。当前结果和评分不变。
4. **Bits同时有工具地址和实际边界错误。** e012/1输出`EDIT ... Bits`头而无body，后续把方法内容交给class符号，被拒绝；另有读`Bits.val`/`Bits.len`/错误限定名失败。e015合法编辑并TEST/FINISH，能归一合法负索引，却遗漏归一后仍小于0的越界检查，私测6个负溢出用例失败。e013另有负移位、错误位值和bool类型回归。

无效响应中还出现模型自行输出`<tool_response> ... </tool_response>`模拟工具反馈，而没有选择实际动作；同一错误反复产生。8次EDIT工具错误中6次为class/函数类型不符、2次语法/缩进错误，另有3次READ不存在符号。

这些原始证据说明：**局部语义改动可学信号已在bytes出现，但四族总体仍被表示保持、合同表述与接口遵循共同限制。** 不能把其余三族全0一概称为无法编辑，也不能把公开通过当作私有合同完成。

## 4. v2.1过滤、梯度与学习信号

| 项目 | 实际结果 |
|---|---|
| behavior eval/可导current train审计 | 两路径全部完成 |
| 训练项异常标记 | **0/12011 Token，0%** |
| 保留Token / 剔除决策或Episode | **12011 / 0、0** |
| 原v2.1暂停 | 无；未启用旧单点0.1全局硬停止 |
| 新鲜可导CISPO backward | **通过，e000/step0** |
| 梯度有限 / FP64归约L2 | **是 / 0.9832648517685207** |
| optimizer创建 / optimizer.step / 参数更新 | **0 / 0 / 0** |
| Mask后非零episode优势 | **32决策、3139 Token** |

梯度来自预登记的单位诊断优势，只验证真实BF16/CUDA可导计算路径，清梯度后raw参数身份不变；它不是回报、训练batch或学习更新。原采样logprob和全部失败数据保留。[梯度证据](local-v3-gpu-001/calibration-fresh-numeric-path.json)。

**研究准入：** 完整roster通过、明确语义失败通过、自然成功工具链通过、数值与有效优势通过；只有`mixed_independent_families=false`。因此仅恢复了**单族**有效RL信号，未恢复冻结所要求的多族训练分布。没有以解析/预算/循环率高为由提前停止。

## 5. GiGPO局部信号的实际范围

- `A_E`非零32决策/3139 Token，来自bytes的2成功/2语义失败；另外三族全0，不提供组相对episode信号。
- 论文环境scope有24个匹配组、4个跨Episode组，只有1个有非零局部优势。
- `A_S`非零 **9决策/1165 Token**：step0为4决策/49 Token，**初态重访5决策/1116 Token**。
- 非初态57决策/5011 Token、20个匹配组，但**跨Episode组0、非零局部优势0**；strict全策略状态诊断匹配组0。
- 所以新增GiGPO代数项仍只作用于初态及重访，没有验证修改后状态上的局部辨别。`B_minus_A`优势数组非零不代表已测到B−A梯度或学习收益；本次没有进行两臂训练/梯度对照。

## 6. A/B执行状态

| 臂 | 新鲜训练Episode | 开发Episode | 训练批次 / 非零优势训练批次 | 实际optimizer.step | 训练/开发曲线 |
|---|---:|---:|---|---:|---|
| A CISPO | **0** | **0** | 0 / 0 | **0** | 未执行 |
| B CISPO＋GiGPO | **0** | **0** | 0 / 0 | **0** | 未执行 |

不把校准优势和单位backward冒充训练批次。conditional-continuation记录冻结`ready_for_paired_short=false`；paired输出目录未创建，独立toolz评估0条、Critic采集0条。用户授权的条件衔接已由外层持久进程执行判断，无阶段性等待确认，也没有绕过未准入条件。

## 7. 时间、资源、归档与止费

- 远端统一会话UTC **14:20:26–14:40:57**，**1230.82秒**，包括Linux绑定和校准。校准子进程1222.11秒；其内部计时1217.62秒，含冷盘模型完整hash读取/加载及数值审计。16条Episode墙钟合计**786.24秒**。这些是包含关系，不相加重复计费；没有CUDA kernel活跃时长的精确计时。
- 30秒遥测41点，采样到磁盘峰值 **23,832,653,824字节（22.20GiB）**；归档生成后盘占用 **23,912,321,024字节（22.27GiB）**。这不是连续精确峰值。Episode CUDA peak allocated/reserved为 **17.72/19.01GiB**；全会话遥测GPU内存峰值21212MiB（含审计/诊断）。无OOM、无磁盘不足。
- 全量原始归档：**`training/artifacts/project2-local-v3-gpu-001.tar.gz`**，**78,772,716字节**。
- SHA256：**`45a2ed0ac2a7e87cee7b22a79e95fa4263ebd22b387272e01f2eb0ca93417c9c`**。
- **1344个payload文件**逐文件大小/SHA256核验通过，整体远端/Mac hash一致，gzip CRC通过；UTC **14:41:57.304**已安全落Mac，早于关机。含原轨迹/奖励/状态/日志/Mask/优势/数值梯度证据、Linux冻结、源码bundle和隔离Runtime。基础公共权重不重复回传，固定revision及分片身份可重建。
- 本地展开证据在`training/artifacts/local-v3-gpu-001-export/`；[归档凭证](local-v3-gpu-001/local-archive-verification.json)。
- 报告与分析已先提交为`6018d7e`，后经平台关机并刷新确认 **UTC14:52:59.851 `Stopped`、实例0/小时**；保留实例和50GB系统盘，当前盘显示0元。见[关机确认](local-v3-gpu-001/shutdown-confirmation.json)。关机取证时页面标签已改变，控制台操作调整到实际实例页面并持续跟进到Stopped；有效请求时刻未单独保存，不编造精确请求时间。
- **本次官方已完成计算订单合计¥2.65**：北京时间21:37:53–22:00:00为¥0.79，22:00:00–22:51:58为¥1.86。两笔订单的资源ID、订单号、状态与首尾连续性均核对，排除以前会话。订单区间4445秒（74分05秒），平台累计usage由7409到11855，增量4446秒，两种原始观测保留1秒差异。见[账单](local-v3-gpu-001/billing-confirmation.json)。
- 平台本次手动启动UTC13:37:53，早于本次首次实例观测14:17:40；实际账单包含这39分47秒，以及部署、实验、归档分析和关机操作，不能仅用20分31秒远端会话估算实付。当前报价¥2.15/h，关机后的实例计算费为0。

## 8. 下一阶段判断

**不具备直接扩为完整多轮A/B的冻结条件。** 下一步只需针对本批已定位的问题做必要的任务级明确化：singular声明原表示/空白保留、split明确修的是参数为0的调用而非改默认值，并把Bits的完整正负越界与方法目标写清。先用保存源码状态/原动作核对描述与合同的一致性，再另行冻结新任务版本及新鲜采样；不更换本批seed、不删私测、不重评失败，不自动启动下一轮。

没有证据要求重做模型/Checkpoint/隔离验收、扩大context、修改CISPO/GiGPO/v2.1或再开发协议。现有bytes成功保留原主干且改动很小，支持继续任务侧路线；但接口错误循环依然显著，不能宣称任务工程已完全解决，也不能凭单族信号越过本次准入。

只读复现：

```sh
.venv-prep/bin/python -B -m training.analysis.local_v3_gpu_review \
  --export training/artifacts/local-v3-gpu-001-export \
  --output training/artifacts/local-v3-gpu-readonly-recheck.json
```
