# 16条真实GPU协议对照：SEARCH/REPLACE v1 未改善当前7B Actor

2026-10-26，实验 `tc-agent-protocol-ac-001`，执行提交 **`3ec7088`**。

**结论：当前新协议不适合作为正式 CISPO/GiGPO 的共同接口直接投入训练。** C 的解析率、真实修改次数和有效工具执行均劣于 A；两版均0/8私有成功、100%预算耗尽，无自然混合奖励。预登记六项筛选全部失败。这是16条协议开发筛选，不能推断所有7B模型或所有SEARCH/REPLACE实现的普遍优劣，也没有测量RL算法效果。

## 1. 实际执行与身份

- 唯一接管实例 `gpu-instance-f7cfb46e`，`cn-bj2/cn-bj2-03`，用户已手动启动。平台确认Running后SSH连接核对hostname，RTX4090/24564MiB，驱动610.57.04，真实CUDA张量分配成功。未发现仍运行的自动启动监控。
- 远端原干净工作区从`93de390` fast-forward至`3ec7088`；执行前冻结代码、配置、合同、seed和调度校验通过，实验实现无修改。
- 复用 `/workspace/p2-v2-venv`：torch2.6.0+cu124/CUDA12.4、transformers4.48.3、PEFT0.14.0；复用模型、boltons缓存和`/workspace/p2-v2-jail`，无重新下载/安装/重建。
- 模型Qwen/Qwen2.5-Coder-7B-Instruct，revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`；加载入口实际核验四分片SHA256及元数据Git blob。Actor与behavior版本同为`42cddbc85dfa0fef98eac6191270dd4ed16340ed9a6f922e8f1033e24fd7789d`，采样及审计后未变。
- Runtime SHA256 `45ac82215e81553d5dcd213f7eb8a1a310665b9e242624a57dbf1d19a2a5961f`与冻结一致；复用原chroot/seccomp隔离证据。
- 原四合同×两个预登记seed×A/C，固定交错顺序，完整16条。每条12决策/动作768/累计4096/context5120，独立终局私有评分；不截断历史，不更改seed、不补采、不重放。
- 远端`start_new_session=True`、stdin DEVNULL、文件日志，独立于SSH/Mac运行。runner正常退出码0，UTC **11:07:14.531–11:28:44.016**，1289.49秒；Episode墙钟合计1152.20秒。共165决策、18451生成token。
- **未创建optimizer，0参数更新，未启动正式CISPO/GiGPO训练或Critic采集。** GPU概率审计里的可导路径是原冻结只读审计。

身份、环境及完成凭证见 [environment](agent-protocol-ac-001/environment.json)、[launch](agent-protocol-ac-001/launch.json)、[exit](agent-protocol-ac-001/exit.json)、[raw Actor](agent-protocol-ac-001/raw-actor.json)。

## 2. A/C并排结果（冻结分母）

| 指标 | A：旧完整函数EDIT | C：SEARCH/REPLACE v1 |
|---|---:|---:|
| Episode / 决策 | 8 / 94 | 8 / 71 |
| Parser合法 | 86/94 = **91.49%** | 39/71 = **54.93%** |
| Parser失败 | 8 | 32 |
| 已解析工具成功dispatch（status=ok） | 65/86 = 75.58% | 30/39 = 76.92% |
| 全响应中成功dispatch | 65/94 = 69.15% | 30/71 = 42.25% |
| 已解析工具错误 | 21/86 = 24.42% | 9/39 = 23.08% |
| 已解析EDIT | 50 | 11 |
| EDIT实际应用 | **31/50 = 62.00%** | **2/11 = 18.18%** |
| EDIT真实改变文件 | **24/50 = 48.00%** | **2/11 = 18.18%** |
| 成功但原样重写 | 7 | 0 |
| 有真实修改的Episode | **7/8** | **1/8** |
| 文件变化事件（非独特文件数） | 24 | 2 |
| 同状态error→error / 可接后续决策的error | 20/26 = **76.92%** | 31/38 = **81.58%** |
| 精确重复失败动作 | 11 | 8 |
| READ调用成功/尝试 | 单读10/12，批读1/1 | 行读12/12 |
| SEARCH调用成功/尝试 | 不适用 | 10/10（调用成功可为0命中） |
| TEST真实执行 / 公开通过 | 23 / 0 | 6 / 0 |
| FINISH真实执行 | 0 | 0 |
| 决策上限结束 | 7/8 | 3/8 |
| 上下文上限结束 | 1/8 | 5/8 |
| 累计生成token上限 / 时间上限结束 | 0 / 0 | 0 / 0 |
| 总预算耗尽 | **8/8 = 100%** | **8/8 = 100%** |
| 生成token | 12022 | 6429 |
| 独立私有合同成功 | **0/8** | **0/8** |
| 有成功的合同 / 混合回报合同 | 0/4 / 0/4 | 0/4 / 0/4 |

工具status=ok表示执行器完成调用，不等于公开测试或合同修复成功。C的条件工具成功率微高仅因大量响应在Parser阶段即失败，不能掩盖全响应有效执行率下降。重复失败绝对次数11→8也不能当作循环改善：C决策更少，冻结循环率反而更高。生成token更少主要伴随无效动作和更早context_limit，不能称为修复效率提升。

原始GPU结果：[results.json](agent-protocol-ac-001/results.json)。本地只读程序重新读取16条steps与episode，逐项计算结果与GPU汇总完全相等：[readonly-review.json](agent-protocol-ac-001/readonly-review.json)。

## 3. 八个固定配对

下表各单元为“私有reward；决策；生成token；结束原因”，D=decision_limit，X=context_limit。

| pair / 合同 / seed | A | C |
|---|---|---|
| p00 replace / 2026120101 | 0；12；1402；D | 0；11；265；X |
| p01 replace / 2026120201 | 0；12；1281；D | 0；5；69；X |
| p02 ISO / 2026121101 | 0；10；2617；X | 0；9；209；X |
| p03 ISO / 2026121201 | 0；12；2354；D | 0；7；3229；X |
| p04 indexed slice / 2026122101 | 0；12；2123；D | 0；3；37；X |
| p05 indexed slice / 2026122201 | 0；12；475；D | 0；12；271；D |
| p06 addlist两份 / 2026123101 | 0；12；658；D | 0；12；1135；D |
| p07 addlist两份 / 2026123201 | 0；12；1112；D | 0；12；1214；D |

## 4. 原始证据与失败机制

证据根目录为本地`training/artifacts/agent-protocol-ac-001/`；下列step均**0基**，`steps.jsonl`行号为step+1，包含原响应、实际参数、stdout/stderr、前后文件hash及评分。完整原文也在只读review的`details.*.action_evidence`，不做事后动作改写。

### A：旧问题仍真实存在

- 19次EDIT工具错误：10次`EDIT supports undecorated functions/methods`、4次`Multiple tool actions in one EDIT response`、3次`one complete definition with unchanged function name required`、1次未闭合括号、1次非法路径。另2次READ的`symbol not found: iter_slice`。
- `p01-A/6–11`反复给出整个`class MultiReplace`及额外代码围栏，不能作为单完整函数替换；工具错误状态未改变。`p07-A/1`一个响应编辑两个文件，命中旧协议混合动作拒绝。
- A虽有31次应用，其中7次原样重写。`p06-A/5、6、8、9、11`重复原内容；工具成功不提供新修复进展。有效落盘也常为错误语义，例如给MultiReplace添加不存在的状态字段引用。

### C：约束表达能力扩大，但Actor自主使用显著失败

- **32次Parser失败**：30次`invalid_action`、1次`missing_separator`、1次`missing_replace_marker`。原始`p05-C/0`同响应串联7个SEARCH及说明；`p07-C/0`在单围栏串联SEARCH/READ/SEARCH/READ，均违反单动作要求。故混合动作问题没有消失，只是从旧EDIT dispatch错误转为新Parser错误，不能只按A旧错误字符串统计。
- `p06-C/0`直接生成两份臆造addlist函数，`>>>>>>> REPLACE`前有缩进，尾部又附TEST，反馈`missing_replace_marker`；**无块落盘**。不能把“可表达跨文件事务”当作这次已经成功执行了跨文件修复。
- **9次已解析EDIT失败全为`match_not_found`**。`p00-C/3、4、8、9`重复搜索不存在的`replacement = self._match_replacements(replacements, text)`；`p03-C/1–4`反复输出627-token长块，包含并非文件原文的文档、实现乃至emoji，全部无法匹配。没有匹配歧义错误；主要问题是没有以真实观察到的文本作为锚点。
- 行读成功不代表找到目标。`p01-C/1、3`字面搜索`MultiReplace.sub`均0命中；源码定义并不包含该限定名。随后反复读500–600等无关区间，5个决策、仅69生成token即context_limit。
- `p04-C/0–2`依次读1–120、121–240、241–360行，prompt长度550→1806→3170；第三次READ之后下次决策无法容纳768-token保留预算，3决策/37生成token即停止，未EDIT/TEST。说明当前行读/定位策略与5120全历史上下文不匹配，而非4096生成额度用完。
- 唯一真改文件的C Episode为`p02-C`。step4把真实一行改为`... if len(p) > 0`，step7再改为`... if len(p) > 0 and '.' not in p`，两次62/75-token局部替换均原样匹配并落盘；**没有实现小数位按精度缩放/截断**。独立私有反馈中`.1`仍得1微秒而非100000，`.051`得51而非51000，超过六位出现`microsecond must be in 0..999999`。这是局部编辑机制可运行但本次语义修复失败的直接证据。

四个合同均没有自然成功：replace缺状态理解；ISO未正确处理小数精度；indexed slice没有有效活序列/负步长修复；addlist未完成迭代器物化及空输入一致性。A/C对比不能把这些语义错误归咎为数值或隔离故障。

## 5. 数值、上下文与奖励诊断

- A/C分别完成精确context重建审计，94/71个决策通过；真实工具反馈进入后继上下文，未截断历史。
- 原v2.1规则原样运行：A异常token **1/12022=0.008318%**，C **1/6429=0.015555%**，各仅标记一个token；两版`passed=true`、无numeric pause、无整个决策/episode剔除。原采样logprob、轨迹和评分不变；没有参数更新。
- GiGPO只读诊断分协议生成；全0终局奖励无法提供本批成功/失败回报差异，不构成正式训练或算法优越性证据。当前主要阻塞是接口与任务交互分布，不能以数值审计通过推定可以训练。
- 预登记C解析≥90%、应用≥80%、循环率≤A一半、成功覆盖≥2合同、成功数>A、耗尽≤50%：**六项全失败**。

## 6. 归档与复现

- 全量远端产物、16条原轨迹/决策pending/anchors/blobs、C闭合边界、独立测试、模型及协议身份、日志、依赖快照、完整源码bundle、源码缓存bundle及原隔离runtime已归档到：
  `training/artifacts/project2-agent-protocol-ac-001.tar.gz`。
- **84,384,893字节，SHA256 `7edb7ba753680f7688918790fa5afe5996be65c5de609e431b68a17112ed0b83`**。
- 远端归档SHA与Mac一致，3066个payload文件逐项SHA/长度通过，gzip CRC通过；解压出的实验目录再次通过runner manifest校验。UTC **11:30:38.776**完成，早于关机。见[归档凭证](agent-protocol-ac-001/local-archive-verification.json)。
- 固定公共模型权重不重复传回Mac，其逐分片哈希、revision、Tokenizer身份及校验加载路径均保留；原raw Actor由原初始化seed、同版代码和未更新基础模型重建，无训练checkpoint需求。
- 归档辅助脚本首次使用系统Python3.10缺少`hashlib.file_digest`，在生成归档前失败；改用既有py312 venv后完成。此为归档工具调用修正，未改冻结代码、产物、采样或评分。

本地只读重算（输出要求新文件，不会调用模型或采样）：

```sh
.venv-prep/bin/python -B -m training.analysis.protocol_ac_review \
  --directory training/artifacts/agent-protocol-ac-001 \
  --output /tmp/agent-protocol-ac-001-review.json
```

## 7. 研究决定与真正必要的下一步

1. **不采用当前C v1直接启动正式A/B。** 也不能因为A相对较好就让旧A进入正式训练：它同样0成功、全预算耗尽。
2. 仅修订已显现的三个接口瓶颈：目标定位（literal SEARCH与qualified symbol差异、避免整段盲读）、小段真实原文复制与分隔符/单动作遵循、只保留必要反馈以适配既定上下文。可先用本批保存状态及显式研究者候选做零采样复现；它们是开发用例，不能冒充新Actor成功。
3. 任务侧需让Actor能以预算内的观察定位缺陷及相关状态/辅助方法；后续独立版本可评估更局部的修复合同/公开诊断，但保留完整独立私有评分。ISO实例表明“编辑应用成功”与“满足语义合同”必须分别验收；不得修改本批seed/预算/评分来追认成功。
4. 只有接口修订后，才另行冻结**新鲜的独立准入校准**，检验原正式条件（≥2混合回报合同、耗尽≤25%等）及一次实际GPU更新路径；随后CISPO/GiGPO两组必须共用同一被选定接口。不重做无关CPU/隔离/历史32条验收，不立即追加本次采样，不启动Critic。

## 8. 费用与止费凭证

- 本次**官方已完成计算订单实付合计¥1.42**：`18:59:47–19:00:00` ¥0.01，`19:00:00–19:39:22` ¥1.41（北京时间）。原v2会话¥3.00不计入本次。两笔订单分别核对订单号、资源ID、起止时间及已完成状态，见[账单凭证](agent-protocol-ac-001/billing-confirmation.json)。
- 本次手动启动UTC10:59:47，实际运行报价¥2.15/h，订单区间共2375秒（39分35秒）；平台累计UsageSeconds由5033变7409，本次增量2376秒，与订单端点差1秒，分别保留原值。
- UTC11:30:38.776完成Mac全量核验，11:34:39报告/分析提交为`1b1c762`；随后操作平台关机。关机对话框必须勾选平台自带确认项，初次点击disabled按钮未发出请求；最终有效请求UTC **11:39:21.407**。
- UTC **11:39:45.840**刷新页面后确认 **`Stopped`、实例`0/小时`**；50GB保留系统盘当前显示¥0/h。只关机，未删除实例或销毁系统盘。见[关机凭证](agent-protocol-ac-001/shutdown-confirmation.json)。收费报价字段仍显示产品运行时单价2.15，并非Stopped时的实际计算费；实际状态与卡片0/小时已同时核对。
- 本地报告分析与关机UI操作也包含在实际计费会话中；不能仅按21分29秒runner墙钟估计实际总费用。后续只读分析均在Mac完成。
