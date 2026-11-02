# mini-coder-agentic-rl-004：正式离线分析与收尾报告

分析日期：2026-10-31。对象：`ricdomolm/mini-coder-4b`，A=CISPO，B=CISPO+GiGPO。

## 结论摘要

1. **工程闭环与真实参数更新成立。** 正式 A/B 各有四轮、128 条调度记录，各三次有效 Optimizer Step；第一轮两组均为零梯度跳过。共同初始 Checkpoint 的模型、LoRA、Optimizer/RNG 文件在两份 GPU 归档和 common 中转包中一致。两份 GPU 包的压缩文件 SHA256、gzip CRC、内部逐文件及 Checkpoint 清单均通过离线复核。
2. **本轮没有证明稳定的任务泛化收益。** 最终 A/B 在共同有效的十个任务上分别成功一项、两项；仅 B 成功一项，仅 A 成功零项，共同成功一项，共同失败八项，精确双侧 McNemar p=1。Base/A/B 三方共同有效九项时为 1/9、1/9、2/9。不能据此宣称 GiGPO 优于 CISPO。
3. **训练缺失严重且两臂不对称。** 正式 256 条中只有 141 条有有效评分，115 条未评分（44.92%）。其中仅五条是完成采样后独立评分超时；其余是采样/执行/准入环节异常。七条工具命令超时存在模型动作与基础设施的混合归因，不能一概称作纯平台问题，也不能填成 Reward=0。
4. **GiGPO 提供了实际的局部系数重加权，但“新增信用分配能力”证据有限。** B 组非零 A_S 覆盖 65,247 个原始动作 Token，过滤后 63,032 个；其中真正非初始仓库投影仅 19,181/18,523 个，全部来自 B-3 的一个 Django 任务、一个投影组。该组的 45 个决策具有 45 个不同的可见上下文/预算签名。没有已认证的完整同状态组，没有仅靠 A_S 新激活的有效 Token，也没有单独保存的 A_E/A_S 梯度向量。
5. **可以进入求职交付阶段，定位为“可复核的 Agentic RL 工程与研究诊断项目”。** 可以展示实验控制、真实更新、失败归因和谨慎的负面/不确定结论；不能包装成“算法显著提升”或“完整同状态局部信用分配已验证”。无需为了求职交付继续开卡或追加实验。

## 1. 分析边界、方法与复核入口

本轮仅使用现存本地记录；未调用云管理 API、启动 GPU、加载模型、执行训练/采样/Verifier，未改冻结协议、旧结果或 Reward，未自动发起补评分。

离线入口：

```sh
python3 -B -m training.analysis.rl004_offline
```

脚本仅写本目录 `offline-*` 统计文件。复用 `actor.train_step.episode_advantages` 和 `actor.gigpo_scopes.statistics`，沿用已有 `training/agentic_rl_report.py` 的 Wilson 与配对统计口径；不调用具有调度、资源操作和额外 continuation 清单生成行为的控制器入口。

**追溯约定：** 以下表格中的阶段名对应原始 `evaluation-{label}.json`、`{label}-checkpoint-update.json` 与 `runs/mini-coder-agentic-rl-004/{label}-checkpoint-{advantages.json,steps.jsonl}`。逐条结果路径在 `offline-rollout-ledger.csv`；输入的字节数/SHA256 在 `offline-source-manifest.json`。所有路径相对项目根目录。原始 Reward=0 是有效评分失败；空值始终保持未评分。

## 2. 数据完整性与实验协议

### 2.1 冻结输入及初始化

| 项目 | 核验结果 | 原始证据 |
|---|---|---|
| 模型 | `ricdomolm/mini-coder-4b`，revision `c87892d046a62415a349a6b3aa244bb630fb7417` | `protocol.json`、`common-identity.json`、逐条 policy |
| 数据 | SWE-bench Verified，revision `c104f840cc67f8b6eec6f759ebc8b2693d585d4a` | `protocol.json` |
| 冻结任务 | 32 个训练任务，四批各八任务；12 个独立评估任务；训练六仓库与评估四仓库隔离 | `protocol.json`、`frozen-agent-data.json` |
| 冻结输入哈希 | Actor 与 Verifier 数据 SHA256 均与协议相符 | `offline-integrity.json`、`offline-source-manifest.json` |
| 共同初始 Actor | `35a0ba8cdbbb24e929396ba2a6223bb8f29dd52f735a146fe2b813f5b3b7db4b`，update_index=0 | common identity、三个归档中的 common manifest |
| 共同底座权重身份 | `3089c38a1259b89c2f2684ecddabca34ccac17a520a58e18f769c53b409efaa5` | common manifest 与各条 policy |
| common Optimizer/RNG 文件 | `training.pt` SHA256=`cd4889f937f274c38d443bb23d87bdc031949c840a2fa4b043efe23be6d6c29e`，三包一致 | `offline-archive-audit.json` |
| 模型/适配器初始化Seed | common manifest 的 config.seed=`2026103104`，两臂共用相同初始Optimizer/RNG文件 | `offline-archive-audit.json` |
| 正式采样预算 | 每臂四 Worker，每任务四条；60 工具调用，65536 Context、4096 Output；temperature=.7、top_p=.8、top_k=20 | 冻结协议及执行源码 |
| 停止条件 | 四轮后两臂均已有三次有效更新，不触发“两臂共同扩展至第5/6轮”条件 | `execution-addendum.json`、`formal-completion.json` |

训练 Seed 按 `sha256("tc-rl004-train:{stage}:{task_id}:{slot}")` 前八位转整数；评估 Seed 按 `sha256("tc-rl004-eval:{task_id}")` 同规则生成。已逐条核对训练任务/slot、Seed、采样 policy 与上一阶段身份，以及全部评估任务/Seed；A/B 不因臂名更换 Seed。

补充协议明确允许准入失败的冻结任务保留未评分、不替换；最低准入门槛为训练30项、评估8项及四评估仓库。正式记录中未进入 Actor 的训练任务是 `django__django-7530` 与 `psf__requests-1921`；评估中是 `sphinx-doc__sphinx-8459` 与 `sphinx-doc__sphinx-9673`。**“冻结32/12”不等于每项均完成采样/有效评分。** 这些缺失属于协议允许保留的覆盖限制。

十个训练任务此前出现在历史校准中，已在 `protocol.json.historical_tasks_used_for_training` 明示；M 还定向使用了两个训练集 SymPy 任务。训练分数因此不能冒充全新独立任务泛化结果；最终评估保持仓库隔离。

### 2.2 M 机制验收与正式 A/B 分开

| 范围 | Rollout 调度记录 | 有效评分 | 成功 | 有效 Optimizer Step | 用途 |
|---|---:|---:|---:|---:|---|
| M-1/M-2/M-3 | 24 | 24 | 19 | 2（M-1、M-2） | 定向 SymPy 工程机制验收，M-3 为更新后评分 |
| A-1…A-4 | 128 | 72 | 23 | 3 | 正式 CISPO |
| B-1…B-4 | 128 | 69 | 25 | 3 | 正式 CISPO+GiGPO |

M 的19次成功不进入正式训练或独立评估统计。A/B 第一轮逐条采样身份均为原始 common，而非 M-2；M 的 update_index=2 和权重身份没有进入正式初始化。Base 交接收据中的评估摘要及保留 result/generations 文件 SHA256 均复核一致，没有为本轮分析重采 Base。

### 2.3 更新与归档

八个正式阶段均有 Update、Identity、优势与 Token/决策文件；每条评估摘要 row 与本地原始 result 完全相等。有效更新均记录有限梯度、非零参数变化、Checkpoint 重载 Logprob 最大误差0、Optimizer State SHA 相等。每轮采样身份衔接上一轮输出，最终 update_index 均为3。

| 归档 | 本轮核验 | SHA256 |
|---|---|---|
| `gpu-evidence.tar.gz` | 208个文件；207个 payload 清单项；Checkpoint 内部文件哈希与 gzip CRC 全通过 | `c7d29a44518ebbae201c90ee5d400f933757eaece5f0d9ff8b8dbcf06c0be726` |
| `gpu-B-evidence.tar.gz` | 157个文件；156个 payload 清单项；Checkpoint 内部文件哈希与 gzip CRC 全通过 | `299ba95b1df94de4bfd3f829d63a513f2d9a3972023aad15e8e22c5071189db2` |
| `original-common-for-B.tar.gz` | 16个文件；common manifest 的13个 payload 全通过，且与上面两包一致 | `07465376bd7bb91a57ca173ed8bfaf2b7f211c221a740369fa7ffd0bd7ac1a4e` |

这里校验的是归档中保存的权重/训练状态文件，未重新下载、加载完整4B底座，也未运行恢复推理。Trainer 收据的 `checkpoint_manifest_sha256` 实际使用 `actor.schema.digest(JSON)`；按该**规范化 JSON 摘要**比较，八轮均相符，不能将它误作原始 manifest 文件字节 SHA256。

停机状态采用用户本次确认“两卡已关闭”。本地最新正式收尾文件是人工控制台停机请求，并非末次运行后的云平台 Stopped 回执；旧自动停机记录不能替代本次最终状态证明。本轮不为此调用云 API。详见 `offline-integrity.json` 与两臂 `manual-shutdown-required.json`。

## 3. 学习曲线与真实更新

### 3.1 训练有效评分及参数变化

每轮训练使用不同的八个任务，不是同一任务集的四个重复 epoch。成功轨迹数/有效评分数仅描述当轮可观测数据；不能用其变化推断学习进步。

| 阶段 | 调度条数 | 有效评分 | 成功轨迹 | 未评分 | 本轮/累计Step | 梯度L2 | 参数变化L2 | 过滤后训练Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A-1 | 32 | 3 | 0 | 29 | 0 / 0 | 0 | 0 | 24,118 |
| A-2 | 32 | 26 | 6 | 6 | 1 / 1 | .00326525 | .03801137 | 134,662 |
| A-3 | 32 | 14 | 2 | 18 | 1 / 2 | .00615861 | .02862863 | 125,334 |
| A-4 | 32 | 29 | 15 | 3 | 1 / 3 | .00335715 | .02321048 | 169,509 |
| B-1 | 32 | 18 | 8 | 14 | 0 / 0 | 0 | 0 | 73,682 |
| B-2 | 32 | 8 | 1 | 24 | 1 / 1 | .02254424 | .04074962 | 28,396 |
| B-3 | 32 | 14 | 1 | 18 | 1 / 2 | .01043016 | .02886270 | 140,577 |
| B-4 | 32 | 29 | 15 | 3 | 1 / 3 | .00412780 | .02287552 | 177,976 |

数据：`offline-training-curves.csv`；成功轨迹的 task/run_id/Seed 见 `offline-rollout-ledger.csv`。A、B 过滤后可用训练 Token 合计分别为453,623、420,631，其中还包含零优势 Token；**有效训练Token数不等于非零梯度贡献Token数**。实际 Token/有效评分任务分布不相等，不能声称此次仅存在算法差异的无缺失理想消融。

B-1 虽有八条成功，但每个已评分任务组内回报相同，A_E/A_S 均为0，因而没有有效更新；成功条数不等于学习信号。非零梯度与 LoRA 变化证明真实更新执行，不单独证明能力提升。

### 3.2 冻结独立评估曲线

| 策略 | 累计有效Step | 成功 / 有效评分 | 冻结任务 | 未评分 | 有效评分子集Wilson 95%区间 |
|---|---:|---:|---:|---:|---|
| Base | 0 | 1 / 9 | 12 | 3 | [1.99%, 43.50%] |
| A-1 | 0 | 2 / 10 | 12 | 2 | [5.67%, 50.98%] |
| B-1 | 0 | 1 / 9 | 12 | 3 | [1.99%, 43.50%] |
| A-2 | 1 | 3 / 10 | 12 | 2 | [10.78%, 60.32%] |
| B-2 | 1 | 1 / 10 | 12 | 2 | [1.79%, 40.42%] |
| A-3 | 2 | 1 / 10 | 12 | 2 | [1.79%, 40.42%] |
| B-3 | 2 | 1 / 10 | 12 | 2 | [1.79%, 40.42%] |
| A-4 | 3 | 1 / 10 | 12 | 2 | [1.79%, 40.42%] |
| B-4 | 3 | 2 / 10 | 12 | 2 | [5.67%, 50.98%] |

Wilson 仅为有效子集上的二项描述，不能修正选择性缺失、任务异质性或同任务重复测量。各阶段不能当作独立新样本相加；本报告未按阶段挑选最高分模型替代冻结最终模型。

### 3.3 逐任务对齐（1成功、0有效失败、—未评分）

以下 Seed 在所有列相同；完整整数 Seed 与路径见 `offline-evaluation-aligned.csv`。

| 冻结任务ID | Base | A1 | A2 | A3 | A4 | B1 | B2 | B3 | B4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| astropy__astropy-14369 | — | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| astropy__astropy-14365 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| astropy__astropy-13977 | 0 | 0 | 0 | 0 | 0 | — | 0 | 0 | 0 |
| sphinx-doc__sphinx-9698 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| sphinx-doc__sphinx-8459 | — | — | — | — | — | — | — | — | — |
| sphinx-doc__sphinx-9673 | — | — | — | — | — | — | — | — | — |
| pylint-dev__pylint-8898 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pylint-dev__pylint-4970 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pylint-dev__pylint-4604 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pydata__xarray-6938 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pydata__xarray-3095 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 |
| pydata__xarray-4094 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |

Base、A-1、B-1 三者权重身份完全相同；A-1 的 xarray-4094 却为成功，而 Base/B-1 为失败。**固定 root Seed 不足以使整个有状态、并发、带工具执行的轨迹完全相同。** 该差异并非参数学习所致；现有证据不足以进一步拆分并发采样、运行时及工具反馈因素。A-2 的阶段峰值也没有保持到最终阶段。整体曲线不支持稳定单调学习结论。

## 4. 115 条训练未评分逐条诊断

权威逐条表：`offline-training-unscored-ledger.csv`，恰好115行（不含表头）。表内包含轮次、任务、仓库、Seed、异常末行、最后工具命令、补丁哈希/大小、生成与工具记录数、终态清单/归档存在性、独立补评分可行性。20条独立评估未评分另列 `offline-evaluation-unscored-ledger.csv`；不混入115条训练分母。

### 4.1 按轮次与故障类型

| 阶段 | 推理/tokenize拒绝连接 | 推理远端断开 | 准入断言 | 独立Verifier超时 | Actor工具命令超时 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| A-1 | 28 | 0 | 0 | 1 | 0 | 29 |
| A-2 | 0 | 0 | 4 | 2 | 0 | 6 |
| A-3 | 13 | 1 | 4 | 0 | 0 | 18 |
| A-4 | 0 | 0 | 0 | 0 | 3 | 3 |
| B-1 | 10 | 2 | 0 | 2 | 0 | 14 |
| B-2 | 20 | 0 | 4 | 0 | 0 | 24 |
| B-3 | 13 | 0 | 4 | 0 | 1 | 18 |
| B-4 | 0 | 0 | 0 | 0 | 3 | 3 |
| 总计 | 84 | 3 | 16 | 5 | 7 | 115 |

按仓库：Django15、Matplotlib5、Requests25、pytest28、scikit-learn28、SymPy14。任务×轮次×仓库×异常完整交叉表见 `offline-unscored-by-task.csv` / `offline-unscored-summary.json`，逐条明细可反查原始异常文件。

**归因分层：**

- 84条来自 localhost 推理端口 `/tokenize` connection refused，三条为远端连接关闭；这是执行链路失败，不是官方修复评分失败。异常说明服务不可达，但不能仅凭异常断定服务退出/调度竞争的具体根因。
- 16条在 `assert load(admission)['passed']` 时即终止，尚无模型采样，来自上述两个训练任务各在A/B的四个slot；不是模型修复失败。
- 五条已经保存终态补丁并进入 `independent_verify`，在官方测试执行等待阶段 TimeoutError；只能认定缺失官方评分。
- 七条为 Actor 调用 Sandbox 工具时 E2B TimeoutException。末次命令包含 Requests 的 `python test_unicode_method.py` / `python reproduce_issue.py`、SymPy 集合迭代脚本或跨行正则编辑命令。长运行/阻塞命令可能与模型行为有关，平台请求超时也实际存在；没有独立成功/失败测试，**保留混合/不确定归因**。

其余有评分的失败轨迹保持官方 Reward=0。例如 `A-1-django__django-16032-s0/result.json` 的补丁已应用，FAIL_TO_PASS通过但部分PASS_TO_PASS失败，resolved=false；这是有效的模型修复失败，与未评分区分。已评分失败不因最后退出为 LimitsExceeded 被重分类成基础设施失败。

### 4.2 补评分可行性，不执行复评

| 类型 | 条数 | 现有证据与判断 |
|---|---:|---|
| 完成轨迹、仅独立Verifier超时 | 5 | 非空 terminal.patch 与 verifier/patch.diff 字节哈希相同；有生成、终态清单、终态归档、eval.sh；可作为未来独立补评分候选 |
| 执行中断，但留有非空补丁 | 17 | 可检查/评分“已保存的部分补丁”，不能恢复原策略本会完成的轨迹或把它当完整提交；语义须单独标注 |
| 执行中断，只留空补丁 | 77 | 空diff字节可验证，但不能恢复缺失采样；重新评分空diff不能推断模型本应完成的结果 |
| 准入前退出，无补丁 | 16 | 无可补评分的模型产物；仅靠离线文件无法恢复策略结果 |

99条留下终态清单与终态归档，其余16条无此记录。该存在性检查不等于重新认证运行时可恢复；本轮未解包重建所有 Sandbox，不将恢复能力说成全部实测通过。对于115条中已经丢失的后续行为，独立补评分无法补回。

五个完成补丁候选如下；补丁字节数来自原文件 stat，路径为 `runs/mini-coder-agentic-rl-004/rollouts/{run_id}/terminal.patch`：

| run_id | 补丁字节 | 已记录生成次数 |
|---|---:|---:|
| A-1-django__django-16032-s3 | 750 | 34 |
| A-2-matplotlib__matplotlib-25332-s3 | 146305 | 60 |
| A-2-pytest-dev__pytest-7324-s3 | 6884 | 60 |
| B-1-django__django-16032-s2 | 607 | 39 |
| B-1-django__django-16032-s3 | 119675 | 60 |

“可补评分”仅指候选补丁及冻结任务/测试脚本足以发起一次独立检查，不保证其能通过测试或评分环境不再超时。未来若补评，也只能作为事后缺失诊断，不能倒填已发生训练所用 Reward，不能声称原训练使用了这五条结果。本轮未发起任何补评。

## 5. GiGPO 信用分配与梯度证据

### 5.1 口径

本实验 A_E 是同任务**每条有效Episode等权**的终局回报中心化；A_S 是同任务、相同仓库/环境投影的**每次访问等权**回报中心化；gamma=1、F_norm=1、omega=1。B 实际使用 A_E+A_S，A 只使用 A_E。不是训练 Critic 或 RTMC。

按每条Episode的 step0 仓库投影分为：首次决策、相同初始仓库投影的后续访问、与该Episode初始投影不同的非初态。**“非初态”仍是仓库投影级概念，不代表完整Agent状态等价。** 本轮重新核算A_E与A_S，并逐决策核对combined、数值过滤后Token和Update路径。

### 5.2 非零覆盖

| B阶段 | 决策总数 | 原始训练Token | 非零A_E决策 / Token | 非零A_S决策 / Token | 有效非零A_S Token | 真正非初态A_S原始 / 有效Token |
|---|---:|---:|---:|---:|---:|---:|
| B-1 | 568 | 76,197 | 0 / 0 | 0 / 0 | 0 | 0 / 0 |
| B-2 | 243 | 29,280 | 154 / 19,300 | 60 / 7,457 | 7,211 | 0 / 0 |
| B-3 | 721 | 145,540 | 190 / 65,459 | 146 / 55,650 | 53,712 | 19,181 / 18,523 |
| B-4 | 1,172 | 183,837 | 174 / 37,345 | 12 / 2,140 | 2,109 | 0 / 0 |
| 合计 | 2,704 | 434,854 | 518 / 122,104 | 218 / 65,247 | 63,032 | 19,181 / 18,523 |

决策非零覆盖：A_E=518/2704=19.16%，A_S=218/2704=8.06%；原始Token覆盖分别为28.08%、15.00%。A_S在数值过滤后的可用Token覆盖为63032/420631=14.99%。分母是进入已评分训练文件的动作Token，不含未评分轨迹潜在Token。

| A_S来源 | 非零决策 | 原始非零Token | 过滤后非零Token |
|---|---:|---:|---:|
| 首次决策 step0 | 12 | 1,032 | 1,003 |
| 初始仓库投影重访 | 161 | 45,034 | 43,506 |
| 真正非初始仓库投影 | 45 | 19,181 | 18,523 |

非初态局部信号并非0，但仅占B全部过滤后训练Token的4.40%，且高度集中；其余局部信号主要来自初始投影重访，不应写成广泛复杂中间状态信用分配。

### 5.3 真正非初态组的具体内容

唯一非初态有信号组在 B-3 / `django__django-14539`，投影SHA256：

`477155bbbb8c7a651a72638cfe022717daf7b0be5c5f11bc68a2536dd5abc40c`

它包含 s1 的12次访问、s2的3次、s3的30次，共45个决策；该组均值回报为3/45=1/15。对应的45个可见上下文/预算签名均不同。没有非初态的严格可见上下文/预算等价有信号组；B-2/3/4各自的严格有信号组都只有四个step0决策。完整OS/进程/外部状态认证组数始终为0。依据：`offline-credit-groups.csv` 及原始 advantages/steps。

所有非零A_S有效Token原本都有非零A_E，新增支持集Token数为0；本批次非零A_S与A_E同号，没有符号翻转。这不意味着A_S在梯度中被忽略：它改变了既有Token的权重。以上非初态组中，失败轨迹的 A_S/A_E=4/15≈.2667，成功轨迹为56/45≈1.2444，因此combined系数相对A_E分别变为约1.2667倍、2.2444倍。这是可核算的系数变化，**不是测得的梯度范数增幅或性能收益**。

### 5.4 实际梯度贡献能证明什么

Update逐决策记录表明上述45个非初态决策均有有效训练Token与combined非零的CISPO计算路径，未记录nonfinite backward剔除。B-3最终Observer计数为190次backward，最终合成梯度L2=.01043016，参数变化L2=.02886270。保留下来的B-3日志尾部直接包含19个上述非初态决策的backward回调，其余不伪装成有逐行日志证明。

三次非零更新的本地 `gpu-logs/B-*-checkpoint-train.log` 均只有尾部19条step回调和final计数（154/190/174），且开头存在截断/非JSON行；Update的逐决策数值Mask/路径比这份日志尾部更完整。见 `offline-credit-decisions.csv` 的 `nonzero_combined_backward_path` 与 `direct_backward_log_line` 两个独立字段，以及 `offline-credit-summary.json`。

由于CISPO优势权重对梯度是线性的，A_S确实改变进入合成梯度的系数；但没有单独保存A_E-only与A_S-only梯度向量，不能恢复局部梯度L2、与Episode梯度的夹角、相互抵消程度或对最终参数步的独立贡献比例。不能用Token覆盖或 `|A_S|×有效Token` 系数质量代替这些量。两臂又使用各自轨迹，不能把B/A总梯度范数差解释为GiGPO新增梯度。

**机制结论：** 仓库投影分组与局部系数加入更新已发生；有限的非初态重加权信号已观察到。完整同状态信用分配和实质泛化收益均未得到证明。

## 6. 配对 A/B 与 Base 评估

### 6.1 同轮A/B共同有效子集

“A-only/B-only”在下表指成功不一致，不是只有一臂有评分。

| 阶段 | 共同有效 | 仅A成功 | 仅B成功 | 双方成功 | 双方失败 |
|---|---:|---:|---:|---:|---:|
| 1 | 9 | 1 | 0 | 1 | 7 |
| 2 | 10 | 2 | 0 | 1 | 7 |
| 3 | 10 | 0 | 0 | 1 | 9 |
| 4（最终） | 10 | 0 | 1 | 1 | 8 |

第一轮A有评分而B缺失的是 `astropy__astropy-13977`；两臂均缺失的两个Sphinx任务贯穿所有轮次。第2–4轮没有仅单臂有评分的任务。第1轮权重未更新，已存在结果差异；第2轮A占优、第4轮B多一项，不构成稳定排序。

### 6.2 最终任务清单与缺失

- **双方成功：** `sphinx-doc__sphinx-9698`。
- **B-only成功：** `pydata__xarray-3095`；A-only成功：无。
- **双方失败：** `astropy__astropy-14369`、`astropy__astropy-14365`、`astropy__astropy-13977`、`pylint-dev__pylint-8898`、`pylint-dev__pylint-4970`、`pylint-dev__pylint-4604`、`pydata__xarray-6938`、`pydata__xarray-4094`。
- **A仅有评分/B仅有评分：** 最终均无。
- **双方未评分：** `sphinx-doc__sphinx-8459`、`sphinx-doc__sphinx-9673`，均在准入前退出，没有可复评的模型补丁。

共同有效10项中，配对差(B−A)=1/10=+10个百分点，只有一个不一致对，精确双侧McNemar p=1。该p值不能证明等效，也不支持优势显著性。单次、少任务、基础设施缺失与跨轨迹差异使因果归因很弱。

Base另缺 `astropy__astropy-14369`（独立评分超时）。三方共同九项时，Base/A-4均只成功Sphinx-9698，B-4还成功xarray-3095，故为1/9、1/9、2/9。Base与A-4配对没有成功变化；Base与B-4仅一项新成功。更严格的Base/B-1共同有效仅八项，不能用1/9与其他分母直接对照。

冻结12项上，对缺失任务不作结果假定时：A最终成功比例界为[1/12,3/12]，B为[2/12,4/12]；差(B−A)可在[-1/12,3/12]，即[-8.33,+25.00]个百分点。**差值方向可能翻转**；这些是缺失极值界，不是置信区间或假想补评分结果。细表见 `offline-paired-evaluation.json`，包含每轮A/B及Base配对的全部任务ID和四格表。

## 7. 交付判断与可使用的表述

| 层级 | 证据判断 | 求职材料适宜表述 |
|---|---|---|
| 工程能力 | 已完成冻结输入、双臂独立状态、采样/评分/训练/重载和归档闭环；故障影响显著且透明留痕 | 实现并完成可审计的4B Agentic RL双GPU对照实验，支持异常隔离和Checkpoint核验 |
| 有效策略更新 | 两臂各三次有限非零梯度及非零参数变化；第一轮无更新如实保留 | 验证真实on-policy策略更新与模型/Optimizer恢复一致性 |
| 局部信用分配 | A_S有真实系数重加权；非初态集中单组；完整同状态认证缺失；局部梯度向量未留存 | 分析局部优势覆盖与初态重访偏重，识别仓库投影不等于完整Agent状态 |
| 最终任务泛化 | 共同有效10项最终1 vs 2，差异不稳定，缺失敏感，不支持可靠算法收益 | 获得有限/不确定结果，并完成配对评估和失败诊断，而非宣称显著提升 |

**收尾判断：已足以进入求职交付。** 本项目的交付价值在端到端执行、可复核证据和研究判断，不以正向算法结果为前提。需要在展示中醒目标注115条未评分、实际有效任务覆盖、同权重不同评估结果、GiGPO状态等价限制和最终结论的不确定性。现有证据无需通过继续训练或复杂恢复工程来“补成正结果”。

尚不能恢复/证明的内容包括：中断轨迹未发生的后续行为、16条训练及两个评估准入失败任务的模型产物、独立局部梯度向量、所有逐决策完整stdout，以及本次末次运行后的平台停机回执。上述缺口已保留为限制，不以推测填补。

## 8. 交付文件索引

| 文件 | 内容 |
|---|---|
| `OFFLINE_ANALYSIS.zh-CN.md` | 本正式报告 |
| `offline-integrity.json` | 初始化、Seed/任务/策略链、Optimizer与Checkpoint摘要、M隔离与停机证据边界 |
| `offline-archive-audit.json` | 三包SHA/CRC、payload与Checkpoint核验、common原始清单 |
| `offline-source-manifest.json` | 本分析实际使用的原始文件与代码SHA256/字节数 |
| `offline-rollout-ledger.csv` | 全部388条记录：正式256、M24、独立评估108，逐条结果路径与补丁哈希 |
| `offline-training-curves.csv` | 八轮训练评分、成功任务、参数更新、Token与数值过滤 |
| `offline-evaluation-curves.json` | Base及八次评估计数、有效子集Wilson与冻结分母极值界 |
| `offline-evaluation-aligned.csv` | 冻结12任务×9策略/阶段，按任务ID和Seed对齐 |
| `offline-paired-evaluation.json` | 同轮A/B、Base配对、三方共同任务与缺失敏感性 |
| `offline-training-unscored-ledger.csv` | 115条训练未评分逐条归因与可恢复性 |
| `offline-evaluation-unscored-ledger.csv` | 20条评估未评分，保持与训练分离 |
| `offline-unscored-ledger.csv` | 上述两张表的合并明细，135条 |
| `offline-unscored-by-task.csv` / `offline-unscored-summary.json` | 训练未评分交叉统计及可行性分类 |
| `offline-credit-summary.json` | B各轮A_E/A_S覆盖、状态分区、总梯度与stdout完整性 |
| `offline-credit-decisions.csv` | B全部2704个训练决策、优势、Mask后Token、backward证据路径 |
| `offline-credit-groups.csv` | 仓库投影与严格上下文/预算下的非零信号组及其差别 |
| `training/analysis/rl004_offline.py`（项目根目录相对路径） | 标准库为主、无资源/训练操作的可复核分析入口 |

本报告表内的小数为显示舍入；JSON/CSV保存原始精度。输入哈希账本不替代文件内容本身；保留现有runs和GPU归档即可复核，无需重新实验。

最终一致性检查通过：388条总记录、256条正式记录、141条有效训练评分、115条训练未评分、20条评估未评分、2704条B训练决策及最终配对四格表相互一致。输入账本共1843个文件；三份归档在分析时完整验证，其余1840个文件在交付前再次核对SHA256。`git diff --check`通过。本轮仅新增离线脚本和本目录分析交付物。
