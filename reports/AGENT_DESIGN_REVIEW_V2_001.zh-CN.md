# 7B Coding Agent 设计审查：动作协议是主要障碍之一，但不是全部

2026-10-26；审查基线 `9143b6c`，历史运行源码 `93de390`。

## 结论与建议

**现有“严格单动作文本 + 按 qualified symbol 替换完整函数”的组合，明显不适合当前 7B Actor 的实际行为。应当更换编辑接口，而不是继续把扩展 Parser 例外作为主路线。**

但不能把 31 条失败全部归因于格式，更不能断言换 Bash 就会解决：11 条耗尽轨迹已经写入代码，仍未产生通过完整合同的修复；一个提前 FINISH 和一个最后公开 TEST 通过的候选都仍违反私有合同。

**首选方案：C，轻量、确定性的 SEARCH/REPLACE 局部编辑，配合可读行区间/文本搜索、原 TEST 和显式 FINISH。** 沿用现有同步文件执行器和状态快照，不引入复杂 Agent 框架。取消完整函数/固定同名 AST 节点作为编辑单位的要求；允许一个明确的编辑事务包含两个文件的多个局部替换。

这项建议需要新动作协议身份和小规模新鲜对照，**尚未迁移或证明改善 7B 成功率**。B（mini-SWE 式单 Bash 接口）是有力候选，但当前执行环境禁止 fork 且没有 shell 会话状态捕获，落地成本高于表面上的“只换一个工具”。本次保留现有冻结版本及 v2.1 数值机制。

## 1. 审查范围、证据和复核方式

- 直接读取全部 **32 Episode / 349 决策 / 43,159 生成 Token**，没有重新生成动作。
- 归档：`training/artifacts/project2-7b-ab-v2-001.tar.gz`，SHA256
  `e666609dbbbc45856cda1b38b1a678a0b185d89ebf77d1bea119bdfc28de4710`。
- tar 内 `trajectory-critic/training/artifacts/ab-v2/calibration/attempt-000/calibration/` 的 `steps.jsonl`、`episodes.json`、`gigpo-audit.json`、全部所需内容寻址 blobs；以及原 Linux freeze。
- 对照当前执行器、采集循环、公开/私有 harness 与原 freeze 的源码 SHA；四者均一致。
- 在临时工作树重放 **349 次 Parser**：动作结果全部一致；重放 **167 次 EDIT dispatch**：成功/失败状态和所有落盘文件内容全部一致，包括全部 117 次错误。
- 将保存的前后快照恢复为 **41 个唯一仓库状态**，用原 SHA 相同的私有 harness 在本地隔离环境重新评分。原 **32/32 终局奖励复现**，唯一通过的中间状态属于 e014。这里是离线、分析性重评分，未改写旧 reward。
- 仅加载本地保存的 Tokenizer 度量参考动作长度和重建上下文；没有加载模型、运行 CUDA、重验 LoRA 或 Checkpoint。

可执行分析：[`training/analysis/agent_design_review.py`](../training/analysis/agent_design_review.py)。
机器证据：[`agent-design-review-v2-001.json`](agent-design-review-v2-001.json)。其中：

- `edit_error_ledger`：117 条逐项原因、原动作、错误、Token 数和状态 hash；
- `edit_error_diagnostic_groups`：覆盖全部错误的 AST/具体语法诊断；
- `all_decision_timeline` / `all_episode_summaries`：全部 349 决策与 32 条轨迹；
- `analysis_private_state_grades`：41 个状态的分析性评分；
- `local_replay`：完整重放结果。

```sh
# 输出必须为新文件；只读归档，临时目录重放
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m training.analysis.agent_design_review \
  --archive training/artifacts/project2-7b-ab-v2-001.tar.gz \
  --output training/artifacts/agent-design-review-new.json \
  --replay --regrade-states
```

**因果边界：** 同一历史轨迹能证实哪些动作被接口拒绝、何时状态改变、已有候选是否满足合同；不能告诉我们更换接口后模型会生成什么，也不能把拒绝动作机械放行后算作新 Agent 成功。

## 2. 实际设计来源：两条链路不能混称为同一个 Agent

### 2.1 项目一及项目二早期 S0：真正继承 mini-SWE-agent

核对项目一 `/Users/Apple/Projects/adaptive-rollout-engine` 当前源码（HEAD `3f6487590841cc1513d0c73678917f8861ba4875`）：

| 代码 | 实际行为 |
|---|---|
| `src/adaptive_rollout/sandbox_runner.py:62–115` | 从 `get_config_from_spec("mini")` 合并配置，构建模型和 local environment，使用 `CheckpointAgent`；local 指部署后沙箱内工作目录，不等于在宿主开放执行 |
| `src/adaptive_rollout/checkpoint_agent.py:75–84,305–327` | 继承 `InteractiveAgent`；复用 query→execute→observation；完整工具边界后保存可恢复状态 |
| 同文件 `:222–303` | 恢复 messages、调用数、成本和格式错误计数，延续原循环 |
| `src/adaptive_rollout/model_budget.py:15–16` | 继承 Litellm 模型并引用原 `BASH_TOOL`，增加预算账本，不另造函数编辑语法 |
| `src/adaptive_rollout/harbor_agent.py:42` | Harbor 包装继承 `LockedMiniSwe`，把上述循环部署到沙箱 |
| 项目二 `s0/live_agent.py:22,85–110` | `ControlledAgent(CheckpointAgent)`：在恢复边界执行原 Bash action，并回到 mini-SWE 续跑 |

本机安装的 mini-SWE-agent 版本为 **2.4.6**。实际依赖源码：
`minisweagent/models/utils/actions_toolcall.py:11–76` 定义 `bash(command)`，解析原生 tool calls；
`agents/default.py:126–157` 驱动模型/执行器；`environments/local.py:24–55,72–92` 同步执行命令、回收超时进程、识别提交标记。
`config/mini.yaml:7–42` 明确允许 Bash/文件编辑、解释文本和至少一个 Bash 调用；每次新 subshell，`cd`/环境变量不持久；提交是独立的 `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` 命令。

**继承的是真正的 Bash 工具、消息闭环、沙箱执行与闭合恢复边界。不是 READ/EDIT 的函数替换协议。** 本机依赖代表本次实际检查的版本，不据此冒称项目一所有历史运行都使用完全相同 Prompt/配置。

### 2.2 项目二可训练 Actor：另写的采集与执行器

通过 `git log --reverse -- actor/multistep.py actor/repo_environment.py` 及逐提交 diff 确认：

| 提交/原始证据 | 实际变化 |
|---|---|
| `plans/MULTISTEP_ACTOR_MINIMUM.zh-CN.md:7` | 最初计划确实写的是固定 Bash schema |
| `training/artifacts/multistep-actor-cispo-001/experiment.json:195–267` | 保存的早期开发运行实际是 1.5B、read/write/test/finish 文件工具及 `<tool_call>` JSON Prompt；不是从文件名推断 |
| `1c2c918` 首次提交 `actor/multistep.py` | 提交时已经是 READ/WRITE/RUN_TESTS/FINISH 明文协议，同时保留 JSON wrapper fallback；Git 没有单独提交先前每个开发中间态，不能虚构一次独立 JSON→明文提交 |
| `reports/MULTISTEP_ACTOR_CISPO_001.zh-CN.md:22–23,96–100` | 当时因复用本地受限 Python evaluator，放弃通用 Bash；1.5B 开发观察到 JSON 围栏/转义/复制元数据错误，改显式文本动作 |
| `1e45cba` 首次增加 `actor/repo_environment.py` | 为真实多文件仓库新增自定义 READ/EDIT/LIST/TEST/FINISH；EDIT 从一开始就是同名完整函数替换。`multistep.collect_episode(..., environment=...)` 接入新执行器 |
| `520f628` | v2：加实际路径/限定符说明、只读多 READ batch、禁止混合动作 |
| `c47f71c` | v2.1 工具协议：强调单次 EDIT 只含一个函数（与数值协议 v2.1 不是同一版本空间） |
| `0b31e91` | v2.2：增加完整围栏/部分只读包装兼容、缺函数体反馈、函数内 import 提示等 |
| `6be3ae0` | EDIT payload 解析前加 `content.strip()`，兼容空行后的单完整 fence |
| `93de390` | 当前工具协议字符串 `tc-repository-actions-v2.3`，v2 任务添加简短 docstring/读取 helpers 提示；冻结并实际运行本批 |
| `9143b6c` | 新增数值异常过滤；没有替换上述 Agent 工具协议 |

**为什么函数级 EDIT？** 代码直接表现为限定写入路径、AST 定位、完整同名函数替换，以便小型文件 RPC、确定性快照和独立评分；早期单文件 evaluator 还限制单函数/禁止 import。
但多文件计划 `plans/MULTIFILE_GIGPO_MINIMUM.zh-CN.md:14–16` 原本允许“写文件或 patch”，并未要求函数级替换。
**没有找到函数 EDIT 优于 Bash/Patch 的对照或算法论证；只能确认这是一条为复用受限本地工程逐步形成的选择。** 不能把早期 1.5B 的 JSON 失败推成当前 7B 对原生 Bash tool call 必然失败。

### 2.3 现在究竟由谁实施哪些限制

| 层 | 代码位置与约束 |
|---|---|
| Prompt | `actor/repo_environment.py:43–72,209–211`：一动作、无解释、完整函数、同一响应带 body、函数内 import、禁止多 EDIT；又声明单完整 fence 可接受，要求模型同时理解这些例外 |
| Parser | 同文件 `:240–277`：精确 TEST/FINISH/LIST；READ 最多一个 symbol；只允许纯 READ 多行；有限围栏兼容；不从普通解释中提取 EDIT；EDIT 必须有 path/symbol/body |
| Executor | `:82–91,279–338`：AST 只定位 class/function/method，不能用 symbol READ 模块变量；EDIT 只写 editable_paths，目标必须是无 decorator 函数/方法；payload 恰好一个同名函数；整函数重缩进替换 |
| 采集循环 | `actor/multistep.py:144–275`：错误也消耗决策，完整历史累积，不压缩；每步预留最大生成长度；仅显式 FINISH 自主提前结束；任何结束原因都独立评分最终文件 |
| Actor 输入 | 同文件 `:167–209`：没有向 `Actor.generate` 传原生 tool schema；`executor_tools` 是审计元数据，不是原生工具绑定。当前是模型学习自定义文本命令，而非 mini-SWE 原生 `bash(command)` |

Prompt 说“preserve signature”，Executor 实际只验证函数名/AST 形状，并不验证签名及语义。这不是“工具成功＝修复正确”的机制。

**RL 必须保留：** 原始 Token/behavior logprob、精确动作与真实反馈、on-policy、唯一执行语义、完整可重放环境、独立终局奖励、公平预算、已消费边界。
**RL 不要求：** 使用这些大写词、禁止解释文本、函数级 AST 编辑、一个响应只能改一个函数、不能编辑模块变量、每错误重复同一格式提示、隐藏剩余预算。这些都可以在新协议中更换。

## 3. 全部 117 次 EDIT 错误：按实际拒绝原因分类

以下主分类互斥，总和 **117**；Episode 列跨分类会重叠。“耗尽 Episode 数”是相关性/实际后续结果，不冒称单一原因的因果归属。

| 主原因 | 次数 | Episode 数 | 其中耗尽 Episode 数 | 具体证据 |
|---|---:|---:|---:|---|
| 明确多个 EDIT 等动作混在 payload | 23 | 7 | 7 | e004、e024/25/27/28/29/31；含双文件 ADDLIST、多个 MultiReplace 方法 |
| 完整函数后附 TEST | 16 | 2 | 2 | e026/27；`TEST` 是合法 Python Name 表达式，绕过 SyntaxError 分支，最后被“one complete definition”拒绝 |
| 模块级 import + 完整函数 | 15 | 2 | 2 | e008 的 8 次、e013 的 7 次；不是函数缺失，是 Executor 不支持这种合理模块编辑形态 |
| 多余/不成对 markdown fence 导致 Python 不可解析 | 17 | 4 | 3 | e000 11 次；另 e002、e009、成功轨迹 e014。部分还含 import/额外表达式，不能声称删 fence 全部就可安全放行 |
| 尾随 `SEND EDIT FOR ...` 计划文字 | 10 | 1 | 1 | e025 连续重复；既不是已执行第二次 EDIT，也不是有效 Python |
| 输出含 `</tool_response>` 等反馈包装 | 9 | 1 | 1 | e022；角色/输出包装混淆，不能当 Python 执行 |
| 目标符号不存在/缺类限定符 | 13 | 4 | 4 | 12 次裸 `iter_slice`/`__getitem__`，1 次不存在的 `MultiReplace._compile_patterns` |
| 向 class 目标提交 EDIT，执行器不支持 | 10 | 2 | 2 | e005 `MultiReplace` 7 次，e018 `IndexedSet` 3 次；后者同时碰到 768 上限 |
| 只有函数体片段、没有 def | 2 | 1 | 1 | e020/2、3：try/if/return 片段，不是完整函数 |
| 真正 Python 语句错误，同时带包装 | 1 | 1 | 1 | e009/5：`microseconds = microbe seconds[:6]` |
| EOS 时函数/docstring 未完成 | 1 | 1 | 1 | e010/7：仅 41 Token，三引号未闭合；不是 768 截断 |

有 **22 个 Episode** 出现 EDIT 工具错误，21 个最终耗尽，另一个就是成功 e014。
`167` 次 EDIT 中 `117/167=70.06%` 被拒绝；50 次 `ok` 中 **10 次没有文件变化**，只有 **40 次实际改动**。

**截断不是这 117 次错误的主要解释：** 全批只有 3 次生成达到长度上限，全部属于 e018 的 class EDIT。其余 114 次 EDIT 错误都在 EOS 结束。有些 EOS 内容本身仍残缺；必须区分模型提前结束与生成预算切断。

### 3.1 不能漏掉 EDIT 之外的失败

- **55 次 Parser 失败**，与上述 117 次 EDIT dispatch 错误互不重复。例：e001 把注释和多个 symbol 放在 READ/EDIT 前；e017 在错误后连续输出 `RETRY`；e024 在道歉/“corrected action”前言后放 EDIT；e014/15/18/22/26 出现只有 EDIT header；另有裸代码、`RETEST`、反馈内容和错误 READ fence。
- **29 次 READ 错误**：16 次未带类限定符的 `iter_slice`，11 次 `MultiReplace.`，2 次模块级 `non_digit_re`。前两类既涉及模型定位，也涉及接口的严格定位要求；最后一类暴露了 AST READ 不能读取 assignment 的能力缺口。
- 总计 **201/349=57.59% 决策**以解析/工具错误结束。49 次 TEST 的 `status=ok` 仅表示真实执行了测试，不表示测试通过；公开通过只有 e014/6、e021/2、e030/11 三次。
- 有后续决策的 181 次错误转移均未改变仓库状态，其中 **157/181=86.74%** 的下一步再次失败。30 条耗尽轨迹中 **22 条**存在“同状态重复同错误字符串”，即便换了道歉措辞也没有有效恢复。

## 4. 30 条预算耗尽：不是主要卡在 FINISH

### 4.1 按最终状态与中间状态划分

| 耗尽轨迹类别 | 数量 | 结论 |
|---|---:|---|
| 没有任何改变文件的 EDIT | **19** | 工具/定位/格式障碍占主导，不能称“有过有效修复” |
| 有文件改动，但所有保存中间状态均未过私有合同 | **11** | 接口已经允许落盘，但语义修复/回归保持仍失败，部分又陷入工具循环 |
| 已过私有合同，却因未 FINISH 耗尽 | **0** | 对全部保存状态重评分后未发现此类情况 |

19 条无改动：e000/001/002/005/006/007/008/009/013/016/017/018/019/022/023/024/025/026/027。
11 条有改动：e003/004/010/011/012/015/020/028/029/030/031。

### 4.2 逐轨迹解释（30 条全部覆盖）

`改动`指文件 hash 实际变化，不等于语义正确；完整顺序见机器证据。

| Episode | 耗尽方式 | 实际过程/主障碍 |
|---|---|---|
| e000 | 12 决策 | READ 后 11 次同样的函数末尾 stray fence，0 改动 |
| e001 | 12 决策 | 全 12 次 Parser 失败，注释/格式道歉循环，无有效 READ 或 EDIT |
| e002 | 12 决策 | 多次 READ，1 次混入 fence/表达式的 EDIT；随后反复裸代码，0 改动 |
| e003 | 12 决策 | 1 次改动后多次 READ/TEST/无变化 EDIT；用了不存在的 `self.sub_map`，不是缺 FINISH |
| e004 | 12 决策 | 4 次改动、多次 TEST；重写构造器并引用不存在 `_compile_patterns`，还混合多个方法 |
| e005 | context | 7 次尝试编辑整个 MultiReplace class；0 改动，冗长重复填满上下文 |
| e006 | context | 裸代码/不合法 `def MultiReplace.method` 与重复 class READ 交替，0 改动 |
| e007 | 12 决策 | READ class 后 11 次读取 `MultiReplace.`；错误限定符不纠正 |
| e008 | context | 8 次带模块 import 的函数，均被完整函数门槛拒绝 |
| e009 | 12 决策 | READ 全局 regex 名失败；4 次 EDIT 格式/代码错误，随后 RETEST 和 READ 错误 |
| e010 | 12 决策 | 3 次改动，反复 TEST/无变化 EDIT；微秒缩放仍错，含超范围字段及一次 EOS 残缺函数 |
| e011 | 12 决策 | 6 次改动与 TEST 交替；没有工具错误，但小数精度/类型/秒字段语义持续错误 |
| e012 | 12 决策 | 6 次改动与 TEST 交替；用错误 splitting expression，`int('2020-02-03')` 失败 |
| e013 | context | 7 次模块 import + 函数全部拒绝；复制 docstring 进一步增加上下文 |
| e015 | 12 决策 | header-only 后 3 次改动/反复 TEST；tzinfo 重复传参，仍未修复 |
| e016 | 12 决策 | 裸 iter_slice READ/EDIT 均定位失败；多次 TEST 仍是原缺陷 |
| e017 | 12 决策 | READ 多符号被拒后连续 11 次 RETRY；0 改动 |
| e018 | context | 3 次 768 Token 的 class EDIT + 2 次 header-only；类目标和长输出同时失败 |
| e019 | 12 决策 | 裸 iter_slice/`__getitem__` 定位失败；反复 TEST 原缺陷，0 改动 |
| e020 | 12 决策 | 两次无 def 的函数体片段后 3 次改动；主要改错 __getitem__，iter_slice 合同仍不满足 |
| e022 | 12 决策 | header-only 后 9 次 payload 混入 tool_response 包装；0 改动 |
| e023 | 12 决策 | READ/EDIT 缺类限定符且部分 body 引号残缺；反复原始失败 |
| e024 | 12 决策 | 双文件 EDIT 被拒，随后 10 次道歉/说明前言导致 Parser 失败 |
| e025 | 12 决策 | 先混合双文件动作，后连续 10 次 code fence + SEND EDIT FOR；无落盘 |
| e026 | 12 决策 | header-only、9 次函数后附 TEST、一次 ED；0 改动 |
| e027 | 12 决策 | READ 围栏及多 EDIT 错误；一次 EDIT 是原样重写；余下反复附 TEST，0 实际改动 |
| e028 | 12 决策 | 4 次改动、2 次 TEST、2 次混合动作；未正确维护一遍迭代后的 values/list 结构 |
| e029 | 12 决策 | 2 次改动、1 次 TEST 后连续混合动作错误；仍未满足 ADDLIST |
| e030 | 12 决策 | 4 次改动，末次公开 TEST 通过；私有测试空 iterator 仍意外插入 missing key，**不是修好但未提交** |
| e031 | 12 决策 | 2 次改动、1 次 TEST 后又陷入双文件混合 EDIT；完整合同仍失败 |

### 4.3 唯一成功轨迹与另一条正常 FINISH

**e014 / ISO：** READ → header-only 错误 → stray fence 错误 → 复制工具反馈错误 → stray fence 错误 → **第 5 步有效 EDIT** → 第 6 步公开 TEST 通过 → 第 7 步 FINISH。
共 8 次决策、1,229 Token、1 次实际改动；第 5 步后的完整私有合同已通过。成功不是因为从不犯协议错误，而是终于纠正格式，并产生了保留日期字段、按字符串处理小数位的正确实现，然后停止。

**e021 / slice：** READ→EDIT→TEST→FINISH，只有 4 次决策/258 Token，工具协议完全顺畅，公开测试通过，但私有测试负边界/stride 等仍失败。证明单纯“让它早 FINISH”不能替代修复能力。

**重要实现事实：** `multistep.py:258` 对所有终止原因评分最终文件；预算耗尽不会自动把本来正确的仓库判 0。因此改 FINISH 主要改善效率/避免进一步破坏，不会给当前 30 条凭空增加正确修复。

## 5. 协议、任务和预算各自的影响

### 5.1 协议：已证实的主要障碍

1. **编辑单位过窄。** 常规 import、class/多个方法、两份 vendored 实现都要转译为不自然的单同名函数动作；15 次模块 import 被拒、10 次 class EDIT 被拒、39 次明确多动作或函数附 TEST 体现了这种张力。不能保证放开后代码正确，但旧接口确实阻止了实际尝试。
2. **阅读能力和定位任务不匹配。** 只有 AST 函数/class 读取，无行区间/文本搜索/全局变量读取；任务又要求检查 regex/helper。`non_digit_re` 无法像一般代码搜索读取；整文件/大 class READ 又会膨胀上下文。
3. **反馈无法有效恢复。** 比如函数后 TEST 被错归为“完整函数不合格”；stray fence 只报 Python line error；class 与 decorated target 共用一句错误。Actor 经常在相同状态重复原错误。
4. **输出表示不一致。** Prompt 先“no fences”后“single fence accepted”，工具元数据不进入原生 schema，而 tool 角色反馈使用模板包装；观察到反馈包装进入下一次代码。包装是否是 9 次复制的直接原因仍是待验证假设，不是已证实的 Tokenizer Bug。
5. **可记录的预算并不等于模型知道预算。** 实际 `budget_before` 进入锚点，但 messages 中没有 `decisions_remaining`/剩余生成 Token；每步只看到累计任务和工具反馈。

### 5.2 四合同：可以表达，不等于当前 Actor 已能稳定完成

直接查看固定 buggy→reference 的 Git diff：replace 只在 sub 加两行 guard；ISO 保留字符串后按位数缩放；slice 修改 apparent-index 归一化；ADDLIST 两份代码在 guard 前各物化一次 iterable。
它们**不需要完整重写 class，也没有必须使用当前工具无法表示的模块新增功能**。既有 bug/reference 私有合同预检也已通过，本次没有重跑那套基础验收。

使用保存的同系列 Tokenizer，参考修复的完整 EDIT 响应长度为：

| 合同/函数 | 保留原完整函数文本 | 去 docstring 后 AST 重排（也去除注释） |
|---|---:|---:|
| replace sub | 71 | 43 |
| ISO isoparse | 463 | 83 |
| slice iter_slice | 233 | 115 |
| ADDLIST dictutils | 215 | 74 |
| ADDLIST urlutils | 214 | 73 |

这是**研究者查看 reference 的静态长度**，没有向 Actor 提供补丁，不是 Actor 已会的证明。

真正的语义负担是：识别现有对象字段而非发明 `sub_map/_replacements`；保留小数原始字符串精度；理解 IndexedSet 的非标准负步长约定；同时保持 OMD 的链表/values 及空迭代器语义。slice、ADDLIST 的理解难度明显高于简单两行编辑长度。
e011/12、e021、e030 提供了“即使协议顺畅也会失败”的直接证据。不能为制造混合奖励而改这些评分义务。

### 5.3 预算：主要是被无效动作浪费，而非普遍太小

- **768/action：** 349 次中仅 3 次达到长度上限，全为重写整个 class 的 e018；参考函数均在限内。不支持直接普遍加倍生成预算。
- **4096/episode：** 没有 episode_token_limit，最大生成量 **3,363**，未触及 4,096；不是本批直接截断原因。
- **12 decisions：** 25 条耗尽于此。19 条无改动、22 条耗尽轨迹重复同状态错误，先改善动作表达/反馈比多给重复槽位更合理。复杂双文件任务需要至少 READ 两处、EDIT 两处、TEST/迭代/FINISH，但并不天然超过 12。
- **5120 context：** 5 条 context_limit；主要是冗长 class/docstring、失败重试和读取输出累积。逐条重建下一步输入：e005/e006/e008/e013/e018 分别为 **4710/5347/4525/4516/4472** Token。
  加预留 768 后全部超限；其中只有 e006 的 Prompt 自身已经超过 5120，其余四条是预留完整动作空间使它们停止。这是预先设定的 stop-before-overflow 行为，不是隐式截断，也不能事后缩预算续跑原轨迹。
- 工具 stdout 只发生 **1 次截断**；大多数循环不能归咎于反馈普遍被截断。

**优先级：先缩短必要动作、补足阅读定位、让预算可见，再用新样本判断是否还需要更长上下文或更多决策。** 本次不改任何预算。

## 6. 训练信号与 GiGPO 状态匹配

- 四组各 8 条回报：replace/slice/ADDLIST 全 0，ISO 只有 e014 成功。因此前三组 A_E 全为 0；ISO 成功 `.875`、失败 `-.125`。二元奖励没有错，但可学习信号集中在一个合同，无法支持“普遍 Coding 改善”的比较。
- 原 GiGPO 审计：34 个匹配组、345/349 决策匹配；其中 **254** 个匹配决策仍在任务初始环境。
- 345 个匹配决策中，前一步是 EDIT tool_error **104**、Parser failure **51**、READ tool_error **26**，合计 **181/345=52.46%**。这部分明确来自失败动作后仓库不变；其余还包含正常 READ/TEST、原样 EDIT，不应一律称为失败循环。
- 所有非零 A_S（46 决策/10,448 Token）均来自 ISO 初态及初态重访；非初态 95 决策/11,108 Token 的局部优势全部为 0。高匹配率本身不能证明具备局部修复信用信号。
- `gigpo_scopes.py:23–35` 按所有状态出现次数中心化，历史/Prompt/剩余预算不进入 env key；所以重复失败影响出现频数，是当前论文式估计器的既定语义，不是本次要“修正”的算法 Bug。不能删掉这些轨迹/改 reward 来造信号。

**现环境具备记录、更新和对照的工程条件，但本批不适合直接进入有说服力的 A/B 学习比较。** 学到的可能首先是接口服从/初态重加权，而不是编辑后局部信用；不能把数值过滤已修好等同于环境可训练性已解决。保留原“≥2 混合任务、预算耗尽≤25%”独立校准条件。

## 7. 候选工作协议比较

下表的模型稳定性是基于机制和历史行为的预测，只有当前协议的实测失败率；其他候选没有本批 7B 成功率。

| 方案 | 对 7B 的动作负担/多步能力 | 记录、训练与 Critic | 实现成本与公平性风险 | 判断 |
|---|---|---|---|---|
| A 完整函数 EDIT + 改 Prompt/Parser | 最小改动可减 fence/import 错误，但仍要重写整函数、理解 qualified symbol、拆两个文件；继续增加例外容易掩盖错误 | 直接复用全部记录与训练 | 低；若自动拆原多动作或猜定位，会改变动作含义和决策预算 | 适合作为冻结基线/诊断对照，不宜继续主投 |
| B mini-SWE 式 Bash/Shell | 接近通用模型学过的代码/命令；grep/sed/Python/patch 可自由读改测；仍可能命令/引号错误，不能假定 7B 原生 JSON 稳定 | CISPO 只需原始输出 logprob，算法无需改；但 shell 的 cwd/env/index/缓存/进程必须被状态捕获，Critic 对照须在完整环境闭合边界恢复 | 中高；当前 runtime 禁 fork，没有 Bash 实体/会话状态，不是更名即可。必须约束同步子进程及残留状态，不能照搬宿主 unrestricted shell | 有实际项目一依据，能力上限高；不建议本轮直接迁移 |
| C Patch/SEARCH-REPLACE 局部编辑 | 省去完整函数/AST 符号要求；模块 import、class、双文件可表示。unified diff 有 hunk 行号负担；exact-text 有匹配/缩进负担 | 纯文件事务能沿用快照、独立评分、原样 Token 训练及闭合 Critic 对照 | 低中；唯一匹配、全事务验证后再落盘，无 fuzzy/自动修复。多文件动作与旧版不同，须统一新协议并记录 dispatch 成本 | **首选 exact-text SEARCH/REPLACE**，先做小样本对照 |
| D whole-file WRITE / 混合轻量工具 | whole-file 简单但这些真实库文件很长，远超 768；若再拆成函数又回到旧问题。原生 read/edit JSON 能结构化但有转义负担 | 可训练，可审计；需明确写入范围和动作身份 | whole-file 会增加生成/回归损坏；多格式并存又增加 Parser 维护 | 不优于 C；不引入第二个模型代写或自动推断修复 |

工程依据：Aider 的 [edit formats](https://aider.chat/docs/more/edit-formats.html) 明确实现 whole、SEARCH/REPLACE diff、diff-fenced、简化 udiff，并指出不同模型适合不同格式、whole 的全文件输出开销。本次参考的是已有格式/经验，不引用其他模型结果冒充 Qwen 实测。

### 首选 C 的最小形态

- READ 改为行区间读取/简单文本搜索，可继续保留方便的 symbol READ，但不作为唯一入口；输出清晰路径及 bounded 内容。
- 采用一种固定的标准 SEARCH/REPLACE envelope；文件路径 + 原文块 + 替换块，原文在当前文件必须唯一匹配；不能模糊修复/猜路径。
- 一个明确编辑事务可含两个文件/多个块；先全部校验，再原子提交，失败则全部不写。不能悄悄把原历史混合动作解释为此事务。
- 支持 imports、class 部分、多个方法及普通文本，不要求完整函数、函数同名或 qualified symbol。仍限制原 editable_paths、文件上限和真实评分。
- TEST 和 FINISH 继续显式、分开。**不因公开 TEST 通过而自动奖励成功/强制结束**，e021/e030 已证明这种改法会错误理解任务完成。
- 新反馈简短、具体：失败路径/匹配数/可定位行，不是泛化“格式错误”；显示剩余决策/Token/上下文预算。不增加按奖励触发的额外重试，不提供参考补丁。
- Prompt 给与任务无关的一次读取/局部编辑语法示例，不给四任务解法。采用一个一致围栏约定，避免禁 fence 与兼容 fence 的双重说明。

选择它不是因为已证明 7B 擅长 diff，而是它直接移除了已证实的编辑单位障碍，同时保留现有纯文件状态和训练主线，实施成本比引入 shell 小。

## 8. 最小必要改动与下一次 GPU 设计验证（待明确批准）

### 8.1 代码边界

本次新增离线分析器和证据，**没有修改生产 Agent、冻结协议、任务/评分或数值代码**。发现的主要问题是接口/交互设计选择；放行 import/class、多文件事务、动态预算提示或改变消息角色都会改变 Actor 可见协议，不伪装成不需版本登记的局部修补。

批准 C 后仅需：

1. 新的编辑事务 Parser/Executor（独立模块，不覆盖旧 `RepositoryEnvironment`），纯文本唯一匹配、原子落盘。
2. 为新环境增加行区间/搜索读取，以及统一短 Prompt/反馈和可见预算；复用已有 rollout 循环与评分入口。
3. 新 protocol ID、独立产物路径及环境 runtime/source hash；CISPO/GiGPO 损失、logprob、v2.1 数值过滤和奖励不改。A/B/C 将来必须共同使用同一选定 Agent 协议，不能 A 用旧 EDIT、B 用新编辑器。
4. 本地只测明确输入/输出：唯一/多重/零匹配、双文件全成或全不写、缩进/特殊字符、路径范围、完整状态可重放和错误反馈。不再验收已经证明可用的模型加载/LoRA/恢复链路。

多文件事务减少一次修改所需决策数，确实改变可用动作空间；应以“Agent 协议整体方案比较”解释，不冒称纯 Parser 因果消融。另报实际修改块数、触及文件数、工具 wall、生成 Token，避免只用决策数宣称省算力。

### 8.2 最小 GPU 试验：先比较协议，不直接训练

**不在本次执行。建议固定总计 16 条，而非再跑完整 32 校准：**

- 同一 raw Qwen2.5-Coder-7B-Instruct、相同采样参数和 v2.1 数值处理。
- 原四个训练合同各 2 个预先登记的新 seed；对照当前冻结 Agent 与新 C，每版 8 条。任务、公开/私有测试、评分、768/action、4096/episode、12 decisions、5120 context 均相同，不调高预算掩盖接口问题。
- 每条从干净初态开始，独立日志/版本；协议顺序交错，按 task×seed 成对报告。无 optimizer 更新，无开发/独立测试开封，无成功后补采或失败后换 seed。
- 主指标：Parser 合法率、EDIT 实际应用率、真实改动数、同状态错误重试率、完整私有合同成功数/任务覆盖、预算耗尽率。
- 分母预先固定：Parser 合法率=成功解析响应/全部响应；EDIT 应用率=成功提交编辑事务/已解析编辑事务（原样写入单列）；同状态错误重试率=错误后的下一步仍报错且状态不变的次数/所有有下一步的错误次数。同步旧版当前同口径为157/181，不拿原样写入充作修复收益。
- 次指标：公开过/私有不过、正确状态后破坏、FINISH 使用、动作截断、上下文占用、每条/每次成功的生成 Token、工具执行数/墙钟；GiGPO 初态/非初态覆盖只诊断。

**预先建议的进入下一步标准（新设计开发筛选，不替代原正式校准门槛）：**

1. 新 C 解析合法率 ≥90%、EDIT 应用率 ≥80%，同状态错误重试占比至少比同期旧版减半；无误定位/部分事务落盘。
2. 至少 2 个不同合同各出现一个完整私有通过，总成功数高于同期旧版，预算耗尽率 ≤50%；记录小样本不确定性，不声称统计显著或 RL 有效。
3. 若只提高格式/应用率却没有语义通过，结论是“编辑接口改善，任务理解仍阻塞”，不自动扩预算/改任务/改评分；转向针对真实代码理解和反馈可用性的下一项明确决定。
4. 如果 exact-text 合法率仍差，才考虑 B 或另一种成熟 edit format 的独立小比较，不能在同一批边看边改 Parser。

这只是最小设计方向筛选。正式 A/B 仍需后续独立版本登记、原既定新鲜校准满足 **≥2 混合回报任务、预算耗尽≤25%** 等条件；本报告既没有追认旧 v2，也没有宣布新协议可直接进入 48 轮训练。

## 9. 已证实与待验证清单

**已证实：** 大量格式/编辑单位拒绝；工具错误后的重复状态；完整函数门槛与 import/class/双文件需求的张力；预算在消息里不可见；只有 3 次动作长度上限；30 条耗尽均没有保存过完整正确状态；语义错误独立存在；GiGPO 高覆盖大量是初态/失败重访。

**待验证：** SEARCH/REPLACE 对 7B 是否更稳定；Bash 是否胜过局部编辑；统一反馈/可见预算能否显著恢复；C 能否带来足够自然成功和非初态信用信号；任何实际 A/B 策略学习或 Critic 收益。

**本次交付结果：完成设计审查和可重复的全量历史重放，不把“发现障碍”写成“已解决障碍”。**
