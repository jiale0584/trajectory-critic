# SEARCH/REPLACE Agent v1：实现、验收与固定16条协议对照

## 1. 当前交付状态

- 新动作协议：**`tc-search-replace-actions-v1`**，实现 `actor/local_edit.py`。
- 独立比较实验：**`tc-agent-protocol-ac-001`**，配置 `actor/protocol_compare.json`。
- **A/C 仅是旧/新动作接口标签，不是 CISPO/GiGPO/Critic 算法组。**
- 已完成 Mac 本地实现、针对性验证、历史意图转换和定义冻结。**没有 GPU 实例；没有创建云资源、运行16条GPU轨迹或声称成功率改善。**
- 旧 `RepositoryEnvironment` 原文、原任务/评分及数值过滤实现保持原样；`multistep.py` 仅增加新环境可选 hooks。旧 A 不使用这些 hooks，继续原 Prompt/Parser/Executor/反馈。

证据目录：[`reports/local-edit-v1/`](../reports/local-edit-v1/README.md)。

## 2. 新动作语法

Actor 仍生成普通文本，完整原始 Token 与 behavior logprob 原样记录。可直接输出动作，也可使用**一层完整代码围栏**；语言标签不影响语义。没有嵌套 JSON 参数，也没有从解释中猜动作。

### READ

```text
READ boltons/timeutils.py
READ boltons/timeutils.py 90 135
```

1 基、两端包含；不带区间从第1行开始，每次最多120行，并保留原有4000字符工具输出上限。返回路径、区间、总行数及逐行编号。大文件用后续区间继续读，不默默截断采样历史。

### SEARCH

```text
SEARCH . _NONDIGIT_RE
SEARCH boltons/setutils.py def iter_slice
```

精确、区分大小写的**单行字面文本**，不是 regex；路径可为一个文件或 `.`（全仓库）。查询中可有空格，不需要 JSON 转义或引号。最多40个命中，含路径、行号及前后各一行上下文；总输出仍受限，截断时反馈提示缩小搜索。

READ/SEARCH 不写文件、不执行候选代码、不改变环境状态。路径限仓库内普通文件，不跟随 symlink；读入文件有字节上限。当前固定仓库使用不含空白的路径和 UTF-8/LF 源文件。

### EDIT

> ```text
> EDIT example.py
> <<<<<<< SEARCH
> limit = 3
> =======
> limit = 4
> >>>>>>> REPLACE
> EDIT other.py
> <<<<<<< SEARCH
> enabled = False
> =======
> enabled = True
> >>>>>>> REPLACE
> ```

- 一个响应中所有 EDIT 块是**一个事务/一次决策**，可以跨多个真实文件，也可以依次修改同一个文件。
- 块按书写顺序作用于暂存文本；后块可明确匹配前块产生的新文本。匹配按字面字符精确完成，包含缩进和空白，不做 fuzzy matching、AST 推断或代码修复。
- 每块 SEARCH 必须在当时的暂存文本中**恰好出现一次**，重叠出现也计为多次。无匹配/多匹配分别返回 `match_not_found` / `match_not_unique`，包含路径、块下标和匹配数。
- SEARCH 不能为空；插入需要提供上下文。空 REPLACE 表示删除。块内行由 LF 连接；分隔符前的结构性换行不属于文本，若需要匹配结尾 LF，保留一个空行。
- 仅允许原冻结 `editable_paths` 的既有文件，保持原文件权限、文件大小限制；非法路径、symlink、非可编辑文件明确拒绝。不提供新建任意文件或 shell 操作。
- 不再限制完整函数、同名函数或 class 类型；函数内部、模块 import、class局部及多方法均可修改。语法/语义不正确的代码由真实 TEST/私有评分暴露，编辑器不代修。
- 不允许把 TEST/FINISH 附加到 EDIT 事务尾部；它们是后续独立决策。源代码块里的同名单词不会被当作额外调用执行。

**原子性边界：** 先验证全部块/路径/大小，再为每个文件暂存并替换。在同步执行器的一次 dispatch 返回前，全部成功或回滚到原内容；已测试第二文件写入失败及可捕获会话中断时的整事务回滚。没有并发可见的中间决策。无法完成回滚则抛出致命错误，不保存闭合边界；不把它包装为可继续的普通工具错误。SIGKILL/断电时不承诺多文件 rename 的物理瞬时原子性；未闭合决策不准恢复或自动重放，使用此前完整边界。

### TEST / FINISH

原 `grade(..., 'public')` 与 `terminal_grade(..., 'private')` 直接复用。公开测试通过不替代完整私有合同，且不会自动 FINISH。所有结束原因都照原定义独立评分最终文件。

新反馈保存结构化 `error` 并将同样的错误摘要放入可见 stderr；显示剩余决策和累计生成 Token。初始提示列出12/4096/768预算；不强制动作序列、不自动重试或补采。

## 3. RL、状态恢复及 Critic 兼容

- `collect_episode(..., environment=LocalEditEnvironment(...))` 使用原采样路径。没有改写原始动作、生成 Token、概率、动作 span 或 generated-token mask。
- 新 `actual_tool_arguments` 使用 `read_range/search_text/edit_text`；独立 `action_protocol`、`action_parsing`、executor runtime/source hash 标识新环境。
- GiGPO 仍通过真实完整工作树及 runtime 建立环境 key；只读操作只改变消息，不制造文件变化。A/C 诊断分别分组，不把两种协议的状态混成一组。
- CISPO/GiGPO/`numeric_filter.py`/`train_step.py` 没有修改。CPU集成测试用受控 tiny Actor 的真实 logprob、实际 READ→EDIT→FINISH 轨迹、非零优势和一个过滤目标，验证现有更新入口可用。这是兼容测试，不是7B能力证据。
- 每次新协议动作闭合后保存 `boundary-<episode>-<step>.json`：完整文件/权限快照、内容寻址 blobs、messages、剩余预算、next_step、episode seed、behavior version、finished 状态及 runtime。
- `env.restore_boundary(path, empty_workdir)` 核对 payload/hash、task/runtime、blob hash，恢复文件与模式，并验证完整快照相等。返回原消息/预算/cursor，允许在两个独立副本上执行不同候选动作。
- 模型/optimizer 仍由原 `actor/checkpoint.py` 保存恢复；文件边界是互补的 Agent 执行状态，不冒充模型 checkpoint。未来恢复模型生成时必须使用 cursor 对应的 behavior/Tokenizer 和 seed，已终止边界不能当作新决策起点。
- 当前固定GPU比较只从新 episode 初态执行，不提供失败 episode 自动续采/重放；目录已存在就拒绝，保留中断证据。

## 4. 本地验收与真实历史转换

`actor/local_edit_tests.py` **12项**覆盖行区间/有界读取、字面搜索、单/多文件及同文件顺序替换、模块 import/class局部、零/多/重叠匹配、非法路径/修改、空替换、无推断 Parser、I/O及中断回滚、完整边界恢复/候选分叉、轨迹 schema/anchors/GiGPO/v2.1 Mask/梯度更新，以及真正遍历16条固定调度的零更新 runner 测试。

另运行 **21项**已有相关回归：`actor.numeric_filter_tests`、`actor.multistep_tests`、`actor.gigpo_scope_tests` 及旧 Parser 的单项回归，全部通过；未重新运行全套模型/隔离/Checkpoint基础设施验收。

历史转换器 `actor/local_edit_history.py` 直接只读原归档，恢复原始 before 快照，保存旧 record hash/raw、转换依据、原文块、新文本及执行结果：

| 原案例 | 明确转换的需求 | 验证结果 |
|---|---|---|
| e008/1 | 模块 import＋isoparse；保留模型原内容，不替它修语义 | 可通过局部文本替换落盘 |
| e005/2 | 完整 MultiReplace class 内容 | 可表达并执行，不再因 class 类型拒绝 |
| e016/5 | 原裸 iter_slice；从原快照唯一同名方法明确登记目标位置 | 可执行，不要求模型提供 qualified symbol |
| e031/1 | 两个文件中明确输出的两个 EDIT 意图 | 一个确定事务应用两份内容 |
| e026/2 | 完整函数后附 TEST | 仅转换可恢复的编辑意图；明确记录 TEST 未执行，不把它混成一次动作 |
| e018/1 | 达到768上限的 class 输出 | **跳过**，不补全/猜测缺失代码 |

5个转换案例全部应用成功，未涉及路径保持原内容；**全部旧原文都不能直接解析成新协议**。它们是研究者显式转换的本地用例，不是新 Actor 样本、不用于训练，也不表示这些原候选已经修复成功。部分转换保留整函数/class内容，因此不是768 Token效率证明；真实对照仍要检验模型能否自主使用小编辑块。

## 5. 已冻结的16条GPU方案

定义冻结：[`reports/local-edit-v1/definition-freeze.json`](../reports/local-edit-v1/definition-freeze.json)，绑定当前代码、原四合同与 harness、Actor配置、v2.1规则、测试证据及完整有序16条 roster。它是 Mac 定义冻结，**不是GPU通过凭证**。

| 原合同 | 两个新的 episode seed |
|---|---|
| replace | 2026120101、2026120201 |
| ISO | 2026121101、2026121201 |
| indexed slice | 2026122101、2026122201 |
| ADDLIST 两份实现 | 2026123101、2026123201 |

每个 task×seed 配对 A/C，偶数pair A→C、奇数pair C→A，共每版8条。每步seed为 episode seed＋决策下标。没有 CLI 参数允许改 seed、样本数或补采。

- Qwen2.5-Coder-7B-Instruct revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`，原固定权重/config/采样参数，context5120、单次768、累计4096、12决策，其余工具/时间限制相同。
- 只创建**一个 raw未更新 Actor/behavior**，所有16条共享；记录初始化seed和版本，并检查采集/重评分前后未变。**不创建optimizer，不调用update**。CPU测试中的参数更新不属于GPU比较。
- A原Prompt/工具；C新Prompt/工具及明确预算反馈。这是整体接口方案对照，不冒称单一Parser消融。
- Parser合法率、工具错误率、EDIT应用率/真实改动率、原样重写、重复同失败动作、error→error同状态转移、READ/EDIT/TEST/FINISH链、预算耗尽、私有成功/混合回报均按冻结口径报告。公开 TEST 失败与工具未执行分别记录。
- 预登记筛选：C解析≥90%、EDIT应用≥80%、同状态错误循环率≤A的一半、成功覆盖至少2合同且总成功数>A、耗尽≤50%。原样编辑单列，不能只靠格式率通过。具体口径见配置 `metric_definitions`。
- 两版各采满8条后按v2.1做概率审计及GiGPO只读诊断；少量异常只记录/过滤，不触发旧`.1`全局退出。若出现20%大规模异常，结果报告标记暂停/不准推进，仍保留全部采样证据；没有任何训练更新。
- 若格式改善但完整成功不足，报告“接口改善、语义能力仍阻塞”，不临时改评分、换seed或追加样本。16条不用于证明RL收益。

## 6. GPU入口（本次未执行）

在已有固定Linux GPU环境部署此提交、原源码缓存及已核验隔离runtime，使用原锁定torch2.6/cu124、transformers4.48.3、PEFT0.14.0和模型路径。复用原隔离证据/身份，不重做32条校准或整套基础设施验收。

```sh
# Mac可直接检查冻结身份与固定16条顺序，不加载模型
.venv-prep/bin/python -B -m actor.protocol_compare plan \
  --freeze reports/local-edit-v1/definition-freeze.json

# GPU：示例路径按原部署，TC_JAIL_RUNTIME指向恢复后的同一runtime
export TC_REPO_SANDBOX=chroot_seccomp
export TC_JAIL_RUNTIME=/workspace/p2-v2-jail
python -u -B -m actor.protocol_compare run \
  --freeze reports/local-edit-v1/definition-freeze.json \
  --model-path /workspace/models/Qwen2.5-Coder-7B-Instruct \
  --output training/artifacts/agent-protocol-ac-001
```

入口只用现有GPU，不包含租机/创建云资源逻辑。输出目录必须不存在；使用既有持久化作业方式运行，失败保留 `failure.json`，不得删除目录重采同一身份。

产物含：冻结/实验身份、raw Actor版本、16条完整轨迹/anchors/blobs、C的闭合文件边界、真实公开及独立私有测试、概率Mask/异常统计、分开的GiGPO诊断、逐task×seed配对结果、`results.json` 和逐文件 SHA `artifact-manifest.json`。
完成后可将整个独立产物目录归档，按 manifest 校验后再作设计决定，不把本次比较混入旧v2曲线。

## 7. 下一步最小条件

1. 有明确可用GPU后，按冻结命令只运行这16条并完整归档；目前尚无自然成功率/成本结果。
2. 同时检查真实文件修改、完整合同结果、错误循环及C的小块生成能力，而不是只看Parser合法率。
3. 根据结果决定是否将新接口用于后续正式Actor；若采用，正式CISPO与GiGPO两臂必须共同使用同一新Agent接口和版本。
4. 正式A/B仍需独立新鲜校准满足原条件（至少2个混合回报任务、预算耗尽≤25%等），并完成新数据实际GPU训练路径的短程验证。本16条不替代该校准，不自动启动多轮训练。
5. Trajectory Critic仍是后续算法C组；当前仅准备可恢复文件状态和候选动作分叉能力，不启动Critic采集。
