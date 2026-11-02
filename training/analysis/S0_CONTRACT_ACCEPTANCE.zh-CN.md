# S0 零付费动作执行契约：工程验收

日期：2026-10-22。依据：[研究路线第6.1、7节](PROJECT_TWO_RESEARCH_DIRECTION.zh-CN.md)。

## 1. 验收结论

**S0 的本地/mock核心契约通过；尚不具备直接进入16次真实受控Continuation的条件。**

- **17项测试通过，0失败、0错误、0跳过。**
- 冻结 **4任务、8状态、8父前缀、16候选**，覆盖4个信息获取状态和4个编辑后验证状态，没有为凑数补无意义字符串变体。
- 每个历史候选做2次独立mock尝试，共32次；模型query为0，未执行任何历史shell命令，全部Reward为null。
- 真正复用了项目一 `load_checkpoint` / `restore_repository`，在**合成本地Git仓库**恢复staged、unstaged和untracked状态，并验证分支间文件隔离。
- 历史8状态通过manifest、payload、轨迹前缀和剩余调用容量检查；其mock执行没有恢复原任务镜像或原仓库base，这是明确未验收项，不能用合成fixture成功替代。
- Full-action A/B与State-only的state token和mask全部相同；现有tokenizer只在CPU用于分词，没有加载模型。
- 项目一HEAD、既有工作树状态及13个相关源/文档文件hash在验收前后保持不变；无新增付费模块导入、云端Sandbox、GPU或训练。

机器证据：[s0-acceptance.json](s0-acceptance.json)。代码与使用说明：[s0/README.zh-CN.md](../../s0/README.zh-CN.md)。

这里“通过”只针对S0声明的本地/mock契约，不表示Q/优势学习成立，不表示真实受控续跑已可用，也不构成下一阶段执行授权。

## 2. 实现内容

| 文件 | 职责 |
|---|---|
| `s0/contract.py` | 原文冻结、严格参数校验、Checkpoint身份/完整step边界、ARE恢复桥、本地分支、mock-only执行与durable attempt账本 |
| `s0/representation.py` | 固定state区与action预留区、两种treatment、候选超长拒绝 |
| `s0/development.py`、`development.json` | 结果已暴露的工程开发状态选择、冻结候选、原轨迹/Checkpoint/config hash与调用边界 |
| `s0/tests.py` | 17项有实际失败断言的契约测试 |
| `s0/acceptance.py` | 只运行S0测试、禁止socket、只读保护与小型证据生成 |

没有修改冻结训练实现、数据集、旧预测或历史报告。没有调用原付费collector、`runner`、云端适配器或真实模型客户端。

### 2.1 从动作前状态到一次指定动作

```text
pin manifest SHA / task
    -> ARE load_checkpoint验证所有payload
    -> 检查runtime/API计数、完整tool反馈边界、非terminal状态
    -> 纯本地新clone -> ARE restore_repository（合成fixture集成测试）
    -> 核对执行前index/worktree snapshot
    -> 持久化attempt身份/原文/初始预算
    -> 校验冻结tool-call list，直接追加assistant
    -> 顺序调用mock工具，每个工具最多一次
    -> 追加匹配tool_call_id的完整mock反馈
    -> 保存用量/剩余预算、结果与mock衔接草稿
```

**路径中没有query、step或resume调用。** 项目一的`step()`原本先query；本适配层不走该路径。工具参数形状兼容已读mini-swe-agent协议（`command`、`tool_call_id`），但这里的JSON反馈格式是S0显式mock协议，尚未宣称与真实observation template逐字一致。

### 2.2 至多一次与失败边界

- 每attempt用新目录原子准入；工具开始事件在工具调用之前flush/fsync。
- 同一已完成attempt重复请求只返回原结果，不再次执行；绑定包含Checkpoint、manifest、动作原文、treatment和预算。冲突身份或结果身份损坏拒绝。
- 模拟工具已有副作用后发生KeyboardInterrupt：保留已开始日志；重复准入拒绝，不能凭没有result文件就重跑。
- 新repeat必须是新attempt、新恢复工作区。workspace有owner标记，不能继承上一attempt的文件修改。
- 工具返回非零可以继续列表下一工具；它是执行反馈，不自动变成任务失败Reward。
- TimeoutError、工具异常、反馈格式异常会停止余下工具，分别记录timeout/error/feedback-format状态，其余工具标为未执行。mock deadline及overrun检测不等于真实进程取消。
- Checkpoint损坏、错误base commit、未完成动作边界及受保护输出路径在准入时抛出明确错误，不执行动作；动作JSON/参数格式错误在attempt中留下format_error记录。

未实现生产级跨进程exactly-once恢复，也不对不可信Python handler提供OS安全隔离。S0 handler是受信任的测试代码，只操作临时fixture；原历史命令从不进入本地shell。

## 3. 统一输入与treatment

状态文本只由`schema + 显式mock预算 + 策略描述 + 已完成Checkpoint中的可见消息`构造。白名单排除provider extra、独立reward、最终patch文件、trace suffix、最终调用数和终止诊断。当前Checkpoint若已包含Agent可见的编辑/测试反馈，那是合法历史，不是未来信息。

- **state区固定6144 tokens**。超长时使用固定省略标记，剩余容量1/4头、3/4尾；决定完全独立于候选长度。
- **action区固定预留2048 tokens**。Full-action写入当前候选，其余padding；State-only整块padding且mask全0，不检查候选长度或ID。总长8192。
- 相同state的A、B、State-only共有的6144个token和mask逐项相等。动作token不含随机tool-call ID或opaque executable hash。
- action超过预留容量立即拒绝，不静默删命令中段。合成测试也强制触发state截断和action溢出，避免只检验短输入padding。
- 历史8状态原state分词长度均大于6144（约6821–41078），实际走过截断。通过只说明**截断不被候选改变**，不证明保留信息足以判断Q。

主处理`executable_only`：中性正文、确定性ID、有序tool名与参数。`full_assistant`另保留原content/reasoning；模式及消息参加treatment hash，不能与前者合并为同一个处理。

允许规范化的是JSON封装、随机ID等无执行语义字段；shell命令的空白、引号、换行、管道、`&&`、重定向、变量和正则原样保存。当前范围仅支持`bash`和单一`command`字符串参数，未知工具／参数／封装被拒绝。本轮没有把规范化后的输入继承旧终局Reward。

## 4. 冻结开发状态与候选

清单：[s0/development.json](../../s0/development.json)。它是工程开发集，不是新确认集。所用任务已在此前采集/诊断中暴露结果，`result_exposed_development_only=true`。

选择规则预先固定为任务名单、cf-ID与step顺序；要求已有可见目标、非terminal完整step、至少一个剩余调用机会。信息获取状态要求当前Checkpoint无patch；验证状态要求当前Checkpoint已有patch并已见相应测试目标，优先不同原parent。**条件不读取terminal_reward、最终patch、最终成功/失败或模型分数**。阶段条件使用当前已保存状态的进度，不是后验winner筛选。

| 状态 | 任务 | 来源 / step | 历史记录剩余模型调用 | 候选A / B的区别 |
|---|---|---|---:|---|
| S0-01 | Ansible multipart | cf-000 / 4 | 8 | 读实现 / 定位multipart测试 |
| S0-02 | 同任务，另一parent | cf-017 / 9 | 2 | 专项行为测试 / 整个URL模块回归测试 |
| S0-03 | Element集成设置 | cf-002 / 5 | 9 | 读集成组件 / 读General设置容器 |
| S0-04 | 同任务，另一parent | cf-011 / 10 | 1 | General设置测试 / Security设置测试 |
| S0-05 | Vuls Ubuntu/EOL | cf-005 / 4 | 9 | EOL配置 / Ubuntu advisory映射实现 |
| S0-06 | 同任务，另一parent | cf-054 / 13 | 1 | config EOL测试 / gost Ubuntu测试 |
| S0-07 | Qutebrowser坐标解析 | cf-008 / 3 | 8 | 看实现 / 查行为测试 |
| S0-08 | 同任务，另一parent | cf-016 / 7 | 4 | utility行为测试 / 仅语法编译 |

这是4个信息获取和4个编辑后验证决策。没有为了增加阶段数另造源码编辑方案；**编辑副作用仅在合成本地fixture中测试**，没有声称已冻结历史编辑前的两种真实修复候选。后续如要研究编辑Q，需要另审查候选本身。

每个状态A/B具有不同可执行hash与明确的信息/测试范围差异，q=.5/.5。路径可见性和工具JSON合法性已检查；但“曾在前缀出现某路径”不等于本轮实际检验了原任务文件存在、依赖可用、命令可运行或两个测试覆盖实质不同。这些真实环境验证未做。

### 4.1 预算含义

清单同时保留历史agent limit与保存点API调用数差，以及recorded elapsed；不把历史1500秒envelope冒充实际1200秒agent配置，也不声称已完整重建实时预算。

S0执行使用**新的显式mock预算**：1个逻辑动作、最多2个工具尝试、5秒动作墙钟、1秒单工具timeout，模型调用配额为`min(2,历史记录剩余调用)`。这些不是未来真实实验的预算。候选生成未在本轮发生，不能据此推断其未来成本为零。

注入冻结动作没有行为模型传输，所以本次模型调用、模型输入/输出token、增量USD均为0；原Checkpoint已有API调用与费用保留，不为了对齐“一个动作”而虚增一次调用。逻辑动作和工具配额分别扣减，墙钟记录为本地测得或专门测试的mock clock值。所有剩余量在`ledger`中明确列出。

`handoff_agent_state`仅是带新消息的mock衔接草稿，**不能直接送进真实resume**；旧Agent config和运行时预算尚未对新协议转换。所有结果都有`live_suffix_ready=false`。

## 5. 逐项验收

| 要求 | 结果与证据 | 限制 |
|---|---|---|
| Checkpoint身份与执行前状态一致 | 通过：manifest/task/fingerprint/payload/计数/消息边界；合成Git的index/worktree/untracked真实恢复与snapshot；故意篡改被拒绝 | 原任务镜像与四个真实仓库未恢复 |
| 指定动作一次，无隐藏query | 通过：顺序参数、tool ID反馈、MockModel query=0；重复attempt/中断/冲突和结果篡改测试 | 至多一次attempt，不是生产exactly-once |
| 原文/参数/hash/反馈/账本 | 通过：原文文件、identity、fsync事件、完整mock结果；`s0-acceptance.json`保留代表性合成事件和逐候选摘要 | 真实大日志留待独立运行目录，不能当Reward数据 |
| 无未来反馈/最终patch污染 | 通过：输入只从动作前保存前缀；对照轨迹prefix一致；故意放入合成diagnostic final_patch/reward也不进入输入 | 不声称自然语言历史已含的信息都无预测捷径 |
| Full/State-only状态token相同 | 通过：16候选与State-only相同，实际长前缀截断；state-only mask不受候选影响 | 未训练/推理Critic，不评价输入质量 |
| 重复分支不继承文件修改 | 通过：真实ARE合成恢复的两个独立clone；32历史mock尝试各独立fixture；workspace禁止跨attempt复用 | 不是云端Sandbox隔离测量 |
| 错误/超时/格式异常 | 通过：格式、预算拒绝、非零返回、超时、overrun、异常、畸形反馈、中断分别测试 | 真实子进程组超时/取消及provider错误处理未接通 |
| 项目一只读、零付费 | 通过：HEAD/status/hash前后不变；测试阻止socket，不加载付费模块，历史shell入口被拦截 | 不代表未来live后端可省略独立验收 |

## 6. 复现与证据

在项目二根目录：

```sh
.venv-prep/bin/python -B -m s0.development
.venv-prep/bin/python -B -m s0.acceptance
```

第一条只校验冻结清单；第二条只运行17项S0测试，约数秒，生成新的mock验收记录。它不运行已有训练测试、旧AUROC诊断或全面数据审计。

`s0-acceptance.json`包含实现文件hash、冻结清单hash、tokenizer hash、16候选state token/mask hash、32次mock重复计数、代表性合成账本，以及项目一保护快照。完整attempt日志在测试临时目录内产生并清理，保留小型示例而不是复制历史轨迹。所有可写临时状态均在忽略的`training/artifacts/s0-local/`下。

## 7. 是否可以进入16次真实受控验收

**现在不能直接进入。** S0已提供本地契约和明确的开发候选，但下列能力仍未通过真实链路验收：

1. **原任务base/image恢复与工具执行后端**：本轮只证明ARE对合成Git有效，未验证四个实际任务的恢复和依赖；当前适配层只接受mock后端。
2. **真实Agent衔接**：需要项目二侧把冻结action注入真实mini-swe-agent执行协议、真实observation template和固定后续策略，保证不重新query首动作、无路径提醒/预算转换漂移；本轮不加载或运行该Agent。
3. **请求级预算**：模型token/成本reserve-settle、候选生成费用、首动作占用的逻辑机会、真实墙钟deadline与进程取消、格式错误计费须按新协议接通，不能把mock的0费用或测试的5秒限额拿去做真实设计。
4. **π₀与环境条件冻结**：服务端权重不可变性／明确服务窗口、镜像/依赖/agent代码/工具模板、重试和停止规则仍需单独冻结，历史config hash不替代这些条件。
5. **pristine regrade与16次协议**：尚未执行独立评分，也未形成真实Reward；A/B交错顺序、重复次数、全结果保留和基础设施失败规则需冻结。这里32次mock不是16次真实实验的先行样本。

建议下一步仍是项目二内的**live桥接与16次协议准备**，先解决上述缺口并独立验收；不自动补采、不自动启动云端，也不开展第二次Critic训练。未来正式泛化评价仍需新的独立任务/仓库，当前8状态只能工程开发。
