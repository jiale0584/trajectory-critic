# night-001 正式采集恢复验收

## 最终结果

- 原冻结队列 **93/93** 完整完成，较接手时新增 **38** 条；未新建批次。
- 有效 Pristine Regrade：**88 条 reward=1，5 条 reward=0**。这5条是有效任务未解决结果，不能与基础设施失败混淆。
- 当前环境失败 **0**、在途 **0**、剩余候选 **0**；Collector 因 `stopped_candidates_exhausted` 正常退出。
- 云端清理复核剩余 Sandbox **0**，没有中断正在执行的任务。
- 保持原60路调度和原CPU/内存/镜像配置，无新增批次时间、样本、美元上限。
- 实测本93条队列 Rollout Agent/工具执行重叠峰值 **46**；本次恢复剩余38条的实测峰值 **37**；Pristine Regrade实测峰值 **36**。这些是Harbor实际执行时间区间的重叠，不是提交数或同时进行的模型HTTP请求数。当前有效并发为0，因为队列耗尽；原60路基线证据仍保留在Ledger。

## 接手时状态与409根因

接手时已不存在48条在途：PID已退出，67条已准入中55条完成、12条基础设施失败，另26条未领取。对全部67条Ledger及Harbor结果逐条核对，12条均终止于environment setup，agent setup/execution/result及verifier均未开始，Agent目录没有文件。这是安全重领的正向证据，不以空费用字段推断未付费。

时间统一为UTC；Harbor顶层job的无时区时间是本地UTC+8，不能与trial的Z时间直接比较。

| 模板 | 云端ID | 受影响候选 | 创建 → READY |
|---|---|---|---|
| `are-a1ab8814-1ecbf3ce-v7`（Ansible） | `84k294ijrougqk40dddm` | cf-014、017、025、029、038、040、044、048、051、056、065 | 2026-10-21 03:52:59.043535Z → 03:54:44.173165Z |
| `are-7d3af21e-7e59a669-v7`（Vuls） | `beubjr8l2i4g1m60nkjx` | cf-039 | 2026-10-21 03:52:58.099290Z → 03:55:13.425447Z |

故障集中于03:52:59.242081Z—03:53:00.224732Z：10次Sandbox使用CREATING模板、1次使用PENDING_BUILD模板，另cf-051重复触发同一CREATING模板构建。两个模板最终均READY、buildCount=1，无本次依赖持续构建失败证据。

根因是原Harbor的alias_exists把“模板存在”当作“模板已就绪”，并且跨进程无创建协调。无需降低Rollout全局并发。12条逐项时间与完整云端模板记录见 `runs/night-001/audit-before-recovery.json`。

## 修复与恢复过程

- `template_ready.py`：本项目专用Alibaba适配层，按alias跨进程锁协调创建；查询真实build状态；PENDING_BUILD/CREATING/building/waiting持续等待READY；error及未知终态保留证据并报错；只对明确模板状态409重试Sandbox创建。共享ARE源文件保持只读复用。
- `recovery.py`：Ledger先写恢复意图再移动失败证据，支持移动过程中中断后的幂等恢复。已完成结果先验证后复用；模型执行不明确则停止，不盲目重跑。
- 12条原模板409全部完成了自动安全重领、模型执行及Pristine Regrade。
- **修复过程中发生并已纠正的回归**：新适配层首次启动漏掉Harbor后置目录初始化，导致36条Regrade缺少reward文件。已恢复原 `ensure_dirs` 和environment上传流程并加入回归测试。这36条归为基础设施失败，原始失败归档于 `history/*-regrade-provisioning/`；校验原Rollout state和patch后仅补失败Regrade，没有重跑模型或重复已有有效Regrade。
- 本次保留并恢复的故障事件共48次（12次原模板409 + 36次上述Regrade基础设施故障），当前未解决环境失败为0。更早cf-006的Regrade超时证据另有历史归档。

## 验收证据

`runs/night-001/recovery-acceptance.json` 来自逐候选离线验证：

- 原93条candidate和顺序未变，Ledger ID唯一；93条result均完成。
- 93份canonical模型Rollout产物、93份有效Pristine Regrade；历史归档没有额外模型phase产物或已成功评分的重复Regrade。
- 全部93条严格state_id与原候选一致，恢复消息前缀、Checkpoint hashes、patch hash和replay reward通过既有验证。
- 对36条regrade-only恢复，原Rollout state的SHA-256及patch hash在恢复前后不变。
- 例：`results/cf-014.json`，原模板409 → READY → 已付费Rollout复用 → Pristine Regrade reward=1，`regrade_only_retry=true`，`matches_historical_decision_state=true`。
- `test_recovery.py` 7项测试通过：READY状态迁移、终态停止、Harbor后置初始化保留、Agent执行后拒绝重领、Agent证据存在时拒绝重领、恢复意图中断幂等、regrade-only不触碰原Rollout。

## 实际训练价值

当前快照：`data/de4763f37a03d7a0`，由 `data/CURRENT.json` 指向。

| 项目 | 数量 |
|---|---:|
| 通过证据验证的Continuation | 729 |
| 成功 / 失败终局后缀 | 237 / 492 |
| Checkpoint身份 | 564 |
| 严格决策状态（含上下文、模型配置、预算身份） | 565 |
| 有多条样本的Checkpoint / 严格状态组 | 120 / 120 |
| 同Checkpoint成功/失败混合组 | 13 |
| 严格同状态、不同动作且不同结果的有效对照组 | **12** |
| 全局不同首动作 | 699 |
| 本队列严格状态对齐 | 93/93 |
| 被验证拒绝的样本 | 0 |

严格状态内不同动作数量分布：1种动作447组、2种94组、3种8组、4种16组。13个混合结果组中有1组没有不同首动作，因此不计入12个有效动作对照组；每状态仅计一对，不做笛卡尔积膨胀。

成功后缀可用于离线SFT筛选，12个对照组可提供已观察的后缀终局偏好；它们不足以证明首动作的因果效果。现有数据缺少行为token logprobs、token IDs及不可变模型权重版本，不能直接作为on-policy CISPO batch。后续划分需按task/repository及共享前缀防止泄漏。本次仅作统计与价值核验。

明细：`runs/night-001/audit-current.json`。当前主要阻塞：无；停止原因是原候选队列全部完成。
