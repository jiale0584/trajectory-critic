# S0：状态—候选动作—真实反馈与受控续跑

## 当前真实集成（2026-10-22）

已完成16/16受控Continuation，详见 [`真实验收/实验报告`](../reports/S0_CONTROLLED_001.zh-CN.md)。4任务×2动作×2重复均保留原始轨迹、动作执行器参数/反馈、独立pristine regrade和费用来源；状态内reward差异0，9条预算guard截断。S0仅是Coding Agent CISPO/GiGPO局部信用分配的研究工具。

新增模块：`live_agent.py`在真实ARE restore之后、第一次query之前，通过原`execute_actions()`分派冻结动作；`live_runner.py`复用原sandbox CLI；`harbor_agent.py`上传项目二适配器；`experiment.py`冻结16条准入/有界预算、进程隔离、失败停止及账本；`report.py`重新核验所有证据hash并统计分组；`evidence.py`扫描外部密钥精确值并以exclusive方式打包新run和4个原checkpoint。项目一源码不改。

```sh
# 无API调用的结果复查，当前批次已耗尽
PYTHONPATH=../adaptive-rollout-engine/src \
  ../adaptive-rollout-engine/.venv/bin/python -B -m s0.experiment report

# 两个真实本地shell/ARE Agent集成测试（suffix模型确定性，无API）
LITELLM_LOCAL_MODEL_COST_MAP=true PYTHONPATH=../adaptive-rollout-engine/src \
  ../adaptive-rollout-engine/.venv/bin/python -B -m unittest \
  s0.live_tests.LiveTests.test_real_injection_suffix_and_branch_isolation \
  s0.live_tests.LiveTests.test_real_restore_contamination_stops_before_action -q
```

真实运行过程为 `python -B -m s0.experiment prepare` → `acceptance` → `batch`；**本批已完成，无需再执行这些付费入口**。`prepare`拒绝覆盖已存在运行目录，准入用exclusive文件防重复；已完成attempt复用结果，已有admission但未落result视为uncertain停止，禁止自动重放。`repair-prelaunch --id ...`仅用于明确未创建Harbor job/state的人工准入修复，不适用于已付费rollout。`cloud`只读GET供应商sandboxes并按本地trial session关联检查。

真实入口必须通过外部 `/Users/Apple/secrets.env` 导出环境变量，使用项目一已有Python环境；`PYTHONPATH`包含本项目、项目一`src`和`SWE-bench_Pro-os/v2/tooling`。不打印密钥，不把密钥写进control。冻结plan在 `reports/s0-controlled-001-plan.json`。模型费用上限每条.05 USD、总16条.80 USD；sandbox参考费用另记。step预算8包含强制动作，后续模型最多7次，实际计费请求以request ledger为准。

下文保留此前零付费/mock契约文档；其中“尚未接通真实后续”仅适用于原mock API，不是当前live链状态。

验收报告：[S0_CONTRACT_ACCEPTANCE.zh-CN.md](../training/analysis/S0_CONTRACT_ACCEPTANCE.zh-CN.md)。

## 仅本地验收

在项目根目录，用已有 `.venv-prep` 环境：

```sh
# 校验冻结开发清单：只读原始 checkpoint/trace，不执行候选
.venv-prep/bin/python -B -m s0.development
# 仅S0测试与mock证据，不调用collector/模型/GPU/云端
.venv-prep/bin/python -B -m s0.acceptance
```

依赖本地 ARE 的 `checkpoint.py`、`restore.py`、现有历史记录与已归档 tokenizer。只导入 ARE 的空包和上述纯 stdlib 模块；不导入付费 runner、CheckpointAgent 或 provider 模型。`-B` 及导入桥接的 bytecode 禁用保护避免写入项目一。`development --freeze` 是首次建立清单的开发工具；已有清单不同会拒绝覆盖，不是执行入口。

## 模块

- `contract.py`：Checkpoint manifest/task/payload/消息边界校验；原文保留的 FrozenAction；本地新分支 clone→真实 ARE restore；mock-only 指定动作执行；attempt 账本、幂等与中断隔离。
- `representation.py`：固定6144 state + 2048 action区域；Full/State-only共享相同state token和mask；超长动作拒绝，不裁剪执行语义。
- `development.py` / `development.json`：固定任务名单，按cf-ID及checkpoint step选择已见信息获取／当前patch后验证状态；不读终局Reward作选择。每状态2个作者预先指定候选，q=.5/.5。
- `tests.py`：真实本地Git恢复fixture、mock模型/工具及历史状态契约测试。
- `acceptance.py`：只运行S0测试，阻止socket网络，检查项目一不变，输出小型mock验收JSON。

## 执行 API 的边界

`execute_once` 接受 `MockModel`、`MockToolExecutor`，没有live backend或`resume()`开关。工具按列表顺序调用，mock按完整命令字符串分派给可信Python handler，**绝不把历史命令交给shell**。它不是任意Python handler的操作系统安全沙箱。

真正的仓库恢复由 `restore_local(checkpoint, local_base_repo, new_branch_dir)` 完成：base的HEAD必须等于checkpoint base commit，目标是全新本地clone，真实应用staged/unstaged patch和untracked archive。返回的 `RestoredWorkspace` 带执行前snapshot，可检测执行前改动。已有分支不清空、不复用；新attempt也不能重用旧workspace。owner标记位于workspace旁边，不能在任务工作树里加入会改变状态的元数据文件。

所有可写运行目录强制位于 `training/artifacts/s0-local/` 下，测试使用临时子目录并清理。历史状态的32次mock尝试使用独立空fixture目录，标记为 `messages_only_mock_workspace`，**不冒充原任务工作区恢复**。

每个attempt保存：`identity.json`、`raw_action.json`、`events.jsonl`、`result.json`。原文/hash、可执行参数/hash、treatment hash、Checkpoint身份、初始预算、动作／工具尝试和完整mock反馈均保留。事件在调用工具前flush/fsync；中断后不自动重执行。相同已完成attempt返回保存结果；改变动作／预算／Checkpoint或损坏结果身份被拒绝。这是**每attempt至多一次**，不是跨崩溃的生产级exactly-once保证。

`ledger.initial` 是可用配额，顶层 `model_calls/tool_attempts/action_decisions` 是本次用量。注入动作占一个逻辑决策机会，但不伪造模型调用：本轮API调用、输入输出模型token、模型增量USD均为0。工具尝试和已用墙钟分别扣减；状态原有模型调用/费用保留。proposal生成不在本轮发生，未来须单列成本。

`handoff_agent_state` 只是带新消息的mock衔接草稿；`live_suffix_ready=false`，不能直接送给真实resume。真实Agent的剩余墙钟、调用上限、计价和observation模板尚未接通。

`executable_only` 用中性正文和确定性call ID，仅保留有序bash参数；`full_assistant` 还保留原content/reasoning。两种treatment hash不同，不共享旧Reward。命令的空格、引号、换行、管道、`&&`、正则等逐字保留；只支持`bash`和单一字符串`command`参数。assistant封装仅接受role/content/reasoning_content/tool_calls，未知parallel或执行选项拒绝，不静默改变调用策略。

mock返回码非零是反馈，不是Reward；超时／异常停止剩余工具并标记未执行，错误结果和未完成attempt不自动重试。所有验收 `reward=null`。真实子进程取消、模型请求预算、后续策略与pristine regrade仍属后续工作。
