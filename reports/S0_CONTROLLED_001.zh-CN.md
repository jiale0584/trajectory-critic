# S0 真实执行验收与16次受控 Continuation

日期：2026-10-22。研究主线：**Coding Agent 多步 RL / 局部信用分配；CISPO + GiGPO + Trajectory Critic 是否优于 CISPO + GiGPO**。本报告仅为机制可行性验证，无 Actor训练或算法有效性声明。

## 1. 已完成与客观证据

**真实集成通过：16/16 动作执行证据、完整预算内后缀、原环境评分和独立 pristine regrade 均已保存并逐条复核。**

执行链：新 Alibaba sandbox（原任务同一 v7 template/build）→ ARE 验证并恢复 checkpoint → 精确校验 HEAD、staged/unstaged patch、untracked inventory/content、原消息前缀 → `ControlledAgent.resume()` 在第一次模型查询之前添加冻结 assistant → **原 `execute_actions()` 和真实 `env.execute()`** → 原 observation formatter → 原 `CheckpointAgent.resume()`完整后续策略 → canonical patch → 新 pristine sandbox 独立 replay/regrade。

这是项目二薄适配层，项目一没有修改。原 `s0.contract.execute_once` 仍是 mock-only；实际实验使用新增 `live_agent.py` / `live_runner.py` / `harbor_agent.py` / `experiment.py`，没有把 mock 结果升级为真实结果。

证据入口：

- 冻结方案与逐动作原文：`reports/s0-controlled-001-plan.json`。
- 逐条状态/动作/返回码/轨迹/reward/实际usage/成本来源及文件SHA：`reports/s0-controlled-001.json`（`rows`、`evidence_files`）。
- 完整本地产物：`runs/s0-controlled-001/`；每条 `admission.json`、`control.json`、`result.json`、`rollout-state.json`；`harbor/jobs/*/*/agent/s0-execution.json`、原始trajectory、`checkpoint-phase.json`、`model.patch`；相应 `*-regrade` 的 `replay.json`、verifier logs与reward。
- 独立证据包：`training/artifacts/s0-controlled-001-evidence.tar.gz`（3,398,102 bytes），SHA及源码清单见 `reports/s0-controlled-001-bundle.json`。包含新run、4个原checkpoint payload、最终适配代码和机器报告；未跟随共享任务symlink，1337个运行/恢复证据文件已做外部密钥精确值扫描，命中0。包留在忽略目录，不将密钥或大型轨迹写入Git。
- `s0-execution.json` 的 **actual_dispatches** 是真实执行器收到的命令及实际返回内容，不是模型宣称执行。证明同时绑定原manifest SHA、原前缀 hash、初始仓库snapshot、tool/config policy hash、首动作hash和真实反馈。审计再次核对它们与最终trajectory逐项相等。
- 示例 `S0-01-A-r1`：真实执行 `cd /app && sed -n '1000,1130p' lib/ansible/module_utils/urls.py`，returncode0，实际输出包含 `prepare_multipart` 实现；原前缀10条不变、注入不增加LM调用/成本，随后6次实际模型请求。完整路径在机器报告该row中。
- 同 checkpoint 4个独立分支初始 repository/prefix/policy hash一致；每分支使用新 sandbox，未复用分支工作区。payload异常会在首动作之前拒绝；已有admission但没有result的执行不自动重试。

**严格性的边界：** checkpoint 恢复的是 Git与Agent持久状态，不是运行进程、时钟、网络或 ignored缓存的全量快照。实验用相同fresh task image独立重建这些因素，记录同工具配置和服务窗口；外部 DeepSeek alias不是不可变开源权重，也没有可验证的服务端独立seed，因此“重复”是独立请求/环境，而非严格公共同随机数实验。不能声称已固定整个物理世界或实现token级完全可复现。

## 2. 设计、结果与异常

沿用上次 frozen development清单，选每任务一个 information checkpoint（S0-01/03/05/07），不根据终局reward或新Critic分数挑选；两动作×两次独立重复，候选原文不更改。验证阶段checkpoint未用于本轮，覆盖四个不同任务；这些任务已结果暴露，只属开发集。顺序 A-r1→B-r1→B-r2→A-r2，任务交错，验收后最多3个进程并发。

| 状态/任务 | A回报（2次） | B回报（2次） | B−A均值 | 证据有效 |
|---|---|---|---|---|
| S0-01 Ansible | 0,0 | 0,0 | 0 | 4/4 |
| S0-03 Element | 0,0 | 0,0 | 0 | 4/4 |
| S0-05 Vuls | 0,0 | 0,0 | 0 | 4/4 |
| S0-07 Qutebrowser | 1,1 | 1,1 | 0 | 4/4 |

共 **16个有效预算终局、4组完整2×2、8个state-repeat配对比较、0组观察到reward差异的动作对照**；12零回报、4成功。不能把“有效配对”误写成“4个正负偏好标签”。

预算每条固定：8个逻辑决策槽（注入占1，后续最多7次模型机会）、900s agent墙钟（包含强制动作）、1200s总运行/regrade envelope，soft增量cost .025 USD、请求保护 .05 USD、输入代理上限65536、输出8192，temperature.7。注入没有虚构LM调用；其工具耗时正常消耗墙钟。

终止分别为：**9个 `input_token_limit` guard-stop、3个 `LimitsExceeded`、4个 `Submitted`**。前两类为预定义预算下未解出，保留截断而不是宣称自然完成；9个guard对应Harbor的NonZeroAgentExitCodeError，但sandbox phase明确为 `controlled_guard_stop`，不是API/环境故障。请求保护使用 serialized UTF8 bytes 的保守输入代理，**65536不是实际token计数**，因此本轮的预算截断对失败任务有强约束。这是本先导的主要限制，不能将三任务全0解释为动作无价值。未在看到结果后放宽本轮预算或补采到出现差异。

额外异常：最早一次Harbor options schema拒绝 `s0_control`，任务目录/sandbox/模型尚未创建，零模型费用；证据保存在 `S0-01-A-r1/prelaunch-schema-rejection/`。修复后显式恢复准入；不计入16次。付费rollout没有重跑。最终未解决restore/API/trajectory异常0；云端只读检查匹配本批次trial的剩余sandbox为0（`s0-controlled-001-cloud.json`）。

## 3. 随机性、Critic与Q可训练性

- **首动作可控：是。** 两种不同动作在每状态均被真实执行两次；真实参数/hash和反馈均核对。
- **终局动作差异：本轮未观察到。** 四状态内 A/B 全平局；既不是“Critic有效”，也不是“两个动作真实等值”的证明。
- **重复随机性：** 8个state-action单元的二次reward样本方差均0，但n=2极弱；对0/2或2/2，二项成功率的95%精确区间仍约 `[0,.842]` 或 `[.158,1]`。全部后缀原始hash不同（其中含时间/usage，单凭此不证明策略不同）；Vuls A与Qutebrowser A/B还出现不同最终patch，费用也不同，说明不能从reward一致断言无随机性。后续模型请求不是配对seed实验。
- **历史Critic是否区分：本轮无法评定。** 没有任何状态内不同reward的pair，动作判别指标没有有效分母。本轮未重新开启GPU，对8个新候选的冻结NF4模型预测记为null，而非把历史其他动作的分数移植过来。旧首训只在既有9个测试pair上6/9，主概率指标未超浅层，证据保留；不能据此宣称能区分本轮候选。若将来单独做GPU inference，应固定原adapter/tokenizer/表示并单列费用，即使分数不同也不能在这些平局上证实排序正确。
- **训练Q的条件：执行/标签结构具备；可靠局部学习信号不具备。** 每条都有明确 `(s,a,b,pi_window,R,cost)`，但同状态回报无差异、候选只为read-only信息检索、9/16预算代理截断、每动作仅2次、仅4任务；足以验证数据管道，不足以训练/验证泛化的局部Q。Qutebrowser成功也不能归因于首个检索动作。

## 4. GiGPO锚点究竟有多少

对已有855条数据只读统计（未覆盖历史数据快照）：

- 565个严格 continuation起点状态，其中 **245个有重复观测**，覆盖535/855条；241个存在不同首动作，82个存在不同动作且相反终局标签。
- 这些起点由项目一/后续补采**主动恢复构造**，不能称为原始GiGPO在同一on-policy batch中免费的自然重访。
- 只计新生成suffix、排除重复继承的prefix，共8,288个assistant决策。按task/model/精确可见完整历史得到7,981组，252组出现在多个continuation；这仅是**可见历史重复清单**，未逐步证实后来完整仓库/剩余预算/策略版本相同，不能把252组当已经合格的严格GiGPO锚点，更不能把它们当全量环境state匹配数量。
- 当前历史数据可直接提供的 **CISPO on-policy batch为0**（无不可变Actor权重与行为token logprob）。真实新Actor自然非初态锚点覆盖率仍待测。
- 本轮主动构造4个严格恢复锚点，每组4条、两动作，但gamma1终局局部优势全0。先实现自然env/策略条件锚点计数与GiGPO，再由覆盖率决定是否需要主动构造；主动分支成本必须计入A/B/C公平比较。

因此不能回答“原始GiGPO在Coding里有245或252个免费有效锚点”。目前证实的是历史恢复点可匹配、自然分组证据不足；新的可训练Actor数据必须重新测量。

## 5. 成本与复查

85次实际settled模型请求，输入1,060,062 tokens、输出38,705 tokens。`n_calls`在预算拒绝前可能递增，不能把Agent计数差当真实请求数。

三种模型费用来源分列在机器报告：Agent/LiteLLM累计费用增量 **USD .042692844**；原request ledger usage×冻结参考价格估算 **USD .085385688**；ledger加1.10 safety multiplier的保守结算 **USD .0939242568**。后两者不是供应商invoice，也不能将request reserve上限直接当费用。Sandbox按旧参考 `.234 CNY/hour`×各运行/regrade实测时长估计 **CNY .1512088211**，不是账单。候选之前人工编写，本轮proposal API费0；GPU训练/推理费0。

费用率差异按原样保留，见每条 `summary.incremental_cost`、`incremental_usage` 和 `checkpoint-phase.json.request_budget`；不修改项目一计价器来使数字看起来一致。第一条验收原result采用旧Agent增量字段，汇总脚本统一从原ledger提取后两种口径，原result不覆盖。

复查（无付费执行）：

```sh
PYTHONPATH=../adaptive-rollout-engine/src \
  ../adaptive-rollout-engine/.venv/bin/python -B -m s0.experiment report
LITELLM_LOCAL_MODEL_COST_MAP=true PYTHONPATH=../adaptive-rollout-engine/src \
  ../adaptive-rollout-engine/.venv/bin/python -B -m unittest \
  s0.tests.ContractTests \
  s0.live_tests.LiveTests.test_real_injection_suffix_and_branch_isolation \
  s0.live_tests.LiveTests.test_real_restore_contamination_stops_before_action \
  s0.live_tests.LiveTests.test_executor_failure_stops_suffix_and_is_invalid -q
```

本批次已经耗尽，不重复启动。真实入口说明见 `s0/README.zh-CN.md`。16项原本地契约测试与3项新增真实执行/污染拒绝/执行器异常集成测试均通过（合计19项）；16份真实轨迹、独立regrade和全部证据hash复核通过。完整数据留在本地忽略目录，冻结plan、逐条证据索引和结果汇总纳入Git。修改后新增fsync证明落盘加固，不改变已执行动作/预算/历史产物；最终本地集成测试覆盖该版本。

## 6. 下一步与Todo

- [x] 真实恢复、指定动作、工具反馈、完整预算后缀、pristine regrade和独立分支核验。
- [x] 16/16受控continuation，四组2×2，所有零回报和预算截断保留。
- [x] 逐条成本/证据SHA、历史起点与suffix可见锚点盘点，失败准入留痕。
- [x] 落实A/B/C工程路线：`plans/ACTOR_RL_MINIMUM.zh-CN.md`。
- [ ] **P0：实现可训练Coding Actor的generate/log_probs/token-mask/version协议，接通一次真实CISPO参数更新。**
- [ ] P0：在相同Actor rollout batch实现GiGPO episode/step优势和自然非初态有效分组覆盖率。
- [ ] P1：建立新任务/仓库隔离与三组等预算评价；按实际Actor任务能力决定小型先导。
- [ ] P1：有适当信号后，交叉拟合action-conditioned Q，并以可回退lambda0=B的优势shrinkage做C组，不加环境reward。
- [ ] 冻结历史Critic对新动作的GPU评分尚未执行，且本轮无可判别终局pair；这不是阻塞Actor闭环的下一优先项。

**最终价值必须由 C 相对 B 的实际Actor策略改进或样本效率决定。** 本轮结果没有证明这项增益。
