# 受控Checkpoint Continuation：最小实验已准备，等待付费授权

日期：2026-10-31。冻结配置：`frozen-v2/plan.json`；本地真实功能验收：`local-v2/summary.json`。

## 1. 本轮完成情况

**交付已从研究建议落实为可执行的冻结队列。** 本轮没有启动GPU、云实例、Sandbox、付费API或真实模型Rollout；正式受控结果仍为0条，所有正式动作Q均为null。

- 在明确限定的4个已有候选位置中，**4个真实非初态Checkpoint通过manifest、全部payload、消息闭合边界、模型身份和计数校验**。这不是全池Checkpoint总量审计，也不冒充已经重建了4个云工作区。
- 选择其中**2个状态、每状态2个不同首动作、每动作2次重复，共8次正式续跑**；最小单次探索可先运行4条，但n=1不能判断稳定效果。
- 两个状态都来自同一不可变策略：mini-coder-4B **B-2 Checkpoint**，后续使用相同Actor、采样配置、工具协议和受控预算。
- 完成4个真实本地分支：ARE恢复→指定原生Bash首动作→原ARE resume→独立干净工作区patch replay→真实unittest评分；状态隔离、同前缀、预算与重复注入拒绝均通过。确定性Actor结果单独标synthetic，不进入4B监督。
- 已提供`prepare/check/local/run-one/report`入口；`run-one`是唯一会使用已提供模型服务和新Sandbox的命令，本轮未调用。没有新建Checkpoint平台或调度器。

## 2. 可用真实状态与选择

| 库存ID | 原轨迹与位置 | 当时可见证据 | 本轮用途 |
|---|---|---|---|
| D1 | B-3 / django-14539 / s1 / query020 | `django/utils/html.py`已有修改，处于后续验证前 | **选定** |
| D2 | B-3 / django-14539 / s3 / query022 | 同任务另一修改前缀；与D1不能仅凭仓库相同而合并 | 备用，不作为额外独立任务 |
| S1 | B-3 / sympy-21596 / s1 / query017 | 多步观察已发生，仓库投影未改，已有复现输出 | 备用 |
| S2 | B-3 / sympy-21596 / s3 / query017 | 已创建`reproduce_issue.py`，末次反馈`NameError: name 'n' is not defined` | **选定** |

选取依据是明确的当前修改/错误反馈和可比较动作，不以新Critic分数或预定成功率选择。相关任务历史结果已暴露，因此这是探索性开发实验，不是盲选泛化评估。

两个选定源目录：

```text
runs/mini-coder-agentic-rl-004/rollouts/B-3-django__django-14539-s1/sandbox/checkpoints/query-020
runs/mini-coder-agentic-rl-004/rollouts/B-3-sympy__sympy-21596-s3/sandbox/checkpoints/query-017
```

D1保存42条消息，原查询Prompt 10,436 Token；S2保存36条消息，原查询Prompt 10,288 Token。两者均原样继承完整消息，不把修改后的新提示伪装成原状态。

**状态范围：** 已保存Git tracked/nonignored untracked文件及Agent消息；不是OS、进程、网络、ignored缓存的完整快照。正式分支用同一任务base commit和同一冻结template/build创建独立环境，再恢复同一Checkpoint；云端恢复本轮尚未执行。

## 3. 冻结动作与要回答的问题

### D1：已有HTML修改后，先执行复现还是先检查修改实现？

- **A：执行公开问题相关复现。** 调用`django.utils.html.urlize`，输出`Search for google.com/?q=1&lt! and see.`的转换结果。
- **B：检查已修改实现。** `sed -n '240,310p' django/utils/html.py`。

两者是执行反馈与代码检查的实际行为差异，不把两种工具类型本身当作好坏标签。

### S2：复现脚本NameError后，先修复探针还是先看交集实现？

- **A：修复复现脚本的变量绑定。** 在其已有导入中加入`symbols`，定义`n = symbols("n", integer=True)`；不提供任务修复答案。
- **B：检查目标实现。** `sed -n '240,310p' sympy/sets/handlers/intersection.py`。

候选来自当前公开问题、已保存源码/反馈，不读取Verifier私有补丁来编写动作。命令、Bash封装和可执行SHA均已冻结，嵌入Python代码已做语法检查；本轮没有在真实SWE环境执行候选。

## 4. 固定策略、上下文与预算

模型：`ricdomolm/mini-coder-4b`，revision `c87892d046a62415a349a6b3aa244bb630fb7417`。

- Actor版本：`f1d50c419250ee34b60ef6e2b833952bb83a19cd46ffb0e2c329e19e598fcbfc`，update_index=1，served name `tc-B-2-checkpoint`。
- 语义Adapter hash：`10c116417402157f630736d177a3d94cbf168e6f3ad5f1cf344b06cba2a400c2`。
- 归档LoRA文件字节SHA：`d4740c3250c32682149475e29c070e0318fb886f313f4b37a93d3466b675e75e`。**文件hash与语义权重hash不是同一种摘要。**
- 当前实际流式读取并核验`gpu-B-evidence.tar.gz`内选中的B-2 manifest、LoRA、adapter config三项；完整归档SHA引用既有OFFLINE_ANALYSIS审计，没有冒充本轮重算全部归档或加载权重。
- 底座权重路径沿用GPU上的`/workspace/models/mini-coder-4b-c87892d`；本轮未联系停机资源，因此盘上底座当前是否仍在，需要开机后确认。

每条受控续跑统一分配：**12个逻辑决策槽=1个强制首动作+最多11个后续模型查询；最多12次工具调用；900秒执行墙钟；每工具最多60秒；65,536 Context、4,096 Output**。采样`.7/.8/top_k=20`。

这是新的、显式更小的受控后续预算，不修改源实验的60调用/3600秒记录：D1原剩余40调用，S2原剩余43调用；同一状态的A/B及各重复全部获得相同12槽额度。预算开始于首动作之前，首动作消耗一个逻辑槽和实际工具/时间，**不伪造模型调用、Token或logprob**。

原采样turn偏移20/17保留；同状态同repeat的A/B使用相同新suffix Seed，两个repeat独立。相同Seed不保证有状态LLM/工具轨迹逐位相同，不宣称完整公共同随机数认证。

Test-in-Loop关闭，没有额外提示、控制Profile或训练更新。来源解析/观察模板直接从Checkpoint继承，不重建根提示或替换协议。总8条队列最多**88次模型生成请求机会**；tokenize请求不是额外Rollout。

## 5. 工程复用与实际本地验收

沿用S0的冻结动作身份、Checkpoint加载/闭合边界、fresh clone/ARE restore、独占写入和真实首动作注入方法；沿用`CheckpointAgent.restore_state/resume`，以及`AliyunBash.restore/snapshot/export_patch`、原`RecordedModel`和`independent_verify`。

旧S0已完成16条DeepSeek/Pro受控续跑，但不能直接当作4B/Verified入口。本轮薄适配只有：

- S0闭合边界兼容原生消息的`tool_calls:null`，不改变旧tool-call行为。
- 将同一个冻结可执行动作封装成4B原生Bash文本，避免插入不存在的模型生成或错误tool-call上下文。
- 绑定新运行目录/日志、固定采样turn、统一剩余预算，原始执行器负责工具和超时。
- 通过现成`TC_EXISTING_TEMPLATES_ONLY`和template admission校验，禁止自动建新模板；失效/漂移则停止该次执行，不重建环境。
- 每个冻结attempt有独占admission；中断/重复不自动重放，也不能换输出目录悄悄重复同一queue ID。

**本地验收结果（local-v2）：**

| 验收项目 | 实测 |
|---|---:|
| 同一真实fixture Checkpoint独立恢复分支 | 4 |
| 初始仓库snapshot种数 / 原消息前缀种数 | 1 / 1 |
| 指定首动作真实Shell执行 | 4 |
| 首动作增加的模型调用 | 0 |
| 同一个确定性Actor后续查询 | 每分支2次，共8次模拟query；真实模型API为0 |
| 独立干净仓库patch replay与unittest有效评分 | 4/4 |
| 状态隔离、原源文件不受子分支改动 | 通过 |
| 重复注入拒绝 | 通过 |

fixture人工设定A为加法修复、B为乘法，两次评分分别[1,1]/[0,0]，只用于证明链路和统计结构。**这些不是4B结果，不能进入正式Critic监督。** 独立测试不在Actor工作区、不回填模型上下文。

4项定向测试通过，包括原生边界、首动作身份、未评分/单样本统计及原记录模型适配器turn/日志/请求格式；最后一项HTTP全部被stub替代，不产生模型调用。43项冻结输入hash与整份plan hash校验通过。未做全仓库审计或新校准。

## 6. 基于已有实测的费用估算

`frozen-v2/cost-estimate.json`保留来源、公式和排除项。取两个原源轨迹从该决策开始的11次查询窗口，不采用模型预算额度冒充费用：

| 历史代理量 | D1 Django | S2 SymPy |
|---|---:|---:|
| 11次请求延迟之和 | 319.511秒 | 56.989秒 |
| 请求窗口墙钟 | 336.023秒 | 74.378秒 |
| 原setup代理 | 6.850秒 | 5.697秒 |
| 原独立Verifier生命周期 | 396.970秒 | 28.220秒 |
| 顺序运行、GPU等待评分的每条服务时间代理 | 739.844秒 | 108.295秒 |

参考旧GPU报价3.8 CNY/h、Sandbox估算费率0.36 CNY/h，考虑GPU在同步评分期间仍开机、再加原20.642秒服务启动：

- **一次D1续跑+评分约0.855 CNY，一次S2约0.125 CNY**，未摊启动/新增恢复开销。
- 默认8条（每状态4条）GPU参考 **3.603 CNY**，Sandbox参考 **0.339 CNY**，合计 **约3.94 CNY**。
- 这是历史窗口代理，不是报价、账单或总费用上限；原数据存在并发等待，强制动作也会改变后续长度。新恢复/证明快照、排队、磁盘保留、计费粒度等不在该数内。
- 若每条都耗尽900秒Actor与1200秒官方测试，且GPU一直同步等待，仅这两段的8条参考费用就约**19.4 CNY**，还未含恢复/启动等其他费用。不能承诺8条只花4元。

不编造Token API美元价格；本实验是自托管固定4B策略，费用以GPU和环境时间为主。实际新费用本轮为0，未获得新供应商账单。

## 7. 可以运行到哪一步、还缺什么授权

**免费准备及本地执行链路已完成；真实4B/Verified云分支尚未运行。** 付费命令已存在，不需要再写Sandbox、Restore或调度控制器。下一次需要用户手动开启/提供：

1. 现有合适GPU资源及SSH/模型端点；恢复并核对固定底座与B-2 LoRA，在原vLLM环境按冻结`server-command.json`启动服务。模块不申请、购买或启动GPU。
2. 一份确认为该模型服务的identity/启动收据、可用的本地端口转发。单靠服务名不认证权重，开机后还须核对冻结文件SHA。
3. 授权8次新执行Sandbox及8次独立评分Sandbox，并确认原有两个template/build仍可用、外部凭据可用。模板失效时另行处理，本入口不会自动重建。
4. 确认新GPU报价/计费粒度以及GPU等待评分期间的计费；完成后由资源所有者关闭模型服务/GPU，脚本只清理本次Sandbox，不自动管理GPU寿命。

源码和配置可直接进入授权后的逐attempt采样，但不能把“本地接口通过”表述成云端已复测。旧全局采集/训练控制器不会被本入口自动启动。

## 8. 为Critic保留什么

实际结果将保存同状态ID/Checkpoint指纹、完整原上下文、首动作及实执行证据、固定策略、Seed、预算、后续轨迹、独立评分、费用字段。`report`按状态/动作汇总有效样本数、回报数组、均值Q、样本方差及B−A；未评分仍null，n=1方差不可计算，n=2也不宣称稳定因果效果。

SymPy与Django分别分配Critic train/validation，按任务/仓库保持分离，同状态两动作及重复不拆散；只有两个开发任务，不足以验证泛化。导出复用现有`training.data.visible(...,'first_action')`，输入不含后续反馈或终局结果。

当前`pending-export/critic-first-action.jsonl`为**0行**，`pending-statistics.json`中所有Q/差值为null。不存在用历史终局或合成fixture补出的新真实标签。若正式结果全平局，也照实报告，不为制造正负标签自动追加采样。
