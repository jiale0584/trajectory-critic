# mini-coder-4B Agentic RL 004 连续执行

## 已授权的可选双48GB执行

- 原实例：`gpu-instance-38e4d58d`；新增B实例：`gpu-instance-3be9e824`。
- 两台均为单卡`4090_48G`、20 CPU、90GB主存、50GB系统盘、Postpay，当前报价各¥3.8/小时。
- 第二台仅调用一次Create API，创建权限及本次配额已由真实分配确认。初次运行6秒后即Stopped；不会在机制验收等待期间空转。
- 复制原实例已保存的vLLM环境、固定4B模型和**原始common Checkpoint**，不重新从HF下载模型，不复制M-1/M-2权重作为B初始化。
- 机制验收仍由原控制器优先完成。只读watcher仅在“机制通过、第二台运行时/权重验证完成、原GPU自然Stopped、正式采样尚未开始”时交接同一session锁。
- A/CISPO使用原卡，B/CISPO+GiGPO使用新卡；每臂4 Worker、相同任务与Seed、独立Checkpoint和停止租约。两臂只按有效更新次数共同决定是否扩展到第5/6轮，不能单臂扩大预算。
- 若单卡正式训练先开始，或者B启动在任何B采样前失败，则保留原单卡流程，不重做已完成实验。
- 仅在双卡已经激活且旧所有者退出时，用以下入口恢复；它复用原训练函数和已保存结果，不是新RL框架：

```sh
.venv-verified/bin/python -B -m training.agentic_rl_parallel A+B
```

主资源锁：`session.lock`；B资源锁：`gpu-B.lock`；推理端口分别18004/18005。B运行元数据位于`reports/mini-coder-agentic-rl-004/gpu-B/`，科学结果保持原A/B命名并统一归档。
创建前余额为¥56.20，双卡同时运行约¥7.6/小时，仅覆盖约7.4小时GPU使用；长程实验可能需要充值。该余额不是全实验预算或费用准备金。

## M-1恢复精度修复

首批8条轨迹/304决策/46,045动作Token保持原SHA不变。首次真实更新已保存，但PEFT在BF16主干上可能先把FP32 LoRA复制到BF16，再提升精度，导致重载SHA失败。
现按Checkpoint原始dtype在复制前恢复适配器类型，并重新加载原始张量；保留原版本/参数/Optimizer SHA校验，未放宽精度要求。
该问题先在CPU BF16主干回归中复现，再完成修复。原4B M-1随后直接恢复已提交Checkpoint：LoRA变化L2约0.04038、重载Logprob误差0、Optimizer没有重复执行。

## 冻结协议

- `reports/mini-coder-agentic-rl-004/protocol.json`：32个训练任务、12个仓库隔离评估任务；此前12个校准任务显式标记。
- 正式A/B各128条新Rollout，4个On-policy批次；各组独立从同一common LoRA/Optimizer/RNG Checkpoint出发。
- 执行补充协议在任何新Rollout前落盘；若四轮后任一臂不足两次有效更新，两臂共同扩展，最多384条正式新Rollout。
- 机制验收采用定向SymPy任务的新鲜轨迹；其权重不进入正式A/B的初始权重，其成绩不计独立评估。

## 连续流程

### 用户授权的执行顺序调整（原研究协议不变）

环境准备保留原后台进程和队列；唯一持有session.lock的控制器先用两个已准入SymPy环境进行机制验收。
验收权重仍不进入正式A/B初始模型。机制通过后，若正式环境尚未就绪，GPU停机等待；就绪后从common独立启动A/B。
Mac与GPU断网时，远端Stop-only租约在最后一次续期后10分钟触发官方Stop API；不传私钥，不赋予Start能力。
Trainer采用按阶段键去重的远端脱离SSH执行，模型、Optimizer、RNG和阶段完成收据保留在原持久盘。
若控制器因断网退出，恢复联网后执行下列命令接续；已完成Rollout、训练边界、评估均复用，不重新采集。

```sh
.venv-verified/bin/python -B -m training.agentic_rl_session --resume-controller
```

旧控制器启动记录及源码快照保留在history/与execution-source*中；原准备进程不重启。

1. GPU关闭时复用原镜像、模板、Checkpoint与官方评分控制，准备新增任务；单任务异常留痕、缓存成功结果。
   官方镜像若自带非忽略的未跟踪构建产物，先归档并下载校验，再在一次性Sandbox中清理；任何已跟踪源文件改动仍拒绝。
2. 准备完成后只启动/接管`gpu-instance-38e4d58d`。Running直接接管；226604等错误复用外部工具的退避策略和持久化下一检查时间，不创建实例。
3. 唯一GPU按vLLM→彻底释放CUDA进程→Trainer→Checkpoint恢复验证→vLLM交替运行。
4. 机制组至少2次有限、非零梯度与非零LoRA变化的真实更新，并以更新后策略再次取得官方评分；达到门槛后自动进入正式训练。
5. 每臂每批新策略采样、官方评分、优势计算、一次Token归一化CISPO更新、保存/恢复、推理加载、独立评估。
6. 保存完整Checkpoint与原始GPU包、SHA256/gzip校验，停止GPU及自动开机监控，再生成中文报告与用户授权的Git提交。

## 概率与状态

- 推理保持BF16、65536 Context、4096 Output、Temperature=.7、Top-p=.8、Top-k=20。
- 使用vLLM 0.11.0的`--logprobs-mode processed_logprobs`直接记录实际采样概率，避免把默认raw model logprob误当截断采样行为概率。
- 训练采用相同的温度、Top-k阈值与升序Top-p质量删除规则；支持集选择stop-gradient，保留归一化Logprob的梯度。
- 原始Token ID、完整Prefix、动作Mask、行为版本和Reward证据绑定。历史全支持采样schema兼容；截断采样必须显式声明语义。
- GiGPO复用原`group_scope`，gamma=1、F_norm=1、omega=1；环境键为经校验Checkpoint的仓库投影。另报告可见消息/预算等价组，完整OS/进程状态认证为0。仓库哈希相同不等于完整Agent状态相同。
- 不训练Critic；候选Continuation必须在未来选定单个精确上下文/预算后验证恢复与运行时，再开展真正同状态不同动作对照。

## 真实进度

### 保留正在运行Base的人工双卡交接

用户明确要求本轮只采用两张独立48GB卡，不回退单卡串行。入口复用原实验函数与已有parallel适配，不引入新的Rollout/Trainer：

```sh
.venv-verified/bin/python -B -m training.agentic_rl_manual_parallel launch-handoff
.venv-verified/bin/python -B -m training.agentic_rl_manual_parallel B-ssh --ssh-command 'ssh -p PORT root@HOST'
.venv-verified/bin/python -B -m training.agentic_rl_manual_parallel launch-B
```

- 当前Base进程在全部Worker及清理结束、完整可解析evaluation-Base.json落盘前不接收任何暂停/终止信号。之后只交接本地调度所有权，保留Base摘要与逐条结果/生成记录SHA；新A进程不重跑Base、不重训M。
- 原session.lock只用于A；gpu-B.lock只用于B。A仅运行arms=('A',)，B仅运行arms=('B',)，端口18004/18005独立。A阶段1–4不依赖GPU2就绪；原冻结的第5/6轮联合扩展判定不变。
- GPU2原有不完整文件保留。新环境独立安装固定torch2.8.0/vLLM0.11.0/Transformers4.56.1/PEFT0.17.1/Accelerate1.10.1；固定revision模型通过12路16MiB HTTP Range独立下载，逐段验证Content-Range、保留断点，最后核对完整文件SHA；不复制多GB环境/模型经过Mac，也不再尝试跨实例SSH。实测单流会停滞、Xet无有效进展后，已只替换GPU2下载任务，未重装已验证环境。
- 只有原始common、common-identity、actor-config经约57MB压缩包中转Mac。传输按字节偏移续传且核对归档SHA；B启动前校验common所有payload（含Optimizer/RNG）、update_index=0、actor_version与原始common一致，绝不使用M/A权重初始化B。
- Base、A、B沿用冻结任务、配对Seed、每臂4Worker、训练/Token预算和独立评估。A/B完成收据与两份GPU归档验证全部具备后自动合并结果。两卡均无自动Start/Stop，完成或阻塞时通知用户关对应实例。

### 控制台人工资源管理（2026-10-30）

- Mac系统及Python环境代理均指向127.0.0.1:19429；项目仅将api.compshare.cn加入NO_PROXY/no_proxy，其他程序和域名的代理保持原状。直连TLS及真实鉴权Describe已验证成功；SDK原超时30秒，不是短超时问题。
- 最新自动启动失败是平台8433 Service error，旧控制器已经退出，不重复提交其start_intent。手动入口仍使用原session.lock和原控制器：

```sh
.venv-verified/bin/python -B -m training.agentic_rl_session --resume-controller --manual-gpu
```

- resource-control.json明确原实例由用户在控制台开关机，禁止本控制器自动Start/Stop；第二张实例不参与。控制器等待48小时内提供最新SSH命令，等待期间不调用管理API，也不创建另一个GPU所有者。
- 用户启动原实例后，将控制台提供的命令通过同一入口登记（仅接受ssh -p PORT root@HOST，不含密码）：

```sh
.venv-verified/bin/python -B -m training.agentic_rl_session --manual-ssh-command 'ssh -p PORT root@HOST'
```

- 该操作只登记0600权限的待验证连接参数，已经运行的同一控制器会自动验证SSH，然后禁用远端旧租约、终止旧lease-guard，再进入原正式A/B流程。正常远端操作完全走SSH，不依赖Describe。M不重训，A/B仍独立从common开始。
- 人工模式不承诺API自动关机：完成或阻塞后保留原持久盘数据、训练状态与证据，写manual-shutdown-required.json、更新session-status，并发送Mac通知。用户必须在控制台停止原实例，不能删除实例或磁盘。自动48小时停机进程不在人工模式启动。

2026-10-30 恢复核查：M 已完成24条有效评分（19成功），M-1/M-2各1次有效更新；M-2参数变化L2=0.0296774871、重载Logprob误差=0、Optimizer State SHA完全一致。机制验收已落盘，不再次采集M-2或执行其Optimizer。

管理API的Describe仅对NETWORK有限重试3次（2/4秒退避），Start/Stop不套用重放。成功SSH参数以0600文件缓存，600秒有效；正常SSH续期不依赖每次管理API调用。SSH传输、管理API、已确认非Running、远端阶段退出分别处理。远端按批次Trainer锁覆盖普通训练及精确恢复，运行中的原阶段优先接管；推理启动也按已有PID/策略身份去重。保留10分钟远端停机租约、48小时Stop-only保护、单一session锁和原始完整Checkpoint。归档下载保留已有字节并有限断点续传。

正式前按已有收据核查准入，不再循环重跑全部环境。仅针对真实日志证实的环境缺陷执行有限对照修复，所有旧对照目录保留在preparation-history；不改变冻结任务、Seed、Token预算或独立评估分母。

```sh
.venv-verified/bin/python -B -m training.agentic_rl_report status
```

`reports/mini-coder-agentic-rl-004/live-status.json`记录已评分Rollout、实际Optimizer Step、Token数和训练GPU秒，不以PID存在充当进度。
`runs/mini-coder-agentic-rl-004/gpu-logs/`在每次真实Backward后追加动作/上下文Token、显存、时间与行为版本。

## 数值与资源边界

- LoRA r16/alpha32/dropout0；BF16、梯度检查点、逐决策微批累积；CISPO clip的IS权重stop-gradient。
- 训练保留完整决策Prefix，最大65536。没有历史截断或工具反馈错位；实际Token覆盖率和最大序列长度逐批报告。
- 复用数值过滤：不可导/非finite/概率差异Token隔离；异常比例达到20%时保留证据并暂停，不制造通过。
- 2次有效更新是工程准入，独立成功率与配对差异才是策略研究指标。局部优势为0如实记录。
- 外部自动启动服务禁用；实验自己的资源获取只在准备完成后运行，Stop-only独立保护最长48小时，无自动重启路径。
- 预计新资源为GPU12–36小时（¥45.6–136.8）和Sandbox约¥15–45，合计¥60.6–181.8；均为规划估计，账单与吞吐以实测为准，历史风险准备金不计作实付费用。

## 当前工程验收的限制

CPU测试证明CISPO梯度、Mask、采样概率规则和A/B策略独立调度；不算4B GPU训练通过。
历史7B归档的一个数值回归依赖已冷存文件，本轮不恢复该归档，也不把缺失Fixture写成算法通过。
只有`mechanism-acceptance.json`及正式多轮更新/独立评分证据完成后，才可声明本轮研究完成。
