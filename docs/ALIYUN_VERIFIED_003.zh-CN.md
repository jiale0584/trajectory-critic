# 阿里云 Verified 续跑与多 Seed 003

## 已通过的无 GPU 真实验收

`sympy__sympy-12481` 的官方镜像已进入现有杭州 ACR 仓库；模板 `are-ea93dd92-febe83df-v7` 实际 READY。真实阿里云 Sandbox 独立评分：未修复基线 Reward=0，参考修复 Reward=1，后者 FAIL_TO_PASS 和 PASS_TO_PASS 全通过。真实文件修改、终局 Patch 导出、跨 Sandbox 的仓库及 Agent 消息/反馈 Checkpoint Restore 通过。验收模型调用 0、GPU 启动 0。证据为 `reports/mini-coder-verified-aliyun-003/canary-result.json` 和 `checkpoint-restore-admission.json`。

复用项目一实际工作树中的 `AlibabaE2BEnvironment`、`ReadyAlibabaEnvironment`、Harbor E2B exec/文件传输、`sandbox_lifecycle.create_sandbox_reconciled`、`checkpoint.create_checkpoint` 和 `restore.restore_repository`。项目一原有未提交修改保留；复用源码哈希保存在 provider-audit.json，未修改项目一。新本地 Harbor E2B 执行模块与项目一工具环境的对应模块逐字节一致，见 local-engineering-checks.json。

## 已定位并修正的兼容问题

1. 杭州 Sandbox 到 `registry-1.docker.io:443` 连接超时，非模型、镜像 ABI 或显存错误。失败记录保留，不再重复此网络路径。
2. 现有 ACR 凭证不允许任意新仓库；沿用已有 `swe-bench_pro-v2` 仓库的新唯一 Verified Tag，不覆盖旧标签。由可达的本地网络按项目一 pull/tag/push 流程传输；本地不执行正式任务。
3. 临时 Docker 配置目录无法发现 buildx 插件，使用已有插件绝对路径。已推送镜像只做只读校验，不重复传输。
4. Docker 传输可能重压缩层、改变 manifest media type；核对相同 image config digest（绑定有序的解压 rootfs DiffID），记录压缩层/manifest 是否相同；再以真实官方基线/正对照验收环境等价性。
5. 官方镜像内有额外 `SWE-bench` 包装提交。SymPy 12481 的包装 HEAD 是 `3820ad5dc0271e374022dcb7a886417dbfdcd2ff`；冻结 base 为 `c807dfe7569692cad24f02a08477b70c1679a4dd`。仅在逐条验证 blob ID 相同、差异只有常规文件可执行位后，才将新的 pristine Sandbox 初始化到冻结 base。真实源码 blob 不同则不准入。历史 002 结果保留，但不把其 Git 包装元数据与新组初态称为完整状态一致。
6. SDK 分离 stdout/stderr，而官方脚本 set-x 边界在 stderr、测试结果在 stdout。进程内 `exec 2>&1` 保持原 Docker 合并流顺序；不修改官方脚本、测试补丁或评分规则。旧分离流的错误验收结果是基础设施记录，不是 Actor Reward。

## 冻结与执行

`freeze.json` 及 Git 外 `runs/mini-coder-verified-aliyun-003/frozen-rollouts.json` 冻结原 002 剩余八任务、原始 base/描述/Seed 流；四条已有效评分结果不重跑。

另固定 16 个新 Seed：SymPy 12481 为 2026103001–2026103008，SymPy 23950 为 2026103009–2026103016。各次从独立 pristine Sandbox 和原生初始消息开始，不继承代码或历史；每个任务八条，不因结果补 Seed。历史成功保留为独立描述性证据；这两任务按已知成功选出，不能用于无偏 Verified 成功率。

模型/采样沿用原 002：mini-coder-4b 固定 Revision `c87892d046a62415a349a6b3aa244bb630fb7417`，BF16，65,536 context，4096/action，temperature .7，top-p .8，top-k 20，60 次 Bash，4 Worker。复用原生 mini-SWE 2.4.6 文本 Bash 解析、提示和原始 Token/Logprob 记录器。四个 Worker 共享 CompShare 模型服务，各自使用阿里云 Sandbox；独立 pristine Verifier 使用官方 SWE-bench 3.0.15 脚本和评分器。

`aliyun_canary.py --batch-after-pass` 已启动，单例通过后自动以两个准备 Worker 继续其他九个任务。每任务先校验官方镜像来源与初始 Commit，再做基线 0 / 参考修复 1 的独立评分控制。单任务异常独立留痕，不取消其他任务。只有可实际准入的冻结任务执行 Actor；其他明确未评分、不换题。

`aliyun_session.py` 等待准备完成及 Checkpoint 验收，另做四个同时存活的独立 Sandbox Bash 配额验收，才启动现有 `gpu-instance-38e4d58d` 一次。复用已有权重和 vLLM，不下载模型、不创建 GPU 实例。真实实例重核权重/Tokenizer/Chat Template SHA；保持 64K/BF16，Agent 不串行化。没有自动重启或后续训练入口。

## 预算与后台保护

既有记账含中转/未观测准备金为 ¥112.6416；本阶段 GPU 最多 6 小时（启动前刷新实际报价），Actor/Verifier TTL 预留 ¥21.60、准备 ¥7.20、镜像仓库/其他 ¥15；按原 GPU 报价累计最高预留约 ¥179.24/¥200。按当前报价超出 ¥200 则不启动 GPU。实付未知项不冒充实付，Sandbox 1 CPU/4GiB 按官方 Pro 参考上界 ¥.36/小时估算。

后台保存结构化进度、调用账本及异常；准备期间 GPU 关闭。模型服务启动意图写盘并先建立独立 Stop-only 守护，最长六小时；Mac idle-sleep 保护伴随守护。正常流程提前留十分钟回传/关闭窗口。异常也先清理本实验 Sandbox、停止自有 GPU，保留远端持久盘；不删模型、Checkpoint 或唯一轨迹。代码 Agent 无须 sleep 或持续读取日志。

默认仅查看 `preparation-progress.json`、`session-status.json`、`progress-summary.json`。完整日志留在 Git 外 runs/。所有结束后复用既有逐成员 SHA256/gzip/密钥扫描打包器，结果在 `local-evidence-verification.json`，平台关机证明在 `shutdown-confirmation.json`。校验、关机及源码一致后自动提交中文结果报告；没有 push。

## 局部信用诊断边界

按任务的新八条轨迹计算既有 CISPO 轨迹优势 `R−mean(R)`，历史成功不混入新 batch。分别报告新组混合回报与加历史后的描述性混合；不把后者当新 on-policy 方差。

仓库 Git 差分/非忽略新增文件投影、完整可见消息/预算/策略上下文、包含 RNG 的指纹分层统计。仓库投影相同不等于完整 OS/进程状态相同；重复读命令后消息增长也不是同一 Agent 决策状态。逐状态保留任务/base、真实 checkpoint、来源 Sandbox、动作、原始生成与后续 Reward。GiGPO 的投影经验优势与未认证的严格局部优势明确分开；RTMC 未执行受控分支记为 0，不将自然分化冒充因果监督。

有合格非初态共同决策上下文和不同真实 Bash 分支时，只输出最多两状态的 Continuation 候选与八条配对后缀的未来计划。本轮不执行分支采集，不训练 LoRA/CISPO、SFT、GiGPO、RTMC 或 Critic。下一步建议依实际数据给出，不预设 Q(s,a) 可泛化。
