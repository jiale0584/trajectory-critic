# mini-coder-4B 64K Verified 校准 002

## 固定协议

- `ricdomolm/mini-coder-4b`，Revision `c87892d046a62415a349a6b3aa244bb630fb7417`，原始 BF16 权重 / Tokenizer / Chat Template。
- vLLM `0.11.0` / PyTorch `2.8.0+cu128` / Transformers `4.56.1`；`max_model_len=65536`，每次最多 4096 新 Token，temperature `.7` / top-p `.8` / top-k `20`。
- 4 个 Agent Worker，各自独立 Docker Sandbox，通过仅监听本机的 SSH 转发调用一个 GPU 服务。48GB 显存允许排队，不要求 4 份完整 64K KV Cache 常驻。
- 每任务最多 60 次模型请求、60 次 Bash 调用，单 Rollout 3600 秒；工具默认 60 秒。四个 Worker 独立运行；官方私测一次运行一个，避免超过现有 8GB Docker VM 内存。
- mini-SWE-agent `2.4.6` 原生 `DefaultAgent` / `LitellmTextbasedModel` / `DockerEnvironment`；原生 `swebench_backticks.yaml` 将 `mswea_bash_command` fence 替换为模型已有轨迹使用的 `bash`，保留其余任务提示和解析逻辑。只新增证据和预算钩子。
- SWE-bench `3.0.15` 官方 `make_test_spec`、测试脚本、`get_eval_report`。私测在与 Actor 分离的 pristine 容器中执行，不向 Actor 暴露 `test_patch` 或参考 Patch。
- 12 个任务由 6 个预登记仓库各选 2 个：按 `sha256("tc-verified-002:" + instance_id)` 排序取前两名。完整冻结和数据 SHA 见 `reports/mini-coder-verified-002/freeze.json`。不根据结果换任务，不补 Seed。
- 每任务一条轨迹，统计跨任务/修复族成功与混合回报；不能声称同任务或同状态已有混合回报组。旧四任务不进入本轮分母。训练 step 恒为 0。

## 已有资源与磁盘

目标为已有 `gpu-instance-38e4d58d`，`cn-sh2-03`，平台 `4090_48G`；实测 NVIDIA GeForce RTX 4090 / 49,140 MiB，驱动 `610.57.04`。20 vCPU / 90GB 内存 / 50GB 系统盘，官方按量报价 ¥3.80/小时、当前系统盘 ¥0/小时。

旧实例 `gpu-instance-f7cfb46e` 仅无卡模式迁移（2 CPU / 4GB / 0 GPU，¥.15/小时）。复用约 8.06GB 已验证模型文件；不复制整个旧盘、旧 7B 模型、旧 venv、HF 缓存和 rejected partial 文件。Mac 中旧实验两个原始归档、2059/34 个载荷成员和完成记录已重核 SHA256。

源文件身份见 `migration-source-manifest.json`；目标逐文件 SHA 相等后写 `migration-verification.json`，再停止旧实例的无卡模式。直连 SSH 传输只在该会话转发现有本地 SSH agent，不复制私钥。所有平台 API 密钥来自仓库外 `~/secrets.env`，平台完整 Describe 记录不得落入报告。

目标部署前实测约 50.6GB 可用；权重约 8.06GB、独立推理环境约 11GB、证据预留至少 5GB，可在 50GB 系统盘内完成。实例镜像在现有本地 Docker 中按任务拉取、评分后清理该任务标签，保留共享/活跃层；不执行全局 prune。无购卡、建机、扩容或数据盘购买。

## 有限验收与自动关闭

`training/verified_vllm.py` 只尝试以下三项，全部保持 BF16 / 65,536：

| 顺序 | 活跃序列上限 | 显存利用率 | 批次 Token |
|---|---:|---:|---:|
| 1 | 4 | .90 | 4096 |
| 2 | 1 | .90 | 2048 |
| 3 | 1 | .95 | 1024 |

最小真实 GPU 验收先执行 **61,440 prompt + 4,096 completion = 65,536 Token** 的边界生成，保存完整请求、响应、usage、服务初始化日志和每秒显存/利用率/功率采样；随后在四个不同 Verified 容器中同时运行原生 Agent 的合成 Bash 验收，验证四个请求真实重叠。合成验收不计 Verified Rollout。

第一次脚本额外要求合成任务在 4 步内 `Submitted`，实际为 3 Submitted / 1 LimitsExceeded，但四个 Worker 均成功写入各自 Bash 标记，四请求峰值重叠已真实出现。这项额外模型完成门槛不属于硬件/并发验收，已移除；只用原始请求、工具结果和 Docker create events 重新生成技术验收证明，**新增合成生成 0**。原异常路径的回传、关机、报告和原始包全部保留在 `history/acceptance-gate-001/`，冻结 12 任务未受影响；目标 48GB 实例恢复推理服务后直接执行正式冻结队列。

第一次恢复服务时，平台在开机阶段关闭了一次新的 SSH 只读连接；后台按异常路径保留了 `history/transport-002/` 并关机，该次尚无正式模型请求。就绪检查现改为已有私有 HTTP 隧道；明确标注只读的 SSH 查询最多三次有限重试，模型生成和可能有副作用的远端代码不重试。后续只允许本次已记录的最后一次目标实例恢复；再有系统异常即保留证据并停止，不自动反复开机。费用按所有已确认开关机窗口累计。

通过才写 `gpu-acceptance.json` 并启动冻结 12 任务。不得缩短上下文、改精度或换 GPU。初始化、迁移和四镜像就绪有有限截止；系统异常停止领取任务，不重试不确定的付费生成。上下文不足完整容纳历史和 4096 预留时显式 `ContextExhausted`，不裁历史。

后台 `training/verified_session.py` 自动按验收→校准→回传 GPU 原始证据→逐文件 SHA/gzip 校验→平台关机→本地汇总/打包执行。异常也会关机；若网络导致回传失败，保留远端原盘，明确记录缺失证据并停止计算。另有独立 **8 小时、仅 Stop、永不 Start** 的守护，GPU 窗口上界 ¥30.40。

单任务全请求/响应、原 prompt Token ID、生成 Token/logprob（vLLM 返回时）、动作、反馈、逐工具文件差分/新增文件归档和完整消息 Checkpoint 均在 `runs/mini-coder-verified-002/tasks/`。终局 Patch 在预算或上下文退出时也会评分；环境/传输异常保留 null，不伪写成失败 Reward。

## 运行和查看

首次冻结操作已执行，**不能再次 freeze 或重新启动本轮任务目录**。

```bash
# 默认仅查看简短状态，不把完整日志送入模型上下文。
python3 -m json.tool reports/mini-coder-verified-002/progress-summary.json
python3 -m json.tool reports/mini-coder-verified-002/rollout-progress.json

# 已有 SDK helper 环境执行后台 session；仅在本轮从未启动时使用。
/Users/Apple/gpu-autostart/.venv/bin/python -u -B -m training.verified_session
```

推理部署入口是 `training/verified_gpu_setup.py`；本地和 GPU 依赖分别固定于 `requirements-verified-local.txt` / `requirements-verified-gpu.txt`，最终完整依赖清单收于证据。SSH/platform 薄适配复用已有 `~/gpu-autostart/gpu_watch.py` 的 `OfficialAPI`，可用 `TC_GPU_HELPER_ROOT` / `TC_SECRETS_FILE` 指定仓库外路径。

最终阅读 `reports/mini-coder-verified-002/REPORT.zh-CN.md`、`results.json`、`local-evidence-verification.json` 和 `shutdown-confirmation.json`。这些文件存在且校验通过前不能宣称实验已完成。完成或异常会发本地通知，不需要 Coding Agent 常驻轮询。后续训练必须另行授权。

## 预算口径

全程累计上限 ¥200；本轮 GPU 按官方价与开关机窗口估计、无卡迁移单列。保留上一 mini-coder GPU 窗口费用、旧 Sandbox 预留上界，并为中转/未观测费用保留 ¥100。用户此前报告约 ¥20/日的 Sol 消耗单列，不当作供应商结算账单。本地无法获取当前中转实付账单，报告必须保留该项 unknown，不能将准备金写成实付。

状态日志包含 GPU 窗口累计估算；原生 Actor 推理在已有 GPU 上执行，不经 Sol 或其他付费模型 API。无正式 RL、无自动后续训练。
