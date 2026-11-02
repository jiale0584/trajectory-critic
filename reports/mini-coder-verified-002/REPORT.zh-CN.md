# mini-coder-4B / SWE-bench Verified 64K 校准 002

- 状态：`stopped_with_exception`；冻结 12 任务 / 6 仓库，每任务一次 Rollout，训练步数 0。
- 模型：`ricdomolm/mini-coder-4b`，Revision `c87892d046a62415a349a6b3aa244bb630fb7417`，BF16，65,536 上下文 / 4,096 最大生成。
- 48GB 已有实例 `gpu-instance-38e4d58d`；四个本地 amd64 Docker Sandbox，经 SSH 私有转发共享 vLLM。
- 成功 2；有效评分 4/12；正式成功率：未完成，不能报告正式成功率。未评分任务不是模型失败。
- 成功修复族 1；族内成功/失败混合 0；上下文耗尽 0。
- 生成 Token 18,768；生成窗口聚合吞吐 88.40440442792196 Token/s（包含排队与工具间隔）。
- 显存采样峰值 44346.0 MiB；KV Cache Token 容量观测 [252736, 252736, 252736]。
- 新 GPU 估算 ¥2.8447，迁移无卡 CPU ¥0.0541；云 Sandbox / 新盘 / 模型 API 新费用均 0。
- 旧 GPU 窗口估算 ¥5.4228，旧 Sandbox 预留上界 ¥4.32，用户此前报告 Sol 约 ¥20/日。含 ¥100 中转/未观测费用准备金的累计记账 ¥112.64/¥200；当前中转账单不可从本地程序取得，未冒充实付金额。
- 正奖励信号：True。每任务仅一条轨迹，同任务混合回报组为 0；不据此声称 GiGPO 局部优势覆盖或已具备正式训练准入。
- 平台关机确认：True；旧四任务完全独立，未计入分母。

## 按修复族

| 修复族 | 成功 | 失败 | 未评分 |
|---|---:|---:|---:|
| api_contract_and_metadata | 0 | 2 | 0 |
| boundary_and_degenerate_inputs | 0 | 0 | 2 |
| expression_and_report_parsing | 0 | 0 | 2 |
| http_encoding_and_headers | 0 | 0 | 2 |
| numerical_and_coordinate_semantics | 0 | 0 | 2 |
| symbolic_semantics | 2 | 0 | 0 |

## 可复现证据

- `freeze.json`、`task-families.json`：采样前冻结的任务/参数；完整私测输入仅存在 Git 外 `runs/mini-coder-verified-002/`。
- `migration-verification.json`：原权重、Tokenizer、Chat Template 的逐文件 SHA256；未从 Hugging Face 重下权重。
- `gpu-acceptance.json`：真实 61,440 输入 + 4,096 输出，以及四个独立 Sandbox/模型请求重叠；若此文件缺失则验收未通过。
- `gpu-export-verification.json`、`shutdown-confirmation.json`、`local-evidence-verification.json`：回传、关机和全量载荷校验。
- 原始请求/响应、Token/logprob、Bash/反馈、逐工具 Checkpoint、终局 Patch、独立官方 Verifier 和 Reward 均在本地证据包中。
- `results.json` 为完整机器结果，含未完成项和异常；没有自动补 Seed、换任务或启动后续训练。

## 停止原因

RuntimeError: run exited 1; full diagnostic retained outside context
