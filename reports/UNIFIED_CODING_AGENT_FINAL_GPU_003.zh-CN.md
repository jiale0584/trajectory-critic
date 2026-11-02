# 统一 Coding Agent 最终真实 GPU 验收 003

2026-10-28，分支 `research/failure-aware-sft-v2`，执行基线 `0484c31d1032dbe3820f721fe983fc7cd8b40544`。

**结论：本轮环境执行链路验收通过，模型任务修复失败。** 一条 Root、同任务一次 1-call Restore Continuation 和两次 pristine Regrade 全部完成。EOS 修复生效，8/8 生成是完整合法 Bash 调用，真实文件读取和修改已发生；Restore 的非空文件状态和 generation lineage 一致。Root/Continuation 独立 Reward 均为 0，不将模型的错误修改算作正确修复。所有证据已回 Mac、完成 SHA256 核验，原实例已确认 Stopped，平台计算费实结 **¥0.48**。没有训练、批量采样、重采成功轨迹或工程故障后的模型复测。

## 1. 执行前状态与唯一补充

- HEAD 精确匹配 `0484c31`，tracked worktree 初始干净；原有未跟踪 `.DS_Store`、`COLD_STORAGE.md`、`training/.DS_Store` 保留。
- 已核对 EOS processor、显式长度、`--preserve-prompt-examples`、Restore manifest/source 校验和 ledger 状态关联。按要求没有重跑此前六项回归测试，也没有重新审计项目。
- gpu-autostart launchd 未加载、进程未运行。唯一实例 `gpu-instance-f7cfb46e` 首查已 Running，**启动请求 0 次**。SSH hostname 一致，RTX4090 24564MiB、系统盘可用 **16,723,537,920 bytes ≈15.575GiB**，使用率 69%。没有再次清盘或删除模型/环境/实验数据。
- 本轮唯一推理代码补充是可观测性：原代码只有 processor 后 scores，不能满足用户要求的三种概率区分。启用同一次 HF `generate(output_logits=True)`，以原始 logits 计算选中 Token 的 `raw_model_logprobs`；现有 `output_scores=True` 保留 processor 后 `decoding_model_logprobs`；greedy `behavior_logprobs=0`。没有第二次 teacher-force forward、修改 logits 选择规则、模型动作、工具协议、Parser 或评分器。另记录每步 EOS 是否被屏蔽、原始 logits argmax Token ID。
- 为这项新增观测仅运行一个新测试 `test_raw_and_processed_probabilities_remain_distinct`，通过；未重复原六项。执行源码逐文件 SHA 与回传的实际部署源码匹配，见 `source-sha256.json`。

模型仍为原 `/workspace/models/Qwen2.5-Coder-7B-Instruct`，revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`；原四份 base 文件通过 `verify_base`。原 NF4 double quantization/BF16 compute、Python/torch/CUDA 环境复用，没有加载 Adapter、安装新环境或下载模型。

Bridge 使用 `--base-only --record-generation --history-policy full --preserve-prompt-examples --require-native-bash`，没有启用示例改写。配置 `max_length=32768`、`max_new_tokens=1024`，temperature=0、seed=20261028。

## 2. 固定任务与实际动作

复用上轮唯一冻结 Vuls 任务：
`instance_future-architect__vuls-cc63a0eccfdd318e67c0a6edeffc7bf09b6025c0`。
仓库 base commit：`fd18df1dd4e4360f8932bc4b894bd8b40d654e7c`。

Root 预算 12 calls / 600s Actor / 1200s total；实际 7 calls 主动 Submitted。Continuation 预算仅新增 1 call / 180s Actor / 600s total，实际 1 call Submitted。**总计新增 8 次生成、414 个生成 Token、24,581 个 prompt Token**；inference ledger 的生成耗时合计约 24.433s。Continuation 包含历史上下文，但不重复计算历史 7 次调用。

Root 模型自主产生的动作顺序：

| 步 | 命令摘要 | 实际结果 |
|---|---|---|
| 1 | `ls -la /app` | 仓库真实目录输出，returncode=0 |
| 2 | `cd /app && ls -la cmd` | 子目录输出，returncode=0 |
| 3 | `cd /app/cmd/scanner && ls -la` | Go 文件目录输出，returncode=0 |
| 4 | `cat /app/cmd/scanner/main.go` | 真实源码输出，returncode=0 |
| 5 | `cd /app/cmd/scanner && cat main.go` | 再次读取同一文件，returncode=0 |
| 6 | 模型自行生成完整 `echo '…' > main.go` | 实际写文件，returncode=0，非空 patch 入 Checkpoint |
| 7 | `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` | 原 mini-SWE 识别的提交动作，Submitted |

Continuation 新增动作也是模型自行生成的单独 submit 命令。模型没有重复执行 `ls -la /app`，但两次读取同一文件，且没有遵循 EOL 元数据修复目标；这是模型自主行为，不是工程协议错误。

8 个工具调用中有 **6 个真实仓库 shell 操作、2 个原 Agent 提交动作**。提交反馈的 `returncode=-1` 是既有 Agent sentinel，不能伪称 shell 错误或真实 shell 退出码。所有 tool-call ID 与对应 feedback 一一匹配，实际工具输出 JSON 的 output/returncode 与 executor 的 raw_output/returncode 一致。现有 executor 使用合并输出，不伪造分离 stdout/stderr；本次没有另外触发 shell 错误分支。

**Actor 自己没有运行测试命令**；独立 verifier 确实运行了测试。模型错误地修改 `cmd/scanner/main.go`，最终 patch 把 Go 字符串中的换行转义变成实际换行，且没有修复 Ubuntu EOL 数据。因此记录为模型任务失败，不通过后处理“修好”它的动作或补丁。

## 3. EOS 与生成边界真实证据

| 指标 | 修复前 002 | 修复后 003 |
|---|---:|---:|
| 实际新增模型调用 | 10 | 8 |
| 实际新增生成 Token | 46 | 414 |
| 单 Token `<|im_end|>` | 6 | **0** |
| 有效 native Bash 调用 | 4 | **8** |
| 反复 `ls -la /app` | 4 次 | 1 次 |
| 文件修改/终局 patch | 无 / 0 bytes | 有 / 369 bytes |

- 逐 Token decode 使用原 revision tokenizer，`prompt_token_ids` 与保存的 messages、原始 chat template、工具 schema 和强制 prefix 重新编码完全一致。记录的 suffix Token IDs decode 与 raw generated text 一致。
- 对每次实际生成的每个**生成前** suffix 做原 `parse_required_call` 检查，均尚不完整；最终 suffix 首次通过该 parser，生成立即停止。没有 JSON 已完整后继续延伸，没有调用达到 1024 Token 截断上限；本次最大 322 Token。
- 414 个实际生成 Token 均没有意外 special token。每次生成前 EOS 都被屏蔽，实际从未生成 `<|im_end|>`。原始未处理 logits 在 **3 个解码位置 argmax 本来为 EOS**，而实际模型在约束下继续输出完整 JSON，直接证明修复不只是在没有 EOS 倾向的样本上“看似有效”。
- 完成 JSON 后由 stopping criteria 立即终止，不再调用下一次 logits processor；因此本轮不声称观察到了“闭合后额外生成 EOS”，而是验证了闭合前屏蔽、首次闭合后立即停止的真实边界。已有完整调用分支的代码保留不屏蔽 EOS。
- 每个 native JSON 中的真实 command 与 API response、tool-call ID、mini-SWE action 和执行反馈准确对应；没有为了验收替换或补写动作。

## 4. Checkpoint Restore 与 RL 导出

Root 形成 step 1–7 共 7 个真实 Checkpoint，35 个 manifest payload SHA 均核验。实际恢复使用本轮最后的 **step 7**：

- manifest SHA256：`c352aa2b65673505a145c79e4e51f33a8907bfa1f5457d46ea9d6f78161302bd`；source api_calls=7。
- 新 Sandbox 实际恢复耗时约 **0.060869s**，message prefix 与 source `agent_state.json` 精确相等。
- source staged patch 为空，unstaged patch 非空；其 SHA 与恢复后真实仓库导出的终局补丁完全相同：`1721bcb98dc8ecb367381ec496809e119b5f71be2d267b391b74457cc2574ec6`。这次恢复验证覆盖了真实文件修改，而非仅空仓库状态。
- Continuation 导出保留 `restored_from_checkpoint`、source rollout 路径和 SHA；历史 **7 条 generation 为 `restored_context`**，只将新增 **1 条 generation 标为 `continuation`**。新 response ID `chatcmpl-1793190872272747677`、tool ID `call_1793190872272458763_0` 指向来源 step 7，root_state_identity=null，没有与 Root 新动作混计。
- Token IDs、mask、选中 Token 的原始模型/processor 后 logprob、greedy behavior logprob、seed、base/tokenizer/runtime/量化/prefix/EOS 约束身份均由同一次生成保存，不重新生成或猜测缺失 Token。ledger 的所有 response ID 唯一。
- greedy 行为为 delta policy，选中 Token behavior logprob=0；原始模型与 processor 后概率一般不同，观测到选中 Token logprob 最大差约 **1.445983**，包含原 generation processors 与 EOS 约束的影响。三种概率明确分开；不将受约束概率冒充原始模型概率。
- 保存的是原始 logits / generation scores 计算出的**选中 Token 值**及诊断，不归档整张词表 tensor。

对本轮实际证据的临时副本运行六种负例，均拒绝 RL 导出：manifest SHA 改动、来源 Checkpoint 缺失、source rollout record SHA 改动、原始轨迹改动、错误 tool-call ID、同时缺失 inline generation 和 ledger 数据。原始证据未改动。

**训练限制保持：** `cispo_sampling_eligible=false`、`direct_legacy_trainer_compatible=false`。NF4/BF16 compute 的推理数值路径与旧 BF16/FP32 residual/head trainer 未对齐；本次通过环境和数据溯源验收不表示可以直接进行 CISPO 更新。

## 5. 终局 pristine Regrade

| 执行段 | 终局 patch | Rollout reward | 新 pristine Regrade reward | 评分测试记录 |
|---|---:|---:|---:|---|
| Root | 369 bytes | 0 | 0 | 57 PASSED / 3 FAILED |
| Continuation | 369 bytes（同 SHA） | 0 | 0 | 57 PASSED / 3 FAILED |

两次 Regrade 在新的 pristine Sandbox 应用真实补丁，并正常输出 reward、原始 verifier 日志及结构化测试状态。四份 Harbor job（两段 rollout、两段 regrade）均无基础设施异常。测试计数是 grader 的记录项（含父测试/子测试），不是声称 60 个互相独立测试。评分规则未变，私有评分结果只在 Actor 完成后读取分析。

## 6. 证据、费用与关机

- 原 GPU 模型服务日志、generation/inference ledger、实际部署源码/config 已打包回 Mac，远端归档 SHA 与本地一致，见 `gpu-transfer.json`。源代码哈希匹配本次实际部署。
- 回传遇到 SSH/SCP 连接中断，保留实验结果，改用 SSH 流读取同一归档后校验；这是传输重试，不是模型重跑或第二次 Rollout。服务已停止，SSH/Cloudflare 转发已关闭。
- 最终本地证据包 [`unified-coding-agent-003/execution-evidence.tar.gz`](unified-coding-agent-003/execution-evidence.tar.gz)：**1,724,475 bytes**，SHA256 **`240218e95a6f16f87fec7dee69832ea8571d00458527da67dcaa86aae023d3c1`**。160 个文件、20,990,199 payload bytes，每个成员读回 SHA256 校验通过。含全部 raw、两段记录/RL 导出、Checkpoints、model.patch、四份 Harbor job/独立评分、配置和运行日志。secret 值扫描无匹配。
- generation ledger SHA256：`7ac35cb1612e2fa29e2850ac7b4948f29b8adaf071a63b5f4623871f3ccf055b`。详见 `acceptance-audit.json`、`evidence-manifest.json`。
- 官方 Stop 返回 RetCode=0；**北京时间 2026-10-28 20:37:28** 查询确认实例 **Stopped**。
- 官方启动/停止计费区间：**20:23:47—20:37:14，共 807s（13m27s）**，包括首次接管之前的运行等待和部署/归档时间，不只算模型推理时间。
- 登录态平台已完成订单表确认本次唯一订单 `20261028057486052468008`，实例 ID 与起止区间一致，**实结计算费 ¥0.48**。¥2.15/h 按 807s 估算 ¥0.481958 仅作交叉核对，不替代实结。见 `billing.json`。本次没有取得单独 Sandbox 账单，不把 GPU 订单冒充所有服务总账；Bridge 的 token API cost=0 字段也不冒充免费 GPU。

## 7. 本地检查与停止边界

运行了新增概率区分测试 1 项、受影响文件 `py_compile`、`git diff --check`，以及新的实际证据审计器：

```sh
.venv-prep/bin/python -B -m training.analysis.verify_unified_final \
  --run runs/unified-coding-agent-003 \
  --tokenizer <已有原 revision tokenizer 目录> \
  --output reports/unified-coding-agent-003/acceptance-audit.json
```

审计全部通过，明确 `environment_acceptance_passed=true`、`task_repair_succeeded=false`。没有重复既有六项测试、训练、模型升级、改变评分规则、追加任务或重采模型轨迹。本次验收结束后停止。最终提交为包含本报告的 Git commit，父提交 `0484c31`。
