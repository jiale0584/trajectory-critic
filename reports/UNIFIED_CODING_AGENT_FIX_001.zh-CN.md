# 统一 Coding Agent 生成与 Restore 数据修复 001

基线提交：`d1ff064`。目标分支：`research/failure-aware-sft-v2`。本次只依据本地原始生成证据修改 Bridge 与统一记录导出；没有改写 `runs/unified-coding-agent-002/` 下的历史轨迹、ledger、Checkpoint 或旧 `.rl.json`。

## 根因

原始依据保存在 `reports/unified-coding-agent-002/generation-anomaly-forensics.json`，来源 generation ledger SHA256 `6b9e982d...65e4c`、inference ledger SHA256 `03a15257...faacc`。

1. **六次一 Token 输出是模型实际生成的 EOS。** 六条 generation record 全部为 Token ID `151645`、原始 decode `<|im_end|>`，对应推理记录为 `finish_reason=stop`、completion token=1。不是 `<|im_start|>`，没有 raw output 被服务/HTTP 层截断；选中 Token 的真实 decoding score 也已保存。EOS 集合为 `[151645, 151643]`。模型在强制工具前缀尚未闭合时仍能合法选择 EOS，这是工具协议终止约束缺失。
2. **不是 `max_new_tokens` 耗尽。** 请求预算 1024；真实生成是被选中的 EOS 而非预算上限。checkpoint 暴露的 `generation_config.max_length=20` 容易误判；Transformers 收到每次请求的 `max_new_tokens` 后按该预算生成。本修复仍明确设置有效 `max_length=input_tokens+max_new_tokens`，消除默认短上限的歧义，但它不是这六个 EOS 的证据根因。
3. **四次 `ls -la /app` 都是实际模型输出，不是 response cache。** 四个响应的 request SHA 各不相同，response ID 和 tool-call ID 不同，输出均为合法 native JSON；服务在 `record_generation=true` 时绕过 response cache。`--align-tool-example` 将任务里的伪动作教学句改写为原生 `<tool_call>`，其命令为 `ls -la`；同一任务文本又提供 `/app` 路径。两者给了模型照抄命令的明显提示。后续格式错误反馈保留同一任务上下文，greedy 策略再次选择该动作。这是 prompt 诱导下的真实模型行为，不是执行桥伪造或重复响应缓存。
4. `temperature=0` 时重复 request 历史会得到相同 greedy 输出；其中 Restore 与 root 有同一个 request SHA，表示恢复到相同消息状态后的确定性再生成，不代表服务端缓存。旧服务日志另有两个服务启动部署遗漏的 import 异常，但发生在 `server-ready` 前、没有接收模型请求，不是本次短输出原因。

## 生成修复

[recovery_sft_serve.py](../training/recovery_sft_serve.py) 复用既有 `parse_required_call()`：在 native Bash JSON 未通过现有 parser 前，用 Hugging Face `LogitsProcessor` 将 tokenizer 配置中的 EOS IDs 置为 `-inf`；完整调用仍由相同 parser 对应的 stopping criteria 停止。没有自动补命令、清洗或重写模型输出。原生成 ID、实际 processor 后 score 和 tool-call 映射仍逐 token 记录；generation metadata 声明 `protocol_constraints` 及条件 decoding 分布，约束采样不冒充 full-support sampling。行为 delta logprob 与 decoding logprob 仍分开。

统一入口应传 `--preserve-prompt-examples`。它可与历史兼容选项 `--align-tool-example` 同时存在，但在该 opt-in 下不会改写 user/task 正文；旧 SFT/legacy 默认仍保留历史行为。推理 ledger 现在记录实际是否重写示例、EOS IDs、最大新 Token 与有效总长度、终止原因。

由于旧 GPU 验收原始证据离线可查，但本次无法以离线测试证明新 logits processor 的真实模型效果，按要求尝试唯一现有 GPU 一次：官方状态为 `Stopped`，本地 autostart 未运行；只发一次原实例启动请求，收到 `226604` 资源不足，未高频重试、未新租实例。故本次**没有声称修复后的真实模型 generation 已通过**，也没有训练或启动 Harbor Rollout。

## Restore 导出修复

[unified_rollout.py](../training/unified_rollout.py) 现在：

- 创建 continuation record 时，要求指定 Checkpoint manifest 唯一匹配一份已保存 source rollout，验证 checkpoint payload、task identity、manifest SHA 和精确恢复消息前缀。
- 导出时重新验证 source Checkpoint 所有文件哈希、manifest SHA、source rollout 原轨迹 SHA 和 source rollout record SHA。任何缺失、匹配不唯一、消息前缀/源记录改动或 generation 不一致都拒绝导出。
- 将继承的上下文 generation 标为 `restored_context`，并从原 source rollout 原样继承其 Checkpoint/root identity；只将源 Checkpoint message count 之后的 response 标为 `continuation`，关联来源 manifest SHA、step、API call count、task 与 base commit。新生成 `root_state_identity=null`，不再伪标为 root。
- continuation raw trajectory 中继承的历史生成仍保留供上下文审计，但通过 `generation_origin` 与新增策略决策区分；response ID、raw token trace 和 tool-call ID 映射保持原始值。Greedy/策略兼容 metadata 仍不授权直接用旧 BF16 trainer。

使用历史 `restore-000` 的原记录和 ledger，在临时目录内重新导出，**没有覆盖原 `.rl.json`**：恢复来源 step 6、manifest SHA `5f2cf637...0a6bb` 正确保存；6 个 inherited context generations、1 个新 continuation generation 分离，新的 response `chatcmpl-1793182232930399353` 指向 step 6，root identity 为空。新的本地测试也验证篡改 source rollout 会拒绝导出。

## 验收

- `training.test_unified_rollout`：6 项通过，覆盖 premature EOS masking、完整 JSON 后 eos 解锁、完整 response/tool join、Restore source lineage、root/continuation 分界和 source record 篡改拒绝。
- `py_compile` 对修改的 Python 模块通过；Qwen bridge 和 `unified_rollout` 的 CLI help/import 可用。
- 对历史 ledger 离线重放既有 parser：4 条实际 Bash JSON 全部与 response ID、tool-call ID 及 inference-ledger request hash 对齐；6 条 EOS 的 ID 和 raw token 保持明确。
- 原始实验目录仅读。离线历史 ledger 验证不等价于修复后真实模型 inference；GPU 启动被 `226604` 阻断。

限制仍包括模型可能在没有违规终止时作出重复或低质量但语法有效的 Bash 动作；工程协议只能确保必需的工具调用格式闭合，不能保证修复正确。NF4/BF16 数值策略兼容性仍未验证，且旧 BF16 trainer 明确不兼容；没有执行 SFT、RL、Critic 或新的任务采样。
