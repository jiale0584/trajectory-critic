# 项目二统一 Coding Agent 执行接口

## 执行边界

```text
training.unified_rollout
  → adaptive_rollout.runner.run_root_rollout / run_checkpoint_continuation
  → Harbor CheckpointHarborAgent（继承既有 LockedMiniSwe）
  → Sandbox 内既有 mini-SWE-agent CheckpointAgent
  → 现有 bash 工具 / 原始观察 / Checkpoint
  → 终局 model.patch → 新 pristine Sandbox PatchReplay/Regrade
```

Qwen 服务是模型请求边界，不是另一个 Coding Agent。它不执行命令、不维护仓库，
也不运行 READ/EDIT/TEST Parser。项目一负责 Agent 决策循环与工具执行。
项目二只配置现有 runner、导出轨迹，并保留真实解码元数据。

| 实现 | 定位 |
|---|---|
| `actor/multistep.py`、`repo_environment.py`、`pilot_7b.py` | legacy 自有工具/执行循环，历史复现保留 |
| `actor/repo_development_harness.py` | legacy 窄合同评分，不是 Harbor 或 mini-SWE-agent |
| `training/recovery_sft_eval_v2.py` | 已验证的项目一接入配置；新增入口直接复用它 |
| `training/recovery_sft_round2_eval.py` | 冻结 SFT 实验驱动，继续保留其历史结果 |
| `training/recovery_sft_serve.py` | 同一个已验证 Qwen/native bash API bridge，新增 opt-in 元数据记录 |
| `training/unified_rollout.py` | 新实验统一入口与轨迹 envelope，无新 Parser/工具/执行器 |

## 模型服务

原 SFT A/B 默认模式、128-token 工具观察转换和 greedy 行为保留。
新统一执行使用 `--base-only --record-generation --history-policy full`：

```sh
python -u -B -m training.recovery_sft_serve \
  --model-path /workspace/models/Qwen2.5-Coder-7B-Instruct \
  --checkpoint-root <本次配置目录，含 freeze.json> \
  --output-dir <本次模型日志目录> \
  --base-only --record-generation --history-policy full \
   --preserve-prompt-examples --require-native-bash
```

`freeze.json` 包含 `max_length` 和 `evaluation_max_new_tokens`；验证时另保存模型 revision、
task ID 和预算。服务继续使用已有唯一 bash native JSON 前缀，**不填入命令内容**。
`full` 不再对 mini-SWE-agent 已经提供的工具反馈做第二次 128 Token 压缩。
`--preserve-prompt-examples` 禁止把任务正文中的说明性伪动作改写成可执行工具示例。
`--require-native-bash` 在完整 Bash JSON 尚未形成前屏蔽 eos，只有解析器接受完整调用后才停止生成。
观察 JSON、退出码、异常和原 stdout/stderr 表达保持原执行器语义；不把合并输出伪造为独立流。

模型 token 与认证密钥仍在仓库外传入环境，不能放进命令行或归档。

## 单条真实执行与 Restore

在项目二根目录、使用已有项目一依赖环境和已配置的外部凭据执行：

```sh
python -B -m training.unified_rollout \
  --endpoint <已有 Qwen bridge 公共地址> \
  --task-id <已有 SWE-bench Pro 冻结任务 ID> \
  --output runs/<新的实验目录> --run-id root-000 \
  --max-calls 12 --max-new-tokens 1024 --temperature 0.7 \
  --actor-wall-seconds 600 --total-wall-seconds 1200
```

`--checkpoint <既有完整 Checkpoint 目录>` 使用项目一的 Restore continuation；
校验 task ID、原 manifest、内容 fingerprint，模型/工具/评分器不另写一套。
新采样需新 run ID；配置 admission 不允许以不同模型、任务或预算覆盖同一个 run。
中断后仍由项目一 launch/state journal 控制，不能自动重复付费 Actor rollout。

## RL 数据契约

- 原始 mini-SWE-agent 轨迹保留，不从展示文本重新 tokenize。
- 服务以 `return_dict_in_generate/output_scores` 保存**实际生成所用的逐 Token decoding scores**；
  logprob 由这些 scores 归一化，不调用第二次 teacher-force forward。
- 真实验收 003 同时启用 `output_logits`：`raw_model_logprobs` 来自同一次生成的原始模型
  logits，`decoding_model_logprobs` 来自 processor 后的 scores；`behavior_logprobs` 对
  greedy 仍为 0。保存的是选中 Token 的值，不是完整词表 score tensor。
- 保存原始 prompt IDs、generated IDs、完整 input IDs、action mask、行为 logprob、解码模型 logprob、
  seed、采样参数、量化/权重/adapter/tokenizer/runtime 身份、原始生成文本与强制前缀。
- 强制 bash schema 前缀属于输入，mask=0；只有 Actor 实际产生的后缀 mask=1。
- `response_id → tool_call_ids` 将生成与真实动作关联。外层保留 Checkpoint manifest SHA、
  仓库信息和终局独立 reward。root 首步标记 root task identity；continuation 继承的上下文
  generation 追溯其源 rollout，新增 generation 指向恢复来源 Checkpoint，不冒充 root。
- `generation-ledger.jsonl` 为模型端原始副本；API 的 `tc_generation` 扩展同时进入可保留它的 provider 响应。
  如客户端丢弃扩展，按 response ID 补接原始 ledger：

```sh
python -B -m training.unified_rollout \
  --export-record runs/<实验>/records/root-000.json \
  --generation-ledger <已下载的 generation-ledger.jsonl>
```

greedy 行为是 delta policy，其被选 Token 的行为 logprob 为 0；另存实际 generate score
经 logits processor 后的 decoding logprob，策略身份明确记载 eos 约束，
不把它冒充随机行为概率。正温度仅允许 top-p=1、top-k=0 的完整支持采样。
缺失 IDs/logprob 或映射不一致时不准入 RL。

**训练边界：**此次不训练。现有成熟 bridge 使用 NF4，而历史 `actor.transport.Actor` 的
RL 路径为 BF16/FP32 residual/head。envelope 明确 `direct_legacy_trainer_compatible=false`，
不把两者概率/策略身份混同。后续训练必须加载精确匹配的量化、权重、adapter、前缀和采样策略，
再校验概率/Token 对齐；环境统一本身不宣称已经验证该训练环节。

私有 Regrade 结果只在结束后写入外层记录，不能回填进 Actor 的消息历史。
参考补丁和私有测试不会由此适配器读入模型请求。
