# 多步 Actor CISPO 001 机器证据

`development-001`、`development-002` 保留协议开发阶段真实生成的原始决策、工具反馈及中止原因，均未用于更新。验收批次使用全新隔离目录与行为快照，不复用这些 token。

完整 LoRA、optimizer 与 tokenizer checkpoint 保存在本地 `training/artifacts/multistep-actor-cispo-*/`，Git 仅保存小型证据和 checkpoint payload SHA 清单。`steps.jsonl` 是终局评分回填后的策略数据；`decisions.pending.jsonl` 是每次工具执行后立即落盘的原始决策，后者 reward=null 属于预期，不能直接送入训练。

`generated_token_mask` 只标记本次决策新生成的完整 assistant 段。历史动作、任务、系统提示和真实工具观察均属于下一步 prompt，mask 为 0。`action_token_span` 保持既有 v1 的整个生成段含 EOS 语义；未引入 GiGPO 优势或 Critic 数据。
