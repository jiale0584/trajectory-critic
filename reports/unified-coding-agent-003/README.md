# Unified Coding Agent final real-GPU acceptance 003

[Complete report](../UNIFIED_CODING_AGENT_FINAL_GPU_003.zh-CN.md).

**Environment acceptance passed; task repair failed.** One root rollout plus one
1-call continuation, same frozen Vuls task and pinned 7B NF4 model. All eight real
generations produced valid executable tool calls (414 tokens; zero premature EOS).
The Actor read and edited real files, produced a 369-byte patch, then submitted.
Pristine regrades completed with reward zero for both runs.

Checkpoint step 7 restored the nonempty patch exactly. The continuation records
seven restored-context generations and one new generation correctly linked to its
source checkpoint. Six negative evidence cases were refused. Greedy behavior,
processed decoding scores and original-model logits are recorded separately; this
does not authorize legacy BF16/CISPO training.

GPU evidence transfer and all 160 local archive members were SHA256-verified.
Archive SHA256: `240218e95a6f16f87fec7dee69832ea8571d00458527da67dcaa86aae023d3c1`.
Original absolute paths are retained in the evidence; restore the archive into
`runs/unified-coding-agent-003` at its original project location to reproduce the
offline audit. The pinned tokenizer is needed for exact chat-template/token checks.

Provider completed order confirms **¥0.48** for this 807-second compute window.
The retained instance is confirmed **Stopped**. No new training or research run
was started.
