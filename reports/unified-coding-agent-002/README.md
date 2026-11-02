# Unified real-GPU acceptance 002

See [the complete Chinese report](../UNIFIED_CODING_AGENT_GPU_002.zh-CN.md).

- One frozen Vuls task, root plus a one-call checkpoint Restore check.
- Real execution and pristine grading completed; task repair failed (reward 0).
- Full acceptance is **partial**: no Actor edit/nonzero Bash exit was exercised,
  and continuation RL export loses its source-checkpoint association.
- Generated token/probability records and response/tool mappings are complete;
  greedy and NF4 traces are not silently admitted to the legacy BF16 trainer.
- Disk availability increased by 6,774,140,928 bytes to 16,724,746,240 bytes.
- Verified transfer completed and the retained instance is confirmed Stopped.

`execution-evidence.tar.gz` preserves original trajectories, generation ledger,
checkpoint payloads, patch/regrade evidence, admissions and logs. Each of its 139
members was SHA256-verified; see `evidence-manifest.json`. Archive SHA256:
`d9e09a009c66b437a33448f9fec356fb0a09f77fc24a35cf81633f028d5410a9`.

Extract into `runs/unified-coding-agent-002` at the original project location to
rerun `training.analysis.verify_unified_acceptance`; original evidence contains
absolute paths. This archive intentionally preserves them rather than changing
historical records. The runner creates its `harbor/v2` task symlink when needed;
this offline audit needs no model, credentials or Sandbox.

The `.rl.json` files are audit exports, **not an authorization to train**. In
particular, restored-state linkage is incomplete in the continuation export;
consult `acceptance-audit.json` and the source checkpoint/original record.
