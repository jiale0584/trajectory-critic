# Early 7B success versus later boltons failures — read-only evidence

Investigation starts at `46bcc8f`. Report:
[EARLY_7B_SUCCESS_VS_BOLTONS_DIFF_001.zh-CN.md](../EARLY_7B_SUCCESS_VS_BOLTONS_DIFF_001.zh-CN.md).

- `summary.json`: archive identities, six dataset partitions, actual prompts/tools/budgets,
  model identities, early patch/state deduplication and source checks.
- `early-successes.json`: six exact successes, initial/final functions and diffs,
  actual actions, seeds, outputs, source lines and terminal private grading.
- `trajectory-evidence.json`: all 854 decisions and 92 terminal records read from
  the four archives; exact raw text, dispatched actions, public/terminal evidence
  and original tar member/JSONL line references. No labels are recomputed.
- `source-contracts.json`: pinned upstream source, reference diffs, function sizes,
  original tokenizer counts for full and docstring-stripped reference functions.
  AST rendering is length analysis only, never an executed or sampled repair.
- `frozen-conditions.json`, `run-identities.json`: actual freezes, early invocation
  (seed20261028 despite the generic freeze's seed20261024), raw checkpoint identities.
- `early-harness-source.json`: archived public/private source and hash comparison.
- `proposed-contracts.json`: five genuine independent upstream-fix proposals,
  four P0 and one P1, with pinned parents/references and test diffs. **Not frozen,
  sampled, graded or admitted for training.**
- `manifest.json`: hashes of generated evidence and the read-only analysis source.

Whole-archive SHA256s, relevant blob hashes, 26 initial source identities and all
early Actor Python hashes versus `c47f71c` were checked. The original archives,
trajectories and rewards remain unchanged. No GPU, sampling or updates were used.
