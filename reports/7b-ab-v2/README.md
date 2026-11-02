# A/B v2 local freeze evidence

Local contract scores and frozen source/config identities. No GPU sampling, policy
updates or measured v2 success rate. Full upstream checkout/large numeric input
payloads stay under ignored `training/artifacts/` and can be regenerated.

- `local-contracts.json`: final 16 bug/reference scores + 17 tool/partial/wrong-repair scores.
- `one-copy-validation-failure.json`: pre-fix vendored alias false positive, retained.
- `local-checks.json`: 10 targeted checks, CLI status, numeric payload identity and actual local scoring counts.
- `definition-freeze.json`: reviewed protocol/task/config/GiGPO/source/dependency/evidence identities; not GPU readiness.
- `prior-linux-freeze.json`: exact historical runtime/held-out preflight evidence for identity-checked reuse.
- `execution-plan.json`: dry-run stage order, no GPU commands executed.

See [frozen protocol](../../docs/PROJECT2_7B_AB_V2_PROTOCOL.zh-CN.md) and
[runbook](../../docs/PROJECT2_7B_AB_V2_RUNBOOK.zh-CN.md). The 70,844,116-byte numeric
input bundle is local at `training/artifacts/ab-v2-numeric-inputs.tar.gz`; it contains
only two original decisions and the true common checkpoint, no base weights.
