# Unified Coding Agent integration — 2026-10-28

Status: local implementation and checks complete; real Qwen acceptance blocked by GPU availability.

Follow-up: the [real GPU acceptance 002](../UNIFIED_CODING_AGENT_GPU_002.zh-CN.md)
has now run on the retained instance, including checkpoint Restore and pristine
Regrade. Disk cleanup succeeded. Full acceptance remains partial: no Actor file
edit occurred, and the continuation RL export loses its source-checkpoint link.
The original blocked attempt below remains historical evidence.

## Result

Project two now has `training.unified_rollout`, delegating root execution and checkpoint
continuation to project one's existing runner. The execution chain remains Harbor,
CheckpointHarborAgent/LockedMiniSwe, mini-SWE-agent, Bash, Checkpoint Restore and
pristine PatchReplay/Regrade. No replacement parser, sandbox, or tool loop was added.
Project one's files were not edited for this integration.

The existing Qwen service has opt-in base-only serving, full feedback preservation,
and actual `generate(output_scores=True)` token metadata. Legacy SFT defaults remain.
Generation records preserve sampled IDs, prompt/action boundaries, behavior logprobs,
sampling and policy identity, and response/tool-call identities. Ledger export checks
the original trajectory hash and fails if required generation traces are absent.
Greedy probability is explicitly a delta behavior policy. NF4 traces are explicitly
not directly compatible with the historical BF16 Actor trainer. No training was run.

The actor README marks the old READ/EDIT/TEST/FINISH environment as legacy. Historical
experiment drivers remain available. Usage and training boundaries are documented in
`docs/UNIFIED_CODING_AGENT.zh-CN.md`.

## Verification

Executed locally in project two's existing `.venv-prep`:

```sh
.venv-prep/bin/python -B -m unittest training.test_unified_rollout -v
.venv-prep/bin/python -B -m training.unified_rollout --help
git diff --check
```

All four tests passed. They cover actual decoding-score alignment and greedy semantics,
original messages/usage, response-ID/tool-ID ledger join, fail-closed missing traces,
trajectory tampering rejection, and delegation to the project-one runner with independent
grading even for empty patches. The delegation test mocks execution; it is not evidence
of a real sandbox rollout. CLI import/help and whitespace checks passed.

## Real acceptance blocker

The intended single frozen task was
`instance_future-architect__vuls-cc63a0eccfdd318e67c0a6edeffc7bf09b6025c0`.
The retained 4090 instance `gpu-instance-f7cfb46e` was Stopped. An initial startup request
returned provider error `226604` (GPU resource unavailable). That initial error was
observed in the session; no structured startup receipt was saved at the time.
After at least the required 600-second backoff, one bounded retry returned the same
error. The retry receipt is `cloud-start-retry-1793170511.json`; subsequent status
verification again showed Stopped, with unchanged provider UsageSeconds.

No new Qwen generation, Bash execution, repository edit, test command, checkpoint
restore, or pristine regrade ran during this acceptance attempt. Consequently this
report makes no end-to-end acceptance claim, no real-task reward claim, and no claim
that provider transport preserves the generation extension end to end. Ledger joining
and extraction are locally tested only. A future available GPU must complete the
single-task execution and ledger export before this integration can be accepted for
real collection. Historical runs were not replayed as substitute acceptance evidence.

The instance remains Stopped; there is no running compute to shut down. Retained disk
billing is controlled by the existing instance configuration. Credentials remain outside
the repository. This archive contains only redacted resource metadata and local results.
