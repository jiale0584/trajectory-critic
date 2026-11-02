# tc-agent-protocol-ac-001 — completed GPU comparison

Source: `3ec7088`; instance: `gpu-instance-f7cfb46e`. Exactly sixteen episodes,
eight per interface, zero optimizer creation/updates. All six C screening checks failed.

Full report: [AGENT_PROTOCOL_AC_001.zh-CN.md](../AGENT_PROTOCOL_AC_001.zh-CN.md).
`readonly-review.json` recomputes frozen metrics from the original trajectories and
includes every raw action with its source episode/step, executor evidence, and terminal tests.

Full local archive: `training/artifacts/project2-agent-protocol-ac-001.tar.gz`.
SHA256: `7edb7ba753680f7688918790fa5afe5996be65c5de609e431b68a17112ed0b83`.
The extracted original experiment is `training/artifacts/agent-protocol-ac-001/`.
Archive payload and extracted runner manifests were both verified before shutdown.

Shutdown confirmed `Stopped` at 2026-10-26T11:39:45.840Z with zero displayed
compute charge; instance and system disk retained. Current-session completed
compute orders total **CNY 1.42**. See `shutdown-confirmation.json` and
`billing-confirmation.json`.
