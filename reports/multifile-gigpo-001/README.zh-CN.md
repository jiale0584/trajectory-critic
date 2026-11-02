# 真实多文件 GiGPO 001 证据索引

本实验固定两个真实上游Python仓库缺陷，各4条自然rollout。任务/规则/预算/源Actor在`freeze.json`采样前冻结；主报告见 `../MULTIFILE_GIGPO_001.zh-CN.md`。

`final/`包含原始逐决策tokens/behavior logprob/mask、真实工具反馈、生成前锚点、完整仓库状态清单、终局评分、三口径审计、A/B梯度标量对照与checkpoint manifests。`decisions.pending.jsonl`为执行后即时落盘、尚未回填reward的副本；`steps.jsonl`是终局回填后的同一批数据，不能合并重复训练。

完整基础模型、LoRA/optimizer/RNG checkpoints、A/B原始梯度向量及全量源文件blob保留在Mac `training/artifacts/multifile-gigpo-001/`。Git仅保存候选新blob；未变的初始内容可从两个固定Git revision恢复。候选blob保留原文件许可头，源仓库LICENSE随证据导出，仓库URL及revision见冻结任务。

上游LICENSE有原始CRLF，候选blob含上游已有行尾空格；`.gitattributes`仅对此原始数据路径保留字节并设置对应空白规则，不为通过格式检查清洗源数据或改变内容SHA。

已有两个源码cache时，可在**不调用Actor、不执行参数更新**的情况下重建每条最终完整文件树并独立复测：

```sh
.venv-prep/bin/python -B -m actor.multifile_report \
  --run reports/multifile-gigpo-001/final --regrade --export /absolute/new/replay-evidence
```

代码会从固定Git归档开始应用内容寻址候选blob，比较完整最终状态，再使用冻结harness/执行器/Python身份启动独立评分。原始输入、历史数据与已消费batch均不再训练。`evidence-sha256.json`覆盖导出小证据所有文件；大梯度/权重的SHA在结果/manifest中。
