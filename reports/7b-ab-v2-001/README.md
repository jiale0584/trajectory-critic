# A/B v2-001执行证据

结论见[完整报告](../7B_AB_V2_001.zh-CN.md)：32条校准全部完成，但新鲜概率审计和离线分布条件失败，正式训练/开发/独立测试均未启动。

- `deployment.json`、`cuda-health-{original,locked}.json`：实际4090健康及版本部署。
- `ranged-model-verification.json`：固定revision四分片字节哈希。
- `final-evidence-summary.json`：原始完成数量、时间、资源及共同checkpoint验证。
- `offline-calibration-metrics.json`：冻结函数在原记录上的只读分布核算，不是通过凭证。
- `readonly-review.json`：概率最差位置、工具失败/预算、GiGPO初态/非初态诊断及原cosine报告异常。
- `local-archive-verification.json`：233MB归档、1626文件逐项哈希和gzip CRC核验。
- `shutdown-confirmation.json`、`billing-confirmation.json`：归档后关机、实例计算0/h、实付计算¥3.00。

大型原始轨迹、日志、Checkpoint、隔离runtime及原审计JSON均在Mac `training/artifacts/project2-7b-ab-v2-001.tar.gz`，完整清单位于包内`p2-v2-ops/artifact-manifest.json`。原大JSON另导出至`training/artifacts/ab-v2-001-export/`；它们不进入Git。

统一GPU执行入口是`actor.ab_v2_run`，原源码`93de390`。可复现实验、离线复核和硬停止后的最小恢复方案见完整报告§8。没有新A/B最终Actor供Critic采集，只有首seed raw common。
