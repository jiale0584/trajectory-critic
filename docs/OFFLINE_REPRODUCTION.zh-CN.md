# 发布后离线复核

## 1. 仅需要 GitHub 发布文件

在仓库根目录使用 Python 3.10+，无需安装模型或云依赖：

```bash
python3 -B -m unittest analysis.test_trajectory_wash analysis.test_rtmc training.test_test_in_loop -v
python3 -B -m analysis.trajectory_wash_cli --help
python3 -B -m analysis.rtmc_offline --help
```

以下只读命令核对随仓库分发的正式计数，不重算/生成报告：

```bash
python3 -B - <<'PY'
import csv
import json
from pathlib import Path

p = Path('reports/mini-coder-agentic-rl-004')
rows = list(csv.DictReader((p / 'offline-rollout-ledger.csv').open()))
assert len(rows) == 388  # 正式训练256 + M机制24 + 独立评估108
protocol = json.loads((p / 'protocol.json').read_text())
assert len(protocol['train_tasks']) == 32
assert len(protocol['evaluation_tasks']) == 12
s = json.loads(Path('reports/test-in-loop/acceptance-v3/summary.json').read_text())
assert s['passed'] and s['cases'] == 13
assert s['controlled_recoveries'] == 2 and s['checkpoint']['passed']
quality = list(csv.DictReader(Path('reports/portfolio-offline-20261031/trajectory-quality.csv').open()))
assert len(quality) == 1111
print('PASS: frozen task counts, retained ledger and local acceptance summaries')
PY
```

这是汇总和代码契约复核，不能替代原始轨迹逐字节核验或完整实验重现。

## 2. 持有原始研究输入时的完整离线重算

| 模块 | 必需本地输入 | 已有命令文档 |
|---|---|---|
| Wash | `data/0b543e15ef46e1a5/`，正式 RL004 轨迹、工具账本及离线账本 | [Wash README](../reports/trajectory-wash/README.zh-CN.md) |
| RTMC | `runs/mini-coder-agentic-rl-004/*-checkpoint-steps.jsonl`、优势、原始轨迹、评分证据 | [RTMC README](../reports/rtmc-offline/README.zh-CN.md) |
| Portfolio | 历史快照、RL004 结果与相邻 Adaptive Rollout Engine 的既有 summary | [指标复现](../reports/portfolio-offline-20261031/REPRODUCE.zh-CN.md) |
| 正式 A/B 汇总 | 原始 result、Token/优势文件、GPU 证据归档及冻结配置 | [RL004 报告](../reports/mini-coder-agentic-rl-004/OFFLINE_ANALYSIS.zh-CN.md) |

完整输入未随 GitHub 分发；部分历史来源使用原机器绝对路径或既有冷存索引。需先恢复/迁移相同输入，再按各模块说明写入**新输出目录**，不能将报告或哈希清单当作原始数据本身。模块文档中的原始文件 SHA 复核命令仅适用于持有相应数据的研究工作区。

本次发布没有重跑正式实验、重新生成既有报告或加载大模型。Test-in-Loop 13 场景与受控恢复的重执行依赖已有 mini-SWE-agent / ARE 环境；GitHub-only 的契约测试不需要这些外部项目。
