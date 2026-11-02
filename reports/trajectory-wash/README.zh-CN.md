# Trajectory Evaluation & Wash 使用与复现

工作目录：`/Users/Apple/Projects/trajectory-critic`。运行只需Python 3.10+标准库，不安装依赖、不读取密钥、不联网。正式结论见[REPORT](REPORT.zh-CN.md)，内容案例见[CASES](CASES.zh-CN.md)。

## 1. 实际已运行的入口

```sh
python3 -B -m analysis.trajectory_wash_cli --help
python3 -B -m analysis.trajectory_wash_cli evaluate --output-dir reports/trajectory-wash/run-v1.1
python3 -B -m analysis.trajectory_wash_cli benchmark --input reports/trajectory-wash/run-v1.1/evaluation.jsonl --pairs reports/trajectory-wash/run-v1.1/preferences.jsonl --output-dir reports/trajectory-wash/benchmark-v1.1
python3 -B -m analysis.trajectory_wash_cli select --input reports/trajectory-wash/run-v1.1/evaluation.jsonl --pairs reports/trajectory-wash/run-v1.1/preferences.jsonl --output-dir reports/trajectory-wash/selected-v1.1
```

这些目录已经存在，**再次运行必须换新输出目录**；工具拒绝覆盖，原始数据也不会改写。以下是一套可直接复现的新路径：

```sh
python3 -B -m analysis.trajectory_wash_cli evaluate --output-dir reports/trajectory-wash/recheck-evaluation
python3 -B -m analysis.trajectory_wash_cli benchmark --input reports/trajectory-wash/recheck-evaluation/evaluation.jsonl --pairs reports/trajectory-wash/recheck-evaluation/preferences.jsonl --output-dir reports/trajectory-wash/recheck-benchmark
python3 -B -m analysis.trajectory_wash_cli select --input reports/trajectory-wash/recheck-evaluation/evaluation.jsonl --pairs reports/trajectory-wash/recheck-evaluation/preferences.jsonl --output-dir reports/trajectory-wash/recheck-selected
```

`evaluate --snapshot PATH`可指定兼容的历史快照目录，其中需要`continuations.jsonl`和`preferences.jsonl`；默认固定855条快照，不随`data/CURRENT.json`未来变动而偷偷改变输入。正式A/B来源沿用本地RL004账本，不扫描/合并其他实验。

## 2. 筛选、分组和导出

### 2.1 真实运行的严格筛选示例

```sh
python3 -B -m analysis.trajectory_wash_cli select --input reports/trajectory-wash/run-v1.1/evaluation.jsonl --pairs reports/trajectory-wash/run-v1.1/preferences.jsonl --output-dir reports/trajectory-wash/filtered-export-v1.1 --cohort formal_ab --require-label --min-score 80 --exclude-error command_or_path_unavailable --group-by task --max-per-group 2 --limit 20
```

实际产物为20条、12任务、6仓库；包含2成功18失败。该路径已存在，复现时也须换新目录。

主要参数：

| 参数 | 含义 |
|---|---|
| `--min-score 60` | 软过程分阈值；不按Reward数值筛选 |
| `--min-evidence .75` | 动作与可读反馈覆盖率硬下限；不是四维评分覆盖率 |
| `--exclude-error TYPE` | 排除含某种诊断标记的轨迹，可重复使用；包括推断标记时需理解误判风险 |
| `--require-label` | 只要可靠标签，不区分成功或失败 |
| `--cohort history/formal_ab` | 指定来源层 |
| `--repository NAME` | 精确匹配仓库名，历史与正式仓库命名格式沿用原记录 |
| `--group-by task/repository`、`--max-per-group N` | 按来源层和任务/仓库限制配额 |
| `--limit N` | 严格总条数上限，不为保对而超限 |
| `--pair-mode expand` | 一侧过分数线时可保留未过线另一侧，明确记录companion理由；硬过滤不能救回 |
| `--pair-mode drop` | 一侧不满足条件则整组丢弃；不会导出单侧 |
| `--format references` | 默认：带质量、证据、独立标签和原始来源的JSONL |
| `--format critic-full-suffix` | 复用`training.data.visible`导出既有CriticDataset可读格式，只支持已评分历史数据 |

配对使用原82条关联图的连通分量，排序按分量平均分降序、ID稳定打破并列；导出行按各自分数降序。expand救回理由为`pair_companion_below_threshold`，其分数不会被改高。未评分可以留在诊断参考集，但不能自动充当带标签训练样本。

### 2.2 真实运行的训练格式适配（不训练）

```sh
python3 -B -m analysis.trajectory_wash_cli select --input reports/trajectory-wash/run-v1.1/evaluation.jsonl --pairs reports/trajectory-wash/run-v1.1/preferences.jsonl --output-dir reports/trajectory-wash/critic-export-v1.1 --cohort history --require-label --group-by repository --max-per-group 4 --limit 12 --format critic-full-suffix
```

实际导出12条，`critic-full-suffix.jsonl`包含`sample_id`、`input`、`label`、`sample_weight`和input之外的`quality`。`input`严格由已有`visible(...,'full_suffix')`产生，不将质量、终局标签、评分证据混进模型输入。`selected.jsonl`保留完整来源和分组字段，`preferences.jsonl`保持原chosen/rejected/state格式。

这是离线Critic数据格式兼容性，不是on-policy RL适配，也没有加载tokenizer或模型。配额只是控制选集分布，不会自动形成防泄漏train/test split；使用数据时仍应依原训练协议隔离task/repository/Checkpoint/父前缀。

## 3. 产物与字段

| 路径 | 内容 |
|---|---|
| `run-v1.1/evaluation.jsonl` | 1,111条评价，原ID、来源、独立标签、基础规则特征、过程评分与诊断 |
| `run-v1.1/preferences.jsonl` | 原82组对照关系，未重新选pair |
| `run-v1.1/rubric.json` | 规则、权重、默认阈值，在开始评价时写入 |
| `run-v1.1/source-manifest.json` | 661项读入文件/执行源码字节数及SHA256 |
| `run-v1.1/quarantine.json` | 本次为空；保存原始记录解析/连接异常，继续处理有效样本 |
| `benchmark-v1.1/comparison.json` | A/B/C、同预算和仅配对补全的公平性对照 |
| `benchmark-v1.1/cases.jsonl` | 固定规则选出的8条高低过程分案例 |
| `selected-v1.1/` | 默认选集1,011条、82组偏好及选择理由/政策 |
| `critic-export-v1.1/` | 12条真实兼容格式导出与配额结果 |
| `filtered-export-v1.1/` | 20条真实错误类型/质量/标签/任务配额联合筛选结果 |
| `run-v1/`、`benchmark-v1/`、`selected-v1/` | 新建脚本解析边界修正前的工程首轮留档；不是最终结论 |

评价行关键字段：

- `label.reward`/`label.reliable`：独立任务结果，仅用于外部描述与可选标签可用性过滤。
- `quality.score`/`dimension_coverage`/`feedback_coverage`：总分、已知维度比例、动作反馈覆盖。100分可能只有2/4维可评价。
- `quality.dimensions`：每维score/support/limitation；未知score为null。
- `quality.action_evidence`：动作时点可用证据，命令摘录、已读目标、可评价修改目标。
- `quality.diagnostics`：观察与推断、归因类别、原消息位置、证据摘录。
- `quality.failure_onset`：首个可观察错误点或外部失败阶段；始终不等同因果根因。
- `quality.external_diagnostics`：正式未评分的既有审计依据。
- `source`：历史快照行号或正式result/trajectory/tools路径；绝对路径保留本地追溯性。

CLI选择摘要的保留率默认以输入评价文件全体1,111条为分母，即使传入cohort过滤也如此；正式对照文件分别以855/256为分母。不要混读两个口径。

## 4. 最小验收

```sh
python3 -B -m unittest analysis.test_trajectory_wash -v
```

17项测试覆盖：模型格式/工具返回分离、失败测试非零不直接视为工具无效、响应尝试不等于修复、未来反馈不可前置、同响应读改不能串成先读、新建脚本不要求先读、未知传播、隐藏raw_output不使用、推断非因果、未评分不当负例、expand/drop、缺配对成员、硬过滤、严格配额及标签置换不影响选择。

检查真实产物与输入完整性（无文件写入）：

```sh
python3 -B - <<'PY'
import hashlib, json
from pathlib import Path
from analysis.trajectory_wash import select
b = Path('reports/trajectory-wash')
manifest = json.loads((b/'run-v1.1/source-manifest.json').read_text())
for name, expected in manifest.items():
    h = hashlib.sha256()
    with Path(name).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    assert h.hexdigest() == expected['sha256'], name
    assert Path(name).stat().st_size == expected['bytes'], name
rows = [json.loads(x) for x in (b/'run-v1.1/evaluation.jsonl').open()]
pairs = [json.loads(x) for x in (b/'run-v1.1/preferences.jsonl').open()]
chosen = [json.loads(x) for x in (b/'selected-v1.1/selected.jsonl').open()]
ids = {r['id'] for r in chosen}
assert len(rows) == 1111 and len(chosen) == 1011 and len(pairs) == 82
assert all((p['chosen'] in ids) == (p['rejected'] in ids) for p in pairs)
assert sum(not r['label']['reliable'] for r in chosen) == 15
original_selection = [r['id'] for r in select(rows, pairs)[0]]
for r in rows:
    if r['label']['reward'] in (0, 1):
        r['label']['reward'] = 1-r['label']['reward']
assert original_selection == [r['id'] for r in select(rows, pairs)[0]]
assert json.loads((b/'run-v1.1/quarantine.json').read_text()) == []
print('PASS: source hashes, row counts, atomic pairs, null labels, label permutation')
PY
```

本次也已实际检查：两组导出配额、12条训练格式及input不含quality/label元数据、B基线与旧portfolio数字一致、变更空白检查。规则没有用最终成功标签调权，没有额外训练验证，因而不宣称语义质量排序准确率或训练性能收益。
