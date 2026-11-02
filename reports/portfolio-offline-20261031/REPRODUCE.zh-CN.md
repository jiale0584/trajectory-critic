# 离线复现与最小验证

## 1. 输入和执行边界

工作目录：`/Users/Apple/Projects/trajectory-critic`。

仅需系统Python 3标准库；不安装依赖、不读取密钥、不导入Collector/云客户端/模型或训练运行模块。脚本直接读现有快照、项目一已完成summary及RL004已有结果/工具日志和offline分析文件。历史`analyze_sampling.py`具有旧729条数据假设并覆写旧分析，本次不重新调用；`rl004_offline.py`已有全面产物，直接复用，不再次读取大归档或重算训练优势。

脚本：`analysis/portfolio_offline.py`。输出只允许是本项目`reports/`直接子目录，非空目录拒绝覆盖。运行不会创建新的Rollout或补评分。

## 2. 复现本次机器结果

以下命令在项目二根目录执行，新路径必须尚不存在或为空：

```sh
python3 -B analysis/portfolio_offline.py --output reports/portfolio-offline-recheck
```

输出：`metrics.json`、`trajectory-quality.csv`、`source-manifest.json`。本次实际运行路径为`reports/portfolio-offline-20261031`。Markdown报告是本次对机器结果与旧报告的人工整合，不由脚本覆盖。

快照指针`data/CURRENT.json`如未来改变，855条/82组断言会阻止无意改变分析口径；需要保留本次原指针内容及`data/0b543e15ef46e1a5/`。原历史数据及部分索引使用绝对路径，跨机器复现需保留或显式迁移这些输入路径，不能假装仅靠报告可重建原实验。

## 3. 复核SHA256、逐条指标与保留数

本次使用以下命令，不产生额外文件。若检查重导出目录，修改`p`即可。

```sh
python3 -B - <<'PY'
import csv, hashlib, json
from pathlib import Path
p = Path('reports/portfolio-offline-20261031')
manifest = json.loads((p / 'source-manifest.json').read_text())
for filename, expected in manifest.items():
    raw = Path(filename).read_bytes()
    assert len(raw) == expected['bytes'], filename
    assert hashlib.sha256(raw).hexdigest() == expected['sha256'], filename
rows = list(csv.DictReader((p / 'trajectory-quality.csv').open()))
m = json.loads((p / 'metrics.json').read_text())
assert len(rows) == 1111
for cohort, expected in [('history', 855), ('formal_ab', 256)]:
    rs = [r for r in rows if r['cohort'] == cohort]
    assert len(rs) == expected
    for key, rule in [('keep_L', 'L_reliable_label'),
                      ('keep_P', 'P_label_nonempty_patch'),
                      ('keep_Z', 'Z_label_patch_zero_nonzero_feedback')]:
        kept = [r for r in rs if r[key] == 'True']
        s = m['project2'][cohort]['rules'][rule]
        assert len(kept) == s['n']
        assert sum(float(r['reward']) == 1 for r in kept) == s['success']
        assert sum(float(r['reward']) == 0 for r in kept) == s['failure']
assert m['project2']['historical_existing_pair_retention'] == {
    'keep_L': 82, 'keep_P': 5, 'keep_Z': 1}
assert m['issues'] == []
print(f'PASS: {len(manifest)} source hashes; {len(rows)} rows; all rule counts')
PY
```

脚本内亦检查855条=308成功+547失败、82组原偏好、256条正式A/B、141条可靠标签、115条未评分及Token策略加总与公共summary一致。未重跑整个项目测试套件；变更仅为标准库离线脚本及新报告。

## 4. 交付核验结果

- 实际生成：1,111条质量记录；425项输入文件哈希；逐条读取/连接跳过0条。
- 原有报告的成功、费用与正式A/B缺失统计直接复用；新增计算为Token按策略加总、相对差、轻量质量特征和规则保留率。
- 最小验证：上述425个输入SHA256重读核验、CSV与JSON各规则计数核验通过；两个项目`git diff --check`通过。
- 所有用户既有修改保留；本次未改项目一源码/数据，未改项目二历史实验文件或旧报告。没有自动启动后续任务。
