# RTMC离线CLI与复现

工作目录：`/Users/Apple/Projects/trajectory-critic`。Python 3.10+标准库及已有本地纯数据模块即可；不加载模型、tokenizer、CUDA、Optimizer或云客户端。

- [正式报告与研究判断](REPORT.zh-CN.md)
- [真实可追溯案例](CASES.zh-CN.md)
- 论文：[RTMC v1，§3–4](https://arxiv.org/html/2604.11037v1)

## 1. 运行

```sh
python3 -B -m unittest analysis.test_rtmc -v
python3 -B -m analysis.rtmc_offline --output reports/rtmc-offline/recheck
```

`recheck`必须尚不存在。CLI只允许写`reports/rtmc-offline/`的新子目录，拒绝覆盖任何已有目录。最终已运行目录是`run-v3/`；`run-v1/`、`run-v2/`为开发校验留档，不用于最终数字。

参数：

| 参数 | 默认 | 含义 |
|---|---|---|
| `--output PATH` | 必填 | 新输出目录 |
| `--gamma FLOAT` | 1 | 终局回报折扣；主对照与旧GiGPO保持一致 |
| `--prior-count FLOAT` | 2 | Eq.11状态价值伪计数；0可关闭平滑 |
| `--normalize` | 关闭 | 可选按namespace步骤优势标准差归一化，另导出A_normalized |
| `--skip-history` | 关闭 | 跳过855条历史配对诊断，仍只用正式数据估计RTMC |

CLI读约1.4GB正式steps JSONL及原始轨迹，以行/episode处理，不解包大GPU归档。输出路径换新即可复现；若原始输入不可用，报告本身不能重建它们。

## 2. 输入与代码复用

- `runs/mini-coder-agentic-rl-004/[AB]-*-checkpoint-steps.jsonl`
- 同目录`*-checkpoint-advantages.json`
- `reports/mini-coder-agentic-rl-004/*-checkpoint-update.json`
- 同报告目录`offline-rollout-ledger.csv`、`protocol.json`
- `runs/mini-coder-agentic-rl-004/rollouts/*/{result,trajectory}.json`
- 固定历史快照`data/0b543e15ef46e1a5/{continuations,preferences}.jsonl`，只做诊断

复用`analysis.trajectory_wash.actions/normalize/command_facts`、现有只读Reader/保存函数及`actor.schema.digest`。没有重做终局评分或Token过滤，也没有导入Actor训练更新函数。

异常步骤标记并隔离其episode，保留错误清单；若某组因此不完整，原基线数组保留并标明不能用删样后的均值重新认证。最终实际运行隔离0条，所有原A_E/A_S组均值核对通过。

## 3. 输出

| 文件 | 内容 |
|---|---|
| `configuration.json` | 版本、gamma、prior、标准化、模式、关闭shaping/训练集成的声明 |
| `coverage.json` | 256调度、141已评分、115未评分、5,599决策及隔离/短哈希诊断 |
| `decisions.jsonl` | 原始ID/来源、task/Seed/策略/轮次、命令与签名、预算、Reward、A_E/A_S、Token计数 |
| `prefix-tree.jsonl` | 按签名序列的前缀树逐决策边；不是完整物理状态树 |
| `MODE-states.jsonl` | 每组first-visit成员、动作计数、Q/V/V'、匹配层级和已知context/budget差异 |
| `MODE-advantages.jsonl` | 每决策Q/V、原始/平滑优势、prior_delta、first_visit、证据类型及限制 |
| `comparison.json` | 每模式总体/A/B、step>0、仓库投影已变的覆盖和符号/数值对照 |
| `cases.json` | 根状态、近似中间态、仓库控制组及prior-only单样本案例 |
| `history-diagnostic.json` | 855条/82组历史身份对齐与缺失不可变策略身份；不参与正式MC |
| `quarantine.json` | 本次为空 |
| `source-manifest.json` | 315项显式读取输入/登记核心源码的字节数与SHA256 |

五个模式：

- `observable_strict`：原已记录完整可见上下文/Prompt、仓库、策略、预算hash。仍不是完整进程状态认证。
- `repository_control`：原GiGPO仓库投影分组，分离估计公式/first-visit权重变化的影响。
- `abstract_pre`：紧凑累计签名，动作不含当前反馈结果；本次主抽象模式。
- `guarded_pre`：主抽象签名再加仓库身份，防止明显不同仓库混合；仍可能有Prompt/预算差异。
- `abstract_effect`：动作附test/execute结果后缀的论文式对照；不是动作发生前可用的决策信息。

`support`区分singleton、同动作重复、不同动作同回报、不同动作不同回报。`A_raw=null`表示该动作没有first-visit实证支持，不能填0。`empirical_action_comparison`只表示有跨动作回报均值差异，不保证状态严格相同或动作具有语义差异；还需阅读`strict_observable_comparison`、组差异及案例。

所有`full_state_certified`为false。`prior_delta`单独导出，先验产生的非零没有被计入新增原始经验支持。数据可供后续研究读取，但没有直接接入正式Actor训练；不要把这些离线文件当作已消费的训练批次。

## 4. 最小复核

已通过15项针对性测试。以下命令复核最终产物和全部登记输入，不写文件：

```sh
python3 -B - <<'PY'
import hashlib, json
from pathlib import Path
from analysis.rtmc import MODES
p = Path('reports/rtmc-offline/run-v3')
rows = [json.loads(x) for x in (p/'decisions.jsonl').open()]
assert len(rows) == 5599 and len({r['episode'] for r in rows}) == 141
assert sum(r['raw_tokens'] for r in rows) == 904029
assert sum(r['valid_tokens'] for r in rows) == 874254
for name, expected in json.loads((p/'source-manifest.json').read_text()).items():
    h = hashlib.sha256()
    with Path(name).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    assert h.hexdigest() == expected['sha256'], name
    assert Path(name).stat().st_size == expected['bytes'], name
for mode in MODES:
    vals = [json.loads(x) for x in (p/(mode+'-advantages.jsonl')).open()]
    groups = [json.loads(x) for x in (p/(mode+'-states.jsonl')).open()]
    assert len(vals) == len(rows)
    for g in groups:
        assert len(set(g['episodes'])) == g['samples']
        assert abs(sum(g['q'][a]*n for a,n in g['action_counts'].items())/g['samples']-g['V']) < 1e-12
        assert abs((g['samples']*g['V']+2*g['V_prior'])/(g['samples']+2)-g['V_smoothed']) < 1e-12
    for r,v in zip(rows,vals):
        assert r['id'] == v['id'] and not v['full_state_certified']
        if v['A_raw'] is not None:
            assert abs(v['A_raw']-(v['Q']-v['V'])) < 1e-12
            assert abs(v['A_smoothed']-v['A_raw']-v['prior_delta']) < 1e-12
c = json.loads((p/'comparison.json').read_text())
assert c['abstract_pre']['all']['noninitial_branch_and_return_groups'] == 8
assert c['abstract_pre']['all']['after_step_zero']['observable_strict_comparison']['decisions'] == 0
assert c['abstract_pre']['all']['all']['additional_vs_GiGPO']['decisions'] == 0
assert json.loads((p/'quarantine.json').read_text()) == []
print('PASS: 315 source hashes, 5599 decisions, MC/prior arithmetic, zero new strict intermediate support')
PY
```

本次另已核验所有episode前缀连接、节点单父性、5模式nprior=0退化等式；源码语法/空白与`git diff --check`通过。没有扩大到全仓库训练、评分或校准测试。
