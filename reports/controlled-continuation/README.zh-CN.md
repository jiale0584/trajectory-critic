# 受控Verified Continuation：使用与授权后执行说明

工作目录：`/Users/Apple/Projects/trajectory-critic`。主报告见[REPORT](REPORT.zh-CN.md)。**当前状态：免费准备完成，等待付费资源授权；正式续跑0条。**

## 1. 已交付文件

| 路径 | 内容 |
|---|---|
| `frozen-v2/plan.json` | 4个已核验库存点、2个选定状态、冻结动作、8条队列、策略、预算及Critic分割 |
| `frozen-v2/plan-sha256.json` | 整份plan摘要，防止只保留queue hash却改动作或预算 |
| `frozen-v2/inputs.json` | 43项冻结来源/核心源码/模板资料hash |
| `frozen-v2/template-admission.json` | 原template/build身份，复用既有只读校验及禁止新建模板机制 |
| `frozen-v2/server-command.json` | 原固定策略vLLM启动argv，**只保存，未执行** |
| `frozen-v2/cost-estimate.json` | 原实测时段与参考估算，非账单/费用上限 |
| `frozen-v2/status.json`、`pending-statistics.json` | 0次正式执行、缺失资源、每动作n=0/Q=null |
| `local-v2/` | 真实本地4分支恢复、注入、续跑、独立评分及fixture Checkpoint |
| `pending-export/` | 空正式数据导出，证明没有混入合成标签 |

`frozen-v1/`和`local-v1/`为开发留档。正式只使用`frozen-v2`；旧配置的源文件hash可能已不匹配，不能绕过检查继续使用。

代码：`s0/verified_continuation.py`、`s0/verified_tests.py`；`s0/contract.py`仅兼容native `tool_calls:null`。没有修改原实验协议、旧Checkpoint或训练系统。

## 2. 免费检查与本地复现

```sh
.venv-verified/bin/python -B -m unittest s0.verified_tests -v
python3 -B -m s0.verified_continuation check --plan reports/controlled-continuation/frozen-v2/plan.json
.venv-verified/bin/python -B -m s0.verified_continuation local --output reports/controlled-continuation/local-recheck
```

输出目录必须不存在。本地命令只使用Git克隆、真实Shell、已有ARE restore/resume、确定性Actor及独立unittest。临时仓库位于原S0允许的`training/artifacts/s0-local/`并自动清理；原项目不创建新提交。

如需重新生成免费配置，必须用新目录：

```sh
.venv-verified/bin/python -B -m s0.verified_continuation prepare --output reports/controlled-continuation/frozen-recheck
```

`prepare`只检查限定候选、模型归档选中成员及历史耗时，不能启动资源。不是全仓库/全Checkpoint扫描。

免费生成空的正式统计/兼容导出：

```sh
python3 -B -m s0.verified_continuation report --plan reports/controlled-continuation/frozen-v2/plan.json --output reports/controlled-continuation/pending-recheck
```

## 3. 授权后才可调用的真实执行命令

先由用户手动开启现有GPU、核验底座/LoRA文件SHA、启动冻结策略服务并提供端口转发与identity收据；本模块没有任何GPU Start/采购逻辑。模型原served name为`tc-B-2-checkpoint`，原服务端口8004、本地转发示例18004。

**下面命令会产生真实模型续跑和新Sandbox费用，本轮未运行：**

```sh
.venv-verified/bin/python -B -m s0.verified_continuation run-one \
  --plan reports/controlled-continuation/frozen-v2/plan.json \
  --attempt D1-A-r1 \
  --endpoint http://127.0.0.1:18004 \
  --identity /absolute/path/to/verified-serving-identity.json \
  --output reports/controlled-continuation/live/D1-A-r1
```

`--identity`可为与冻结策略完全一致的identity对象，或包含`identity`字段的实际服务启动收据；它应来自用户核验后的服务，不是拿旧文件代替当前权重核验。原模型文件摘要和启动argv在plan/server-command中。

外部Sandbox凭据沿用原后端的`~/secrets.env`，不要写进plan或命令。原`AliyunBash`负责新执行环境及清理，原`independent_verify`创建独立干净评分环境。模板仅可复用冻结身份，缺失/变化不自动建新模板。模块不启动旧`agentic_rl_session`、S0旧付费批次或任何训练。

建议按冻结队列顺序逐条执行，无需新调度器：

```text
D1-A-r1, S2-A-r1, D1-B-r1, S2-B-r1,
D1-B-r2, S2-B-r2, D1-A-r2, S2-A-r2
```

只做最小n=1探索时，可仅授权前4条。默认8条使每动作有2次独立后缀；没有要求成功率达到某阈值才算有效。每次必须使用相同plan和独立新输出目录。

每queue ID在`frozen-v2/attempt-admissions/`独占领取，不能换输出目录重复领取。存在admission却缺结果属于不确定执行，停止并人工检查，不自动重放或重试模型请求；没有为了补齐数据无限追加attempt的入口。

## 4. 独立结果汇总与Critic导出

实际付费执行后才使用真实结果路径：

```sh
.venv-verified/bin/python -B -m s0.verified_continuation report \
  --plan reports/controlled-continuation/frozen-v2/plan.json \
  --results reports/controlled-continuation/live/*/result.json \
  --output reports/controlled-continuation/real-results
```

汇总验证plan、策略、预算、Seed、Checkpoint、恢复来源和首动作证明；拒绝混入synthetic结果或重复attempt。有效独立评分才导出标签；未评分不填0。

输出`summary.json`包含每状态两动作的有效回报数组、n、Q均值、样本方差及观测B−A。`critic-first-action.jsonl`复用已有输入结构：

```text
sample_id / input / label / sample_weight / split
state_id / controlled_state_id / action_id / repeat / policy / source / label_kind
```

`input`由`training.data.visible(...,'first_action')`产生，只含原上下文、受控预算和候选动作；label及后续结果不进入输入。Source result保留完整plan hash、真实轨迹、独立评分与成本字段。不能跨模型/预算/不同plan无条件合并；SymPy train与Django validation不拆到彼此任务。

## 5. 本轮核验

```sh
python3 -B - <<'PY'
import json
from pathlib import Path
from s0.verified_continuation import check_plan
p = Path('reports/controlled-continuation/frozen-v2')
plan = check_plan(p/'plan.json')
assert sum(r['valid'] for r in plan['source_inventory']) == 4
assert len(plan['states']) == 2 and len(plan['queue']) == 8
assert plan['model_requests_max'] == 88
for state in plan['states']:
    for repeat in (1, 2):
        pair = [r for r in plan['queue'] if r['state_id'] == state['id'] and r['repeat'] == repeat]
        assert len(pair) == 2 and len({r['seed'] for r in pair}) == 1
assert not (p/'attempt-admissions').exists()  # 授权执行后这项自然不再成立。
local = json.loads(Path('reports/controlled-continuation/local-v2/summary.json').read_text())
assert local['passed'] and local['synthetic']
assert local['restored_branches'] == local['forced_actions_executed'] == local['independent_valid_grades'] == 4
assert local['real_model_api_calls'] == 0
assert local['state_isolation'] and local['duplicate_injection_refused']
assert Path('reports/controlled-continuation/pending-export/critic-first-action.jsonl').stat().st_size == 0
print('PASS: frozen inputs, paired seeds, local chain, no paid executions, no synthetic Critic labels')
PY
```

完成后等待授权；不自动采样、训练Critic或启动C组RL。
