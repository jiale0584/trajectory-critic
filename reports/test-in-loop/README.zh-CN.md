# Test-in-Loop配置与复现

## 1. 运行已完成的本地功能验收

工作目录：`/Users/Apple/Projects/trajectory-critic`。使用已有环境，不安装依赖：

```sh
python3 -B -m unittest training.test_test_in_loop analysis.test_trajectory_wash -v
.venv-verified/bin/python -B -m unittest training.test_unified_rollout.UnifiedRolloutTests.test_native_text_actions_are_preserved_without_fabricated_tool_ids training.test_unified_rollout.UnifiedRolloutTests.test_execution_delegates_to_project_one_without_a_tool_loop -v
.venv-verified/bin/python -B -m training.test_in_loop_acceptance --output reports/test-in-loop/recheck
```

输出目录必须不存在。最终已运行产物是`acceptance-v3/`；时间数字会随机器负载变化，应复核通过/失败/恢复、预算和兼容性断言，而非要求耗时逐位相同。脚本只执行本地确定性Actor与临时仓库，既不查询模型也不创建云资源。

临时文件位于预批准目录`/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode`，验收结束自动清理；轨迹、源内容、测试输出、Checkpoint及指标保存在报告目录。

## 2. 独立使用与开关

```python
from pathlib import Path
from training.unified_rollout import execution_environment, check_execution_budget

# env为已经建立的现有环境；本函数不会创建Sandbox。
env = execution_environment(env, {
    "test_in_loop": {
        "enabled": True,
        "source_globs": ["calc.py"],
        "tests": [{"command": "python3 -B -m unittest test_calc -v",
                   "paths": ["calc.py"], "source": "public task configuration"}],
        "max_tests": 3,
        "timeout_seconds": 10,
        "max_total_seconds": 30,
        "tool_limit": 60
    }
}, Path("reports/test-in-loop/my-execution"))

# 原Agent继续使用env.execute；无需替换其循环。
# 与当前原生worker一致，在query之前调用：
check_execution_budget(env)
```

将`enabled`设为false即可关闭；未提供任务配置且没有环境配置文件时也关闭。关闭返回原环境对象，无额外源探测或测试。若自己的Agent有更低工具预算，应将`tool_limit`与其对齐。

### 原生worker外部配置

当前`training.agentic_rl_rollout.worker`已调用该适配函数，支持通过`TC_TEST_IN_LOOP_CONFIG=/absolute/path/config.json`提供单独配置文件，不需要修改已有冻结数据。可以直接使用[config.example.json](config.example.json)，或使用按任务配置：

```json
{
  "default": {"enabled": false},
  "by_task": {
    "your-task-id": {
      "enabled": true,
      "source_globs": ["src/*.py", "src/**/*.py"],
      "tests": [{"command": "python -m pytest tests/test_public_behavior.py -q",
                 "paths": ["src/*.py", "src/**/*.py"]}],
      "max_tests": 3,
      "timeout_seconds": 10,
      "max_total_seconds": 30
    }
  }
}
```

任务自身`test_in_loop`字段优先，显式`enabled:false`可覆盖外部开启。配置文件路径/哈希进入序列化状态；测试命令必须来自公开任务执行配置，不将Verifier私有测试或参考补丁传给Actor。新模式应使用新运行身份，不以原实验目录的缓存结果冒充新模式结果。

旧Harbor远端`unified_rollout.run_one`不自动启用该原生钩子；本轮未执行其云端兼容性验证。

## 3. 日志与状态

- `test-in-loop.jsonl`：`automatic_test`与`action_boundary`；触发原因、真实命令、返回码、status、耗时、源版本、上次测试关系、输出摘录/哈希和预算。
- 原`trajectory.json.messages[].extra.test_in_loop`：由原生formatter保留结构化反馈；相同内容通过`<test_in_loop>...</test_in_loop>`进入模型可见工具输出。
- 原工具返回码与自动测试返回码分开，超时/不可用不改终局Reward。
- `agent.serialize().test_in_loop`：有效配置、来源和runtime；随原Checkpoint一起保存。
- `env.restore(checkpoint)`：原后端恢复后自动载入功能状态；独立本地恢复可调用`env.restore_test_in_loop(agent_state)`。
- Wash将自动测试标记为`origin=test_in_loop`，统一记录单列`automatic_tests`；不新增Actor生成、Token或行为logprob。

当前日志和轨迹输出均有截断标记/哈希。长测试命令在可见反馈中可能仅显示摘要，完整配置和命令仍在执行日志；不要将截断输出当作完整stdout。

## 4. 最终结果与复核

```sh
python3 -B - <<'PY'
import hashlib, json
from pathlib import Path
p = Path('reports/test-in-loop/acceptance-v3')
s = json.loads((p/'summary.json').read_text())
assert s['passed'] and s['cases'] == 13
assert s['real_local_tests'] == 13
assert s['statuses'] == {'passed': 7, 'failed': 3, 'timeout': 2, 'unavailable': 1}
assert s['feedback_available'] == 13 and s['feedback_delivered'] == 12
assert s['controlled_recoveries'] == 2 and s['checkpoint']['passed']
assert s['paired']['off']['oracle_passed'] is False
assert s['paired']['on']['oracle_passed'] is True
for name, expected in json.loads((p/'source-manifest.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
print('PASS: real local execution, feedback/recovery, bounds, checkpoint, source hashes')
PY
```

完整架构、真实数字、案例与后续SWE-bench所需条件见[REPORT](REPORT.zh-CN.md)。本轮没有把固定Actor验收表述为大模型性能提升，也没有自动进入下一阶段。
