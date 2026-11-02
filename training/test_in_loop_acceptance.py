"""Real local mini-SWE execution with a deterministic, NO-API Actor.

Run using existing .venv-verified; tests use native LocalEnvironment subprocesses,
native action parsing/observation formatting, and real temporary Git repositories.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

from training.test_in_loop import test_in_loop_feedback
from training.unified_rollout import execution_environment, check_execution_budget, trajectory_record

ROOT = Path(__file__).resolve().parents[1]
__test__ = False
TEMP = Path('/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode')
GOOD = 'def add(a, b):\n    return a + b\n'
BAD = 'def add(a, b):\n    return a - b\n'
TEST = '''import unittest
from calc import add
class AddTest(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)
if __name__ == '__main__': unittest.main()
'''


def write_command(content):
    return shlex.quote(sys.executable) + ' -B -c ' + shlex.quote('from pathlib import Path;Path("calc.py").write_text(' + repr(content) + ')')


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')


class ScriptedActor:
    """Fixed local policy, not a model or an autonomous-repair measurement."""
    def __init__(self, commands):
        self.commands, self.turn, self.decisions = commands, 0, []

    def get_template_vars(self, **kwargs):
        return kwargs

    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, message, outputs, template_vars):
        from minisweagent.models.utils.actions_text import format_observation_messages
        return format_observation_messages(outputs, observation_template=(
            '<returncode>{{output.returncode}}</returncode>\n<output>{{output.output}}</output>'), template_vars=template_vars)

    def query(self, messages):
        from minisweagent.models.utils.actions_text import parse_regex_actions
        last = messages[-1]
        visible = test_in_loop_feedback(last.get('content', ''))
        hidden = (last.get('extra') or {}).get('test_in_loop')
        if visible:
            assert hidden == visible, 'Native formatter did not carry the same visible feedback'
        command = self.commands[self.turn]
        command = command(visible) if callable(command) else command
        self.decisions.append(dict(turn=self.turn, feedback_received=visible,
                                   command=command, context_chars=sum(len(m.get('content', '')) for m in messages)))
        self.turn += 1
        text = 'Deterministic local acceptance action.\n```bash\n' + command + '\n```'
        actions = parse_regex_actions(text, action_regex=r'```bash\s*\n(.*?)\n```', format_error_template='{{error}}')
        return dict(role='assistant', content=text, extra={'actions': actions, 'cost': 0})

    def serialize(self):
        return {'info': {'config': {'model_type': 'deterministic_local_acceptance_no_api'}}}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run_case(name, repo, out, commands, config, *, initial=BAD, expected_exit='Submitted'):
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.local import LocalEnvironment
    from analysis.trajectory_wash import normalize, diagnose
    directory = out / name
    directory.mkdir()
    if not (repo / '.git').exists():
        subprocess.run(['git', 'init', '-q', str(repo)], check=True, capture_output=True)
    (repo / 'calc.py').write_text(initial)
    (repo / 'test_calc.py').write_text(TEST)
    base = LocalEnvironment(cwd=str(repo), timeout=5, env={'PYTHONDONTWRITEBYTECODE': '1'})
    env = execution_environment(base, {'test_in_loop': config}, directory)
    model = ScriptedActor(commands)
    class BudgetAwareAgent(DefaultAgent):
        def query(self):
            check_execution_budget(self.env)  # Same native worker hook; no new loop.
            return super().query()
    agent = BudgetAwareAgent(model, env, system_template='Local deterministic acceptance only.',
        instance_template='{{task}}', step_limit=len(commands), cost_limit=0,
        wall_time_limit_seconds=30, output_path=directory/'trajectory.json')
    began = time.monotonic()
    info = agent.run('Fix calc.add. Use only the configured local fixture; no network.')
    elapsed = time.monotonic()-began
    assert info['exit_status'] == expected_exit, info
    events = rows(directory / 'test-in-loop.jsonl')
    tests = [e for e in events if e['kind'] == 'automatic_test']
    observations = [d['feedback_received'] for d in model.decisions if d['feedback_received']]
    available = sum(len(((m.get('extra') or {}).get('test_in_loop') or {}).get('tests', [])) for m in agent.messages)
    assert available == len(tests), name
    if expected_exit == 'Submitted':
        assert sum(len(d['tests']) for d in observations) == len(tests), name
    wash = diagnose(normalize(agent.messages))
    automatic = [e for e in normalize(agent.messages) if e.get('origin') == 'test_in_loop']
    assert len(automatic) == len(tests), name
    record = trajectory_record({}, directory/'trajectory.json', None,
                               task={'task_id': name, 'repository': 'local_fixture'}, arm='acceptance', run_id=name)
    assert len(record['automatic_tests']) == len(tests)
    assert record['tool_call_count'] == len(model.decisions), 'Automatic tests were counted as Actor actions'
    result = dict(name=name, configuration=config, exit=info, actor_calls=agent.n_calls,
        test_attempts=len(tests), completed_test_executions=sum(t['status'] in ('passed', 'failed') for t in tests),
        statuses=dict(Counter(t['status'] for t in tests)), feedback_delivered=len(observations),
        feedback_available=available,
        total_seconds=elapsed, automatic_test_seconds=sum(t['seconds'] for t in tests),
        state=env.state if hasattr(env, 'state') else None,
        final_source=(repo/'calc.py').read_text(), wash=wash,
        boundary_reasons=dict(Counter(e['reason'] for e in events if e['kind'] == 'action_boundary')),
        feedback_max_chars=max((len(json.dumps(d, ensure_ascii=False)) for d in observations), default=0))
    save(directory/'decisions.json', model.decisions)
    save(directory/'result.json', result)
    return result, agent, env


def checkpoint_check(repo, destination, agent, env, out, config):
    """Actual ARE checkpoint capture/restore; no commits or cloud execution."""
    from adaptive_rollout.checkpoint import create_checkpoint, load_checkpoint
    from adaptive_rollout.restore import restore_repository
    from minisweagent.environments.local import LocalEnvironment
    cp = out / 'repository-checkpoint'
    state = agent.serialize()
    create_checkpoint(cp, agent_state=state, step=agent.n_calls, task_id='local-test-in-loop',
                      run_id='acceptance', repo_root=repo)
    manifest, loaded = load_checkpoint(cp)
    restore_repository(cp, destination)
    assert (destination/'calc.py').read_text() == GOOD
    resumed = execution_environment(LocalEnvironment(cwd=str(destination)), {'test_in_loop': config}, out/'resume')
    resumed.restore_test_in_loop(loaded)
    before = resumed.state['tests_used']
    resumed.execute({'command': write_command(GOOD)})
    assert resumed.state['tests_used'] == before == env.state['tests_used']
    assert resumed.state['tested'] == env.state['tested']
    result = dict(passed=True, manifest_sha256=hashlib.sha256((cp/'manifest.json').read_bytes()).hexdigest(),
        tests_used_restored=before, no_duplicate_test_after_restore=True,
        messages_preserved=loaded['messages'] == state['messages'], source_restored=True,
        additional_probe_calls=resumed.state['probe_calls']-loaded['test_in_loop']['runtime']['probe_calls'],
        additional_probe_seconds=resumed.state['probe_seconds']-loaded['test_in_loop']['runtime']['probe_seconds'],
        base_commit=manifest['repo']['base_commit'])
    save(out/'checkpoint-verification.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    allowed = ROOT/'reports/test-in-loop'
    if not out.is_relative_to(allowed) or out == allowed:
        parser.error('Output must be a new child of reports/test-in-loop/')
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT.parent/'adaptive-rollout-engine/src'))
    test_command = shlex.quote(sys.executable) + ' -B -m unittest test_calc -v'
    config = dict(enabled=True, source_globs=['calc.py'], tests=[{'command': test_command, 'paths': ['calc.py'],
        'source': 'public local task configuration'}], max_tests=3, timeout_seconds=3, max_total_seconds=6)
    submit = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
    read = 'cat calc.py'
    def repair(feedback):
        return write_command(GOOD) if feedback and feedback['tests'][0]['status'] == 'failed' else read
    results = []
    with tempfile.TemporaryDirectory(prefix='tc-til-', dir=TEMP) as temporary:
        root = Path(temporary)
        def case(name, commands, cfg=config, initial=BAD, expected_exit='Submitted'):
            repo = root/name
            repo.mkdir()
            r, agent, env = run_case(name, repo, out, commands, cfg, initial=initial, expected_exit=expected_exit)
            results.append(r)
            return r, agent, env
        correct, _, _ = case('correct', [write_command(GOOD), read, write_command(GOOD), submit])
        assert correct['statuses'] == {'passed': 1}
        wrong, _, _ = case('wrong', [write_command(BAD), read, submit], initial=GOOD)
        assert wrong['statuses'] == {'failed': 1}
        recovered, _, _ = case('recovery', [write_command(BAD), repair, read, submit], initial=GOOD)
        assert recovered['statuses'] == {'failed': 1, 'passed': 1} and recovered['final_source'] == GOOD
        timeout, _, _ = case('timeout', [write_command(GOOD), read, submit], dict(config,
            timeout_seconds=.15, tests=[{'command': shlex.quote(sys.executable)+' -B -c '+shlex.quote('import time; print("started",flush=True); time.sleep(3)'), 'paths': ['calc.py']}]))
        assert timeout['statuses'] == {'timeout': 1} and timeout['automatic_test_seconds'] < 2
        missing, _, _ = case('missing', [write_command(GOOD), read, submit], dict(config,
            tests=[{'command': 'tc_missing_test_command_20261031', 'paths': ['calc.py']}]))
        assert missing['statuses'] == {'unavailable': 1}
        unconfigured, _, _ = case('unconfigured', [write_command(GOOD), read, submit], dict(config, tests=[]))
        assert unconfigured['test_attempts'] == 0
        budget, _, _ = case('budget', [write_command(GOOD), write_command(GOOD+'# changed\n'),
                                     write_command(GOOD+'# changed again\n'), read, submit], dict(config, max_tests=1))
        assert budget['test_attempts'] == 1 and budget['boundary_reasons']['test_or_tool_budget_exhausted'] == 2
        time_budget, _, _ = case('time_budget', [write_command(GOOD), write_command(GOOD+'# changed\n'), read, submit],
            dict(config, timeout_seconds=1, max_total_seconds=.1,
                 tests=[{'command': shlex.quote(sys.executable)+' -B -c '+shlex.quote('import time; time.sleep(3)'), 'paths': ['calc.py']}]))
        assert time_budget['test_attempts'] == 1 and time_budget['statuses'] == {'timeout': 1}
        assert time_budget['boundary_reasons']['test_or_tool_budget_exhausted'] == 1
        tool_budget, _, _ = case('tool_budget', [write_command(GOOD), read, submit],
                                 dict(config, tool_limit=2), expected_exit='LimitsExceeded')
        assert tool_budget['actor_calls'] == 1 and tool_budget['test_attempts'] == 1
        # Same fixed conditional Actor, initial source, tool limit and commands.
        sequence = [write_command(BAD), repair, read, submit]
        off, _, _ = case('paired_off', sequence, dict(config, enabled=False), initial=GOOD)
        on, _, _ = case('paired_on', sequence, initial=GOOD)
        assert off['test_attempts'] == 0 and off['final_source'] == BAD
        assert on['statuses'] == {'failed': 1, 'passed': 1} and on['final_source'] == GOOD
        config_path = out/'native-config.json'
        save(config_path, config)
        prior = os.environ.get('TC_TEST_IN_LOOP_CONFIG')
        os.environ['TC_TEST_IN_LOOP_CONFIG'] = str(config_path)
        try:
            file_config, file_agent, _ = case('configured_from_file', [write_command(GOOD), read, submit], None)
            assert file_config['statuses'] == {'passed': 1}
            assert file_agent.serialize()['test_in_loop']['config_source']['sha256'] == hashlib.sha256(config_path.read_bytes()).hexdigest()
        finally:
            if prior is None:
                os.environ.pop('TC_TEST_IN_LOOP_CONFIG', None)
            else:
                os.environ['TC_TEST_IN_LOOP_CONFIG'] = prior
        for name, expected in [('paired_off', 1), ('paired_on', 0)]:
            checked = subprocess.run(test_command, shell=True, cwd=root/name, capture_output=True, text=True, timeout=3)
            assert checked.returncode == expected
            save(out/name/'acceptance-oracle.json', dict(returncode=checked.returncode, output=checked.stdout+checked.stderr,
                purpose='independent local functional check, excluded from automatic-test overhead'))
        # Clone local tracked code to obtain an existing base commit WITHOUT
        # creating a commit or touching the working tree of the source project.
        source, dest = root/'checkpoint-source', root/'checkpoint-restore'
        for target in (source, dest):
            subprocess.run(['git', 'clone', '--shared', '-q', str(ROOT), str(target)], check=True, capture_output=True)
        cp_result, agent, env = run_case('checkpoint', source, out,
            [write_command(GOOD), read, submit], config)
        results.append(cp_result)
        cp = checkpoint_check(source, dest, agent, env, out, config)
    summary = dict(passed=True, actor='fixed deterministic local policy, not a language model',
        cases=len(results), real_local_tests=sum(r['test_attempts'] for r in results),
        completed_test_executions=sum(r['completed_test_executions'] for r in results),
        statuses=dict(sum((Counter(r['statuses']) for r in results), Counter())),
        feedback_delivered=sum(r['feedback_delivered'] for r in results),
        feedback_available=sum(r['feedback_available'] for r in results),
        automatic_test_seconds=sum(r['automatic_test_seconds'] for r in results),
        probe_calls=sum(r['state']['probe_calls'] for r in results if r['state'])+cp['additional_probe_calls'],
        probe_seconds=sum(r['state']['probe_seconds'] for r in results if r['state'])+cp['additional_probe_seconds'],
        bad_edit_detections=sum(r['statuses'].get('failed',0) for r in results),
        controlled_recoveries=sum(r['statuses'].get('failed',0)>0 and r['statuses'].get('passed',0)>0 and r['final_source']==GOOD for r in results), checkpoint=cp,
        paired=dict(off={'actor_calls':off['actor_calls'], 'tests':off['test_attempts'], 'seconds':off['total_seconds'], 'oracle_passed':False},
                    on={'actor_calls':on['actor_calls'], 'tests':on['test_attempts'], 'seconds':on['total_seconds'], 'oracle_passed':True}),
        case_results=[{k:r[k] for k in ('name','actor_calls','test_attempts','statuses','feedback_delivered','total_seconds','automatic_test_seconds','feedback_max_chars')} for r in results])
    save(out/'summary.json', summary)
    tracked = [Path(__file__), ROOT/'training/test_in_loop.py', ROOT/'training/unified_rollout.py',
               ROOT/'training/agentic_rl_rollout.py', ROOT/'analysis/trajectory_wash.py']
    save(out/'source-manifest.json', {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
