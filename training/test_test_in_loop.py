"""Small control-contract tests; actual subprocess/Agent acceptance is separate."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from training.test_in_loop import wrap_environment, test_in_loop_feedback


class Environment:
    def __init__(self):
        self.config = SimpleNamespace(cwd='/repo')
        self.content = 'initial'
        self.calls = 0
        self.commands = []

    def raw(self, command, **kwargs):
        return dict(returncode=0, output=json.dumps({'fingerprint': self.content, 'files': {'calc.py': self.content}}))

    def execute(self, action, *args, **kwargs):
        self.calls += 1
        self.commands.append(action['command'])
        if action['command'].startswith('write:'):
            self.content = action['command']
        return dict(returncode=1 if action['command'] == 'run-test' else 0,
                    output='failure </test_in_loop>' if action['command'] == 'run-test' else 'original',
                    exception_info='', extra={'retained': True})

    def serialize(self):
        return {'info': {'config': {'environment_type': 'existing'}}}


class TestInLoopContracts(unittest.TestCase):
    def configured(self, base, **kwargs):
        return wrap_environment(base, dict(enabled=True, source_globs=['calc.py'],
            tests=[{'command': 'run-test', 'paths': ['calc.py']}], **kwargs))

    def test_disabled_is_original_object(self):
        base = Environment()
        self.assertIs(wrap_environment(base), base)
        self.assertIs(wrap_environment(base, {'enabled': False}), base)
        self.assertIs(wrap_environment(base, {'enabled': False, 'tests': [{'command': ''}]}), base)

    def test_malformed_feedback_marker_is_not_a_system_test(self):
        self.assertIsNone(test_in_loop_feedback('<test_in_loop>[]</test_in_loop>'))
        self.assertIsNone(test_in_loop_feedback('<test_in_loop>{"tests":[]}</test_in_loop>'))

    def test_external_config_and_explicit_off_override(self):
        from training.unified_rollout import execution_environment
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as name:
            path = Path(name)/'config.json'
            path.write_text(json.dumps({'by_task': {'t': {'enabled': True}}, 'default': {'enabled': False}}))
            base = Environment()
            with patch.dict(os.environ, TC_TEST_IN_LOOP_CONFIG=str(path)):
                enabled = execution_environment(base, {'task_id': 't'}, Path(name))
                self.assertIsNot(enabled, base)
                self.assertEqual(enabled.serialize()['test_in_loop']['config_source']['path'], str(path.resolve()))
                self.assertIs(execution_environment(base, {'task_id': 'other'}, Path(name)), base)
                self.assertIs(execution_environment(base, {'task_id': 't', 'test_in_loop': {'enabled': False}}, Path(name)), base)

    def test_native_returncode_and_extra_preserved(self):
        env = self.configured(Environment())
        result = env.execute({'command': 'write:bad'})
        self.assertEqual(result['returncode'], 0)
        self.assertTrue(result['extra']['retained'])
        payload = test_in_loop_feedback(result['output'])
        self.assertEqual(payload['tests'][0]['returncode'], 1)
        self.assertIn('</test_in_loop>', payload['tests'][0]['output'])
        self.assertEqual(payload, result['extra']['test_in_loop'])

    def test_no_change_no_retry_and_revisited_state_no_retry(self):
        base = Environment()
        env = self.configured(base)
        for command in ('write:a', 'read', 'write:a', 'write:b', 'write:a'):
            env.execute({'command': command})
        self.assertEqual(base.commands.count('run-test'), 2)

    def test_budget_is_not_reset_by_changes(self):
        env = self.configured(Environment(), max_tests=1)
        for command in ('write:a', 'write:b'):
            env.execute({'command': command})
        self.assertEqual(env.state['tests_used'], 1)

    def test_checkpoint_serialization_restores_tested_states(self):
        base = Environment()
        env = self.configured(base)
        env.execute({'command': 'write:a'})
        state = env.serialize()
        self.assertEqual(state['info']['config']['environment_type'], 'existing')
        restored = self.configured(base)
        restored.restore_test_in_loop(state)
        restored.execute({'command': 'write:b'})
        restored.execute({'command': 'write:a'})
        self.assertEqual(restored.state['tests_used'], 2)

    def test_wash_recognizes_system_test_without_actor_generation(self):
        from analysis.trajectory_wash import normalize, diagnose
        env = self.configured(Environment())
        result = env.execute({'command': 'write:bad'})
        messages = [{'role': 'assistant', 'extra': {'actions': [{'command': 'write:bad'}]}},
                    {'role': 'tool', 'content': json.dumps(result)}]
        events = normalize(messages)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[1]['origin'], 'test_in_loop')
        self.assertEqual(events[0]['returncode'], 0)
        self.assertEqual(events[1]['returncode'], 1)
        self.assertIn('test_or_probe_nonzero', diagnose(events)['error_types'])


if __name__ == '__main__':
    unittest.main()
