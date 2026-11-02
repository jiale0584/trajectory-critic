"""Real shell + real ARE resume, with a deterministic non-network suffix model."""
import copy
import os
from pathlib import Path
from unittest.mock import patch

from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel

from .contract import action_from_commands, digest, parse, restore_local, write_new
from .live_agent import ControlledAgent
from .tests import ContractTests


class LiveTests(ContractTests):
    # Inherit the same real Git/ARE checkpoint fixture, plus these integration tests.
    def live(self, name, command, corrupt=False, execution_error=False):
        workspace = restore_local(self.cp, self.base, self.root / name)
        logs = self.root / (name + '-logs')
        logs.mkdir()
        action = action_from_commands([command])
        control = logs / 'control.json'
        write_new(control, {'remote_checkpoint': str(self.cp.path),
            'manifest_sha256': self.cp.manifest_sha, 'raw_message': action.raw,
            'executable_hash': action.executable_hash})
        model = LitellmModel(model_name='deepseek/deepseek-flash')
        calls = []

        def query(messages):
            calls.append(copy.deepcopy(messages))
            self.assertTrue((workspace.path / 'actual.txt').exists())
            message = action_from_commands(['printf suffix > suffix.txt']).message
            message['extra']['cost'] = 0.001
            return message

        model.query = query
        agent = ControlledAgent(model, LocalEnvironment(cwd=str(workspace.path)),
            system_template='Synthetic', instance_template='{{task}}',
            mode='yolo', confirm_exit=False, output_path=logs / 'trajectory.json',
            checkpoint_repo_root=str(workspace.path), step_limit=5,
            checkpoint_every=0, cost_limit=1)
        agent.restore_state(self.cp.agent)
        if corrupt:
            (workspace.path / 'code.txt').write_text('contamination')
        with patch.dict(os.environ, TC_S0_CONTROL=str(control)):
            if execution_error:
                with patch.object(agent.env, 'execute', side_effect=TimeoutError('fixture lost executor')):
                    with self.assertRaises(TimeoutError):
                        agent.resume()
                proof = parse((logs / 's0-execution.json').read_text())
                self.assertEqual(proof['status'], 'action_execution_invalid')
                self.assertNotIn('output', proof['actual_dispatches'][0])
                self.assertEqual(calls, [])
                self.assertFalse((workspace.path / 'actual.txt').exists())
                return
            if corrupt:
                with self.assertRaisesRegex(ValueError, 'patch mismatch'):
                    agent.resume()
                self.assertFalse((workspace.path / 'actual.txt').exists())
                return
            result = agent.resume()
        self.assertEqual(result['exit_status'], 'LimitsExceeded')
        self.assertEqual(len(calls), 1)
        self.assertEqual(agent.n_calls, 4)  # injection is not an API call
        self.assertEqual((workspace.path / 'suffix.txt').read_text(), 'suffix')
        proof = parse((logs / 's0-execution.json').read_text())
        self.assertEqual(proof['status'], 'executed')
        self.assertEqual(proof['actual_dispatches'][0]['output']['returncode'], 0)
        self.assertEqual(proof['prefix_hash'], digest(self.cp.agent['messages']))
        with patch.dict(os.environ, TC_S0_CONTROL=str(control)):
            with self.assertRaises(FileExistsError):
                agent.resume()
        return proof, workspace

    def test_real_injection_suffix_and_branch_isolation(self):
        a, wa = self.live('live-a', 'printf A > actual.txt; printf A')
        b, wb = self.live('live-b', 'printf B > actual.txt; printf B')
        self.assertEqual(a['repository_snapshot'], b['repository_snapshot'])
        self.assertEqual(a['prefix_hash'], b['prefix_hash'])
        self.assertNotEqual(a['executable_hash'], b['executable_hash'])
        self.assertEqual((wa.path / 'actual.txt').read_text(), 'A')
        self.assertEqual((wb.path / 'actual.txt').read_text(), 'B')
        self.assertIn('A', a['feedback'][0]['content'])

    def test_real_restore_contamination_stops_before_action(self):
        self.live('contaminated', 'printf BAD > actual.txt', corrupt=True)

    def test_executor_failure_stops_suffix_and_is_invalid(self):
        self.live('broken-executor', 'printf BAD > actual.txt', execution_error=True)
