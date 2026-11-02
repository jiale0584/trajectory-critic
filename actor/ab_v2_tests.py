"""Only changed v2 contracts/admission/orchestration; no pretrained model/GPU."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from .ab_tasks import validate_splits
from .ab_v2_tasks import tasks
from .ab_train import calibration_metrics
from .ab_v2_audit import probability_audit
from .ab_v2_run import continuation_gate, main, plan
from .repo_environment import ROOT


class V2Tests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((ROOT / 'actor/ab_v2_protocol.json').read_text())

    def test_task_version_split_and_disjoint_seed_streams(self):
        items = tasks()
        self.assertEqual(items, json.loads((ROOT / self.protocol['task_manifest']).read_text())['tasks'])
        validate_splits(items)
        self.assertEqual(sum(t['split'] == 'train' for t in items), 4)
        self.assertEqual(sum(t['split'] == 'dev' for t in items), 3)
        self.assertEqual(sum(t['split'] == 'test' for t in items), 2)
        old = json.loads((ROOT / 'actor/ab_tasks_frozen.json').read_text())['tasks']
        self.assertEqual([t for t in items if t['split'] != 'train'], [t for t in old if t['split'] != 'train'])
        cal = {self.protocol['calibration']['seed']+20000000+i*100+j for i in range(32) for j in range(12)}
        train = {seed+r*100000+i*100+j for seed in self.protocol['seeds'] for r in range(8) for i in range(24) for j in range(12)}
        evaluation = {seed+10000000+offset+i*100+j for seed in self.protocol['seeds'] for offset in (0,1000000) for i in range(32) for j in range(12)}
        self.assertFalse(cal & train or cal & evaluation or train & evaluation)

    def test_calibration_fixed_counts_real_operations_and_no_fork_gate(self):
        episodes, steps = [], []
        for t in range(4):
            for i in range(8):
                eid = f'{t}-{i}'
                episodes.append(dict(task_id=str(t), episode_id=eid, reward=float(i < 4), termination='actor_finish'))
                for name in ('read_file', 'edit_function', 'run_tests'):
                    steps.append(dict(episode_id=eid, actual_tool_arguments={'name': name},
                        tool_output_evidence=[{'status': 'ok', 'changed_files': ['a.py'] if name == 'edit_function' else []}]))
        self.assertTrue(calibration_metrics(steps, episodes, self.protocol['calibration'])['passed'])
        self.assertFalse(calibration_metrics(steps, [dict(e, reward=0.) for e in episodes], self.protocol['calibration'])['passed'])
        bad = copy.deepcopy(steps)
        for s in bad[:40]:
            s['actual_tool_arguments'] = None
        self.assertFalse(calibration_metrics(bad, episodes, self.protocol['calibration'])['passed'])

    def test_numerical_gate_checks_train_mode_and_preserves_failure_evidence(self):
        class Fake:
            config = {'bf16_logprob_parity_atol': .1}
            def score_step(self, step, policy='default', differentiable=False):
                return torch.tensor([-1.+(.13 if differentiable else 0.)], requires_grad=differentiable)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'audit.json'
            with self.assertRaises(RuntimeError):
                probability_audit(Fake(), [dict(episode_id='e', step_id=0, generated_token_ids=[1], behavior_token_logprobs=[-1.])], path, self.protocol['numeric_admission'])
            evidence = json.loads(path.read_text())
            self.assertFalse(evidence['passed'])
            self.assertEqual(evidence['rows'][1]['path'], 'current_train')
            self.assertEqual(evidence['rule']['max_absolute_logprob_error'], .1)

    def test_continuation_requires_updates_cost_not_noninitial_or_B_win(self):
        results = [{'result': {'arm': arm, 'optimizer_step': True}, 'resources': {'elapsed_seconds': 100}} for arm in ('A','A','B','B')]
        self.assertTrue(continuation_gate(self.protocol, results, 2.15, 1000)['passed'])
        results[2]['result']['optimizer_step'] = results[3]['result']['optimizer_step'] = False
        self.assertFalse(continuation_gate(self.protocol, results, 2.15, 1000)['passed'])
        results[2]['result']['optimizer_step'] = True
        self.assertFalse(continuation_gate(self.protocol, results, 10000, 1000)['passed'])

    def test_one_session_all_stages_and_completed_resume_without_resampling(self):
        # Mock only GPU subprocesses; exercise the real planner/receipts/gates.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            inputs = base / 'inputs'
            inputs.mkdir()
            (inputs / 'inputs.json').write_text('{}')
            freeze = base / 'freeze.json'
            freeze.write_text('{}')
            argv = ['ab_v2_run', '--freeze', str(freeze), '--model-path', str(base/'model'),
                    '--numeric-inputs', str(inputs), '--runs', str(base/'runs'), '--hourly-cost', '2.15']
            calls, rounds = [], []
            def execute(command, **kwargs):
                calls.append(command)
                output = Path(command[command.index('--output')+1])
                module = command[command.index('-m')+1]
                if module == 'actor.ab_v2_numerics':
                    output.write_text(json.dumps({'ready_for_fresh_calibration': True}))
                    return
                if module == 'actor.ab_report':
                    self.assertEqual(len(rounds), 48)
                    output.write_text('{}')
                    return
                output.mkdir(parents=True)
                mode = command[command.index(module)+1]
                (output/'experiment.json').write_text('{}')
                if mode == 'init':
                    (output/'checkpoint').mkdir()
                    (output/'checkpoint/manifest.json').write_text('{}')
                if mode == 'calibrate':
                    (output/'calibration').mkdir()
                    (output/'calibration/metrics.json').write_text(json.dumps({'passed': True, 'optimizer_steps': 0}))
                if mode == 'train':
                    seed = int(command[command.index('--seed')+1])
                    arm = command[command.index('--arm')+1]
                    end = int(command[command.index('--until-round')+1])
                    start = 2 if '--resume-from' in command else 0
                    for r in range(start, end):
                        folder = output / f'round-{r:03d}'
                        (folder/'checkpoint').mkdir(parents=True)
                        (folder/'checkpoint/manifest.json').write_text('{}')
                        (folder/'result.json').write_text(json.dumps({'arm': arm, 'optimizer_step': True}))
                        (folder/'resources.json').write_text(json.dumps({'elapsed_seconds': 100}))
                        rounds.append((seed, arm, r))
                if mode == 'test':
                    self.assertEqual(len(rounds), 48)  # Test never opened early.
                (output/'result.json').write_text(json.dumps({'status': 'complete'}))
            with patch.object(sys, 'argv', argv), patch('actor.ab_train.verify_freeze', return_value={'protocol': self.protocol}), patch('actor.ab_v2_run.subprocess.run', side_effect=execute):
                main()
                self.assertEqual(len(calls), 24)
                self.assertEqual(len(set(rounds)), 48)
                calls.clear()
                with patch.object(sys, 'argv', argv+['--resume']):
                    main()
                self.assertEqual(calls, [])
                numeric_receipt = json.loads((base/'runs/numerics/completed.json').read_text())
                Path(numeric_receipt['output'], 'result.json').write_text('{}')
                with patch.object(sys, 'argv', argv+['--resume']), self.assertRaises(ValueError):
                    main()


if __name__ == '__main__':
    unittest.main()
