"""Minimal CPU checks for direct exploratory execution and measured gradients."""
import argparse
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from .ab_prepare import code_hashes
from .ab_train import train_round
from .checkpoint import state_sha
from .local_v31 import PROTOCOL, diagnostics, read, select_context, summarize
from .local_v31_gradients import attributed_update
from .local_v3 import paired_commands
from .local_v3_tests import fixture
from .numeric_filter import RULE
from .schema import behavior_hash, write_new
from .tests import tiny_actor, sample
from .train_step import make_optimizer, update


class ExploratoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_largest_feasible_selected_once_only_oom_falls_back(self):
        calls = []
        def probe(n):
            calls.append(n)
            return {'passed': n <= 7168, 'oom': n > 7168}
        self.assertEqual(select_context(read(PROTOCOL), probe), 7168)
        self.assertEqual(calls, [8192, 7168])
        with self.assertRaisesRegex(RuntimeError, 'non-OOM'):
            select_context(read(PROTOCOL), lambda n: {'passed': False})
        with self.assertRaisesRegex(RuntimeError, 'no feasible'):
            select_context(read(PROTOCOL), lambda n: {'passed': False, 'oom': True})

    def test_no_calibration_or_test_or_performance_gate_in_plan(self):
        p = read(PROTOCOL)
        self.assertNotIn('calibration', p)
        commands = paired_commands(Path('freeze'), Path('model'), Path('runs'), 2.15, p)
        self.assertEqual([n for n, _ in commands], ['common', 'A', 'B'])
        self.assertEqual(p['rounds']*2*p['budget']['samples_per_task']*4, 96)
        self.assertEqual(len(p['dev_evaluation_rounds'])*2*p['dev_samples_per_task']*3, 48)
        self.assertEqual([p['budget'][k] for k in ('max_steps', 'max_new_tokens', 'max_episode_generated_tokens')], [16, 1024, 8192])
        steps, episodes = fixture()
        for e in episodes:
            e['reward'] = 0.
        d = diagnostics(steps, episodes)
        self.assertNotIn('signal_checks', d)
        self.assertNotIn('task_signal_observed', d)
        self.assertTrue(d['quality_metrics_are_diagnostics_only'])

    def test_filtered_capture_does_not_change_actual_update_and_attributes_states(self):
        actor = tiny_actor()
        steps = []
        for i, env in enumerate(['initial', 'initial', 'changed']):
            s = sample(actor, step=i)
            s['environment_only_sha256'] = env
            steps.append(s)
        optimizer = make_optimizer(actor)
        before = copy.deepcopy(actor.model.state_dict())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = attributed_update(actor, optimizer, steps, [1., 1., 1.],
                [1., 2., 3.], RULE, [[True]*len(s['generated_token_ids']) for s in steps], out)
            report = read(out/'gradient-comparison.json')
            self.assertTrue(result['optimizer_step'])
            self.assertTrue(report['comparable'])
            self.assertGreater(report['gradient_difference_l2'], 0)
            self.assertLess(report['category_sum_vs_total_difference_residual_l2'], 1e-5)
            self.assertEqual(len(report['category_differences']), 3)
            for s in report['per_step']:
                self.assertLess(s['linearity_norm_error'], 1e-5)
            expected = {k: v.clone() for k, v in actor.model.state_dict().items()}
        # Independent direct existing update must produce the same parameters.
        actor.model.load_state_dict(before)
        actor.update_index = 0
        direct = update(actor, make_optimizer(actor), steps, [1., 2., 3.], numeric_rule=RULE)
        self.assertTrue(direct['optimizer_step'])
        for k, v in actor.model.state_dict().items():
            torch.testing.assert_close(v, expected[k], atol=0, rtol=0)

    def test_zero_round_then_fresh_nonzero_round_real_optimizer(self):
        actor = tiny_actor()
        optimizer = make_optimizer(actor)
        protocol = read(PROTOCOL)
        initial = actor.version(), state_sha(optimizer.state_dict())
        frozen = {'protocol': protocol, 'gigpo': {}}
        with tempfile.TemporaryDirectory() as tmp:
            for r, advantage in enumerate([0., 1.]):
                s = sample(actor)
                s['environment_only_sha256'] = 'initial'
                s['tool_output_evidence'] = [{'status': 'invalid_action', 'stderr': '', 'changed_files': []}]
                s['actual_tool_arguments'] = None
                episode = {'reward': 0., 'task_id': s['task_id'], 'episode_id': s['episode_id'],
                    'termination': 'decision_limit', 'evidence': {'test_results': None}}
                out = Path(tmp)/f'round-{r}'
                out.mkdir()
                with patch('actor.ab_train.collect', return_value=([s], [episode])), \
                     patch('actor.ab_train.estimate', return_value={'A_E': [advantage], 'combined': [advantage], 'statistics': {}}), \
                     patch('actor.ab_train.audit_context', return_value={}):
                    result = train_round(actor, optimizer, frozen, out, 123, r, 'B')
                self.assertEqual(result['optimizer_step'], bool(r))
                if not r:
                    self.assertEqual((actor.version(), state_sha(optimizer.state_dict())), initial)
            self.assertEqual(actor.update_index, 1)

    def test_complete_counts_even_when_both_arms_all_skipped_and_dev_worse(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for arm in ('A', 'B'):
                (out/arm).mkdir()
                write_new(out/arm/'initial-state.json', {'actor': 'raw', 'optimizer_sha256': 'empty'})
                for r in (0, 1):
                    folder = out/arm/f'round-{r:03d}'
                    folder.mkdir()
                    write_new(folder/'result.json', {'round': r, 'episodes': 24, 'optimizer_step': False})
                for r in (0, 2):
                    folder = out/arm/f'dev-{r:03d}'
                    folder.mkdir()
                    write_new(folder/'metrics.json', {'round': r, 'episodes': 12, 'macro_pass_at_1': 1.-r/2})
            result = summarize(out)
            self.assertEqual(result['optimizer_steps_per_arm'], {'A': 0, 'B': 0})
            self.assertFalse(result['quality_gates_applied'])

    def test_direct_session_reaches_B_after_zero_A_without_calibration(self):
        from .local_v31 import RAW, run, verify_archive_payload
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            definition = base/'definition.json'
            write_new(definition, {})
            out = base/'paired'
            def bind(folder, context, probe):
                self.assertEqual(context, 8192)
                write_new(folder/'freeze.json', {})
                return folder/'freeze.json'
            def execute(command, **kwargs):
                module = command[command.index('-m')+1]
                mode = command[command.index(module)+1]
                calls.append((module, mode))
                target = Path(command[command.index('--output')+1])
                if mode == 'probe':
                    write_new(target, {'passed': True})
                    return
                target.mkdir()
                if mode == 'init':
                    (target/'checkpoint').mkdir()
                    write_new(target/'checkpoint/manifest.json', {'actor_version': read(RAW)['actor_version']})
                    return
                self.assertEqual(mode, 'train')
                write_new(target/'initial-state.json', {'actor': 'same raw', 'optimizer_sha256': 'empty'})
                for r in (0, 1):
                    folder = target/f'round-{r:03d}'
                    folder.mkdir()
                    write_new(folder/'result.json', {'round': r, 'episodes': 24, 'optimizer_step': False})
                for r in (0, 2):
                    folder = target/f'dev-{r:03d}'
                    folder.mkdir()
                    write_new(folder/'metrics.json', {'round': r, 'episodes': 12, 'macro_pass_at_1': 0.})
            with patch('actor.local_v31.verify_definition'), patch('actor.local_v31.DEFINITION', definition), \
                 patch('actor.local_v31.bind', side_effect=bind), \
                 patch('actor.local_v31.subprocess.check_output', return_value='cpu-mock-commit'), \
                 patch('actor.local_v31.subprocess.run', side_effect=execute):
                run(base/'model', out, 2.15)
            self.assertEqual(calls, [('actor.local_v31', 'probe'), ('actor.ab_train', 'init'),
                ('actor.ab_train', 'train'), ('actor.ab_train', 'train')])
            self.assertEqual(read(out/'results.json')['optimizer_steps_per_arm'], {'A': 0, 'B': 0})
            self.assertTrue(read(out/'session-exit.json')['completed'])
            self.assertIn('B/round-001/result.json', read(out/'artifact-manifest.json')['files'])
            verify_archive_payload(out, base/'verified.json')
            self.assertTrue(read(base/'verified.json')['passed'])
            (out/'B/round-001/result.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                verify_archive_payload(out, base/'must-not-verify.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ExploratoryTests))
    write_new(args.output, {'passed': result.wasSuccessful(), 'tests': result.testsRun,
        'details': stream.getvalue(), 'code_sha256': code_hashes(), 'CPU_only': True,
        'GPU_feasibility_and_learning_claimed': False})
    print(stream.getvalue())
    raise SystemExit(not result.wasSuccessful())


if __name__ == '__main__':
    main()
