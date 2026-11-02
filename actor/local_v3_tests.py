"""Targeted new-runner semantics only; no model/CUDA/checkpoint acceptance reruns."""
import argparse
import ast
import io
import json
from pathlib import Path
import subprocess
import unittest

from .local_v3 import PROTOCOL, paired_commands, roster, signal_metrics
from .local_v3_tasks import tasks
from .ab_prepare import code_hashes
from .repo_environment import ROOT
from .schema import write_new


def fixture():
    steps, episodes = [], []
    for row in roster(json.loads(PROTOCOL.read_text()), tasks()):
        i = int(row['episode_id'][1:])
        success = i in (0, 4)
        e = {**row, 'reward': float(success), 'termination': 'actor_finish' if success else 'decision_limit',
             'evidence': {'test_results': {'successful': success}}}
        episodes.append(e)
        for index, name in enumerate(['read_file', 'edit_function', 'run_tests']+(['finish'] if success else [])):
            steps.append({'episode_id': e['episode_id'], 'step_id': index, 'environment_state_id': 'state',
                'raw_assistant_text': name, 'actual_tool_arguments': {'name': name, 'arguments': {}},
                'generated_token_ids': [1], 'tool_output_evidence': [{'status': 'ok', 'stderr': '',
                    'changed_files': ['source.py'] if name == 'edit_function' else []}]})
    return steps, episodes


class LocalRunnerTests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads(PROTOCOL.read_text())

    def test_complete_roster_disjoint_decision_seeds(self):
        rows = roster(self.protocol, tasks())
        self.assertEqual(len(rows), 16)
        seeds = [r['seed']+i for r in rows for i in range(12)]
        self.assertEqual(len(seeds), len(set(seeds)))
        train = {20310101+r*100000+e*100+i for r in range(2) for e in range(24) for i in range(12)}
        dev = {20310101+10000000+e*100+i for e in range(12) for i in range(12)}
        self.assertFalse(set(seeds) & (train | dev))
        self.assertEqual(len({t['repair_family'] for t in tasks() if t['split'] == 'train'}), 4)

    def test_budget_and_parse_rates_do_not_veto_signal(self):
        steps, episodes = fixture()
        # Keep e001 a real semantic failure; add format failures elsewhere.
        for e in episodes:
            if e['episode_id'] in ('e000', 'e001', 'e004'):
                continue
            for i in range(3):
                steps.append({'episode_id': e['episode_id'], 'step_id': 3+i, 'environment_state_id': 'state',
                    'raw_assistant_text': 'not an action', 'actual_tool_arguments': None,
                    'generated_token_ids': [1], 'tool_output_evidence': [{'status': 'invalid_action',
                        'stderr': 'format', 'changed_files': []}]})
        result = signal_metrics(steps, episodes, self.protocol)
        self.assertGreater(result['parse_failure_fraction'], .2)
        self.assertGreater(result['budget_exhaustion_fraction'], .25)
        self.assertTrue(result['task_signal_observed'])
        self.assertIn('e001', result['semantic_failure_episodes'])

    def test_no_mixed_reward_no_signal(self):
        steps, episodes = fixture()
        for e in episodes:
            e['reward'] = 0.
        self.assertFalse(signal_metrics(steps, episodes, self.protocol)['task_signal_observed'])

    def test_parser_failures_are_not_semantic_failures(self):
        steps, episodes = fixture()
        for s in steps:
            if s['episode_id'] not in ('e000', 'e004') and s['actual_tool_arguments']['name'] == 'edit_function':
                s['actual_tool_arguments'] = None
                s['tool_output_evidence'][0].update(status='invalid_action', changed_files=[])
        result = signal_metrics(steps, episodes, self.protocol)
        self.assertEqual(result['semantic_failure_episodes'], [])
        self.assertFalse(result['task_signal_observed'])

    def test_private_process_exit_is_not_proven_semantic_failure(self):
        steps, episodes = fixture()
        for e in episodes:
            if not e['reward']:
                e['evidence']['test_results'] = None
        self.assertFalse(signal_metrics(steps, episodes, self.protocol)['task_signal_observed'])

    def test_no_finish_and_incomplete_roster_not_accepted(self):
        steps, episodes = fixture()
        steps = [s for s in steps if s['actual_tool_arguments']['name'] != 'finish']
        self.assertFalse(signal_metrics(steps, episodes, self.protocol)['task_signal_observed'])
        self.assertFalse(signal_metrics(*fixture()[:1], episodes[:-1], self.protocol)['task_signal_observed'])

    def test_paired_plan_stops_after_two_arms_without_test(self):
        commands = paired_commands(Path('freeze'), Path('model'), Path('output'), 2.15, self.protocol)
        self.assertEqual([name for name, _ in commands], ['common', 'A', 'B'])
        for name, command in commands[1:]:
            self.assertEqual(command[command.index('--until-round')+1], '2')
            self.assertNotIn('test', command)
            self.assertNotIn('--resume-from', command)

    def test_existing_action_parser_executor_and_system_unchanged(self):
        old = subprocess.check_output(['git', 'show', '341bf1c:actor/repo_environment.py'], cwd=ROOT, text=True)
        new = (ROOT/'actor/repo_environment.py').read_text()
        def methods(source):
            tree = ast.parse(source)
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RepositoryEnvironment')
            return {n.name: ast.dump(n, include_attributes=False) for n in cls.body if isinstance(n, ast.FunctionDef)}
        before, after = methods(old), methods(new)
        for name in ('parse', 'dispatch', 'initialize', 'observe', 'terminal_grade'):
            self.assertEqual(before[name], after[name])
        # Only suite routing changes; the System construction bytes stay intact.
        self.assertEqual(old[old.index('PROTOCOL ='):old.index('\ndef extract')],
                         new[new.index('PROTOCOL ='):new.index('\ndef extract')])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(LocalRunnerTests))
    report = {'passed': result.wasSuccessful(), 'tests_run': result.testsRun, 'details': stream.getvalue(),
              'no_model_or_gpu': True, 'code_sha256': code_hashes()}
    write_new(args.output, report)
    print(stream.getvalue())
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
