"""Targeted P0 regressions: historical syntax, token budgets and pinned shards."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .model_identity import verify_base
from .protocol_audit import CATEGORIES, failures
from .repo_environment import ROOT, RepositoryEnvironment, sandbox_command
from .schema import digest, file_sha


class PreparationTests(unittest.TestCase):
    def parser(self):
        return object.__new__(RepositoryEnvironment)

    def test_all_historical_failures_only_one_deterministic_read_batch(self):
        rows = failures(ROOT / 'reports/multifile-gigpo-001/final/steps.jsonl')
        self.assertEqual(len(rows), 25)
        accepted = []
        for s in rows:
            key = (s['episode_id'], s['step_id'])
            self.assertEqual(sum(key in keys for keys in CATEGORIES.values()), 1)
            try:
                action = self.parser().parse(s['raw_assistant_text'])
            except ValueError:
                continue
            accepted.append(key)
            self.assertEqual(action, {'name': 'read_files', 'arguments': {'reads': [
                {'name': 'read_file', 'arguments': {'path': 'boltons/dictutils.py'}},
                {'name': 'read_file', 'arguments': {'path': 'boltons/urlutils.py'}}]}})
        self.assertEqual(accepted, [('e002', 0)])

    def test_read_batch_executes_exact_reads_without_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / 'a.py').write_text('x = 1\n')
            (work / 'b.py').write_text('y = 2\n')
            env = RepositoryEnvironment({}, work, {})
            result = env.dispatch(work, env.parse('READ a.py\nREAD b.py'))
            self.assertEqual(result['exit_code'], 0)
            self.assertEqual(len(result['read_results']), 2)
            self.assertEqual((work / 'a.py').read_text(), 'x = 1\n')
            for invalid in ('READ a.py\nTEST', 'READ a.py\nEDIT b.py f', 'TEST\nFINISH'):
                with self.assertRaises(ValueError):
                    env.parse(invalid)
            denied = env.dispatch(work, env.parse('READ ../secret\nREAD a.py'))
            self.assertEqual(denied['exit_code'], 1)

    def test_sharded_weights_and_metadata_reject_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'one.safetensors').write_bytes(b'fixture-not-model')
            index = json.dumps({'weight_map': {'weight': 'one.safetensors'}}).encode()
            (path / 'model.safetensors.index.json').write_bytes(index)
            config = {'base_files_sha256': {'one.safetensors': file_sha(path / 'one.safetensors')},
                'metadata_git_blobs': {'model.safetensors.index.json':
                    hashlib.sha1(f'blob {len(index)}\0'.encode() + index).hexdigest()}}
            self.assertEqual(verify_base(path, config), digest(config['base_files_sha256']))
            (path / 'model.safetensors.index.json').write_text('{}')
            with self.assertRaises((ValueError, KeyError)):
                verify_base(path, config)
            (path / 'model.safetensors.index.json').write_bytes(index)
            (path / 'one.safetensors').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                verify_base(path, config)

    def test_linux_sandbox_command_requires_isolation(self):
        with patch('actor.repo_environment.sys.platform', 'linux'), patch('actor.repo_environment.shutil.which', return_value=None):
            with self.assertRaises(OSError):
                sandbox_command(Path('/tmp/repo'), ROOT / 'actor/repo_public_harness.py', {'task_id': 'fixture'}, 'public', Path('/tmp'))
        with patch('actor.repo_environment.sys.platform', 'linux'), patch('actor.repo_environment.shutil.which', return_value='/usr/bin/bwrap'):
            command = sandbox_command(Path('/tmp/repo'), ROOT / 'actor/repo_public_harness.py', {'task_id': 'fixture'}, 'public', Path('/tmp'))
            self.assertIn('--unshare-all', command)
            self.assertIn('--clearenv', command)
            self.assertIn('--cap-drop', command)
            self.assertNotIn(str(ROOT), command)

    def test_episode_token_pool_caps_generation_and_anchor(self):
        # Synthetic tiny numerical fixture only, no pretrained sampling or reward training.
        from .multistep import collect_episode, snapshot
        from .tests import tiny_actor
        actor = tiny_actor()
        actor.config['max_context_tokens'] = 2048
        original_generate = actor.generate
        observed_caps = []

        def generate(*args, **kwargs):
            observed_caps.append(kwargs['sampling']['max_new_tokens'])
            return original_generate(*args, **kwargs)

        actor.generate = generate

        class FixtureEnvironment:
            tools = []
            system = 't1'
            runtime = {'protocol': 'synthetic-test-only'}
            budget = {'max_episode_generated_tokens': 5, 'tool_timeout_seconds': 1,
                      'max_file_bytes': 100, 'max_tool_output_chars': 100}

            def initialize(self, work):
                (work / 'solution.py').write_text('fixture')
                return 't2'

            observe = staticmethod(snapshot)

            def repository_identity(self, initial):
                return {'task_id': 'fixture', 'initial_tree_sha256': digest(initial)}

            def parse(self, text):
                raise ValueError('synthetic invalid action')

            def terminal_grade(self, work):
                return {'status': 'graded', 'reward': 0., 'evidence': {'kind': 'synthetic-test-only'}}

        with tempfile.TemporaryDirectory() as tmp:
            steps, summary = collect_episode(actor, {'task_id': 'fixture'}, Path(tmp),
                batch_id='fixture', episode_id='fixture', seed=7, max_steps=16,
                max_tokens=3, environment=FixtureEnvironment())
        self.assertEqual(summary['termination'], 'episode_token_limit')
        self.assertEqual(sum(len(s['generated_token_ids']) for s in steps), 5)
        self.assertEqual(observed_caps[0], 3)
        self.assertLessEqual(observed_caps[-1], 3)
        self.assertEqual(steps[-1]['budget_after']['episode_generated_tokens_remaining'], 0)
        self.assertIn('shared episode', steps[0]['decision_anchor_payload']['budget']['token_budget_semantics'])

    def test_session_deadline_is_not_swallowed_as_candidate_tool_error(self):
        from .pilot_7b import PilotDeadline, timeout
        with self.assertRaises(PilotDeadline):
            timeout()
        with tempfile.TemporaryDirectory() as tmp:
            env = RepositoryEnvironment({}, Path(tmp), {})
            with patch('actor.repo_environment.grade', side_effect=PilotDeadline('test deadline')):
                with self.assertRaises(PilotDeadline):
                    env.dispatch(Path(tmp), env.parse('TEST'))

    def test_combined_edit_feedback_does_not_apply_partial_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = 'def f():\n    return 0\n'
            (root / 'a.py').write_text(source)
            env = RepositoryEnvironment({'editable_paths': ['a.py']}, root, {})
            action = env.parse('EDIT a.py f\ndef f():\n    return 1\n\nEDIT a.py f\ndef f():\n    return 2')
            result = env.dispatch(root, action)
            self.assertEqual(result['status'], 'tool_error')
            self.assertIn('ONE complete replacement function', result['stderr'])
            self.assertEqual((root / 'a.py').read_text(), source)

    def test_cuda_arithmetic_controls_cannot_change_silently(self):
        import torch
        from .transport import Actor
        actor = object.__new__(Actor)
        controls = {'allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'allow_bf16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}
        actor.base_identity = {'cuda_numerical_controls': controls}
        actor.assert_numerical_controls()
        controls['allow_tf32'] = not controls['allow_tf32']
        with self.assertRaises(RuntimeError):
            actor.assert_numerical_controls()


if __name__ == '__main__':
    unittest.main()
