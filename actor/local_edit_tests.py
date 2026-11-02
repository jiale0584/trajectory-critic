"""Focused file-transaction, state-fork, rollout and zero-update comparison checks."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from .anchors import audit_payload
from .local_edit import ActionError, LocalEditEnvironment, parse
from .repo_environment import snapshot
from .schema import digest, validate, write_new

ROOT = Path(__file__).resolve().parents[1]
BUDGET = json.loads((ROOT/'actor/protocol_compare.json').read_text())['budget']


def edit(path, old, new):
    return f'EDIT {path}\n<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE'


class LocalEditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.work = self.base/'work'
        self.work.mkdir()
        (self.work/'a.py').write_text('value = 1\nclass Thing:\n    x = 2\n')
        (self.work/'b.py').write_text('other = 3\n')
        self.task = {'task_id': 'fixture', 'editable_paths': ['a.py', 'b.py'],
            'repository': 'fixture', 'revision': 'fixture'}
        self.env = LocalEditEnvironment(self.task, self.base, {})
        self.env.budget = BUDGET

    def dispatch(self, text):
        return self.env.dispatch(self.work, self.env.parse(text))

    def test_read_range_search_and_read_only_state(self):
        before = snapshot(self.work)
        out = self.dispatch('READ a.py 2 3')
        self.assertIn('2: class Thing:', out['stdout'])
        self.assertNotIn('1: value', out['stdout'])
        hits = json.loads(self.dispatch('SEARCH . x =')['stdout'])['hits']
        self.assertEqual((hits[0]['path'], hits[0]['line']), ('a.py', 3))
        self.assertEqual(snapshot(self.work), before)
        self.assertEqual(self.dispatch('READ a.py 99 100')['error']['code'], 'invalid_range')

    def test_interrupted_commit_rolls_back_and_propagates(self):
        before = snapshot(self.work)
        import os
        replace = os.replace
        calls = []
        def interrupt_second(source, dest):
            calls.append(dest)
            if len(calls) == 2:
                raise RuntimeError('session deadline')
            return replace(source, dest)
        with patch('actor.local_edit.os.replace', side_effect=interrupt_second):
            with self.assertRaisesRegex(RuntimeError, 'session deadline'):
                self.dispatch(edit('a.py', 'value = 1', 'value = 9')+'\n'+edit('b.py', 'other = 3', 'other = 9'))
        self.assertEqual(snapshot(self.work), before)

    def test_multifile_sequential_import_and_class_edits(self):
        action = '\n'.join([edit('a.py', 'value = 1', 'import math\nvalue = 4'),
            edit('a.py', '    x = 2', '    x = 5'), edit('b.py', 'other = 3', 'other = 6')])
        result = self.dispatch(action)
        self.assertEqual(result['transaction']['blocks'], 3)
        self.assertEqual(result['transaction']['changed_files'], ['a.py', 'b.py'])
        self.assertTrue((self.work/'a.py').read_text().startswith('import math'))
        self.assertIn('    x = 5', (self.work/'a.py').read_text())
        # The second block explicitly sees the tentative result of the first.
        result = self.dispatch(edit('b.py', 'other = 6', 'other = 7')+'\n'+edit('b.py', 'other = 7', 'other = 8'))
        self.assertEqual(result['status'], 'ok')
        self.assertEqual((self.work/'b.py').read_text(), 'other = 8\n')

    def test_bounded_read_and_literal_search(self):
        (self.work/'a.py').write_text(''.join(f'number_{i} = {i}\n' for i in range(1, 301)))
        out = self.dispatch('READ a.py 1 300')['stdout']
        self.assertIn('lines 1-120 of 300', out)
        self.assertNotIn('121: ', out)
        # Literal text is not interpreted as a regex.
        self.assertEqual(json.loads(self.dispatch('SEARCH a.py .*')['stdout'])['hits'], [])
        action = parse('```python\n'+edit('b.py', 'other = 3', 'token = "<|im_end|>"')+'\n```')
        self.assertIn('<|im_end|>', action['arguments']['blocks'][0]['new'])

    def test_atomic_validation_zero_multiple_and_overlapping_matches(self):
        for old in ('missing', 'a'):
            (self.work/'b.py').write_text('aaaa\n')
            before = snapshot(self.work)
            result = self.dispatch(edit('a.py', 'value = 1', 'value = 9')+'\n'+edit('b.py', old, 'z'))
            self.assertEqual(result['status'], 'tool_error')
            self.assertEqual(snapshot(self.work), before)
            self.assertEqual(result['error']['code'], 'match_not_found' if old == 'missing' else 'match_not_unique')
        self.assertEqual(self.dispatch(edit('b.py', 'aaa', 'x'))['error']['matches'], 2)

    def test_io_failure_rolls_back_all_files_and_cleans_staging(self):
        before = snapshot(self.work)
        import os
        replace = os.replace
        calls = []
        def fail_second(source, dest):
            calls.append(dest)
            if len(calls) == 2:
                raise OSError('controlled write failure')
            return replace(source, dest)
        with patch('actor.local_edit.os.replace', side_effect=fail_second):
            result = self.dispatch(edit('a.py', 'value = 1', 'value = 9')+'\n'+edit('b.py', 'other = 3', 'other = 9'))
        self.assertEqual(result['error']['code'], 'commit_failed')
        self.assertEqual(snapshot(self.work), before)

    def test_paths_symlinks_noneditable_and_size_limit(self):
        for path in ('../escape.py', '/tmp/escape.py', '.git/config', 'unknown.py'):
            self.assertEqual(self.dispatch('READ '+path)['status'], 'tool_error')
        (self.work/'test.py').write_text('untouchable')
        self.assertEqual(self.dispatch(edit('test.py', 'untouchable', 'changed'))['error']['code'], 'not_editable')
        (self.work/'link.py').symlink_to('a.py')
        self.assertEqual(self.dispatch('READ link.py')['error']['code'], 'invalid_path')
        before = snapshot(self.work)
        self.env.budget = dict(BUDGET, max_file_bytes=40)
        self.assertEqual(self.dispatch(edit('b.py', 'other = 3', 'x'*41))['error']['code'], 'file_too_large')
        self.assertEqual(snapshot(self.work), before)

    def test_parser_boundary_no_inference_and_deletion(self):
        for text in ('EDIT a.py Thing\ndef Thing():\n    pass', 'def f():\n    pass',
                     edit('a.py', 'value = 1', 'value = 2')+'\nTEST',
                     'Here is the edit:\n'+edit('a.py', 'value = 1', 'value = 2')):
            with self.assertRaises(ActionError):
                parse(text)
        with self.assertRaises(ActionError):
            parse(edit('a.py', '', 'insert'))
        self.assertEqual(self.dispatch('```text\n'+edit('a.py', 'value = 1\n', '')+'\n```')['status'], 'ok')
        self.assertTrue((self.work/'a.py').read_text().startswith('class Thing'))

    def test_boundary_restores_files_context_budget_and_candidate_forks(self):
        messages = [{'role': 'user', 'content': 'fixture'}, {'role': 'tool', 'content': 'real observation'}]
        budget = {'decisions_remaining': 10, 'episode_generated_tokens_remaining': 4000}
        boundary = self.base/'boundary.json'
        self.env.save_boundary(self.work, boundary, messages, budget, {'next_step': 2})
        before = snapshot(self.work)
        hashes = []
        for value in (5, 6):
            restored = self.base/f'fork-{value}'
            restored.mkdir()
            state = self.env.restore_boundary(boundary, restored)
            self.assertEqual(snapshot(restored), before)
            self.assertEqual(state['messages'], messages)
            self.assertEqual(state['budget'], budget)
            self.env.dispatch(restored, parse(edit('a.py', 'value = 1', f'value = {value}')))
            hashes.append(digest(snapshot(restored)))
        self.assertNotEqual(*hashes)
        self.assertEqual(snapshot(self.work), before)
        # Corrupt one blob: restoration must not silently accept it.
        first = next((self.base/'blobs').iterdir())
        first.write_text('corrupt')
        destination = self.base/'invalid'
        destination.mkdir()
        with self.assertRaises(ValueError):
            self.env.restore_boundary(boundary, destination)

    def test_real_rollout_schema_anchors_numeric_mask_and_gradient_update(self):
        from .tests import tiny_actor
        from .multistep import collect_episode, audit_context
        from .train_step import update, make_optimizer
        from .numeric_filter import RULE
        from .transport import tokenizer_sha
        from .gigpo import estimate, config
        actor = tiny_actor()
        actor.config['max_context_tokens'] = 4096
        # Add action words to the tiny numerical fixture, NOT to a real model tokenizer.
        edit_action = edit('a.py', 'value = 1', 'value = 2')
        actor.tokenizer.add_tokens(['READ', 'a.py', 'FINISH', edit_action])
        actor.tokenizer.add_special_tokens({'eos_token': '<|im_end|>'})
        actor.model.resize_token_embeddings(len(actor.tokenizer), mean_resizing=False)
        actor.tokenizer_sha = tokenizer_sha(actor.tokenizer)
        actor.snapshot_behavior()
        actions = iter(['READ a.py', edit_action, 'FINISH', 'READ a.py', edit_action, 'FINISH'])
        generate = actor.generate
        originals = []
        def scripted(messages, **kwargs):
            # Force known token IDs only for a controlled CPU schema/gradient fixture.
            text = next(actions)
            ids = actor.tokenizer.encode(text, add_special_tokens=False) + [actor.tokenizer.eos_token_id]
            with patch('actor.transport.torch.multinomial', side_effect=[torch.tensor([i]) for i in ids]):
                step = generate(messages, **kwargs)
            self.assertEqual(step['raw_assistant_text'].replace('<|im_end|>', '').strip(), text)
            originals.append(copy.deepcopy(step['behavior_token_logprobs']))
            return step
        class Fixture(LocalEditEnvironment):
            def initialize(inner, work):
                (work/'a.py').write_text('value = 1\n')
                return 'fixture'
            def terminal_grade(inner, work):
                return {'status': 'graded', 'reward': float(inner.reward), 'evidence': {'fixture_only': True}}
        all_steps, episodes = [], []
        with patch.object(actor, 'generate', side_effect=scripted), patch('sys.stdout', new_callable=io.StringIO):
            for i in range(2):
                output = self.base/f'rollout-{i}'
                output.mkdir()
                env = Fixture(self.task, output, {})
                env.budget, env.reward = BUDGET, i
                steps, episode = collect_episode(actor, self.task, output, batch_id='fixture', episode_id=f'e{i}',
                    seed=100+i*100, max_steps=12, max_tokens=768, environment=env)
                all_steps.extend(steps)
                episodes.append(episode)
        for step in all_steps:
            validate(step)
            audit_payload(step)
            self.assertEqual(step['action_protocol'], self.env.runtime['protocol'])
            self.assertEqual(sum(step['generated_token_mask']), len(step['generated_token_ids']))
            self.assertIn('Remaining:', step['observation_message']['content'])
            self.assertTrue(step['environment_boundary_file'])
        audit_context(actor, all_steps)
        self.assertEqual(sum(bool(s['tool_output_evidence'][0]['changed_files']) for s in all_steps), 2)
        advantage = estimate(all_steps, config())['combined']
        # Mask a real target position while preserving original generated evidence.
        masks = [[True]*len(s['generated_token_ids']) for s in all_steps]
        masks[0][0] = False
        result = update(actor, make_optimizer(actor), all_steps, advantage, numeric_rule=RULE, training_masks=masks)
        # Explicitly masked fixture target; all other positions remain trainable.
        self.assertTrue(result['optimizer_step'])
        self.assertEqual([s['behavior_token_logprobs'] for s in all_steps], originals)
        self.assertEqual(result['anomalous_tokens'], 1)

    def test_comparison_pairs_and_metrics_do_not_call_update(self):
        from .protocol_compare import schedule, metrics, screen
        protocol = json.loads((ROOT/'actor/protocol_compare.json').read_text())
        rows = schedule(protocol)
        self.assertEqual(len(rows), 16)
        for i in range(0, 16, 2):
            self.assertEqual(rows[i]['seed'], rows[i+1]['seed'])
            self.assertEqual({rows[i]['protocol_label'], rows[i+1]['protocol_label']}, {'A', 'C'})
        # Successful public TEST is neither a private success nor a tool dispatch failure.
        step = {'actual_tool_arguments': {'name': 'run_tests', 'arguments': {}}, 'episode_id': 'e',
            'tool_output_evidence': [{'status': 'ok', 'test_evidence': {'reward': 1.}, 'changed_files': []}],
            'generated_token_ids': [1]}
        result = metrics([step], [{'episode_id': 'e', 'task_id': 't', 'reward': 0., 'termination': 'decision_limit'}])
        self.assertEqual(result['private_success_rate'], 0.)
        self.assertEqual(result['public_test_passes'], 1)
        self.assertEqual(result['tool_error_rate'], 0.)
        self.assertFalse(screen(protocol, {'A': result, 'C': result})['worth_further_validation'])

    def test_fixed_runner_sixteen_episodes_one_actor_zero_updates(self):
        from types import SimpleNamespace
        import peft
        import transformers
        from .protocol_compare import run, schedule
        protocol = json.loads((ROOT/'actor/protocol_compare.json').read_text())
        # Mock hardware/model only. Exercise the real frozen-order runner and aggregation.
        protocol['runtime_versions'] = {'torch': torch.__version__, 'cuda': torch.version.cuda,
            'transformers': transformers.__version__, 'peft': peft.__version__}
        tasks = json.loads((ROOT/protocol['task_manifest']).read_text())['tasks'][:4]
        frozen = {'protocol': protocol, 'config': {'seed': 1}, 'schedule': schedule(protocol),
            'tasks': tasks, 'frozen_tasks': {t['task_id']: {} for t in tasks}, 'numeric_rule': {},
            'reused_isolation': {'sandbox_backend': 'bubblewrap', 'linux_isolation_probe': {'reused': True}}}
        freeze_path = self.base/'definition.json'
        write_new(freeze_path, frozen)
        actor = SimpleNamespace(version=lambda name='default': name, update_index=0,
            base_identity={'fixture_only': True}, tokenizer_sha='fixture')
        calls = []
        def collect(actor, task, directory, **kwargs):
            calls.append((kwargs['episode_id'], kwargs['seed'], type(kwargs['environment']).__name__))
            step = {'actual_tool_arguments': {'name': 'finish', 'arguments': {}},
                'episode_id': kwargs['episode_id'], 'generated_token_ids': [1],
                'tool_output_evidence': [{'status': 'ok', 'changed_files': []}]}
            episode = {'episode_id': kwargs['episode_id'], 'task_id': task['task_id'],
                'reward': 0., 'termination': 'actor_finish'}
            return [step], episode
        with patch('actor.protocol_compare.verify_definition', return_value=frozen), \
             patch('actor.protocol_compare.platform.system', return_value='Linux'), \
             patch.dict('os.environ', {'TC_REPO_SANDBOX': 'bubblewrap'}), \
             patch('actor.transport.Actor.load', return_value=actor) as load, \
             patch('actor.multistep.collect_episode', side_effect=collect), \
             patch('actor.multistep.audit_context', return_value={}), \
             patch('actor.numeric_filter.probability_audit', return_value={'passed': True}), \
             patch('actor.gigpo.estimate', return_value={}), \
             patch('actor.train_step.update', side_effect=AssertionError('comparison must not update')):
            run(freeze_path, self.base/'unused-model', self.base/'comparison')
        load.assert_called_once()
        self.assertEqual([(r['episode_id'], r['seed']) for r in frozen['schedule']], [(e, s) for e, s, _ in calls])
        self.assertEqual(sum(cls == 'LocalEditEnvironment' for _, _, cls in calls), 8)
        report = json.loads((self.base/'comparison/results.json').read_text())
        self.assertEqual(report['episodes'], 16)
        self.assertEqual(report['optimizer_steps'], 0)
        self.assertEqual(report['protocol_results']['C']['episodes'], 8)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(LocalEditTests))
    if args.output:
        from .ab_prepare import code_hashes
        write_new(args.output, {'schema': 'tc-local-edit-tests-v1', 'tests': result.testsRun,
            'passed': result.wasSuccessful(), 'failures': len(result.failures), 'errors': len(result.errors),
            'code_sha256': code_hashes(),
            'CPU_fixture_not_7B_success_evidence': True})
    raise SystemExit(not result.wasSuccessful())
