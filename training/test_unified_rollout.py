import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import ModuleType, SimpleNamespace

from training.unified_rollout import export_with_ledger, trajectory_record


class UnifiedRolloutTests(unittest.TestCase):
    def test_truncated_sampling_probability_is_not_raw_softmax(self):
        import torch
        from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
        from training.generation_trace import decoding_trace, validate_trace
        raw = torch.tensor([[3., 2., 1., 0., -1.]])
        scores = raw.clone()
        for processor in (TemperatureLogitsWarper(.7), TopKLogitsWarper(3), TopPLogitsWarper(.8)):
            scores = processor(torch.tensor([[5]]), scores)
        trace = decoding_trace(SimpleNamespace(sequences=torch.tensor([[5, 0]]), logits=(raw,), scores=(scores,)),
            [5], tokenizer=SimpleNamespace(decode=lambda ids, **kwargs: str(ids)), temperature=.7,
            top_p=.8, top_k=3, identity={'revision': 'pinned'})
        trace.update(response_id='r', tool_call_ids=[])
        validate_trace(trace, 'r', [])
        self.assertFalse(trace['full_support_sampling'])
        self.assertNotEqual(trace['raw_model_logprobs'], trace['behavior_logprobs'])
        self.assertEqual(trace['behavior_logprobs'], trace['decoding_model_logprobs'])

    def test_native_text_actions_are_preserved_without_fabricated_tool_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / 'trajectory.json'
            raw.write_text(json.dumps({'messages': [{'role': 'assistant', 'content': '```bash\nfalse\n```',
                'extra': {'actions': [{'command': 'false'}]}},
                {'role': 'user', 'content': '<returncode>1</returncode><output>real failure</output>'}]}))
            record = trajectory_record({}, raw, None, task={'task_id': 't'}, arm='base', run_id='r')
            self.assertEqual(record['tool_calls'][0]['arguments'], {'command': 'false'})
            self.assertIsNone(record['tool_calls'][0]['id'])
            self.assertEqual(record['messages'][1]['role'], 'user')

    def test_multistep_continuation_uses_new_checkpoint_after_first_action(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.json'
            source.write_text('{"messages": []}')
            raw = root / 'trajectory.json'
            messages = [{'role': 'assistant', 'extra': {'response': {'id': 'first'}}},
                        {'role': 'user', 'content': 'real feedback'},
                        {'role': 'assistant', 'extra': {'response': {'id': 'second'}}}]
            raw.write_text(json.dumps({'messages': messages}))
            cp = root / 'checkpoints/step-0004'
            cp.mkdir(parents=True)
            (cp / 'manifest.json').write_text(json.dumps({'agent': {'api_calls': 4, 'message_count': 2}, 'repo': {}}))
            record = trajectory_record({}, raw, None, task={'task_id': 't'}, arm='base', run_id='r',
                restore_source={'task_id': 't', '_messages': [], 'agent': {'message_count': 0},
                                'checkpoint': {'path': 'original'}},
                source_rollout={'raw_trajectory': str(source)})
            self.assertEqual(record['generations'][0]['environment_checkpoint_before']['path'], 'original')
            self.assertEqual(record['generations'][1]['environment_checkpoint_before']['path'], str(cp))

    def test_raw_and_processed_probabilities_remain_distinct(self):
        import torch
        from training.generation_trace import decoding_trace

        result = SimpleNamespace(sequences=torch.tensor([[4, 1]]),
            logits=(torch.tensor([[3., 1., 0.]]),),
            scores=(torch.tensor([[-float('inf'), 1., 0.]]),))
        tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: str(ids))
        trace = decoding_trace(result, [4], tokenizer=tokenizer, temperature=0.,
                               identity={'revision': 'fixed'}, full_support_sampling=False)
        self.assertEqual(trace['behavior_logprobs'], [0.])
        self.assertAlmostEqual(trace['decoding_model_logprobs'][0], -.3132617, places=6)
        self.assertAlmostEqual(trace['raw_model_logprobs'][0], -2.169846, places=6)

    def test_premature_eos_is_masked_until_native_call_is_complete(self):
        import torch
        from training.recovery_sft_protocol_diagnostic import parse_required_call, suppress_eos_until_native_call

        partial = '<tool_call>\n{"name":"bash","arguments":'
        with self.assertRaises(ValueError):
            parse_required_call(partial)
        scores = torch.zeros((1, 8))
        suppress_eos_until_native_call(scores, [2, 5], call_complete=False)
        self.assertTrue(torch.isneginf(scores[0, 2]))
        self.assertTrue(torch.isneginf(scores[0, 5]))
        self.assertEqual(scores[0, 1].item(), 0.)

        complete = '<tool_call>\n{"name":"bash","arguments":{"command":"git status"}}</tool_call>'
        parse_required_call(complete)
        scores = torch.zeros((1, 8))
        suppress_eos_until_native_call(scores, [2, 5], call_complete=True)
        self.assertEqual(scores[0, 2].item(), 0.)
        self.assertEqual(scores[0, 5].item(), 0.)

    def test_preserves_messages_usage_and_marks_rl_gaps_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'mini-swe-agent.trajectory.json'
            path.write_text(json.dumps({'messages': [
                {'role': 'assistant', 'content': '', 'tool_calls': [{
                    'id': 'call-1', 'function': {'name': 'bash',
                    'arguments': '{"command":"ls"}'}}]},
                {'role': 'tool', 'tool_call_id': 'call-1',
                 'content': '{"returncode":0,"output":"x"}',
                 'extra': {'response': {'usage': {'prompt_tokens': 12,
                                                   'completion_tokens': 4}}}},
            ]}))
            record = trajectory_record(
                {'regrade_reward': 0, 'rollout_reward': 0,
                 'termination_reason': 'Submitted'}, path, None,
                task={'task_id': 'task', 'repository': 'repo'},
                arm='base', run_id='r')
        self.assertEqual(record['tool_calls'][0]['arguments'], {'command': 'ls'})
        self.assertEqual(record['usage']['input_tokens'], 12)
        self.assertEqual(record['usage']['output_tokens'], 4)
        self.assertIsNone(record['generated_token_ids'])
        self.assertFalse(record['rl_metadata']['generation_logprobs_available'])

    def test_decoding_scores_are_aligned_without_a_second_forward(self):
        import torch
        from types import SimpleNamespace
        from training.generation_trace import decoding_trace

        class Tokenizer:
            def decode(self, ids, **kwargs):
                return str(ids)

        result = SimpleNamespace(sequences=torch.tensor([[5, 6, 1, 2]]),
            scores=(torch.tensor([[0., 2., 1.]]), torch.tensor([[0., 1., 2.]])))
        trace = decoding_trace(result, [5, 6], tokenizer=Tokenizer(),
                               temperature=1., identity={'revision': 'fixed'})
        self.assertEqual(trace['generated_token_ids'], [1, 2])
        self.assertEqual(trace['generated_token_mask'], [0, 0, 1, 1])
        self.assertAlmostEqual(trace['behavior_logprobs'][0], -0.40760596, places=6)
        self.assertTrue(trace['full_support_sampling'])
        greedy = decoding_trace(result, [5, 6], tokenizer=Tokenizer(),
                                temperature=0., identity={'revision': 'fixed'})
        self.assertEqual(greedy['behavior_logprobs'], [0., 0.])
        self.assertFalse(greedy['full_support_sampling'])

    def test_trace_response_id_join_and_original_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'mini-swe-agent.trajectory.json'
            messages = [{'role': 'assistant', 'content': '', 'extra': {'response': {
                'id': 'generation-1', 'usage': {'completion_tokens': 1}, 'choices': [
                    {'message': {'tool_calls': [{'id': 'call-1'}]}}]}}},
                {'role': 'tool', 'tool_call_id': 'call-1', 'content': '{"returncode":2,"output":"real stderr"}'}]
            path.write_text(json.dumps({'messages': messages}))
            trace = {'schema': 'tc-native-bash-generation-v1', 'response_id': 'generation-1',
                     'prompt_token_ids': [4], 'generated_token_ids': [8],
                     'input_ids': [4, 8], 'generated_token_mask': [0, 1],
                     'behavior_logprobs': [-.5], 'full_support_sampling': True,
                     'sampling': {'temperature': 1., 'top_p': 1., 'top_k': 0},
                     'tool_call_ids': ['call-1'], 'policy_identity': {'revision': 'fixed'}}
            record = trajectory_record({'regrade_reward': 0}, path, None,
                task={'task_id': 't'}, arm='base', run_id='r',
                generation_records={'generation-1': trace})
            self.assertEqual(record['messages'], messages)
            self.assertEqual(record['generations'][0]['tool_call_ids'], ['call-1'])
            self.assertEqual(record['generated_token_ids'], [[8]])
            self.assertTrue(record['rl_metadata']['cispo_sampling_eligible'])
            self.assertFalse(record['rl_metadata']['direct_legacy_trainer_compatible'])
            record_path = Path(directory) / 'record.json'
            ledger = Path(directory) / 'ledger.jsonl'
            record_path.write_text(json.dumps(record))
            ledger.write_text(json.dumps(trace) + '\n')
            exported = export_with_ledger(record_path, ledger)
            self.assertEqual(json.loads(exported.read_text())['generated_token_ids'], [[8]])
            missing = trajectory_record({'regrade_reward': 0}, path, None,
                task={'task_id': 't'}, arm='base', run_id='r')
            record_path.write_text(json.dumps(missing))
            ledger.write_text('')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                export_with_ledger(record_path, ledger)
            path.write_text('{"messages": []}')
            with self.assertRaisesRegex(ValueError, 'trajectory changed'):
                export_with_ledger(record_path, ledger)

    def test_restore_export_preserves_checkpoint_and_generation_state_identity(self):
        import hashlib
        import sys

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            trace = {'schema': 'tc-native-bash-generation-v1', 'prompt_token_ids': [4],
                'generated_token_ids': [8], 'input_ids': [4, 8],
                'generated_token_mask': [0, 1], 'behavior_logprobs': [0.],
                'decoding_model_logprobs': [-.2], 'full_support_sampling': False,
                'sampling': {'temperature': 0.}, 'tool_call_ids': [],
                'policy_identity': {'revision': 'fixed'}}
            old = dict(trace, response_id='old')
            source_message = {'role': 'assistant', 'content': '', 'extra': {'response': {
                'id': 'old', 'usage': {'completion_tokens': 1}, 'choices': [
                    {'message': {'tool_calls': []}}], 'tc_generation': old}}}
            source_messages = [source_message]
            manifest = {'task_id': 't', 'run_id': 'root', 'step': 3,
                'agent': {'api_calls': 1, 'message_count': 1},
                'repo': {'base_commit': 'abc', 'untracked_files': []}, 'files': {}}
            (checkpoint / 'manifest.json').write_text(json.dumps(manifest))
            (checkpoint / 'agent_state.json').write_text(json.dumps({'messages': source_messages}))
            manifest_sha = hashlib.sha256((checkpoint / 'manifest.json').read_bytes()).hexdigest()
            source_raw = root / 'source-trajectory.json'
            source_raw.write_text(json.dumps({'messages': source_messages}))
            checkpoint_info = {'path': str(checkpoint), 'manifest_sha256': manifest_sha,
                'api_calls': 1, 'message_count': 1, 'repository': manifest['repo']}
            source_record = {'task_id': 't', 'raw_trajectory': str(source_raw),
                'raw_trajectory_sha256': hashlib.sha256(source_raw.read_bytes()).hexdigest(),
                'checkpoints': [checkpoint_info], 'generations': [{
                    'message_index': 0, 'response_id': 'old', 'trace': old, 'tool_call_ids': [],
                    'environment_checkpoint_before': None, 'root_state_identity': 'root:t'}]}
            source_record_path = root / 'root.json'
            source_record_path.write_text(json.dumps(source_record))
            new = dict(trace, response_id='new')
            continuation_message = {'role': 'assistant', 'content': '', 'extra': {'response': {
                'id': 'new', 'usage': {'completion_tokens': 1}, 'choices': [
                    {'message': {'tool_calls': []}}], 'tc_generation': new}}}
            raw = root / 'continuation.json'
            raw.write_text(json.dumps({'messages': source_messages + [continuation_message]}))
            source_descriptor = {'path': str(checkpoint), 'manifest_sha256': manifest_sha,
                'task_id': 't', 'run_id': 'root', 'step': 3, 'api_calls': 1,
                'agent': manifest['agent'], 'repo': manifest['repo'], 'files': {},
                '_messages': source_messages,
                'checkpoint': {'path': str(checkpoint), 'manifest_sha256': manifest_sha,
                    'step': 3, 'api_calls': 1, 'task_id': 't', 'base_commit': 'abc'},
                'source_rollout': str(source_record_path)}
            record = trajectory_record({'regrade_reward': 0}, raw, None,
                task={'task_id': 't'}, arm='base', run_id='restore',
                restore_source=source_descriptor, source_rollout=source_record)
            self.assertEqual(record['generations'][0]['generation_origin'], 'restored_context')
            self.assertEqual(record['generations'][0]['root_state_identity'], 'root:t')
            self.assertEqual(record['generations'][1]['generation_origin'], 'continuation')
            self.assertIsNone(record['generations'][1]['root_state_identity'])
            self.assertEqual(record['generations'][1]['environment_checkpoint_before']['manifest_sha256'], manifest_sha)

            adaptive = ModuleType('adaptive_rollout')
            module = ModuleType('adaptive_rollout.checkpoint')
            def load_checkpoint(path):
                manifest = json.loads((Path(path) / 'manifest.json').read_text())
                state = json.loads((Path(path) / 'agent_state.json').read_text())
                return manifest, state
            module.load_checkpoint = load_checkpoint
            saved = root / 'record.json'
            ledger = root / 'ledger.jsonl'
            saved.write_text(json.dumps(record))
            ledger.write_text(json.dumps(old) + '\n' + json.dumps(new) + '\n')
            with patch.dict(sys.modules, {'adaptive_rollout': adaptive,
                                          'adaptive_rollout.checkpoint': module}):
                exported = json.loads(export_with_ledger(saved, ledger).read_text())
            self.assertEqual(exported['restored_from_checkpoint']['manifest_sha256'], manifest_sha)
            self.assertEqual(exported['generations'][1]['generation_origin'], 'continuation')
            self.assertEqual(exported['generations'][1]['trace']['response_id'], 'new')
            source_record_path.write_text(json.dumps(dict(source_record, changed=True)))
            tampered_record = root / 'tampered-record.json'
            tampered_record.write_text(json.dumps(exported))
            with patch.dict(sys.modules, {'adaptive_rollout': adaptive,
                                          'adaptive_rollout.checkpoint': module}):
                with self.assertRaisesRegex(ValueError, 'source rollout record changed'):
                    export_with_ledger(tampered_record, ledger)

    def test_execution_delegates_to_project_one_without_a_tool_loop(self):
        from training.unified_rollout import run_one
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'v2/tasks/task').mkdir(parents=True)
            (root / 'trial/agent').mkdir(parents=True)
            (root / 'trial/agent/mini-swe-agent.trajectory.json').write_text('{"messages":[]}')
            calls = []

            def rollout(**kwargs):
                calls.append(kwargs)
                return {'regrade_reward': 0, 'termination_reason': 'Submitted'}, root / 'trial', None

            ingest = ModuleType('adaptive_rollout.ingest')
            ingest.find_trial = lambda job: job
            runner = SimpleNamespace(run_root_rollout=rollout)
            with patch('training.unified_rollout.configure', return_value=(runner, {}, root)), \
                 patch.dict('sys.modules', {'adaptive_rollout.ingest': ingest}):
                result = run_one(endpoint='https://model.example', task={'task_id': 'task'},
                    output=root / 'out', model='openai/base', arm='base', run_id='test', max_calls=3)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['checkpoint_every'], 1)
            self.assertFalse(calls[0]['regrade_nonempty_patch_only'])
            self.assertEqual(calls[0]['budget_config']['remaining_api_calls'], 3)
            self.assertEqual(result['execution_backend'].split(' -> ')[0], 'adaptive_rollout.runner')


if __name__ == '__main__':
    unittest.main()
