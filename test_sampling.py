"""Offline policy and batch-path integration checks; all paid execution mocked."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sampling import candidate_pool
from critic_data import ROOT, read
import collect
from prepare_next import validate_queue


def row(state, action, reward, n):
    return {'state_id': state, 'action_id': action, 'terminal_reward': reward, 'sample_id': str(n),
            'checkpoint_path': '/unused', 'checkpoint_fingerprint': state, 'task_id': 'task',
            'checkpoint_step': 1, 'budget': {}, 'repository': 'repo', 'parent_run_id': 'parent',
            'verification': {'patch_sha256': str(n)}, 'model': {}}


class SamplingTests(unittest.TestCase):
    def test_full_queue_policy_preserves_original_boundary_evidence(self):
        queue = read(ROOT/'plans/counterfactual-002/queue.json')
        config = read(ROOT/'plans/counterfactual-002/config.json')
        original = read(ROOT/'plans/counterfactual-002/history/first-task-coverage.json')
        self.assertEqual(collect.review_boundary(config, queue), len(queue))
        self.assertEqual(collect.review_boundary(original['config'], queue), len({c['task_id'] for c in queue}))
        self.assertEqual(config['queue_digest'], original['queue_digest'])

    def test_no_fixed_checkpoint_sample_cap(self):
        rows = [row('failure', 'a', 0, n) for n in range(8)] + [row('other', 'b', 1, 9)]
        c = next(c for c in candidate_pool(rows) if c['state_id'] == 'failure')
        self.assertTrue(c['recommended'])
        self.assertEqual(c['history_count'], 8)

    def test_existing_contrast_reenters_on_action_outcome_ambiguity(self):
        rows = [row('s', 'a', 0, 1), row('s', 'b', 1, 2)]
        self.assertFalse(candidate_pool(rows)[0]['recommended'])
        rows.append(row('s', 'a', 1, 3))
        self.assertTrue(candidate_pool(rows)[0]['recommended'])
        self.assertEqual(candidate_pool(rows)[0]['priority'], 0)

    def test_new_batch_executes_through_existing_chain_with_isolated_paths(self):
        c = read(ROOT/'plans/counterfactual-002/queue.json')[0]
        ledger = {'attempts': []}
        summary = {'regrade_reward': 1, 'incremental_cost': 0,
                   'timing': {'rollout_wall_seconds': 0, 'regrade_wall_seconds': 0}}
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            run = Path(tmp)
            with patch.object(collect, 'RUN', run), \
                 patch.object(collect, 'EXPERIMENT', 'trajectory-critic-counterfactual-002'), \
                 patch.object(collect, 'progress'), \
                 patch.object(collect, 'validate', return_value={'sample_id': 'mock', 'state_id': c['state_id']}), \
                 patch.object(collect, 'run_checkpoint_continuation', return_value=(summary, run/'rollout', run/'regrade')) as chain:
                result = collect.execute_once(c, 0, ledger)
            self.assertEqual(result['status'], 'completed')
            chain.assert_called_once()
            self.assertEqual(chain.call_args.kwargs['job_name'], 'trajectory-critic-counterfactual-002')
            self.assertEqual(chain.call_args.kwargs['continuation_state_path'], run/'states/cf-000.json')
            self.assertEqual(chain.call_args.kwargs['swebench_root'], run/'harbor')
            self.assertEqual(chain.call_args.kwargs['budget_config']['remaining_api_calls'], 10)

    def test_preflight_rejects_relaxed_state_identity(self):
        c = deepcopy(read(ROOT/'plans/counterfactual-002/queue.json')[0])
        from analyze_sampling import load_rows
        _, rows = load_rows()
        c['budget']['model_calls'] = 11
        with self.assertRaises(AssertionError):
            validate_queue([c], rows)


if __name__ == '__main__':
    unittest.main()
