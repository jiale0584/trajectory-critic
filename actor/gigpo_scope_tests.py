"""Paper equations and read-only real-trajectory regression; never update old batch."""
import copy
import json
import unittest
from pathlib import Path

import torch

from .anchors import attach
from .cispo import cispo_loss
from .gigpo import config, estimate, strict_config
from .gigpo_tests import fixtures, tree
from .schema import behavior_hash, collate, digest

ROOT = Path(__file__).resolve().parents[1]


def make_initial_replay(s):
    s['environment_before'] = tree('initial')
    s['environment_state_id'] = digest(s['environment_before'])
    s['strict_state_anchor'] = digest({'environment': s['environment_state_id'],
        'prompt_ids': s['prompt_token_ids'], 'policy': s['behavior_version'], 'budget': s['budget_before']})
    s['behavior_record_hash'] = behavior_hash(s)
    attach(s, task={'task_id': 'unit-task'}, initial=tree('initial'),
           runtime={'executor': 'unit-only', 'cwd': '$ROLLOUT_ROOT'}, context_limit=8192)


class PaperScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_initial_and_noninitial_groups_and_identical_action_no_gate(self):
        _, steps = fixtures(same_action=True)
        audit = estimate(steps, config())
        self.assertEqual(audit['A_S'], [-.5, -.5, .5, .5])
        self.assertEqual(audit['combined'], [-1., -1., 1., 1.])
        self.assertEqual(audit['scopes']['paper_environment']['signal_groups'], 2)
        self.assertEqual(audit['scopes']['noninitial_environment']['A_S'], [0., -.5, 0., .5])
        self.assertTrue(all(r['distinct_actions'] == 1 for r in audit['scopes']['paper_environment']['groups']))
        self.assertEqual(audit['legacy_strict_noninitial']['A_S'], [0.] * 4)

    def test_environment_matching_not_gated_by_prompt_or_strict_comparability(self):
        _, steps = fixtures(different_context=True)
        audit = estimate(steps, config())
        self.assertEqual(audit['A_S'][1::2], [-.5, .5])
        self.assertEqual(audit['legacy_strict_noninitial']['strict']['effective']['groups'], 0)
        self.assertTrue(audit['scopes']['strict_all_diagnostic']['diagnostic_only'])

    def test_same_episode_terminal_revisits_zero_but_mixed_group_can_be_nonzero(self):
        _, steps = fixtures()
        for s in steps:
            make_initial_replay(s)
        only = estimate(steps[:2], config())
        self.assertEqual(only['A_S'], [0., 0.])
        mixed = estimate(steps, config())
        self.assertEqual(mixed['A_S'], [-.5, -.5, .5, .5])
        group = mixed['scopes']['paper_environment']['groups'][0]
        self.assertTrue(group['same_episode_revisit'])
        self.assertTrue(group['cross_episode'])
        self.assertEqual(group['within_episode_max_return_difference'], 0.)

    def test_occurrence_mean_not_deduplicated_episode_or_action_mean(self):
        _, steps = fixtures(same_action=True)
        make_initial_replay(steps[3])
        selected = [steps[0], steps[2], steps[3]]  # failure once; success twice
        audit = estimate(selected, config())
        self.assertEqual(audit['A_E'], [-.5, .5, .5])
        for actual, expected in zip(audit['A_S'], [-2/3, 1/3, 1/3]):
            self.assertAlmostEqual(actual, expected)
        self.assertNotEqual(audit['A_S'], audit['A_E'])

    def test_zero_variance_singleton_and_zero_omega_fallback(self):
        _, steps = fixtures(same_return=True)
        self.assertTrue(estimate(steps, config())['fallback_exact'])
        _, steps = fixtures()
        self.assertEqual(estimate(steps[:2], config())['A_S'], [0., 0.])
        audit = estimate(steps, {**config(), 'omega': 0.})
        self.assertTrue(audit['fallback_exact'])
        self.assertTrue(any(audit['A_S']))

    def test_current_generation_mask_and_local_advantage_gradients_only(self):
        _, steps = fixtures(different_context=True)
        audit = estimate(steps, config())
        batch = collate(steps, 0)
        lp = batch['old_log_probs'].clone().requires_grad_()
        advantages = torch.tensor(audit['combined'])[:, None].expand_as(lp)
        loss, _ = cispo_loss(lp, batch['old_log_probs'], advantages, batch['generated_token_mask'])
        loss.backward()
        self.assertTrue(torch.all(lp.grad[~batch['generated_token_mask']] == 0))
        torch.testing.assert_close(lp.grad[batch['generated_token_mask']],
            -advantages[batch['generated_token_mask']] / batch['generated_token_mask'].sum())

    def test_reject_unsupported_specification_and_mixed_batch(self):
        _, steps = fixtures()
        for change in ({'omega': float('nan')}, {'omega': -1}, {'gamma': .9},
                       {'normalization': 'std'}, {'grouping': 'strict'}, {'initial_exclusion': 'all'}):
            with self.assertRaises(ValueError):
                estimate(steps, {**config(), **change})
        changed = copy.deepcopy(steps)
        changed[-1]['batch_id'] = 'foreign'
        changed[-1]['behavior_record_hash'] = behavior_hash(changed[-1])
        with self.assertRaises(ValueError):
            estimate(changed, config())

    def test_real_eight_episode_offline_expected_values_and_legacy_exact_reproduction(self):
        source = ROOT / 'reports/gigpo-anchor-baseline-001/final'
        steps = [json.loads(line) for line in (source / 'steps.jsonl').read_text().splitlines()]
        unchanged = digest(steps)
        audit = estimate(steps, config())
        paper = audit['scopes']['paper_environment']
        self.assertEqual(paper['group_count'], 10)
        self.assertEqual(paper['matched_groups'], 5)
        self.assertEqual(paper['signal_groups'], 1)
        self.assertEqual(paper['statistics']['nonzero_decisions'], 8)
        self.assertEqual(paper['statistics']['nonzero_tokens'], 324)
        self.assertEqual(paper['contributions']['step_zero']['nonzero_tokens'], 16)
        self.assertEqual(paper['contributions']['initial_environment_revisit']['nonzero_tokens'], 308)
        self.assertEqual(audit['scopes']['noninitial_environment']['statistics']['nonzero_tokens'], 0)
        self.assertEqual(audit['statistics']['B_minus_A']['absolute_sum'], 3.)
        first = audit['reweighting']['first_action_identical_input_action_old_probability_groups']
        self.assertEqual(sorted(r['size'] for r in first), [4, 4])
        self.assertTrue(all(r['extra_CISPO_gradient_cancels_in_exact_arithmetic'] for r in first))
        self.assertEqual(audit['reweighting']['later_actions']['nonzero_tokens'], 308)
        for s, ae, local in zip(steps, audit['A_E'], audit['A_S']):
            self.assertEqual(local, ae if s['task_id'] == 'first_index' and s['step_id'] < 2 else 0.)
        legacy = estimate(steps, strict_config())
        # JSON object keys stringify integer histogram bins on disk.
        self.assertEqual(json.loads(json.dumps(legacy)), json.loads((source / 'gigpo-audit.json').read_text()))
        self.assertEqual(digest(steps), unchanged)


if __name__ == '__main__':
    unittest.main()
