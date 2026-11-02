"""Controlled numerical fixtures, NOT evidence of natural on-policy local signal."""
import copy
import unittest

import torch

from .anchors import attach, audit_payload
from .cispo import cispo_loss
from .gigpo import strict_config as config, estimate
from .multistep import TOOLS
from .schema import behavior_hash, collate, digest
from .tests import tiny_actor
from .train_step import make_optimizer, update
from .transport import adapter_sha


def tree(text):
    return {'executor': 'unit-fixture', 'files': {'solution.py': text},
            'files_sha256': {'solution.py': digest(text)}, 'pending_processes': []}


def fixtures(*, same_action=False, same_return=False, different_context=False):
    actor = tiny_actor()
    steps = []
    for episode in range(2):
        for index in range(2):
            environment = tree('initial' if index == 0 else 'changed')
            context = 't3' if index == 0 else ('t4 t5' if different_context and episode else 't4')
            s = actor.generate([{'role': 'user', 'content': context}],
                batch_id='unit-only', episode_id=f'e{episode}', task_id='unit-task', step_id=index,
                environment_state_id=digest(environment), seed=7 if same_action else 7 + episode * 10,
                sampling={'temperature': .7, 'top_p': 1, 'top_k': 0, 'max_new_tokens': 3},
                budget_before={'decisions_remaining': 3 - index, 'max_new_tokens': 3,
                               'tool_timeout_seconds': 3., 'max_file_bytes': 16384})
            s.update(environment_before=environment, executor_tools=TOOLS,
                     terminal_reward=0. if same_return else float(episode),
                     reward_source={'kind': 'controlled_unit_fixture_not_environment_RL'})
            attach(s, task={'task_id': 'unit-task'}, initial=tree('initial'),
                   runtime={'executor': 'unit-only', 'cwd': '$ROLLOUT_ROOT'}, context_limit=8192)
            steps.append(s)
    return actor, steps


class GigpoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_formula_group_statistics_and_local_current_token_gradients(self):
        actor, steps = fixtures()
        audit = estimate(steps, config())
        self.assertEqual(audit['A_E'], [-.5, -.5, .5, .5])
        self.assertEqual(audit['A_S'], [0., -.5, 0., .5])
        self.assertEqual(audit['combined'], [-.5, -1., .5, 1.])
        self.assertEqual(audit['strict']['effective']['groups'], 1)
        self.assertEqual(audit['strict']['effective']['decision_coverage'], 1.)
        batch = collate(steps, 0)
        x = batch['old_log_probs'].clone().requires_grad_()
        advantages = torch.tensor(audit['combined'])[:, None].expand_as(x)
        loss, _ = cispo_loss(x, batch['old_log_probs'], advantages, batch['generated_token_mask'])
        loss.backward()
        self.assertTrue(torch.all(x.grad[~batch['generated_token_mask']] == 0))
        expected = -advantages[batch['generated_token_mask']] / batch['generated_token_mask'].sum()
        torch.testing.assert_close(x.grad[batch['generated_token_mask']], expected)
        old = adapter_sha(actor.model, 'behavior')
        actual = update(actor, make_optimizer(actor), steps, audit['combined'])
        self.assertEqual(actual['microbatches'], 4)
        self.assertGreater(actual['parameter_delta_l2'], 0)
        self.assertEqual(adapter_sha(actor.model, 'behavior'), old)
        self.assertEqual(estimate(steps, {**config(), 'omega': 0})['combined'], audit['A_E'])

    def test_singleton_identical_actions_zero_variance_and_context_mismatch_fallback(self):
        for options in ({'same_action': True}, {'same_return': True}, {'different_context': True}):
            _, steps = fixtures(**options)
            audit = estimate(steps, config())
            self.assertEqual(audit['A_S'], [0.] * 4)
            self.assertTrue(audit['fallback_exact'])
            if options.get('different_context'):
                self.assertEqual(audit['environment_only']['effective']['groups'], 1)
                self.assertEqual(audit['strict']['effective']['groups'], 0)
        _, steps = fixtures()
        self.assertEqual(estimate(steps[:2], config())['A_S'], [0., 0.])

    def test_provenance_never_matches_but_context_budget_policy_and_tree_do(self):
        _, steps = fixtures()
        reference = steps[1]['decision_anchor_sha256']
        other = copy.deepcopy(steps[1])
        other['anchor_provenance'] = {'episode_id': 'random-other', 'temporary_directory': '/tmp/random'}
        self.assertEqual(digest(audit_payload(other)), reference)
        for mutation in ('context', 'budget', 'environment'):
            other = copy.deepcopy(steps[1])
            if mutation == 'context':
                other['context_messages'][0]['content'] = 'changed'
            elif mutation == 'budget':
                other['budget_before']['decisions_remaining'] -= 1
            else:
                other['environment_before'] = tree('different')
            with self.assertRaises(ValueError):
                audit_payload(other)
        with self.assertRaises(ValueError):
            estimate(steps + [steps[1]], config())
        other = copy.deepcopy(steps)
        other[0]['batch_id'] = 'foreign'
        other[0]['behavior_record_hash'] = behavior_hash(other[0])
        with self.assertRaises(ValueError):
            estimate(other, config())

    def test_initial_environment_replay_excluded_and_exact_A_B_optimizer_fallback(self):
        _, steps = fixtures()
        for s in steps:
            s['environment_before'] = tree('initial')
            s['environment_state_id'] = digest(tree('initial'))
            s['strict_state_anchor'] = digest({'environment': s['environment_state_id'],
                'prompt_ids': s['prompt_token_ids'], 'policy': s['behavior_version'], 'budget': s['budget_before']})
            s['behavior_record_hash'] = behavior_hash(s)
            attach(s, task={'task_id': 'unit-task'}, initial=tree('initial'),
                   runtime={'executor': 'unit-only'}, context_limit=8192)
        audit = estimate(steps, config())
        self.assertEqual(audit['initial_environment_replays_excluded'], 2)
        self.assertEqual(audit['noninitial_decisions'], 0)
        self.assertTrue(audit['fallback_exact'])
        a, sa = fixtures(different_context=True)
        b, sb = fixtures(different_context=True)
        ar, br = estimate(sa, config()), estimate(sb, config())
        oa, ob = make_optimizer(a), make_optimizer(b)
        update(a, oa, sa, ar['A_E'])
        update(b, ob, sb, br['combined'])
        self.assertEqual(adapter_sha(a.model), adapter_sha(b.model))

    def test_unsupported_normalization_or_nonfinite_weight_rejected(self):
        _, steps = fixtures()
        for change in ({'omega': float('nan')}, {'omega': -1}, {'gamma': .9},
                       {'normalization': 'std'}, {'version': 'unknown'}):
            with self.assertRaises(ValueError):
                estimate(steps, {**config(), **change})


if __name__ == '__main__':
    unittest.main()
