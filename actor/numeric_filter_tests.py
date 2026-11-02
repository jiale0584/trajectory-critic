"""Targeted v2.1 CPU checks; historical scalars/vectors are NOT GPU reruns."""
import copy
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import torch

from .cispo import cispo_loss
from .numeric_filter import RULE, NumericPause, token_mask, probability_audit
from .schema import behavior_hash, digest, file_sha, validate
from .tests import tiny_actor, sample
from .train_step import make_optimizer, update

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = {}


class FilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self, n=100):
        actor = tiny_actor()
        s = sample(actor)
        # Explicit synthetic long decision, not a new historical trajectory.
        s['generated_token_ids'] = [3]*n
        p = len(s['prompt_token_ids'])
        s['input_ids'] = s['prompt_token_ids'] + s['generated_token_ids']
        s['attention_mask'] = [1]*(p+n)
        s['generated_token_mask'] = [0]*p+[1]*n
        s['action_token_span'] = [p, p+n]
        s['behavior_token_logprobs'] = [-2.]*n
        s['behavior_record_hash'] = behavior_hash(s)
        s['behavior_token_logprobs'] = actor.score_step(s, policy='behavior').tolist()
        s['behavior_record_hash'] = behavior_hash(s)
        validate(s)
        return actor, s

    def test_actual_backward_and_optimizer_boundary(self):
        for bad in (1, 2, 3):
            actor, s = self.fixture()
            original = copy.deepcopy(s)
            score = actor.score_step
            captured = []
            def injected(step, **kwargs):
                value = score(step, **kwargs)
                if kwargs.get('differentiable'):
                    offset = torch.zeros_like(value)
                    offset[:bad] = .1678702831
                    value = value + offset
                    value.retain_grad()
                    captured.append(value)
                return value
            with patch.object(actor, 'score_step', side_effect=injected):
                result = update(actor, make_optimizer(actor), [s], [1.], numeric_rule=RULE)
            self.assertTrue(result['optimizer_step'])
            self.assertEqual(result['anomalous_tokens'], bad)
            self.assertEqual(result['valid_tokens'], 100-bad)
            torch.testing.assert_close(captured[0].grad[:bad], torch.zeros(bad))
            # Per-decision backward is a SUM; parameters are divided by final count.
            expected = -(captured[0].detach()[bad:] - torch.tensor(s['behavior_token_logprobs'][bad:])).exp()
            torch.testing.assert_close(captured[0].grad[bad:], expected)
            self.assertEqual(s, original)
            self.assertEqual(result['concentration_review'], bad > 2)
            EVIDENCE[f'optimizer_{bad}_percent'] = result

    def test_normal_parameter_gradients_match_selected_loss(self):
        actor, s = self.fixture()
        params = [p for p in actor.model.parameters() if p.requires_grad]
        current = actor.score_step(s, differentiable=True)
        old = torch.tensor(s['behavior_token_logprobs'])
        mask = torch.ones(100, dtype=torch.bool)
        mask[:2] = False
        loss, _ = cispo_loss(current, old, torch.ones(100), mask)
        expected = torch.autograd.grad(loss, params, allow_unused=True)
        def observe(stage, index, actor):
            for p, g in zip(params, expected):
                if g is not None:
                    torch.testing.assert_close(p.grad, g, atol=1e-7, rtol=1e-5)
        result = update(actor, make_optimizer(actor), [s], [1.], numeric_rule=RULE,
                        training_masks=[mask.tolist()], apply_optimizer=False, gradient_observer=observe)
        self.assertAlmostEqual(result['loss'], loss.item(), places=5)

    def test_pause_twenty_percent_and_isolate_damaged_decision(self):
        actor, s = self.fixture()
        mask = [False]*20+[True]*80
        optimizer = make_optimizer(actor)
        version = actor.version()
        with self.assertRaises(NumericPause) as ctx:
            update(actor, optimizer, [s], [1.], numeric_rule=RULE, training_masks=[mask])
        self.assertFalse(ctx.exception.report['optimizer_step'])
        self.assertEqual(actor.version(), version)
        self.assertFalse(optimizer.state)
        # A small corrupted action is excluded in full, the normal decision updates.
        broken = copy.deepcopy(s)
        broken['episode_id'] = 'broken'
        broken['generated_token_ids'] = [3]
        result = update(actor, optimizer, [s, broken], [1., 1.], numeric_rule=RULE)
        self.assertTrue(result['optimizer_step'])
        self.assertEqual(result['excluded_decisions'], 1)
        self.assertEqual(result['excluded_episodes'], 1)

    def test_nonfinite_token_and_unisolatable_system_error(self):
        old = torch.full((100,), -2.)
        x = old.clone().requires_grad_()
        with torch.no_grad():
            x[0] = float('nan')
            x[1] = float('inf')
        mask = token_mask(x, old, RULE)
        loss, _ = cispo_loss(x, old, torch.ones(100), mask)
        loss.backward()
        torch.testing.assert_close(x.grad[:2], torch.zeros(2))
        self.assertTrue(torch.isfinite(x.grad).all())
        actor, s = self.fixture()
        with patch.object(actor, 'score_step', side_effect=RuntimeError('systemic forward failure')):
            with self.assertRaisesRegex(RuntimeError, 'systemic'):
                update(actor, make_optimizer(actor), [s], [1.], numeric_rule=RULE)
        self.assertTrue(all(p.grad is None for p in actor.model.parameters()))

    def test_probability_audit_union_and_shape_isolation(self):
        actor, s = self.fixture()
        old = torch.tensor(s['behavior_token_logprobs'])
        def replay(step, **kwargs):
            value = old.clone()
            value[0 if kwargs.get('policy') else 1] -= .1305446625
            return value
        with tempfile.TemporaryDirectory() as tmp, patch.object(actor, 'score_step', side_effect=replay):
            result = probability_audit(actor, [s], Path(tmp)/'audit.json', RULE)
        self.assertEqual(result['anomalous_tokens'], 2)
        self.assertTrue(result['passed'])
        with tempfile.TemporaryDirectory() as tmp, patch.object(actor, 'score_step', return_value=old[:1]):
            with self.assertRaises(NumericPause):
                probability_audit(actor, [s], Path(tmp)/'audit.json', RULE)
            self.assertTrue((Path(tmp)/'audit.json').exists())

    def test_poisoned_backward_isolated_before_accumulation(self):
        actor, s = self.fixture()
        bad = copy.deepcopy(s)
        bad['episode_id'] = 'bad-backward'
        p = len(bad['prompt_token_ids'])
        bad['generated_token_ids'] = bad['generated_token_ids'][:1]
        bad['input_ids'] = bad['input_ids'][:p+1]
        bad['attention_mask'] = [1]*(p+1)
        bad['generated_token_mask'] = [0]*p+[1]
        bad['action_token_span'] = [p, p+1]
        bad['behavior_token_logprobs'] = bad['behavior_token_logprobs'][:1]
        bad['behavior_record_hash'] = behavior_hash(bad)
        class Poison(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                return value.clone()
            @staticmethod
            def backward(ctx, grad):
                return torch.full_like(grad, float('nan'))
        score = actor.score_step
        def poisoned(step, **kwargs):
            value = score(step, **kwargs)
            return Poison.apply(value) if step['episode_id'] == 'bad-backward' else value
        with patch.object(actor, 'score_step', side_effect=poisoned):
            result = update(actor, make_optimizer(actor), [bad, s], [1., 1.], numeric_rule=RULE)
        self.assertEqual(result['valid_tokens'], 100)
        self.assertEqual(result['excluded_decisions'], 1)
        self.assertTrue(result['optimizer_step'])
        self.assertTrue(result['gradients_finite'])

    def test_training_round_uses_admission_mask(self):
        from .ab_train import train_round
        actor, s = self.fixture()
        score = actor.score_step
        def injected(step, **kwargs):
            value = score(step, **kwargs)
            delta = torch.zeros_like(value)
            delta[:2] = -.1305446625
            return value + delta
        frozen = {'protocol': {'numeric_admission': RULE, 'budget': {'samples_per_task': 1}}, 'gigpo': {}}
        episode = {'reward': 1.}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(actor, 'score_step', side_effect=injected), \
             patch('actor.ab_train.collect', return_value=([s], [episode])), \
             patch('actor.ab_train.estimate', return_value={'A_E': [1.], 'combined': [1.], 'statistics': {}}), \
             patch('actor.ab_train.audit_context', return_value={}):
            result = train_round(actor, make_optimizer(actor), frozen, Path(tmp), 123, 0, 'B')
            persisted = json.loads((Path(tmp)/'result.json').read_text())
        self.assertEqual(persisted['valid_tokens'], 98)
        self.assertEqual(result['anomalous_tokens'], 2)
        self.assertTrue(persisted['optimizer_step'])

    def test_historical_records(self):
        archive = ROOT/'training/artifacts/project2-7b-ab-v2-001.tar.gz'
        self.assertEqual(file_sha(archive), 'e666609dbbbc45856cda1b38b1a678a0b185d89ebf77d1bea119bdfc28de4710')
        prefix = 'trajectory-critic/training/artifacts/'
        with tarfile.open(archive) as tar:
            def load(name):
                return json.load(tar.extractfile(prefix+name))
            numerics = load('ab-v2/numerics/attempt-000/result.json')
            audit = load('ab-v2/calibration/attempt-000/calibration/probability-audit.json')
            steps = [json.loads(line) for line in tar.extractfile(prefix+'ab-v2-numeric-inputs/steps.jsonl')]
        historical = []
        for row in numerics['rows']:
            s = next(s for s in steps if s['episode_id'] == row['episode_id'] and s['step_id'] == row['step_id'])
            old = torch.tensor(s['behavior_token_logprobs'])
            train = torch.tensor(row['train_logprobs'], requires_grad=True)
            mask = token_mask(train, old, RULE)
            loss, _ = cispo_loss(train, old, torch.ones_like(train), mask)
            loss.backward()
            self.assertEqual(int((~mask).sum()), 1)
            self.assertEqual(train.grad[~mask].abs().sum().item(), 0.)
            self.assertGreater(train.grad[mask].abs().sum().item(), 0.)
            historical.append({'episode_id': s['episode_id'], 'step_id': s['step_id'],
                'tokens': len(old), 'excluded': int((~mask).sum()), 'max_gap': (train.detach()-old).abs().max().item()})
        class HistoricalReplay:
            def score_step(self, step, **kwargs):
                row = next(r for r in numerics['rows'] if r['episode_id'] == step['episode_id'] and r['step_id'] == step['step_id'])
                return torch.tensor(row['train_logprobs'] if kwargs.get('differentiable') else row['behavior_teacher_logprobs'])
        with tempfile.TemporaryDirectory() as tmp:
            replay_audit = probability_audit(HistoricalReplay(), steps, Path(tmp)/'audit.json', RULE)
        self.assertTrue(replay_audit['passed'])
        self.assertEqual(replay_audit['anomalous_tokens'], 2)
        unique = {}
        for row in audit['rows']:
            gap = row['worst_signed_log_ratio']
            if abs(gap) > .1:
                unique[(row['episode_id'], row['step_id'], row['worst_generated_token_index'])] = gap
        self.assertEqual(len(unique), 3)
        for gap in unique.values():
            x = torch.full((100,), -2.)
            x[0] += gap
            x.requires_grad_()
            mask = token_mask(x, torch.full((100,), -2.), RULE)
            loss, _ = cispo_loss(x, torch.full((100,), -2.), torch.ones(100), mask)
            loss.backward()
            self.assertEqual(x.grad[0].item(), 0.)
            self.assertEqual(int(mask.sum()), 99)
        EVIDENCE['history'] = {'archive_sha256': file_sha(archive), 'v1_complete_decision_vectors': historical,
            'v1_complete_vector_probability_audit': replay_audit,
            'v2_known_worst_tokens': [{'episode_id': k[0], 'step_id': k[1], 'index': k[2], 'gap': v} for k, v in unique.items()],
            'v2_complete_rescores_available': False, 'v2_known_outliers_are_lower_bound': True,
            'v2_replay_scope': 'saved real worst gaps embedded in explicit 100-token CPU fixtures; no invented full rescore',
            'historical_sources_unchanged': True}

    def test_protocol_scope(self):
        old = json.loads((ROOT/'actor/ab_v2_protocol.json').read_text())
        new = json.loads((ROOT/'actor/ab_v21_protocol.json').read_text())
        for key in set(old) - {'schema', 'definition_manifest', 'numeric_admission'}:
            self.assertEqual(old[key], new[key], key)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FilterTests))
    if args.output:
        from .schema import write_new
        write_new(args.output, dict(tests=result.testsRun, passed=result.wasSuccessful(), evidence=EVIDENCE))
    raise SystemExit(not result.wasSuccessful())
