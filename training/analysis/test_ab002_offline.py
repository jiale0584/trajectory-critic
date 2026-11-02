"""Targeted checks: archived fence compatibility and actual CISPO coefficients."""
import ast
import json
import math
from pathlib import Path
import unittest

import torch

from actor.cispo import cispo_loss
from actor.repo_environment import RepositoryEnvironment
from training.analysis.ab002_offline import analyze, probability_metrics


class OfflineTests(unittest.TestCase):
    def test_signed_ratio_detached_gradient_and_zero_advantage(self):
        for gap in (-0.13054466247558594, 0.1013190746307373, 0.3):
            for advantage in (-1., 0., 1.):
                old = torch.tensor([-2.])
                current = torch.tensor([-2. + gap], requires_grad=True)
                loss, info = cispo_loss(current, old, torch.tensor([advantage]), torch.ones(1), denominator=20868)
                loss.backward()
                weight = min(math.exp(float(current.detach()[0] - old[0])), 1.2)
                self.assertAlmostEqual(current.grad.item(), -advantage * weight / 20868, places=10)
                self.assertEqual(info['clip_fraction'] > 0, gap > math.log(1.2))
                metrics = probability_metrics(-2., -2.+gap, 20868)
                self.assertAlmostEqual(metrics['cispo_detached_weight'], min(math.exp(gap), 1.2))

    def test_historical_single_fence_blank_line(self):
        env = object.__new__(RepositoryEnvironment)
        result = analyze(Path('training/artifacts/project2-7b-ab-002.tar.gz'),
                         Path('reports/7b-ab-002/readonly-parity-diagnostic.json'))
        self.assertEqual(result, json.loads(Path('reports/7b-ab-002-offline.json').read_text()))
        evidence = json.loads(Path('reports/7b-ab-002/local-verification.json').read_text())
        # Locate raw examples without depending on incidental report nesting.
        def walk(value):
            if isinstance(value, dict):
                for k, v in value.items():
                    if k == 'raw_assistant_text':
                        yield v
                    else:
                        yield from walk(v)
            elif isinstance(value, list):
                for v in value:
                    yield from walk(v)
        checked = 0
        for raw in walk(evidence):
            if '\n\n```python' not in raw or not raw.startswith('EDIT '):
                continue
            action = env.parse(raw)
            parsed = ast.parse(action['arguments']['content'])
            self.assertEqual(len(parsed.body), 1)
            self.assertIsInstance(parsed.body[0], ast.FunctionDef)
            checked += 1
        self.assertGreater(checked, 0)
        for raw in ('EDIT a.py f\n\n', 'EDIT a.py f\n\n```python\ndef f():\n    pass\n```\nTEST'):
            try:
                action = env.parse(raw)
                ast.parse(action['arguments']['content'])
            except (ValueError, SyntaxError):
                pass
            else:
                self.fail('missing body or multiple action accepted as Python')


if __name__ == '__main__':
    unittest.main()
