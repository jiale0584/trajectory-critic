"""Necessary file-RPC and gradient instrumentation tests; no pretrained rollouts."""
import ast
import tempfile
import unittest
from pathlib import Path

import torch

from .gradient_compare import GradientCapture, compare
from .repo_environment import RepositoryEnvironment, safe_path, snapshot
from .schema import digest
from .tests import sample, tiny_actor
from .train_step import make_optimizer, update
from .transport import adapter_sha


class RepositoryTests(unittest.TestCase):
    def test_symbol_read_edit_and_complete_snapshot_path_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            work.mkdir()
            (work / 'example.py').write_text('class C:\n    def f(self, x):\n        return x\n\n    def g(self):\n        return 9\n')
            task = {'task_id': 'unit-only', 'editable_paths': ['example.py']}
            env = RepositoryEnvironment(task, root, {})
            before = snapshot(work)
            read = env.dispatch(work, env.parse('READ example.py C.f'))
            self.assertIn('def f(self, x)', read['stdout'])
            edited = env.dispatch(work, env.parse('EDIT example.py C.f\ndef f(self, x):\n    return x + 1'))
            self.assertEqual(edited['exit_code'], 0)
            tree = ast.parse((work / 'example.py').read_text())
            self.assertEqual([n.name for n in tree.body[0].body], ['f', 'g'])
            self.assertNotEqual(digest(snapshot(work)), digest(before))
            self.assertEqual(snapshot(work), snapshot(work))
            with self.assertRaises(ValueError):
                safe_path(work, '../private')
            (work / 'escape').symlink_to(root)
            with self.assertRaises(ValueError):
                safe_path(work, 'escape/private')

    def test_A_B_independent_gradient_linearity_and_B_parameter_update(self):
        torch.set_num_threads(1)
        a, b = tiny_actor(), tiny_actor()
        steps = [sample(a, 'e0', seed=7), sample(a, 'e1', seed=8)]
        for s in steps:
            s['environment_only_sha256'] = 'unit-initial'
        original = adapter_sha(a.model)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ca, cb = GradientCapture(a, steps), GradientCapture(b, steps)
            ar = update(a, make_optimizer(a), steps, [-.5, .5], gradient_observer=ca, apply_optimizer=False)
            self.assertFalse(ar['optimizer_step'])
            self.assertEqual(adapter_sha(a.model), original)
            ca.save(a, root / 'A.pt')
            br = update(b, make_optimizer(b), steps, [-1., 1.], gradient_observer=cb)
            self.assertTrue(br['optimizer_step'])
            self.assertGreater(br['parameter_delta_l2'], 0)
            cb.save(b, root / 'B.pt')
            result = compare(root / 'A.pt', root / 'B.pt', steps, [-.5, .5], [-1., 1.])
            self.assertAlmostEqual(result['B_gradient_l2'], 2 * result['A_gradient_l2'], places=6)
            self.assertAlmostEqual(result['cosine_similarity'], 1., places=6)
            self.assertAlmostEqual(result['gradient_difference_l2'], result['A_gradient_l2'], places=6)

    def test_zero_advantage_records_zero_gradients_without_optimizer_momentum_step(self):
        actor = tiny_actor()
        steps = [sample(actor)]
        steps[0]['environment_only_sha256'] = 'unit-initial'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cap = GradientCapture(actor, steps)
            result = update(actor, make_optimizer(actor), steps, [0.], gradient_observer=cap)
            self.assertFalse(result['optimizer_step'])
            cap.save(actor, root / 'A.pt')
            report = compare(root / 'A.pt', root / 'A.pt', steps, [0.], [0.])
            self.assertTrue(report['both_zero'])
            self.assertIsNone(report['cosine_similarity'])


if __name__ == '__main__':
    unittest.main()
