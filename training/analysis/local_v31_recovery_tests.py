"""Regression for the real v3.1 zero-advantage forward-graph lifetime OOM."""
import unittest
import weakref
from unittest.mock import patch

from actor.numeric_filter import RULE
from actor.numeric_filter_tests import FilterTests
from actor.train_step import make_optimizer, update


class LifetimeTests(unittest.TestCase):
    def test_zero_advantage_graph_released_before_next_forward(self):
        actor, step = FilterTests().fixture(8)
        score = actor.score_step
        previous = []

        def checked(*args, **kwargs):
            if kwargs.get('differentiable'):
                self.assertTrue(all(ref() is None for ref in previous))
            value = score(*args, **kwargs)
            if kwargs.get('differentiable'):
                previous.append(weakref.ref(value))
            return value

        optimizer = make_optimizer(actor)
        with patch.object(actor, 'score_step', side_effect=checked):
            result = update(actor, optimizer, [step, step, step], [0., 0., 1.], numeric_rule=RULE)
        self.assertTrue(result['optimizer_step'])
        self.assertEqual(len(previous), 3)
        self.assertTrue(all(ref() is None for ref in previous))


if __name__ == '__main__':
    unittest.main()
