"""Independent binary suites for explicitly narrower development tasks.

These are NOT partial scores or replacements for the original two-defect suite.
Old episodes retain their original rewards; only newly declared task IDs use this.
"""
import json
import os
import sys
import unittest


class BoundaryDevelopmentCases(unittest.TestCase):
    def test_positive(self):
        import more_itertools as mi
        self.assertEqual([list(c) for c in mi.ichunked(range(7), 3)], [[0, 1, 2], [3, 4, 5], [6]])
        self.assertEqual([list(c) for c in mi.ichunked([], 2)], [])

    def test_zero(self):
        import more_itertools as mi
        for values in ([], [1, 2, 3], list(range(8))):
            source = iter(values)
            self.assertEqual(list(mi.ichunked(source, 0)), [])
            self.assertEqual(list(source), values)

    def test_negative(self):
        import more_itertools as mi
        for n in (-1, -3):
            for values in ([], [1, 2]):
                with self.assertRaisesRegex(ValueError, '^n must be at least 0$'):
                    list(mi.ichunked(values, n))

    def test_out_of_order(self):
        import more_itertools as mi
        chunks = mi.ichunked(range(10), 3)
        first, second, third = next(chunks), next(chunks), next(chunks)
        self.assertEqual(list(third), [6, 7, 8])
        self.assertEqual(list(first), [0, 1, 2])
        self.assertEqual(list(second), [3, 4, 5])
        self.assertEqual([list(c) for c in chunks], [[9]])


if __name__ == '__main__':
    sys.path.insert(0, os.getcwd())
    task_id, visibility = sys.argv[1:]
    if visibility != 'private' or task_id not in ('more-itertools-zero-dev', 'more-itertools-negative-dev'):
        raise ValueError('this independent suite admits only its two development task IDs')
    target = 'test_zero' if task_id == 'more-itertools-zero-dev' else 'test_negative'
    names = ['test_positive', target, 'test_out_of_order']
    result = unittest.TestResult()
    unittest.TestSuite(BoundaryDevelopmentCases(name) for name in names).run(result)
    output = {'tests_run': result.testsRun, 'expected_tests': len(names),
        'failures': [(str(test), detail) for test, detail in result.failures],
        'errors': [(str(test), detail) for test, detail in result.errors],
        'successful': result.wasSuccessful() and result.testsRun == len(names)}
    print(json.dumps(output))
    raise SystemExit(0 if output['successful'] else 1)
