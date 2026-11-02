"""Public smoke suite only. Private regression code is absent from this process."""
import json
import os
import sys
import unittest


class PublicCases(unittest.TestCase):
    def test_boltons(self):
        from boltons.dictutils import OrderedMultiDict
        from boltons.urlutils import OrderedMultiDict as Vendored
        for cls in (OrderedMultiDict, Vendored):
            value = cls([('a', -1)])
            value.addlist('a', [1, 2])
            value.addlist('b', (3, 4))
            self.assertEqual(value.getlist('a'), [-1, 1, 2])
            self.assertEqual(value.get('b'), 4)

    def test_more(self):
        import more_itertools as mi
        self.assertEqual([list(c) for c in mi.ichunked(range(7), 3)], [[0, 1, 2], [3, 4, 5], [6]])
        self.assertEqual(mi.take(2, range(4)), [0, 1])


if __name__ == '__main__':
    sys.path.insert(0, os.getcwd())
    name = 'test_boltons' if sys.argv[1].startswith('boltons') else 'test_more'
    result = unittest.TestResult()
    PublicCases(name).run(result)
    output = {'tests_run': result.testsRun, 'expected_tests': 1,
        'failures': [(str(test), detail) for test, detail in result.failures],
        'errors': [(str(test), detail) for test, detail in result.errors],
        'successful': result.wasSuccessful() and result.testsRun == 1}
    print(json.dumps(output))
    raise SystemExit(0 if output['successful'] else 1)
