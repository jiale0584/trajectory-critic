"""Independent stdlib unittest harness. NEVER copied into Actor workspaces.

Private regressions adapt the maintainer tests in the pinned upstream fix commits.
Public tests exercise existing list/chunk behavior; no hidden regression output
is sent to the Actor. Executed as code in an OS-restricted separate interpreter.
"""
import json
import os
import sys
import unittest


class RepositoryCases(unittest.TestCase):
    def implementations(self):
        from boltons.dictutils import OrderedMultiDict
        from boltons.urlutils import OrderedMultiDict as Vendored
        return OrderedMultiDict, Vendored

    def test_boltons_public(self):
        for cls in self.implementations():
            value = cls([('a', -1)])
            value.addlist('a', [1, 2])
            value.addlist('b', (3, 4))
            self.assertEqual(value.getlist('a'), [-1, 1, 2])
            self.assertEqual(value.get('b'), 4)

    def test_boltons_iterators(self):
        for cls in self.implementations():
            for source in (iter([1, 2, 3]), (x for x in [1, 2, 3])):
                with self.subTest(implementation=cls.__module__):
                    value = cls([('a', -1)])
                    value.addlist('a', source)
                    self.assertEqual(value.getlist('a'), [-1, 1, 2, 3])
                    self.assertEqual(value.get('a'), 3)
                    self.assertEqual(list(value.iteritems(multi=True)), [('a', -1), ('a', 1), ('a', 2), ('a', 3)])

    def test_boltons_empty(self):
        for cls in self.implementations():
            value = cls()
            value.addlist('missing', (x for x in []))
            self.assertEqual(len(value), 0)
            self.assertEqual(value.keys(), [])
            self.assertIsNone(value.get('missing'))

    def test_more_public(self):
        import more_itertools as mi
        self.assertEqual([list(c) for c in mi.ichunked(range(7), 3)], [[0, 1, 2], [3, 4, 5], [6]])
        self.assertEqual(mi.take(2, range(4)), [0, 1])

    def test_more_zero(self):
        import more_itertools as mi
        for values in ([], [1, 2, 3], list(range(8))):
            source = iter(values)
            self.assertEqual([list(c) for c in mi.ichunked(source, 0)], [])
            self.assertEqual(list(source), values)

    def test_more_negative(self):
        import more_itertools as mi
        for n in (-1, -3):
            with self.assertRaisesRegex(ValueError, 'n must be at least 0'):
                list(mi.ichunked(iter([1, 2]), n))

    def test_more_out_of_order(self):
        import more_itertools as mi
        chunks = mi.ichunked(range(10), 3)
        first, second, third = next(chunks), next(chunks), next(chunks)
        self.assertEqual(list(third), [6, 7, 8])
        self.assertEqual(list(first), [0, 1, 2])
        self.assertEqual(list(second), [3, 4, 5])
        self.assertEqual([list(c) for c in chunks], [[9]])


def main():
    task, visibility = sys.argv[1:]
    sys.path.insert(0, os.getcwd())
    if task.startswith('boltons'):
        names = ['test_boltons_public']
        if visibility == 'private':
            names += ['test_boltons_iterators', 'test_boltons_empty']
    else:
        names = ['test_more_public']
        if visibility == 'private':
            names += ['test_more_zero', 'test_more_negative', 'test_more_out_of_order']
    result = unittest.TestResult()
    unittest.TestSuite(RepositoryCases(name) for name in names).run(result)
    output = {'tests_run': result.testsRun, 'expected_tests': len(names),
        'failures': [(str(test), detail) for test, detail in result.failures],
        'errors': [(str(test), detail) for test, detail in result.errors],
        'successful': result.wasSuccessful() and result.testsRun == len(names)}
    print(json.dumps(output))
    raise SystemExit(0 if output['successful'] else 1)


if __name__ == '__main__':
    main()
