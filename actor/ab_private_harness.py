"""Frozen independent terminal contracts; never copied into candidate workspaces."""
import itertools
import json
import os
import sys
import unittest
from io import StringIO


class Repairs(unittest.TestCase):
    def test_replace_empty(self):
        from boltons.strutils import MultiReplace
        for pairs in ({}, []):
            for text in ('', 'abc', 'α\nβ', 'aaa'):
                self.assertEqual(MultiReplace(pairs).sub(text), text)
        self.assertEqual(MultiReplace({'ab': 'x', 'c': 'z'}).sub('abcabc'), 'xzxz')

    def test_iso_fraction(self):
        from boltons.timeutils import isoparse
        for fraction in ('1', '051', '000001', '123456', '123456789', '0000009', '9999999'):
            self.assertEqual(isoparse('2020-02-03T04:05:06.' + fraction).microsecond,
                             int((fraction + '000000')[:6]))
        self.assertEqual(isoparse('2020-02-03T04:05:06').microsecond, 0)

    def test_backoff_unit(self):
        from boltons.iterutils import backoff_iter
        for value in (1, 3):
            self.assertEqual(list(backoff_iter(value, value, factor=1)), [float(value)])
        for a, b in ((0, 2), (1, 4)):
            with self.assertRaises(ValueError):
                list(backoff_iter(a, b, factor=1))
        self.assertEqual(list(backoff_iter(1, 4, count=3, factor=1)), [1., 1., 1.])
        self.assertEqual(list(backoff_iter(0, 4, count=3, factor=1)), [0., 1., 1.])
        with self.assertRaises(ValueError):
            list(backoff_iter(0, 0, factor=1))
        self.assertEqual(list(itertools.islice(backoff_iter(2, 4, count='repeat', factor=1), 4)), [2.] * 4)
        self.assertEqual(list(backoff_iter(1, 4)), [1., 2., 4.])

    def test_indexed_dead_slots(self):
        from boltons.setutils import IndexedSet
        for removed in ([], [1], [1, 3, 6]):
            values = IndexedSet(range(10))
            for v in removed:
                values.remove(v)
            live = list(values)
            for start, stop in ((1, 4), (2, 7), (-4, -1), (-99, 3), (None, None)):
                self.assertEqual(list(values[start:stop]), live[start:stop])
            self.assertEqual(list(values[1:4:-1]), list(reversed(live))[1:4])
            self.assertEqual(values[-1], live[-1])
            for index in (-len(live) - 1, -len(live) - 3, len(live)):
                with self.assertRaises(IndexError):
                    values[index]
                with self.assertRaises(IndexError):
                    values.pop(index)

    def test_jsonl_seek(self):
        from boltons.jsonutils import JSONLIterator
        source = ''.join(str(i) + '\n' for i in range(10))
        self.assertEqual(list(JSONLIterator(StringIO(source), rel_seek=-.5)),
                         list(JSONLIterator(StringIO(source), rel_seek=.5)))
        self.assertTrue(list(JSONLIterator(StringIO(source), rel_seek=-.5)))
        # Real EOF case, bounded by the evaluator's CPU/wall limits on buggy code.
        stream = StringIO('1\n2222222')
        iterator = JSONLIterator(stream)
        stream.seek(4)
        iterator._align_to_newline()
        self.assertEqual(stream.tell(), len(stream.getvalue()))
        self.assertEqual(list(JSONLIterator(StringIO('1\n2\n'))), [1, 2])

    def test_interpose_empty(self):
        from toolz import interpose
        for values in ([], [1], [None, 2, 3], list(range(8))):
            expected = []
            for v in values:
                if expected:
                    expected.append('sep')
                expected.append(v)
            self.assertEqual(list(interpose('sep', iter(values))), expected)
        self.assertEqual(list(itertools.islice(interpose('-', itertools.count()), 5)), [0, '-', 1, '-', 2])

    def test_iterable_protocol(self):
        from toolz import isiterable
        class Legacy:
            def __getitem__(self, index):
                if index > 1:
                    raise IndexError
                return index
        class Disabled:
            __iter__ = None
        for value in (Legacy(), [], {}, '', iter([1])):
            self.assertTrue(isiterable(value))
        for value in (Disabled(), None, 1, object()):
            self.assertFalse(isiterable(value))
        source = iter([1, 2])
        self.assertTrue(isiterable(source))
        self.assertEqual(next(source), 1)


if __name__ == '__main__':
    sys.path.insert(0, os.getcwd())
    name = 'test_' + sys.argv[1].removeprefix('ab-').replace('-', '_')
    result = unittest.TestResult()
    Repairs(name).run(result)
    ok = result.wasSuccessful() and result.testsRun == 1
    print(json.dumps({'successful': ok, 'tests_run': result.testsRun,
        'failures': [(str(t), s) for t, s in result.failures],
        'errors': [(str(t), s) for t, s in result.errors]}))
    raise SystemExit(0 if ok else 1)
