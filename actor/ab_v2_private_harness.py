"""Independent v2 binary terminal suites; never exposed through public TEST."""
import json
import os
import re
import runpy
import sys
import unittest
from datetime import datetime


class Private(unittest.TestCase):
    def test_replace(self):
        from boltons.strutils import MultiReplace, multi_replace
        for pairs in ({}, [], ()):
            for text in ('', 'abc', 'α\nβ', 'aaa', 'a.b*'):
                with self.subTest(empty=type(pairs).__name__, text=text):
                    self.assertEqual(MultiReplace(pairs).sub(text), text)
                    self.assertEqual(multi_replace(text, pairs), text)
        self.assertEqual(MultiReplace({'ab': 'x', 'c': 'z'}).sub('abcabc'), 'xzxz')
        self.assertEqual(MultiReplace([('a.b', 'literal'), ('cat', 'pet')]).sub('a.b acb cat'), 'literal acb pet')
        self.assertEqual(MultiReplace([(r'\d+', '#')], regex=True).sub('a12b345'), 'a#b#')
        self.assertEqual(MultiReplace({'abc': 'yes'}, flags=re.I).sub('ABC'), 'yes')
        self.assertEqual(MultiReplace({'foo': 'bar', 'bar': 'baz'}).sub('foo bar'), 'bar baz')

    def test_iso(self):
        from boltons.timeutils import isoparse
        for fraction in ('1', '051', '000001', '123456', '123456789', '0000009', '9999999', '07', '0059', '12345'):
            with self.subTest(fraction=fraction):
                expected = datetime(2020, 2, 3, 4, 5, 6, int((fraction + '000000')[:6]))
                self.assertEqual(isoparse('2020-02-03T04:05:06.' + fraction), expected)
        self.assertEqual(isoparse('2024-02-29T23:59:58'), datetime(2024, 2, 29, 23, 59, 58))
        for stamp in ('2020-01-01T00:00:00.000008', '1999-12-31T23:59:59.654321'):
            expected = datetime.fromisoformat(stamp)
            self.assertEqual(isoparse(expected.isoformat()), expected)

    def test_slice(self):
        from boltons.setutils import IndexedSet
        for removed in ([], [1], [1, 3, 6], [0, 2, 5, 7]):
            value = IndexedSet(range(10))
            for item in removed:
                value.remove(item)
            live = list(value)
            for start, stop in ((1, 4), (2, 7), (-4, -1), (-99, 3), (None, None), (None, 4), (3, None), (99, 102), (4, 1)):
                for step in (None, 1, 2, 3, -1, -2):
                    with self.subTest(removed=removed, start=start, stop=stop, step=step):
                        if step is not None and step < 0:
                            norm = lambda x: max(len(live) + x, 0) if x is not None and x < 0 else x
                            expected = list(reversed(live))[norm(start):norm(stop):-step]
                        else:
                            expected = live[start:stop:step]
                        self.assertEqual(list(value[slice(start, stop, step)]), expected)
                        self.assertEqual(list(value.iter_slice(start, stop, step)), expected)
            for i in (0, len(live)-1, -1, -len(live)):
                self.assertEqual(value[i], live[i])
            clone = IndexedSet(live)
            self.assertEqual(clone.pop(1), live[1])
            self.assertEqual(list(clone), live[:1] + live[2:])
            value.add(20)
            self.assertEqual(list(value[:]), live + [20])
        self.assertEqual(list(IndexedSet()[:]), [])
        # Integer overflow is deliberately not this repair family's target.

    def test_addlist(self):
        from boltons.dictutils import OrderedMultiDict
        Vendored = runpy.run_path('boltons/urlutils.py', run_name='private_vendored_urlutils')['OrderedMultiDict']
        self.assertIsNot(OrderedMultiDict, Vendored)
        for cls in (OrderedMultiDict, Vendored):
            for factory in (list, tuple, iter, lambda x: (v for v in x)):
                with self.subTest(implementation=cls.__module__, factory=str(factory)):
                    value = cls([('a', -1), ('b', 9)])
                    value.addlist('a', factory([1, 2, 3]))
                    value.addlist('c', factory([4, 5]))
                    self.assertEqual(value.getlist('a'), [-1, 1, 2, 3])
                    self.assertEqual(value.get('a'), 3)
                    self.assertEqual(value.getlist('c'), [4, 5])
                    self.assertEqual(value.keys(), ['a', 'b', 'c'])
                    self.assertEqual(list(value.iteritems(multi=True)), [('a', -1), ('b', 9), ('a', 1), ('a', 2), ('a', 3), ('c', 4), ('c', 5)])
                    value.addlist('missing', factory([]))
                    value.addlist('a', factory([]))
                    self.assertNotIn('missing', value)
                    self.assertIsNone(value.get('missing'))
                    self.assertEqual(value.getlist('a'), [-1, 1, 2, 3])
                    self.assertEqual(value.keys(), ['a', 'b', 'c'])
            empty = cls()
            empty.addlist('missing', (x for x in []))
            self.assertEqual(len(empty), 0)
            self.assertEqual(empty.keys(), [])


if __name__ == '__main__':
    sys.path.insert(0, os.getcwd())
    names = {'ab2-replace-observable': 'replace', 'ab2-iso-observable': 'iso',
             'ab2-indexed-slice': 'slice', 'ab2-addlist-two-copy': 'addlist'}
    result = unittest.TestResult()
    Private('test_' + names[sys.argv[1]]).run(result)
    ok = result.wasSuccessful() and result.testsRun == 1
    print(json.dumps({'successful': ok, 'tests_run': result.testsRun,
        'failures': [(str(t), s) for t, s in result.failures], 'errors': [(str(t), s) for t, s in result.errors]}))
    raise SystemExit(0 if ok else 1)
