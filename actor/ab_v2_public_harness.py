"""Public diagnostic examples only. No private suite imported into this process."""
import json
import os
import runpy
import sys
import unittest


class Public(unittest.TestCase):
    def test_replace(self):
        from boltons.strutils import MultiReplace
        for name, pairs, text, expected in (
            ('empty mapping', {}, 'public sample', 'public sample'),
            ('nonempty replacement', {'cat': 'dog'}, 'a cat!', 'a dog!')):
            with self.subTest(case=name):
                self.assertEqual(MultiReplace(pairs).sub(text), expected)

    def test_iso(self):
        from boltons.timeutils import isoparse
        for value, expected in (('2031-06-07T08:09:10', 0), ('2031-06-07T08:09:10.2', 200000)):
            with self.subTest(timestamp=value):
                self.assertEqual(isoparse(value).microsecond, expected)

    def test_slice(self):
        from boltons.setutils import IndexedSet
        value = IndexedSet(range(9))
        value.remove(1)
        for bounds, expected in (((2, 5), [3, 4, 5]), ((0, 2), [0, 2])):
            with self.subTest(bounds=bounds):
                self.assertEqual(list(value[slice(*bounds)]), expected)

    def test_addlist(self):
        from boltons.dictutils import OrderedMultiDict
        # Package import aliases dictutils at the bottom; standalone execution
        # exercises the REAL vendored implementation, not that alias twice.
        Vendored = runpy.run_path('boltons/urlutils.py', run_name='public_vendored_urlutils')['OrderedMultiDict']
        for cls in (OrderedMultiDict, Vendored):
            with self.subTest(implementation=cls.__module__):
                value = cls([('public', 10)])
                value.addlist('public', iter([20, 30]))
                self.assertEqual(value.getlist('public'), [10, 20, 30])
                self.assertEqual(list(value.iteritems(multi=True)), [('public', 10), ('public', 20), ('public', 30)])


if __name__ == '__main__':
    sys.path.insert(0, os.getcwd())
    names = {'ab2-replace-observable': 'replace', 'ab2-iso-observable': 'iso',
             'ab2-indexed-slice': 'slice', 'ab2-addlist-two-copy': 'addlist'}
    result = unittest.TestResult()
    Public('test_' + names[sys.argv[1]]).run(result)
    ok = result.wasSuccessful() and result.testsRun == 1
    print(json.dumps({'successful': ok, 'tests_run': result.testsRun,
        'failures': [(str(t), s) for t, s in result.failures], 'errors': [(str(t), s) for t, s in result.errors]}))
    raise SystemExit(0 if ok else 1)
