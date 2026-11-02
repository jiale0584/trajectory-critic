"""Only smoke tests, with no private cases in the public interpreter."""
import json
import os
import sys
import unittest


class Smoke(unittest.TestCase):
    def test_smoke(self):
        task = sys.argv[1]
        if task == 'ab-replace-empty':
            from boltons.strutils import MultiReplace
            self.assertEqual(MultiReplace({'a': 'b'}).sub('cat'), 'cbt')
        elif task == 'ab-iso-fraction':
            from boltons.timeutils import isoparse
            self.assertEqual(isoparse('2020-01-02T03:04:05').second, 5)
        elif task == 'ab-backoff-unit':
            from boltons.iterutils import backoff_iter
            self.assertEqual(list(backoff_iter(1, 4)), [1., 2., 4.])
        elif task == 'ab-indexed-dead-slots':
            from boltons.setutils import IndexedSet
            self.assertEqual(list(IndexedSet(range(5))[1:3]), [1, 2])
        elif task == 'ab-jsonl-seek':
            from boltons.jsonutils import JSONLIterator
            from io import StringIO
            self.assertEqual(list(JSONLIterator(StringIO('1\n2\n'))), [1, 2])
        elif task == 'ab-interpose-empty':
            from toolz import interpose
            self.assertEqual(list(interpose('-', [1, 2])), [1, '-', 2])
        elif task == 'ab-iterable-protocol':
            from toolz import isiterable
            self.assertTrue(isiterable([1]))
            self.assertFalse(isiterable(1))
        else:
            raise ValueError('unknown task')


if __name__ == '__main__':
    sys.path.insert(0, os.getcwd())
    result = unittest.TestResult()
    Smoke('test_smoke').run(result)
    print(json.dumps({'successful': result.wasSuccessful() and result.testsRun == 1,
        'tests_run': result.testsRun, 'failures': [(str(t), s) for t, s in result.failures],
        'errors': [(str(t), s) for t, s in result.errors]}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
