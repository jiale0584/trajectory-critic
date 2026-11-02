"""Public diagnostic examples only; no import of the private suite."""
import json
import os
import sys
import unittest


class Public(unittest.TestCase):
    def test_bytes(self):
        from boltons.strutils import bytes2human
        self.assertEqual(bytes2human(1024), '1K')
        self.assertEqual(bytes2human(2048), '2K')

    def test_singular(self):
        from boltons.strutils import singularize
        self.assertEqual(singularize('glass'), 'glass')
        self.assertEqual(singularize('glasses'), 'glass')

    def test_split(self):
        from boltons.iterutils import split_iter
        self.assertEqual(list(split_iter((1, None, 2), maxsplit=0)), [[1, None, 2]])
        self.assertEqual(list(split_iter([1, None, 2])), [[1], [2]])

    def test_bits(self):
        from boltons.mathutils import Bits
        self.assertIs(Bits('101')[-1], True)
        self.assertIs(Bits('101')[1], False)


if __name__ == '__main__':
    sys.path.insert(0, os.getcwd())
    names = {'local3-bytes-boundary': 'bytes', 'local3-singular-ss': 'singular',
             'local3-split-zero': 'split', 'local3-bits-negative': 'bits'}
    if sys.argv[2] != 'public':
        raise ValueError('public examples only')
    result = unittest.TestResult()
    Public('test_'+names[sys.argv[1]]).run(result)
    ok = result.wasSuccessful() and result.testsRun == 1
    print(json.dumps({'successful': ok, 'tests_run': result.testsRun,
        'failures': [(str(t), s) for t, s in result.failures],
        'errors': [(str(t), s) for t, s in result.errors]}))
    raise SystemExit(0 if ok else 1)
