"""Independent terminal binary contracts. No partial/process reward."""
import json
import os
import sys
import unittest


class Bytes(unittest.TestCase):
    def test_boundaries(self):
        from boltons.strutils import bytes2human as f
        for exponent, unit in enumerate('KMGT', 1):
            for sign in (1, -1):
                with self.subTest(exponent=exponent, sign=sign):
                    self.assertEqual(f(sign*1024**exponent), ('-' if sign < 0 else '')+'1'+unit)

    def test_formatting_and_regression(self):
        from boltons.strutils import bytes2human as f
        for value, digits, expected in ((0, 2, '0.00B'), (1023, 0, '1023B'),
                (-1023, 0, '-1023B'), (1024**2-1, 1, '1024.0K'),
                (128991, 0, '126K'), (100001221, 0, '95M'),
                (1536, 1, '1.5K'), (-1536, 2, '-1.50K'), (1024**3, 3, '1.000G')):
            with self.subTest(value=value, digits=digits):
                self.assertEqual(f(value, digits), expected)


class Singular(unittest.TestCase):
    def test_target_and_case(self):
        from boltons.strutils import singularize as f
        for word in ('boss', 'class', 'kiss', 'address', 'business', 'press', 'Glass', 'BOSS', ' Class '):
            with self.subTest(word=word):
                self.assertEqual(f(word), word)
                self.assertEqual(f(f(word)), word)

    def test_regression(self):
        from boltons.strutils import singularize as f
        for word, expected in (('glasses', 'glass'), ('bosses', 'boss'), ('classes', 'class'),
                ('addresses', 'address'), ('Activities', 'Activity'), ('FEET', 'FOOT'),
                ('chances', 'chance'), ('cats', 'cat'), ('', ''), ('cat', 'cat')):
            with self.subTest(word=word):
                self.assertEqual(f(word), expected)


class Split(unittest.TestCase):
    def test_shapes_and_one_shot(self):
        from boltons.iterutils import split_iter
        for values in ([], [9], [7, None, 8, None]):
            for factory in (list, tuple, iter, lambda v: (x for x in v)):
                with self.subTest(values=values, factory=str(factory)):
                    source = factory(values)
                    result = list(split_iter(source, maxsplit=0))
                    self.assertEqual(result, [values])
                    self.assertIs(type(result[0]), list)
                    if isinstance(source, list):
                        self.assertEqual(source, values)
                        self.assertIsNot(result[0], source)

    def test_consumption_and_outer_laziness(self):
        from boltons.iterutils import split_iter
        consumed = []
        def source():
            for value in (4, 5, 6):
                consumed.append(value)
                yield value
        original = source()
        groups = split_iter(original, maxsplit=0)
        self.assertEqual(consumed, [])
        self.assertEqual(next(groups), [4, 5, 6])
        self.assertEqual(consumed, [4, 5, 6])
        self.assertEqual(list(groups), [])
        self.assertEqual(list(original), [])

    def test_normal_splitting(self):
        from boltons.iterutils import split_iter
        self.assertEqual(list(split_iter([None, 1, None, None, 2, None])), [[1], [2]])
        self.assertEqual(list(split_iter([1, None, None, 2], sep=[None])), [[1], [], [2]])
        self.assertEqual(list(split_iter([1, 0, 2, 0, 3], sep=0, maxsplit=1)), [[1], [2, 0, 3]])
        self.assertEqual(list(split_iter(iter([1, -1, 2, -2, 3]), sep=lambda x: x < 0)), [[1], [2], [3]])


class BitIndex(unittest.TestCase):
    def test_valid_integers(self):
        from boltons.mathutils import Bits
        for text in ('0', '1', '10', '00101', '1100100'):
            value = Bits(text)
            for index in range(-len(text), len(text)):
                with self.subTest(text=text, index=index):
                    self.assertIs(value[index], text[index] == '1')

    def test_bounds(self):
        from boltons.mathutils import Bits
        for text in ('1', '10', '00101'):
            for index in (-len(text)-1, -len(text)-7, len(text), len(text)+5):
                with self.subTest(text=text, index=index):
                    with self.assertRaises(IndexError):
                        Bits(text)[index]

    def test_slices_and_types(self):
        from boltons.mathutils import Bits
        value = Bits('001101')
        for bounds in (slice(1, 5), slice(None, None, -1), slice(-4, -1), slice(None, None, 2)):
            self.assertIsInstance(value[bounds], Bits)
            self.assertEqual(value[bounds].as_bin(), '001101'[bounds])
        for index in ('1', 1.0, None, True):
            with self.subTest(index=index):
                with self.assertRaises(TypeError):
                    value[index]


if __name__ == '__main__':
    sys.path.insert(0, os.getcwd())
    suites = {'local3-bytes-boundary': Bytes, 'local3-singular-ss': Singular,
              'local3-split-zero': Split, 'local3-bits-negative': BitIndex}
    if sys.argv[2] != 'private':
        raise ValueError('independent private terminal suites only')
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(suites[sys.argv[1]])
    expected = suite.countTestCases()
    result = unittest.TestResult()
    suite.run(result)
    ok = result.wasSuccessful() and result.testsRun == expected
    print(json.dumps({'successful': ok, 'tests_run': result.testsRun, 'expected_tests': expected,
        'failures': [(str(t), s) for t, s in result.failures],
        'errors': [(str(t), s) for t, s in result.errors]}))
    raise SystemExit(0 if ok else 1)
