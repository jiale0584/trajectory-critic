"""Preregistered real upstream repair contracts; no model-generated tasks or scores."""
import argparse
import json
import subprocess
from pathlib import Path

from .repo_environment import ROOT
from .schema import write_new


# All boltons tasks are training (including previously observed addlist).
# The whole more-itertools repository/fix family remains development only.
# toolz has never been used for model calibration; all its tasks are test only.
REPAIRS = [
    ('replace-empty', '435774e', 'strutils.py', 'MultiReplace.sub', 'easy',
     'An empty MultiReplace mapping must be an identity operation for all strings. Preserve nonempty replacement behavior.'),
    ('iso-fraction', '1f37cce', 'timeutils.py', 'isoparse', 'easy',
     'Scale ISO fractional seconds to microseconds: .1 means 100000, .051 means 51000. Truncate digits beyond six; preserve whole-second timestamps.'),
    ('backoff-unit', 'ead236e', 'iterutils.py', 'backoff_iter', 'medium',
     'For valid stop>0, with factor=1 and count=None, equal start/stop yields exactly one value; unequal start/stop raises ValueError. Explicit finite count and repeat must still work, including zero start. Keep rejecting stop=0 and preserve growing factors.'),
    ('indexed-dead-slots', 'd0a284f', 'setutils.py', 'IndexedSet.iter_slice and IndexedSet._get_real_index and IndexedSet.__getitem__', 'hard',
     'Fix IndexedSet slicing after removals using apparent indices, not dead slots; negative bounds clamp to zero. Preserve the historical negative-step convention of slicing the reversed stream with forward bounds. Integer indexing and pop must reject indices outside [-len, len), including negative overflow, before and after removals. Inspect iter_slice, _get_real_index, __getitem__, pop; more than one method may need editing.'),
    ('jsonl-seek', 'f1034b0', 'jsonutils.py', 'JSONLIterator.__init__ and JSONLIterator._align_to_newline', 'hard',
     'Fix JSONLIterator negative rel_seek normalization (-0.5 means halfway from end) and nontermination when aligning past the last newline. At EOF alignment must stop at EOF, not spin. Preserve normal forward iteration and complete-line alignment.'),
]


def resolve(cache, rev):
    return subprocess.check_output(['git', '-C', str(cache), 'rev-parse', rev], text=True).strip()


def tasks():
    result = []
    cache = ROOT / 'training/artifacts/ab-source-boltons'
    for name, fix, path, symbols, difficulty, description in REPAIRS:
        # Both closely related IndexedSet fixes form ONE repair family/task.
        buggy = '609cabe^' if name == 'indexed-dead-slots' else fix + '^'
        result.append(dict(task_id='ab-' + name, repository='https://github.com/mahmoud/boltons',
            revision=resolve(cache, buggy), upstream_fix=resolve(cache, fix),
            source_cache=str(cache.relative_to(ROOT)), package='boltons', split='train',
            repair_family='boltons-' + name, difficulty=difficulty, grading_suite='ab-repairs-v1',
            editable_paths=['boltons/' + path], regression_path='tests',
            description=description + ' Inspect boltons/' + path + ' (' + symbols + '). Do not modify tests.'))
    legacy = json.loads((ROOT / 'actor/repo_tasks.json').read_text())['tasks']
    result.append({**legacy[0], 'split': 'train', 'repair_family': 'boltons-addlist', 'difficulty': 'hard'})
    for task in json.loads((ROOT / 'actor/repo_tasks_dev7b.json').read_text())['tasks'] + legacy[1:]:
        result.append({**task, 'split': 'dev', 'repair_family': 'more-itertools-ichunked-boundaries',
                       'difficulty': 'calibration'})
    cache = ROOT / 'training/artifacts/ab-source-toolz'
    for name, fix, symbol, difficulty, description in [
        ('interpose-empty', 'd2eba03', 'interpose', 'easy',
         'interpose(separator, sequence) must return an empty iterator for empty sequences and preserve lazy interposition for nonempty and one-shot inputs.'),
        ('iterable-protocol', '5a3b8b1', 'isiterable', 'medium',
         'isiterable must implement the actual Python iteration protocol: legacy __getitem__ sequences are iterable, __iter__=None is not iterable, and ordinary noniterables return False. Do not consume elements.')]:
        result.append(dict(task_id='ab-' + name, repository='https://github.com/pytoolz/toolz',
            revision=resolve(cache, fix + '^'), upstream_fix=resolve(cache, fix),
            source_cache=str(cache.relative_to(ROOT)), package='toolz', split='test',
            repair_family='toolz-' + name, difficulty=difficulty, grading_suite='ab-repairs-v1',
            editable_paths=['toolz/itertoolz.py'], regression_path='toolz/tests/test_itertoolz.py',
            description=description + ' Inspect toolz/itertoolz.py ' + symbol + '. Do not modify tests.'))
    return result


def validate_splits(items):
    if len({t['task_id'] for t in items}) != len(items):
        raise ValueError('duplicate task')
    for key in ('repository', 'repair_family'):
        for value in {t[key] for t in items}:
            if len({t['split'] for t in items if t[key] == value}) != 1:
                raise ValueError('split leakage: ' + key + ':' + value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    items = tasks()
    validate_splits(items)
    write_new(args.output, {'schema': 'tc-ab-task-distribution-v1', 'tasks': items})


if __name__ == '__main__':
    main()
