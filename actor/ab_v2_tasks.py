"""Build v2 from pinned upstream sources; v1 contracts remain untouched."""
import argparse
import json
from pathlib import Path

from .ab_tasks import validate_splits, resolve
from .repo_environment import ROOT
from .schema import write_new


def tasks():
    old = json.loads((ROOT / 'actor/ab_tasks_frozen.json').read_text())['tasks']
    by_id = {t['task_id']: t for t in old}
    specs = [
        ('ab-replace-empty', 'ab2-replace-observable',
         'Fix MultiReplace so an empty mapping or empty pair iterable is an identity operation, while nonempty literal/regex replacements retain their semantics. Inspect MultiReplace.sub, its constructor and callback in boltons/strutils.py to understand how replacement state is represented. Public TEST includes an empty case and normal replacement feedback. Do not modify tests.'),
        ('ab-iso-fraction', 'ab2-iso-observable',
         'Fix isoparse fractional seconds in boltons/timeutils.py: scale fractional digits to microseconds, preserve leading-zero precision, truncate beyond six digits, and preserve whole-second/date fields. Inspect isoparse and the splitting expression it uses. Public TEST includes a fractional-second example. Do not modify tests.'),
        ('ab-indexed-dead-slots', 'ab2-indexed-slice',
         'Fix IndexedSet slicing after removals. Slice bounds refer to the live apparent sequence, not internal dead slots. Normalize negative bounds with clamping; support None bounds and positive strides. Preserve the historical negative-step convention: slice the reversed live stream using forward bounds (with negative bounds normalized by live length). Keep legal integer access, pop and mutation behavior working. Integer out-of-range/negative-overflow repair is a separate defect and is NOT required by this contract. Inspect IndexedSet.iter_slice, _get_real_index, __getitem__ and iteration in boltons/setutils.py. Public TEST exercises a deletion followed by slicing. Do not modify tests.'),
        ('boltons-addlist-iterators', 'ab2-addlist-two-copy',
         'Fix OrderedMultiDict.addlist for one-shot iterators/generators in BOTH boltons/dictutils.py and the vendored implementation in boltons/urlutils.py. Nonempty and empty iterators must behave like lists: preserve existing values, do not introduce keys for empty inputs, and keep getlist/get/keys/iteritems internally consistent. Read both implementations and relevant helpers to understand the representation; preserve list/tuple inputs. Public TEST supplies iterator feedback for each implementation. Do not modify tests.')]
    result = []
    for source, task_id, description in specs:
        task = {**by_id[source], 'task_id': task_id, 'grading_suite': 'ab-repairs-v2',
                'description': description, 'difficulty': 'moderate' if 'addlist' not in task_id else 'harder',
                'preflight_public_rewards': {'buggy': 0., 'upstream_reference': 1.}}
        if task_id == 'ab2-indexed-slice':
            task['upstream_fix'] = resolve(ROOT / task['source_cache'], '609cabe')
        result.append(task)
    result += [t for t in old if t['split'] != 'train']
    validate_splits(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    write_new(args.output, {'schema': 'tc-ab-task-distribution-v2', 'tasks': tasks(),
        'excluded_v1_train': ['ab-backoff-unit', 'ab-jsonl-seek'],
        'split_unit': 'repository AND upstream repair family; all boltons seen training domain'})


if __name__ == '__main__':
    main()
