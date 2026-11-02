"""Four real, independent upstream repair families; held-out contracts unchanged."""
import argparse
import json
from pathlib import Path

from .ab_tasks import validate_splits
from .repo_environment import ROOT
from .schema import write_new

SPECS = [
    ('bytes-boundary', '8a2a93d8213e1fa4da30c8167ab1a18caad17a17',
     '766b5547392fe8d54c1e000098499dc556bb5cb7', 'strutils.py', 'bytes2human',
     'Fix bytes2human unit selection at exact powers of 1024 in the B-through-T range: '
     '1024 is 1K, and successive powers through 1024**4 use M, G and T. Preserve '
     'negative signs, ordinary and just-below-boundary values, and ndigits formatting. '
     'The separate largest-suffix/yottabyte issue is outside this contract. '
     'Preserve the existing conversion/formatting body; inspect bytes2human in boltons/strutils.py.'),
    ('singular-ss', '55dfe5077bcb5fa76611b5f2a557ea6c442ad87c',
     '1e61524a798ea73632029a013a7686036d5c126f', 'strutils.py', 'singularize',
     'Fix singularize so already-singular English words ending in double s stay unchanged, '
     'with their original case preserved. Keep the existing irregular-word, ies, es and '
     'ordinary-plural rules, and make repeated singularization stable on these double-s '
     'words. This is the existing heuristic, not a general English inflection engine. '
     'Inspect singularize and _match_case in boltons/strutils.py; retain the working branches.'),
    ('split-zero', '3970a80f63807392e512340c25dc2db473bcba70',
     '4aa77cddb5d06def130df6f09aefab4018fa487c', 'iterutils.py', 'split_iter',
     'Fix split_iter(src, sep=None, maxsplit=0) to yield one list containing the original '
     'elements, not a list containing the source object. Lists, tuples and one-shot '
     'iterators must agree, without mutating the input. An empty source yields one empty '
     'group ([[]] after list()). Preserve lazy creation of the outer generator, normal '
     'separator behavior and positive maxsplit limits. Inspect split_iter in boltons/iterutils.py '
     'and preserve its working normal-splitting body.'),
    ('bits-negative', '19bd337cad0760945dfe0245434d8253156ee390',
     '5eb6cc045560abf320712f262346ae95fb66d448', 'mathutils.py', 'Bits.__getitem__',
     'Fix Bits integer indexing: negative indices must refer to the corresponding bit '
     'from the end, and indices outside [-len, len) must raise IndexError. Valid integer '
     'access still returns bool. Preserve positive indexing, slicing and TypeError for '
     'unsupported index types. Inspect Bits.__getitem__, Bits.__len__ and Bits.as_bin in '
     'boltons/mathutils.py; retain the existing bit representation and slice branch.'),
]


def tasks():
    result = []
    for name, parent, fix, filename, target, description in SPECS:
        result.append({'task_id': 'local3-'+name,
            'repository': 'https://github.com/mahmoud/boltons', 'revision': parent,
            'upstream_fix': fix, 'source_cache': 'training/artifacts/ab-source-boltons',
            'package': 'boltons', 'split': 'train', 'repair_family': 'boltons-local-'+name,
            'grading_suite': 'local-repairs-v3', 'editable_paths': ['boltons/'+filename],
            'target_symbol': target, 'description': description+' Do not modify tests.',
            'preflight_public_rewards': {'buggy': 0., 'upstream_reference': 1.}})
    old = json.loads((ROOT/'actor/ab_v2_tasks_frozen.json').read_text())['tasks']
    result += [t for t in old if t['split'] != 'train']
    validate_splits(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    write_new(args.output, {'schema': 'tc-local-repairs-v3-tasks', 'tasks': tasks(),
        'split_unit': 'repository AND repair family; vendored copies stay in same family',
        'backup_not_in_roster': {'family': 'url-empty-user-password',
            'revision': 'e4eb59ff791c58100c935e6a39400bead540137d',
            'upstream_fix': '6c42ebb48f604f3fdce654cfddb0def2e3c0a2af',
            'status': 'not sampled, not an automatic replacement'}})


if __name__ == '__main__':
    main()
