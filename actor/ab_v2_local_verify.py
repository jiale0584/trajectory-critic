"""Targeted Mac contract evidence: real tools, reference-only edits and wrong repairs.

Maintainer diagnostics, NOT Actor samples/rewards used for learning.
"""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import tempfile

from .ab_v2_tasks import tasks
from .ab_tasks import validate_splits
from .repo_environment import ROOT, RepositoryEnvironment, extract, grade, snapshot, symbol_node
from .schema import digest, file_sha, write_new

SYMBOLS = {
    'ab2-replace-observable': [('boltons/strutils.py', 'MultiReplace.sub')],
    'ab2-iso-observable': [('boltons/timeutils.py', 'isoparse')],
    'ab2-indexed-slice': [('boltons/setutils.py', 'IndexedSet.iter_slice')],
    'ab2-addlist-two-copy': [('boltons/dictutils.py', 'OrderedMultiDict.addlist'), ('boltons/urlutils.py', 'OrderedMultiDict.addlist')]}


def compact_source(source, symbol):
    node = symbol_node(source, symbol)
    if isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
        node.body.pop(0)
    return ast.unparse(node)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True, help='Existing archived tokenizer only, no model weights')
    args = p.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    items = tasks()
    assert items == json.loads((ROOT / 'actor/ab_v2_tasks_frozen.json').read_text())['tasks']
    validate_splits(items)
    frozen = json.loads((args.preflight / 'freeze.json').read_text())
    evidence = {'scope': 'maintainer contract/tool diagnostics only; no Actor/model, no historical regrades',
        'split_validation': 'repository and repair-family disjoint across splits', 'train_tasks': [],
        'historical_v1_manifest_sha256': file_sha(ROOT / 'actor/ab_tasks_frozen.json'),
        'numeric_input_manifest': json.loads((ROOT / 'training/artifacts/ab-v2-numeric-inputs/inputs.json').read_text())}
    for task in (t for t in items if t['split'] == 'train'):
        preflight = json.loads((args.preflight / (task['task_id'] + '-preflight.json')).read_text())
        row = {'task': task, 'bug_reference_preflight': preflight, 'tools': [], 'compact_reference_action_tokens': []}
        with tempfile.TemporaryDirectory(prefix='tc-ab2-tools-') as tmp:
            base = Path(tmp)
            work, out = base / 'work', base / 'output'
            work.mkdir()
            out.mkdir()
            env = RepositoryEnvironment(task, out, frozen['frozen_tasks'][task['task_id']])
            env.initialize(work)
            license_path = next(p for p in work.iterdir() if p.name.startswith('LICENSE'))
            row['license_sha256'] = file_sha(license_path)
            supporting = (['READ boltons/strutils.py MultiReplace.__init__', 'READ boltons/strutils.py MultiReplace._get_value'] if 'replace' in task['task_id'] else
                ['READ boltons/timeutils.py'] if 'iso' in task['task_id'] else
                ['READ boltons/setutils.py IndexedSet.__getitem__', 'READ boltons/setutils.py IndexedSet._get_real_index'] if 'slice' in task['task_id'] else
                ['READ boltons/dictutils.py OrderedMultiDict._insert', 'READ boltons/urlutils.py OrderedMultiDict._insert'])
            for action in supporting:
                observed = env.dispatch(work, env.parse(action))
                assert observed['status'] == 'ok'
                row['tools'].append(observed)
            for i, (path, symbol) in enumerate(SYMBOLS[task['task_id']]):
                read = env.dispatch(work, env.parse(f'READ {path} {symbol}'))
                assert read['status'] == 'ok'
                reference = subprocess.check_output(['git', '-C', str(ROOT / task['source_cache']), 'show',
                    task['upstream_fix'] + ':' + path], text=True)
                source = compact_source(reference, symbol)
                action = f'EDIT {path} {symbol}\n{source}'
                row['compact_reference_action_tokens'].append(len(tokenizer.encode(action)) + 1)
                edit = env.dispatch(work, env.parse(action))
                assert edit['status'] == 'ok'
                row['tools'] += [read, edit]
                if 'addlist' in task['task_id'] and i == 0:
                    row['one_file_only_private'] = grade(work, task, 'private')
                    assert row['one_file_only_private']['reward'] == 0
            public = env.dispatch(work, env.parse('TEST'))
            private = env.terminal_grade(work)
            assert public['exit_code'] == 0 and private['reward'] == 1
            row.update(reference_function_edits_public=public, reference_function_edits_private=private)
            assert max(row['compact_reference_action_tokens']) < 768
            # Wrong but plausible repairs must still fail independent private tests.
            path, symbol = SYMBOLS[task['task_id']][0]
            if 'replace' in task['task_id']:
                mutant = 'def sub(self, text):\n    return text'
            elif 'iso' in task['task_id']:
                mutant = "def isoparse(iso_str):\n    parts = _NONDIGIT_RE.split(iso_str)\n    args = [int(p) for p in parts]\n    if len(parts) > 6:\n        args[6] = int(str(int(parts[6])).ljust(6, '0')[:6])\n    return datetime(*args)"
            elif 'slice' in task['task_id']:
                mutant = "def iter_slice(self, start, stop, step=None):\n    stream = self\n    if start is not None and start < 0:\n        start += len(self)\n    if stop is not None and stop < 0:\n        stop += len(self)\n    if step is not None and step < 0:\n        step = -step\n        stream = reversed(self)\n    return islice(stream, start, stop, step)"
            else:
                mutant = "def addlist(self, k, v):\n    if not v:\n        return\n    v = list(v)\n    values = super().setdefault(k, [])\n    for item in v:\n        self._insert(k, item)\n    values.extend(v)"
            assert env.dispatch(work, env.parse(f'EDIT {path} {symbol}\n{mutant}'))['status'] == 'ok'
            row['wrong_repair_public'] = grade(work, task, 'public')
            row['wrong_repair_private'] = grade(work, task, 'private')
            assert row['wrong_repair_private']['reward'] == 0
            if 'replace' not in task['task_id']:
                assert row['wrong_repair_public']['reward'] == 1
            row['diagnostic_scoring_calls'] = 5 if 'addlist' in task['task_id'] else 4
        evidence['train_tasks'].append(row)
    evidence['all_four_contracts_passed'] = True
    evidence['preflight_scoring_calls'] = 16
    evidence['additional_diagnostic_scoring_calls'] = sum(t['diagnostic_scoring_calls'] for t in evidence['train_tasks'])
    write_new(args.output, evidence)


if __name__ == '__main__':
    main()
