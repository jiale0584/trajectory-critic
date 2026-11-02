"""Researcher-converted historical edit intents; never new Actor trajectories."""
import argparse
import ast
import json
from pathlib import Path
import re
import tarfile
import tempfile
import textwrap

from .local_edit import ActionError, LocalEditEnvironment, parse
from .protocol_compare import HISTORICAL_SHA
from .repo_environment import ROOT, snapshot, symbol_node
from .schema import digest, file_sha, write_new

CAL = 'trajectory-critic/training/artifacts/ab-v2/calibration/attempt-000/calibration/'
CASES = [('e008', 1, 'module_imports'), ('e005', 2, 'complete_class'),
         ('e016', 5, 'unqualified_method'), ('e031', 1, 'two_files'),
         ('e026', 2, 'function_followed_by_TEST')]


def verify(archive, output):
    if file_sha(archive) != HISTORICAL_SHA:
        raise ValueError('unexpected historical evidence')
    with tarfile.open(archive) as tar:
        all_steps = [json.loads(line) for line in tar.extractfile(CAL+'steps.jsonl')]
        frozen = json.load(tar.extractfile('trajectory-critic/training/artifacts/ab-v2-linux-freeze/freeze.json'))
        chosen = [next(s for s in all_steps if (s['episode_id'], s['step_id']) == (e, i)) for e, i, _ in CASES]
        needed = {info['sha256'] for s in chosen for info in s['environment_before']['files'].values() if info['type'] == 'file'}
        blobs = {}
        for member in tar.getmembers():
            sha = member.name.rsplit('/', 1)[-1]
            if member.name.startswith(CAL+'blobs/') and sha in needed:
                blobs[sha] = tar.extractfile(member).read()
        for sha, data in blobs.items():
            import hashlib
            assert hashlib.sha256(data).hexdigest() == sha
        assert set(blobs) == needed
    tasks = {t['task_id']: t for t in frozen['tasks']}
    results = []
    for step, (_, _, kind) in zip(chosen, CASES):
        raw = step['raw_assistant_text']
        try:
            parse(raw)
        except ActionError:
            pass
        else:
            raise AssertionError('historical legacy action unexpectedly accepted as new protocol')
        action = step['actual_tool_arguments']
        args = action['arguments']
        interpretations = []
        if kind == 'two_files':
            text = raw.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()
            parts = re.split(r'(?m)^EDIT (\S+) (\S+)\n', text)
            assert parts[0] == '' and len(parts) == 7
            for i in (1, 4):
                interpretations.append((parts[i], parts[i+1], parts[i+2].strip()))
        else:
            content = args['content'].strip()
            if kind == 'function_followed_by_TEST':
                assert content.endswith('\nTEST')
                content = content[:-len('\nTEST')]
            interpretations.append((args['path'], args['symbol'], content))
        blocks, basis, expected_files = [], [], {}
        for path, symbol, content in interpretations:
            fence = re.fullmatch(r'```(?:python)?\s*\n(.*?)\n```', content, re.S)
            if fence:
                content = fence.group(1)
            ast.parse(textwrap.dedent(content))  # Do not complete truncated code.
            source = blobs[step['environment_before']['files'][path]['sha256']].decode()
            if kind == 'unqualified_method':
                candidates = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == symbol]
                assert len(candidates) == 1
                node = candidates[0]
                qualification = 'IndexedSet.'+symbol
                assert symbol_node(source, qualification).lineno == node.lineno
            else:
                node = symbol_node(source, symbol)
                qualification = symbol
            old = '\n'.join(source.splitlines()[node.lineno-1:node.end_lineno])
            replacement = textwrap.indent(textwrap.dedent(content).strip(), ' '*node.col_offset)
            assert source.count(old) == 1
            expected_files[path] = source.replace(old, replacement, 1)
            blocks.append(f'EDIT {path}\n<<<<<<< SEARCH\n{old}\n=======\n{replacement}\n>>>>>>> REPLACE')
            basis.append({'path': path, 'original_header_symbol': symbol, 'source_target': qualification,
                'original_lines': [node.lineno, node.end_lineno], 'old_text_sha256': digest(old),
                'new_text_sha256': digest(replacement)})
        converted = '\n'.join(blocks)
        task = tasks[step['task_id']]
        with tempfile.TemporaryDirectory(prefix='tc-historical-edit-') as tmp:
            base = Path(tmp)
            work = base/'work'
            work.mkdir()
            for relative, info in step['environment_before']['files'].items():
                target = work/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if info['type'] == 'file':
                    target.write_bytes(blobs[info['sha256']])
                    target.chmod(info['mode'])
                else:
                    target.symlink_to(info['target'])
            assert snapshot(work) == step['environment_before']
            env = LocalEditEnvironment(task, base, frozen['frozen_tasks'][task['task_id']])
            env.budget = frozen['protocol']['budget']
            before = snapshot(work)
            result = env.dispatch(work, parse(converted))
            after = snapshot(work)
            assert result['status'] == 'ok', result
            for relative, info in before['files'].items():
                if relative not in {b['path'] for b in basis}:
                    assert after['files'][relative] == info
            for path, _, content in interpretations:
                # The executor applied recorded text, not a hidden task-specific patch.
                assert (work/path).read_bytes() == expected_files[path].encode('utf-8')
            results.append({'episode_id': step['episode_id'], 'step_id': step['step_id'], 'kind': kind,
                'task_id': step['task_id'], 'historical_record_hash': step['behavior_record_hash'],
                'historical_raw_sha256': digest(raw), 'historical_raw_action': raw,
                'historical_error': step['tool_output_evidence'][0]['stderr'],
                'conversion_basis': basis, 'converted_action': converted,
                'omitted_action': 'TEST (not executed or counted as a new sample)' if kind == 'function_followed_by_TEST' else None,
                'result': result, 'before_sha256': digest(before), 'after_sha256': digest(after),
                'new_model_samples': 0, 'researcher_converted_not_on_policy': True,
                'repair_success_claimed': False})
    skipped = next(s for s in all_steps if (s['episode_id'], s['step_id']) == ('e018', 1))
    assert skipped['termination_kind'] == 'max_new_tokens'
    report = {'schema': 'tc-local-edit-historical-intents-v1', 'archive_sha256': HISTORICAL_SHA,
        'code_sha256': {name: file_sha(ROOT/'actor'/name) for name in ('local_edit.py', 'local_edit_history.py')},
        'cases': results, 'converted_cases_applied': len(results),
        'skipped': [{'episode_id': 'e018', 'step_id': 1,
            'reason': 'length-limited class output; no complete replacement inferred'}],
        'historical_data_unchanged': file_sha(archive) == HISTORICAL_SHA,
        'new_actor_samples': 0, 'not_training_data': True}
    write_new(output, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=ROOT/'training/artifacts/project2-7b-ab-v2-001.tar.gz')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = verify(args.archive, args.output)
    print(json.dumps({'converted_cases_applied': result['converted_cases_applied'], 'skipped': result['skipped'],
        'not_training_data': True}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
