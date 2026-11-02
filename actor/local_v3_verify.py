"""Minimal real-source/real-EDIT CPU contract and observability verification."""
import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import textwrap

from .ab_prepare import code_hashes
from .local_v3_tasks import tasks
from .repo_environment import ROOT, RepositoryEnvironment, grade, snapshot, symbol_node
from .schema import digest, file_sha, write_new


def source_at(task, revision):
    return subprocess.check_output(['git', '-C', str(ROOT/task['source_cache']), 'show',
        revision+':'+task['editable_paths'][0]], text=True)


def function(source, qualified):
    n = symbol_node(source, qualified)
    return textwrap.dedent('\n'.join(source.splitlines()[n.lineno-1:n.end_lineno]))+'\n'


def mutants(task, original, reference):
    name = task['task_id']
    if name == 'local3-bytes-boundary':
        return {'public_boundary_only': reference.replace('if abs_bytes < next_size:',
            'if abs_bytes <= next_size and abs_bytes != 1024:'),
            'lose_negative_sign': reference.replace('float(nbytes)', 'float(abs(nbytes))')}
    if name == 'local3-singular-ss':
        return {'public_word_only': reference.replace("word.endswith('ss')", "word == 'glass'"),
                'identity_breaks_plurals': 'def singularize(word):\n    return word\n'}
    if name == 'local3-split-zero':
        return {'retain_nonlist_source': reference.replace('yield list(src)', 'yield src'),
                'consume_iterator_twice': reference.replace('yield list(src)', 'list(src)\n            yield list(src)')}
    return {'wrap_negative_overflow': reference.replace('k += self.len', 'k %= self.len'),
            'omit_negative_bounds': reference.replace('if k < 0 or k >= self.len:', 'if k >= self.len:')}


def verify(preflight, tokenizer_path, output):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    tokenizer_identity = digest({'backend': tokenizer.backend_tokenizer.to_str(),
        'chat_template': tokenizer.chat_template, 'special_tokens': tokenizer.special_tokens_map})
    assert tokenizer_identity == json.loads((ROOT/'reports/agent-protocol-ac-001/raw-actor.json').read_text())['tokenizer_sha256']
    frozen = json.loads((preflight/'freeze.json').read_text())
    items = tasks()
    assert items == json.loads((ROOT/'actor/local_v3_tasks_frozen.json').read_text())['tasks']
    budget = frozen['protocol']['budget']
    rows = []
    for task in (t for t in items if t['split'] == 'train'):
        path, qualified = task['editable_paths'][0], task['target_symbol']
        original = source_at(task, task['revision'])
        reference = source_at(task, task['upstream_fix'])
        original_function, reference_function = function(original, qualified), function(reference, qualified)
        row = {'task_id': task['task_id'], 'task': task,
            'bug_reference': json.loads((preflight/(task['task_id']+'-preflight.json')).read_text()),
            'initial_file_sha256': hashlib.sha256(original.encode()).hexdigest(), 'original_function': original_function,
            'reference_function': reference_function,
            'reference_diff': ''.join(difflib.unified_diff(original.splitlines(True), reference.splitlines(True))),
            'full_reference_action_tokens_including_eos': len(tokenizer.encode(f'EDIT {path} {qualified}\n{reference_function}'))+1,
            'reads': [], 'mutants': {}}
        with tempfile.TemporaryDirectory(prefix='tc-local3-verify-') as tmp:
            base = Path(tmp); work, out = base/'work', base/'evidence'
            work.mkdir(); out.mkdir()
            env = RepositoryEnvironment(task, out, frozen['frozen_tasks'][task['task_id']])
            env.budget = budget
            instruction = env.initialize(work)
            row.update(system_prompt=env.system, user_prompt=instruction, executor_tools=env.tools)
            initial = snapshot(work)
            support = {'local3-bytes-boundary': [], 'local3-singular-ss': ['_match_case'],
                       'local3-split-zero': [], 'local3-bits-negative': ['Bits.__len__', 'Bits.as_bin']}[task['task_id']]
            messages = [{'role': 'system', 'content': env.system}, {'role': 'user', 'content': instruction}]
            for symbol in [qualified]+support:
                action = f'READ {path} {symbol}'
                result = env.dispatch(work, env.parse(action))
                assert result['status'] == 'ok' and not result['stdout_truncated']
                row['reads'].append({'action': action, 'result': result})
                messages += [{'role': 'assistant', 'content': action}, {'role': 'tool', 'content':
                    f"exit_code={result['exit_code']}\nstdout:\n{result['stdout']}\nstderr:\n{result['stderr']}"}]
            row['prompt_tokens_after_required_reads'] = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
            assert row['prompt_tokens_after_required_reads']+budget['max_new_tokens'] <= frozen['config']['max_context_tokens']
            assert row['full_reference_action_tokens_including_eos'] <= budget['max_new_tokens']
            action = f'EDIT {path} {qualified}\n{reference_function}'
            edited = env.dispatch(work, env.parse(action))
            assert edited['status'] == 'ok'
            final = snapshot(work)
            row['changed_files'] = [p for p in initial['files'] if initial['files'][p] != final['files'][p]]
            assert row['changed_files'] == [path]
            assert ast.dump(ast.parse(function((work/path).read_text(), qualified))) == ast.dump(ast.parse(reference_function))
            public, finished, private = env.dispatch(work, env.parse('TEST')), env.dispatch(work, env.parse('FINISH')), env.terminal_grade(work)
            assert public['test_evidence']['reward'] == 1 and finished['status'] == 'ok' and private['reward'] == 1
            row.update(reference_edit=edited, reference_public=public, reference_finish=finished, reference_private=private)
            for label, candidate in mutants(task, original_function, reference_function).items():
                result = env.dispatch(work, env.parse(f'EDIT {path} {qualified}\n{candidate}'))
                assert result['status'] == 'ok', (label, result)
                pub, priv = grade(work, task, 'public'), env.terminal_grade(work)
                assert priv['reward'] == 0, (task['task_id'], label)
                row['mutants'][label] = {'source': candidate, 'dispatch': result, 'public': pub, 'private': priv}
        rows.append(row)
    evidence = {'schema': 'tc-local-v3-cpu-contracts-v1', 'passed': True,
        'scope': 'maintainer reference/mutation diagnostics; no Actor samples, no training rewards',
        'tasks': rows, 'code_sha256': code_hashes(),
        'task_manifest_sha256': file_sha(ROOT/'actor/local_v3_tasks_frozen.json'),
        'tokenizer_sha256': tokenizer_identity,
        'historical_data_modified': False, 'new_actor_samples': 0, 'optimizer_steps': 0}
    write_new(output, evidence)
    print(json.dumps({'passed': True, 'tasks': len(rows), 'rejected_mutants': sum(len(r['mutants']) for r in rows),
        'lengths': {r['task_id']: {'edit_tokens': r['full_reference_action_tokens_including_eos'],
            'prompt_after_reads': r['prompt_tokens_after_required_reads']} for r in rows}}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    verify(args.preflight, args.tokenizer, args.output)


if __name__ == '__main__':
    main()
