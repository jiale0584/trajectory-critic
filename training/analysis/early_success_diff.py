"""Read archived samples and Git objects only; never execute candidate code or regrade.

Outputs new evidence files. No checkout, model loading, sampling, or training imports.
"""
import argparse
import ast
from collections import Counter, defaultdict
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

from actor.schema import digest, file_sha

ROOT = Path(__file__).resolve().parents[2]
EARLY = 'training/artifacts/7b-boundary-reference-001/round-000/'
V1 = 'trajectory-critic/training/artifacts/ab-v1/20261026-A-first/'
V2 = 'trajectory-critic/training/artifacts/ab-v2/calibration/attempt-000/calibration/'
AC = 'trajectory-critic/training/artifacts/agent-protocol-ac-001/'
ARCHIVES = {
    'early': ('project2-7b-archive-001.tar.gz', 'cf5e731aac1881f307e715ad191d4bb5e6055c42dd3f99cfba20e71ed3f23ba6'),
    'v1': ('project2-7b-ab-002.tar.gz', 'dcb443784646d8dcb4b145573e399a9490109f90c1307419120398c4b29e27c1'),
    'v2': ('project2-7b-ab-v2-001.tar.gz', 'e666609dbbbc45856cda1b38b1a678a0b185d89ebf77d1bea119bdfc28de4710'),
    'ac': ('project2-agent-protocol-ac-001.tar.gz', '7edb7ba753680f7688918790fa5afe5996be65c5de609e431b68a17112ed0b83'),
}


def git(*args, cwd=ROOT):
    return subprocess.check_output(['git', '-C', str(cwd), *args], text=True)


def read_archive(path, kind):
    selected, blobs = {}, {}
    prefixes = {'early': ['training/artifacts/7b-boundary-reference-001/', 'training/artifacts/7b-linux-freeze-005/', 'evidence/source/actor/'],
                'v1': ['trajectory-critic/training/artifacts/ab-v1/', 'trajectory-critic/training/artifacts/ab-linux-freeze-001/'],
                'v2': ['trajectory-critic/training/artifacts/ab-v2/', 'trajectory-critic/training/artifacts/ab-v2-linux-freeze/'],
                'ac': [AC]}[kind]
    # Stream once: large checkpoints/gradient tensors are skipped, not extracted.
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            name = member.name
            if not member.isfile() or not any(name.startswith(p) for p in prefixes):
                continue
            if '/blobs/' in name:
                data = archive.extractfile(member).read()
                sha = hashlib.sha256(data).hexdigest()
                assert sha == Path(name).name
                if sha in blobs:
                    assert blobs[sha] == data
                blobs[sha] = data
            elif (name.endswith(('steps.jsonl', 'episodes.json', '/episode.json', 'freeze.json', 'tokenizer/tokenizer.json', '/experiment.json', '/manifest.json', '/raw-actor.json'))
                  or name.startswith('evidence/source/actor/') and name.endswith(('.py', '.json'))):
                selected[name] = archive.extractfile(member).read()
    return selected, blobs


def parse_json(data):
    return json.loads(data)


def load_steps(files, name):
    return [json.loads(line) for line in files[name].splitlines()]


def symbol(source, qualified):
    nodes = ast.parse(source).body
    for part in qualified.split('.'):
        node = next(n for n in nodes if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == part)
        nodes = node.body
    return node


def function_source(source, qualified):
    node = symbol(source, qualified)
    return '\n'.join(source.splitlines()[node.lineno-1:node.end_lineno]) + '\n'


def strip_docstring(source, qualified):
    node = symbol(source, qualified)
    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
        node.body.pop(0)
    return ast.unparse(node) + '\n'


def patch(before, after, path):
    return ''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
        fromfile='before/'+path, tofile='after/'+path))


def stage_summary(steps, episodes, prefix):
    tasks = {}
    for task_id in sorted({e['task_id'] for e in episodes}):
        es = [e for e in episodes if e['task_id'] == task_id]
        ss = [s for s in steps if s['task_id'] == task_id]
        edits = [s for s in ss if s['actual_tool_arguments'] and s['actual_tool_arguments']['name'].startswith('edit_')]
        tests = [s for s in ss if s['actual_tool_arguments'] and s['actual_tool_arguments']['name'] == 'run_tests']
        tasks[task_id] = {'episodes': len(es), 'successes': sum(e['reward'] == 1 for e in es),
            'decisions': len(ss), 'parser_failures': sum(s['actual_tool_arguments'] is None for s in ss),
            'tool_errors': sum(s['tool_output_evidence'][0]['status'] == 'tool_error' for s in ss),
            'applied_edits': sum(s['tool_output_evidence'][0]['status'] == 'ok' for s in edits),
            'changed_edits': sum(bool(s['tool_output_evidence'][0]['changed_files']) for s in edits),
            'public_calls': len(tests), 'public_passes': sum(s['tool_output_evidence'][0]['test_evidence']['reward'] == 1 for s in tests),
            'terminations': dict(Counter(e['termination'] for e in es)),
            'max_prompt_tokens': max(len(s['prompt_token_ids']) for s in ss),
            'max_generated_action_tokens': max(len(s['generated_token_ids']) for s in ss),
            'action_cap_hits': sum(len(s['generated_token_ids']) == s['sampling']['max_new_tokens'] for s in ss)}
    first = steps[0]
    identity = {k: first[k] for k in ('model_id', 'model_revision', 'base_weight_sha256', 'tokenizer_sha', 'actor_version', 'behavior_version', 'action_protocol')}
    return {'source_prefix': prefix, 'tasks': tasks, 'identity': identity,
        'system_prompts': sorted({s['context_messages'][0]['content'] for s in steps}),
        'user_prompts': {s['task_id']: s['context_messages'][1]['content'] for s in steps},
        'sampling_variants': list({digest(s['sampling']): s['sampling'] for s in steps}.values()),
        'first_budget': first['budget_before'], 'executor_tools': first['executor_tools'],
        'model_tools_argument': first['tools'],
        'context_limit': first['decision_anchor_payload']['budget']['context_limit'],
        'runtime': first['decision_anchor_payload']['environment']['runtime']}


def decision_evidence(s, prefix):
    ev = s['tool_output_evidence'][0]
    return {'episode': s['episode_id'], 'step': s['step_id'], 'task': s['task_id'],
        'source': prefix+'steps.jsonl', 'seed': s['seed'],
        'raw_assistant_text': s['raw_assistant_text'], 'actual_tool_arguments': s['actual_tool_arguments'],
        'sampling': s['sampling'], 'prompt_tokens': len(s['prompt_token_ids']),
        'generated_tokens': len(s['generated_token_ids']), 'status': ev['status'],
        'raw_response_sha256': hashlib.sha256(s['raw_assistant_text'].encode()).hexdigest(),
        'stdout': ev['stdout'], 'stderr': ev['stderr'], 'changed_files': ev['changed_files'],
        'before_state': s['environment_state_id'], 'after_state': digest(s['environment_after']),
        'public_reward': ev.get('test_evidence', {}).get('reward')}


def success_evidence(steps, episodes, blobs):
    records, patches = [], defaultdict(list)
    for e in episodes:
        if e['reward'] != 1:
            continue
        ss = [s for s in steps if s['episode_id'] == e['episode_id']]
        assert [s['actual_tool_arguments']['name'] for s in ss] == ['read_file', 'edit_function', 'run_tests', 'finish']
        before, after = ss[0]['environment_before'], ss[-1]['environment_after']
        changes = [p for p in before['files'] if before['files'][p] != after['files'][p]]
        assert changes == ['more_itertools/more.py']
        path = changes[0]
        a, b = (blobs[state['files'][path]['sha256']].decode() for state in (before, after))
        diff = patch(a, b, path)
        edits = ss[1]['actual_tool_arguments']['arguments']['content']
        ast_sha = digest(ast.dump(ast.parse(edits), include_attributes=False))
        patches[hashlib.sha256(diff.encode()).hexdigest()].append(e['episode_id'])
        record = {'episode_id': e['episode_id'], 'task_id': e['task_id'],
            'system_prompt': ss[0]['context_messages'][0]['content'], 'user_prompt': ss[0]['context_messages'][1]['content'],
            'initial_state_sha256': digest(before), 'final_state_sha256': digest(after),
            'initial_environment_with_task_runtime_sha256': ss[0]['environment_only_sha256'],
            'final_environment_with_task_runtime_sha256': digest({
                **ss[-1]['decision_anchor_payload']['environment'], 'worktree': after}),
            'initial_file_sha256': before['files'][path]['sha256'], 'final_file_sha256': after['files'][path]['sha256'],
            'initial_function': function_source(a, 'ichunked'), 'final_function': function_source(b, 'ichunked'),
            'unified_diff': diff, 'patch_sha256': hashlib.sha256(diff.encode()).hexdigest(),
            'replacement_ast_sha256': ast_sha,
            'actions': [dict(decision_evidence(s, EARLY), line=steps.index(s)+1) for s in ss],
            'terminal_evidence': e['evidence'], 'reward': e['reward'],
            'max_prompt_tokens': max(len(s['prompt_token_ids']) for s in ss),
            'max_sequence_tokens': max(len(s['input_ids']) for s in ss),
            'generated_tokens': sum(len(s['generated_token_ids']) for s in ss)}
        records.append(record)
    assert len(records) == 6
    return {'episodes': records, 'unique_exact_patches': len(patches), 'patch_groups': dict(patches),
        'unique_replacement_asts': len({r['replacement_ast_sha256'] for r in records}),
        'unique_initial_states': len({r['initial_state_sha256'] for r in records}),
        'unique_final_states': len({r['final_state_sha256'] for r in records}),
        'unique_initial_files': len({r['initial_file_sha256'] for r in records}),
        'unique_final_files': len({r['final_file_sha256'] for r in records}),
        'unique_initial_environments_including_task_runtime': len({r['initial_environment_with_task_runtime_sha256'] for r in records}),
        'unique_final_environments_including_task_runtime': len({r['final_environment_with_task_runtime_sha256'] for r in records}),
        'unique_before_after_states_all_success_steps': len({h for r in records for s in r['actions'] for h in (s['before_state'], s['after_state'])})}


SYMBOLS = {'strutils.py': ['MultiReplace.__init__', 'MultiReplace.sub', 'MultiReplace._get_value'],
           'timeutils.py': ['isoparse'], 'iterutils.py': ['backoff_iter'],
           'setutils.py': ['IndexedSet.iter_slice', 'IndexedSet._get_real_index', 'IndexedSet.__getitem__', 'IndexedSet.pop'],
           'jsonutils.py': ['JSONLIterator.__init__', 'JSONLIterator._align_to_newline'],
           'dictutils.py': ['OrderedMultiDict.addlist', 'OrderedMultiDict._insert', 'OrderedMultiDict.setdefault'],
           'urlutils.py': ['OrderedMultiDict.addlist', 'OrderedMultiDict._insert', 'OrderedMultiDict.setdefault'],
           'more.py': ['ichunked', '_ichunk', 'chunked']}


def source_review(task, tokenizer, override_symbols=None):
    cache = ROOT/task['source_cache']
    result = {'task': task, 'files': {}}
    for path in task['editable_paths']:
        a = git('show', task['revision']+':'+path, cwd=cache)
        b = git('show', task['upstream_fix']+':'+path, cwd=cache)
        diff = patch(a, b, path)
        symbols = {}
        for qualified in (override_symbols or SYMBOLS.get(Path(path).name, [])):
            try:
                old, new = function_source(a, qualified), function_source(b, qualified)
            except StopIteration:
                continue
            compact = strip_docstring(b, qualified)
            symbols[qualified] = {'initial_lines': len(old.splitlines()), 'initial_chars': len(old),
                'initial_body_ast_statements': sum(isinstance(n, ast.stmt) for n in ast.walk(symbol(a, qualified))),
                'initial_source': old, 'reference_source': new,
                'full_reference_edit_tokens': len(tokenizer.encode('EDIT '+path+' '+qualified+'\n'+new).ids),
                'compact_reference_edit_tokens': len(tokenizer.encode('EDIT '+path+' '+qualified+'\n'+compact).ids),
                'compact_reference_source': compact,
                'source_changed': old != new}
        result['files'][path] = {'initial_sha256': hashlib.sha256(a.encode()).hexdigest(),
            'initial_lines': len(a.splitlines()), 'initial_chars': len(a),
            'module_bindings': [ast.get_source_segment(a, n) for n in ast.parse(a).body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_NONDIGIT_RE' for t in n.targets)],
            'reference_diff': diff,
            'reference_added_lines': sum(l.startswith('+') and not l.startswith('+++') for l in diff.splitlines()),
            'reference_removed_lines': sum(l.startswith('-') and not l.startswith('---') for l in diff.splitlines()),
            'symbols': symbols}
    return result


def proposed_contracts(tokenizer):
    # Research proposals, NOT an executable task manifest or an admission receipt.
    cache = ROOT/'training/artifacts/ab-source-boltons'
    specifications = [
        ('bytes-unit-boundary', '766b554', 'strutils.py', 'bytes2human', 'P0',
         'Within the B-through-T unit range, exact powers 1024**1 through 1024**4 select the next unit; preserve negative signs, sub-boundary values and ndigits formatting. The separate maximum-suffix/yottabyte defect is outside this contract.'),
        ('singular-double-s', '1e61524', 'strutils.py', 'singularize', 'P0',
         'Already-singular words ending in ss stay unchanged with case preserved; retain existing ies/es and ordinary plural behavior, including idempotency on these ss words.'),
        ('split-zero-maxsplit', '4aa77cd', 'iterutils.py', 'split_iter', 'P0',
         'maxsplit=0 yields one list of the original elements rather than a nested source object, for list, tuple and one-shot sources; an empty source yields one empty group ([[]] after list()). Preserve the normal separator/maxsplit behavior.'),
        ('bits-negative-index', '5eb6cc0', 'mathutils.py', 'Bits.__getitem__', 'P0',
         'Negative integer indices follow sequence normalization; valid indices return bool bits, out-of-range indices on either side raise IndexError. Preserve slicing and invalid-type behavior.'),
        ('url-empty-user-password', '6c42ebb', 'urlutils.py', 'URL.get_authority', 'P1',
         'Serialize a present password even with an empty username when userinfo is enabled; preserve quoting, ordinary credentials and with_userinfo=False redaction.'),
    ]
    output = []
    for family, fix, filename, qualified, priority, contract in specifications:
        reference = git('rev-parse', fix, cwd=cache).strip()
        task = {'task_id': 'proposed-local-'+family, 'repository': 'https://github.com/mahmoud/boltons',
            'revision': git('rev-parse', fix+'^', cwd=cache).strip(), 'upstream_fix': reference,
            'source_cache': str(cache.relative_to(ROOT)), 'editable_paths': ['boltons/'+filename],
            'repair_family': family, 'proposed_split': 'train', 'contract': contract,
            'priority': priority, 'not_executed_or_frozen': True}
        entry = source_review(task, tokenizer, [qualified])
        assert qualified in entry['files']['boltons/'+filename]['symbols']
        entry['upstream_test_diff'] = git('diff', task['revision'], reference, '--', 'tests', cwd=cache)
        output.append(entry)
    assert len({r['task']['repair_family'] for r in output}) == 5
    return {'status': 'proposals_only_no_actor_samples_or_scoring', 'contracts': output,
        'split_policy': {'train': 'boltons only, whole families and vendored duplicates grouped',
            'dev': 'more-itertools entire repository; ichunked variants count as one family',
            'test': 'toolz entire repository; no candidate selection using its final Actor scores'}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True, help='New evidence directory')
    args = p.parse_args()
    assert not args.output.exists() or not any(args.output.iterdir()), 'output must be new or empty'
    evidence, stages, archive_ids, freezes, source_files, run_identities = {}, {}, {}, {}, {}, {}
    early_blobs, tokenizer = None, None
    from tokenizers import Tokenizer
    for label, (filename, expected) in ARCHIVES.items():
        path = ROOT/'training/artifacts'/filename
        actual = file_sha(path)
        assert actual == expected, filename
        archive_ids[label] = {'path': str(path.relative_to(ROOT)), 'sha256': actual, 'bytes': path.stat().st_size}
        files, blobs = read_archive(path, label)
        if label == 'early':
            tokenizer = Tokenizer.from_str(files[EARLY+'before/tokenizer/tokenizer.json'].decode())
            early_blobs = blobs
            freezes[label] = parse_json(files['training/artifacts/7b-linux-freeze-005/freeze.json'])
            source_files = {name.removeprefix('evidence/source/actor/'): data.decode() for name, data in files.items() if name.startswith('evidence/source/actor/')}
            run_identities['early_experiment'] = parse_json(files['training/artifacts/7b-boundary-reference-001/experiment.json'])
            run_identities['early_before_manifest'] = parse_json(files[EARLY+'before/manifest.json'])
            selected_stages = [('early', EARLY)]
        elif label == 'v1':
            freezes[label] = parse_json(files['trajectory-critic/training/artifacts/ab-linux-freeze-001/freeze.json'])
            run_identities['v1_common_manifest'] = parse_json(files['trajectory-critic/training/artifacts/ab-v1/20261026-common/checkpoint/manifest.json'])
            selected_stages = [('v1_dev', V1+'dev-000/'), ('v1_train', V1+'round-000/')]
        elif label == 'v2':
            freezes[label] = parse_json(files['trajectory-critic/training/artifacts/ab-v2-linux-freeze/freeze.json'])
            run_identities['v2_common_manifest'] = parse_json(files['trajectory-critic/training/artifacts/ab-v2/20261101-common/attempt-000/checkpoint/manifest.json'])
            selected_stages = [('v2', V2)]
        else:
            freezes[label] = parse_json(files[AC+'freeze.json'])
            run_identities['ac_raw_actor'] = parse_json(files[AC+'raw-actor.json'])
            selected_stages = []
            for protocol in ('A', 'C'):
                rows = [r for r in freezes[label]['schedule'] if r['protocol_label'] == protocol]
                ss, es = [], []
                for row in rows:
                    prefix = AC+row['episode_id']+'/'
                    ss.extend(load_steps(files, prefix+'steps.jsonl'))
                    es.append(parse_json(files[prefix+'episode.json']))
                stages['ac_'+protocol] = (ss, es, AC)
        for stage, prefix in selected_stages:
            ss, es = load_steps(files, prefix+'steps.jsonl'), parse_json(files[prefix+'episodes.json'])
            stages[stage] = (ss, es, prefix)
        print('Read and hash-verified', label, flush=True)
    freezes['early']['actual_actor_config_from_source_snapshot'] = parse_json(source_files['config-7b.json'])
    assert file_sha(ROOT/'reports/local-edit-v1/definition-freeze.json') == hashlib.sha256(files[AC+'freeze.json']).hexdigest()
    for name, (ss, es, prefix) in stages.items():
        evidence[name] = stage_summary(ss, es, prefix)
    successes = success_evidence(*stages['early'][:2], early_blobs)
    task_map = {}
    for frozen in freezes.values():
        for task in frozen['tasks']:
            if task['repository'].endswith('/boltons') or task['task_id'] == 'more-itertools-zero-dev':
                task_map[task['task_id']] = task
    sources = {task_id: source_review(task, tokenizer) for task_id, task in task_map.items()}
    source_checks = 0
    for name, (ss, es, prefix) in stages.items():
        for task_id in {s['task_id'] for s in ss} & sources.keys():
            first = next(s for s in ss if s['task_id'] == task_id)
            for path, metadata in sources[task_id]['files'].items():
                assert first['environment_before']['files'][path]['sha256'] == metadata['initial_sha256']
                source_checks += 1
    trajectories = {}
    for name, (ss, es, prefix) in stages.items():
        def located(s, i):
            if name.startswith('ac_'):
                return dict(decision_evidence(s, AC+s['episode_id']+'/'), line=s['step_id']+1)
            return dict(decision_evidence(s, prefix), line=i+1)
        trajectories[name] = {'actions': [located(s, i) for i, s in enumerate(ss)],
            'episodes': [{k: e[k] for k in ('episode_id', 'task_id', 'reward', 'termination', 'decisions', 'generated_tokens', 'evidence')} for e in es]}
    expected_counts = {'early': 8, 'v1_dev': 12, 'v1_train': 24, 'v2': 32, 'ac_A': 8, 'ac_C': 8}
    assert {k: len(v[1]) for k, v in stages.items()} == expected_counts
    assert sum(e['reward'] == 1 for e in stages['v1_dev'][1]) == 5
    assert sum(e['reward'] == 1 for e in stages['v2'][1]) == 1
    assert len({tuple(evidence[k]['identity'][f] for f in ('model_id', 'model_revision', 'base_weight_sha256', 'tokenizer_sha')) for k in evidence}) == 1
    assert evidence['v1_dev']['identity'] == evidence['v1_train']['identity']
    commits = ['c47f71c', '0b31e91', 'd171bcf', '93de390', '3ec7088']
    code_identity = {commit: {name: hashlib.sha256(git('show', commit+':actor/'+name).encode()).hexdigest()
        for name in ('repo_environment.py', 'config-7b.json')} for commit in commits}
    assert hashlib.sha256(source_files['repo_environment.py'].encode()).hexdigest() == code_identity['c47f71c']['repo_environment.py']
    for name, expected in freezes['early']['collection_code_sha256'].items():
        assert hashlib.sha256(git('show', 'c47f71c:actor/'+name).encode()).hexdigest() == expected, name
    assert all(run_identities[k]['update_index'] == 0 for k in ('early_before_manifest', 'v1_common_manifest', 'v2_common_manifest'))
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {'summary.json': {'schema': 'tc-early-success-direct-diff-v1',
        'investigation_head': git('rev-parse', 'HEAD').strip(), 'archive_identities': archive_ids,
        'stages': evidence, 'early_success_dedup': {k: v for k, v in successes.items() if k != 'episodes'},
        'code_identity': code_identity, 'raw_source_file_identities_checked': source_checks,
        'actual_ac_freeze_matches_local_definition': True,
        'all_early_frozen_actor_python_matches_c47f71c': True, 'no_sampling_no_regrade_no_updates': True},
        'early-successes.json': successes, 'source-contracts.json': sources,
        'trajectory-evidence.json': trajectories,
        'frozen-conditions.json': freezes, 'run-identities.json': run_identities,
        'proposed-contracts.json': proposed_contracts(tokenizer),
        'early-harness-source.json': {name: {'source': source_files[name],
            'sha256': hashlib.sha256(source_files[name].encode()).hexdigest(),
            'current_head_source_sha256': file_sha(ROOT/'actor'/name)}
            for name in ('repo_public_harness.py', 'repo_development_harness.py')}}
    for name, content in outputs.items():
        with (args.output/name).open('x') as f:
            json.dump(content, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
    with (args.output/'manifest.json').open('x') as f:
        json.dump({'files': {n: file_sha(args.output/n) for n in outputs},
            'analysis_source_sha256': file_sha(Path(__file__))}, f, indent=2)
    print(json.dumps({'episodes': {k: len(v[1]) for k, v in stages.items()},
        'early_success_dedup': outputs['summary.json']['early_success_dedup'],
        'source_file_identities_checked': source_checks, 'outputs': list(outputs)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
