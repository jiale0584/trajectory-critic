"""Audit actual mini-SWE calibration artifacts without generating or training."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from training.generation_trace import validate_trace
from training.mini_coder_calibration import sha


def read(path):
    return json.loads(Path(path).read_text())


def audit_record(path, task, tokenizer=None):
    row = read(path)
    raw = read(row['raw_trajectory'])
    assert sha(row['raw_trajectory']) == row['raw_trajectory_sha256']
    assert row['task_id'] == task['task_id']
    commands = [a['arguments']['command'] for a in row['tool_calls']]
    feedback = [m for m in raw['messages'] if 'returncode' in (m.get('extra') or {})]
    tool_errors = [m for m in feedback if m['extra']['returncode'] not in (0, -1)]
    traces = []
    for entry in row['generations']:
        trace = entry['trace']
        if trace is None:
            continue  # Explicit context/transport gaps remain non-trainable.
        validate_trace(trace, entry['response_id'], entry['tool_call_ids'])
        assert trace['policy_identity']['revision'] == 'c87892d046a62415a349a6b3aa244bb630fb7417'
        assert trace['sampling']['temperature'] == .7
        assert trace['sampling']['top_p'] == .8 and trace['sampling']['top_k'] == 20
        assert not trace['full_support_sampling']
        if tokenizer:
            assert tokenizer.decode(trace['generated_token_ids'], skip_special_tokens=False) == trace['raw_generated_text']
            prompt = tokenizer.apply_chat_template(trace['visible_messages'], tools=trace.get('tools'),
                add_generation_prompt=True, tokenize=False) + trace.get('forced_prefix', '')
            assert tokenizer.encode(prompt, add_special_tokens=False) == trace['prompt_token_ids']
        traces.append(trace)
    checkpoints = []
    for cp in row['checkpoints']:
        directory = Path(cp['path'])
        assert sha(directory / 'manifest.json') == cp['manifest_sha256']
        manifest = read(directory / 'manifest.json')
        for name, expected in manifest['files'].items():
            assert sha(directory / name) == expected
        patch = (directory / 'staged.patch').read_text() + (directory / 'unstaged.patch').read_text()
        files = re.findall(r'^diff --git a/(.*?) b/', patch, re.M)
        checkpoints.append({'path': str(directory), 'api_calls': manifest['agent']['api_calls'],
            'message_count': manifest['agent']['message_count'], 'base_commit': manifest['repo']['base_commit'],
            'nonempty_patch': bool(patch), 'modified_files': files,
            'untracked_files': manifest['repo'].get('untracked_files', []),
            'base_matches_frozen': manifest['repo']['base_commit'] == task['base_commit']})
    patch_path = Path(row['raw_trajectory']).parent / 'model.patch'
    assert patch_path.exists() and sha(patch_path) == row['patch_sha256']
    terminal_files = re.findall(r'^diff --git a/(.*?) b/', patch_path.read_text(), re.M)
    verifier_tests = Counter()
    if row.get('regrade_job'):
        for output in Path(row['regrade_job']).glob('*/verifier/output.json'):
            verifier_tests.update(t['status'] for t in read(output).get('tests', []))
    test_commands = [c for c in commands if re.search(r'\b(pytest|go test|npm test|npm run test|npx mocha|unittest)\b', c)]
    # Same task root is comparable; intermediate grouping below requires exact visible history.
    visible = lambda m: {k:v for k,v in m.items() if k in ('role', 'content', 'tool_calls', 'tool_call_id')}
    initial = [visible(m) for m in raw['messages'][:2]]
    initial_identity = hashlib.sha256(json.dumps([task['task_id'], task['base_commit'], initial], sort_keys=True).encode()).hexdigest()
    return {'run_id': row['run_id'], 'task_id': row['task_id'], 'family': task['family'],
        'reward': row['reward'], 'termination': row['termination'], 'usage': row['usage'],
        'seconds': row.get('elapsed_seconds'), 'commands': commands,
        'test_commands': test_commands, 'legal_actions': len(commands),
        'feedback_count': len(feedback), 'tool_errors': len(tool_errors),
        'generation_count': len(row['generations']), 'recorded_generation_count': len(traces),
        'generated_tokens': sum(len(t['generated_token_ids']) for t in traces),
        'peak_cuda_allocated_bytes': max((t.get('cuda_memory', {}).get('peak_allocated_bytes', 0) for t in traces), default=0),
        'nonempty_terminal_patch': patch_path.stat().st_size > 0,
        'terminal_patch_bytes': patch_path.stat().st_size, 'terminal_files': terminal_files,
        'checkpoint_count': len(checkpoints), 'checkpoints': checkpoints,
        'verifier_statuses': dict(verifier_tests), 'initial_state_identity': initial_identity,
        'first_action': commands[0] if commands else None,
        'failed_tool_followed_by_action': any(
            any(n.get('role') == 'assistant' for n in raw['messages'][i+1:])
            for i,m in enumerate(raw['messages']) if m in tool_errors),
        'training_eligible': False}


def analyze(run, frozen, tokenizer=None):
    rows = []
    missing = []
    for ti, task in enumerate(frozen['tasks'], 1):
        for si, seed in enumerate(frozen['seeds'], 1):
            name = f't{ti:02d}-s{si}'
            path = run / 'records' / (name + '.json')
            if not path.exists():
                missing.append(name)
                continue
            admission = read(run / 'admissions' / (name + '.json'))
            assert admission['seed'] == seed and admission['max_calls'] == frozen['max_calls']
            rows.append(audit_record(path, task, tokenizer))
    per_task = []
    for task in frozen['tasks']:
        group = [r for r in rows if r['task_id'] == task['task_id']]
        rewards = [r['reward'] for r in group]
        per_task.append({'task_id': task['task_id'], 'family': task['family'], 'rewards': rewards,
            'successes': rewards.count(1), 'valid_scored': sum(v in (0, 1) for v in rewards),
            'mixed': len(rewards) == 4 and all(v in (0, 1) for v in rewards) and 0 < sum(rewards) < 4,
            'first_action_branches': len({r['first_action'] for r in group}),
            'same_initial_visible_state': len({r['initial_state_identity'] for r in group}) == 1})
    groups = defaultdict(list)
    for row in rows:
        record = read(run / 'records' / (row['run_id'] + '.json'))
        for entry in record['generations']:
            trace = entry['trace']
            if trace is None:
                continue
            cp = entry.get('environment_checkpoint_before')
            if cp:
                manifest = read(Path(cp['path']) / 'manifest.json')
                repo_state = [manifest['repo']['base_commit'], manifest['files']['staged.patch'],
                    manifest['files']['unstaged.patch'],
                    manifest['files']['untracked.tar.gz'] if manifest['repo'].get('untracked_files') else 'empty']
            else:
                repo_state = ['pristine', next(t['base_commit'] for t in frozen['tasks'] if t['task_id'] == row['task_id'])]
            turns = sum(m['role'] == 'assistant' for m in trace['visible_messages'])
            key = hashlib.sha256(json.dumps([row['task_id'], trace['prompt_token_ids'], repo_state,
                frozen['max_calls']-turns, frozen['protocol']], sort_keys=True).encode()).hexdigest()
            actions = [a['arguments']['command'] for a in record['tool_calls'] if a['message_index'] == entry['message_index']]
            groups[key].append({'run_id': row['run_id'], 'response_id': entry['response_id'],
                'turns_before': turns, 'actions': actions, 'terminal_reward': row['reward']})
    comparable = []
    for key, members in groups.items():
        if len({m['run_id'] for m in members}) < 2:
            continue
        comparable.append({'identity': key, 'members': members,
            'noninitial': all(m['turns_before'] > 0 for m in members),
            'action_branches': len({json.dumps(m['actions']) for m in members}),
            'mixed_terminal_rewards': {m['terminal_reward'] for m in members} == {0,1},
            'equivalence_scope': 'exact model-visible prompt, repository checkpoint payload and call budget; external process/DB state and elapsed wall time not snapshotted'})
    families = sorted({r['family'] for r in rows if r['reward'] == 1})
    return {'rows': rows, 'per_task': per_task, 'missing': missing,
        'successful_families': families, 'successes': sum(r['reward'] == 1 for r in rows),
        'comparable_observable_state_groups': comparable,
        'mixed_tasks': sum(t['mixed'] for t in per_task),
        'research_signal_gate': not missing and all(r['reward'] in (0,1) for r in rows) and len(families) >= 2 and any(t['mixed'] for t in per_task),
        'training_eligible': False, 'training_executed': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--freeze', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    tokenizer = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    result = analyze(a.run, read(a.freeze), tokenizer)
    a.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
