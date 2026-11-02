"""Read-only v2 agent audit. Local replay results never replace historical rewards."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import textwrap

from actor.repo_environment import RepositoryEnvironment, grade, private_harness, symbol_node
from actor.schema import digest, file_sha, write_new

ROOT = Path(__file__).resolve().parents[2]
SHA = 'e666609dbbbc45856cda1b38b1a678a0b185d89ebf77d1bea119bdfc28de4710'
CAL = 'trajectory-critic/training/artifacts/ab-v2/calibration/attempt-000/calibration/'


def category(step):
    action = step['actual_tool_arguments']
    error = step['tool_output_evidence'][0]['stderr']
    content = action['arguments'].get('content', '')
    if 'Multiple tool actions' in error:
        return 'mixed_actions'
    if 'symbol not found' in error:
        return 'target_symbol_not_found'
    if 'one complete definition' in error:
        try:
            nodes = ast.parse(textwrap.dedent(content).strip()).body
        except SyntaxError:
            return 'unexpected_ast_error'
        if len(nodes) > 1:
            if any(isinstance(n, ast.Expr) and isinstance(n.value, ast.Name) and n.value.id == 'TEST' for n in nodes):
                return 'function_followed_by_TEST'
            if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in nodes):
                return 'function_body_without_def'
            extra = [n for n in nodes if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if extra and all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in extra):
                return 'module_imports_with_function'
            if extra and any(isinstance(n, (ast.Assign, ast.AnnAssign)) for n in extra):
                return 'module_assignments_with_function'
            return 'multiple_python_statements'
        if nodes and isinstance(nodes[0], ast.ClassDef):
            return 'class_instead_of_function'
        if nodes and isinstance(nodes[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
            return 'wrong_function_name'
        return 'not_a_function_definition'
    if 'EDIT supports undecorated' in error:
        return 'unsupported_target_kind'
    if 'No such file' in error:
        return 'wrong_path'
    if any(x in error for x in ('invalid syntax', 'expected', 'unterminated', 'unexpected', 'unindent', 'never closed', 'indent')):
        if 'SEND EDIT FOR' in content:
            return 'code_fence_plus_edit_intent_prose'
        if '</tool_response>' in content:
            return 'tool_response_wrapper_in_code'
        cleaned = re.sub(r'(?m)^\s*```(?:python)?\s*$', '', content).strip()
        try:
            ast.parse(textwrap.dedent(cleaned))
        except SyntaxError:
            if '```' in content:
                return 'actual_python_syntax_with_wrapper'
            return 'incomplete_function_at_eos'
        if '```' in content:
            return 'stray_markdown_fence'
        return 'python_syntax_or_incomplete_body'
    return 'other'


def restore(work, state, blobs):
    for relative, info in state['files'].items():
        target = work / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if info['type'] == 'file':
            target.write_bytes(blobs[info['sha256']])
        else:
            target.symlink_to(info['target'])


def reference_sizes(tasks, tokenizer):
    """Static budget comparison, researcher/reference code, NOT Actor success."""
    symbols = {'ab2-replace-observable': ['MultiReplace.sub'], 'ab2-iso-observable': ['isoparse'],
        'ab2-indexed-slice': ['IndexedSet.iter_slice'],
        'ab2-addlist-two-copy': ['OrderedMultiDict.addlist', 'OrderedMultiDict.addlist']}
    rows = []
    for task_id, names in symbols.items():
        task = tasks[task_id]
        for relative, symbol in zip(task['editable_paths'], names):
            source = subprocess.check_output(['git', 'show', task['upstream_fix']+':'+relative],
                cwd=ROOT/task['source_cache'], text=True)
            node = symbol_node(source, symbol)
            full = textwrap.dedent('\n'.join(source.splitlines()[node.lineno-1:node.end_lineno]))
            concise = ast.parse(full).body[0]
            if isinstance(concise.body[0], ast.Expr) and isinstance(concise.body[0].value, ast.Constant) and isinstance(concise.body[0].value.value, str):
                concise.body = concise.body[1:]
            prefix = f'EDIT {relative} {symbol}\n'
            rows.append({'task_id': task_id, 'path': relative, 'symbol': symbol,
                'complete_reference_action_tokens': len(tokenizer.encode(prefix+full, add_special_tokens=False)),
                'docstring_removed_reference_action_tokens': len(tokenizer.encode(prefix+ast.unparse(concise), add_special_tokens=False)),
                'source_revision': task['upstream_fix'], 'reference_not_actor_output': True})
    return rows


def audit(archive_path, *, replay=False, regrade=False):
    assert file_sha(archive_path) == SHA
    with tarfile.open(archive_path) as tar:
        steps = [json.loads(line) for line in tar.extractfile(CAL+'steps.jsonl')]
        episodes = json.load(tar.extractfile(CAL+'episodes.json'))
        gigpo = json.load(tar.extractfile(CAL+'gigpo-audit.json'))
        frozen = json.load(tar.extractfile('trajectory-critic/training/artifacts/ab-v2-linux-freeze/freeze.json'))
        needed = {v['sha256'] for s in steps for side in ('environment_before', 'environment_after')
                  for v in s[side]['files'].values() if v['type'] == 'file'}
        blobs = {}
        for member in tar.getmembers():
            if member.name.startswith(CAL+'blobs/') and member.name.rsplit('/', 1)[-1] in needed:
                data = tar.extractfile(member).read()
                sha = member.name.rsplit('/', 1)[-1]
                assert hashlib.sha256(data).hexdigest() == sha
                blobs[sha] = data
        assert needed == set(blobs)
    tasks = {t['task_id']: t for t in frozen['tasks']}
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ROOT/'training/artifacts/ab-v2-numeric-inputs/checkpoint/tokenizer', local_files_only=True)
    tokenizer_identity = digest({'backend': tokenizer.backend_tokenizer.to_str(),
        'chat_template': tokenizer.chat_template, 'special_tokens': tokenizer.special_tokens_map})
    assert {s['tokenizer_sha'] for s in steps} == {tokenizer_identity}
    for name in ('repo_environment.py', 'multistep.py', 'ab_v2_private_harness.py', 'ab_v2_public_harness.py'):
        assert frozen['code_sha256'][name] == file_sha(ROOT/'actor'/name), 'historical executor/harness source changed: '+name
    errors, timeline, parser_mismatches, replay_results = [], [], [], []
    diagnostic_groups = {}
    statuses, unchanged, by_episode = Counter(), Counter(), defaultdict(list)
    states = {}
    for s in steps:
        assert tokenizer.apply_chat_template(s['context_messages'], tools=s['tools'],
            tokenize=True, add_generation_prompt=True) == s['prompt_token_ids']
        by_episode[s['episode_id']].append(s)
        task = tasks[s['task_id']]
        action = s['actual_tool_arguments']
        evidence = s['tool_output_evidence'][0]
        name = action['name'] if action else 'parse_failure'
        changed = evidence['environment_before'] != evidence['environment_after']
        statuses[(name, evidence['status'])] += 1
        if not changed:
            unchanged[(name, evidence['status'])] += 1
        for side in ('environment_before', 'environment_after'):
            states[(s['task_id'], digest(s[side]))] = s[side]
        row = {'episode_id': s['episode_id'], 'step_id': s['step_id'], 'task_id': s['task_id'],
            'tool': name, 'status': evidence['status'], 'changed': changed,
            'generated_tokens': len(s['generated_token_ids']), 'termination_kind': s['termination_kind'],
            'context_tokens': len(s['prompt_token_ids']), 'error': evidence['stderr'] if evidence['status'] != 'ok' else None,
            'public_reward': evidence.get('test_evidence', {}).get('reward'),
            'before': digest(s['environment_before']), 'after': digest(s['environment_after']),
            'stdout_truncated': evidence.get('stdout_truncated', False),
            'raw_action': s['raw_assistant_text']}
        timeline.append(row)
        if name == 'edit_function' and evidence['status'] == 'tool_error':
            errors.append(dict(row, category=category(s), action_arguments=action['arguments']))
            content = textwrap.dedent(action['arguments']['content']).strip()
            try:
                nodes = ast.parse(content).body
                detail = [type(n).__name__+':'+ast.unparse(n).splitlines()[0] for n in nodes]
            except SyntaxError as exc:
                lines = content.splitlines()
                detail = [str(exc), 'error_line: '+(lines[exc.lineno-1] if exc.lineno and exc.lineno <= len(lines) else '<EOF>')]
            key = (category(s), tuple(detail))
            diagnostic_groups.setdefault(key, {'category': category(s), 'detail': detail, 'decisions': []})['decisions'].append([s['episode_id'], s['step_id']])
        if replay:
            with tempfile.TemporaryDirectory(prefix='tc-agent-audit-') as tmp:
                base = Path(tmp)
                env = RepositoryEnvironment(task, base, frozen['frozen_tasks'][s['task_id']])
                env.budget = frozen['protocol']['budget']
                try:
                    parsed = env.parse(s['raw_assistant_text'])
                except (ValueError, TypeError):
                    parsed = None
                if parsed != action:
                    parser_mismatches.append([s['episode_id'], s['step_id']])
                if name == 'edit_function':
                    work = base/'work'
                    work.mkdir()
                    restore(work, s['environment_before'], blobs)
                    result = env.dispatch(work, action)
                    status_match = result['status'] == evidence['status']
                    content_match = all(file_sha(work/path) == info['sha256'] for path, info in s['environment_after']['files'].items() if info['type'] == 'file')
                    replay_results.append({'episode_id': s['episode_id'], 'step_id': s['step_id'],
                        'status_match': status_match, 'after_files_match': content_match,
                        'replayed_error': result['stderr']})
    grades = {}
    if regrade:
        for (task_id, state_id), state in states.items():
            task = tasks[task_id]
            original = next(e for e in episodes if e['task_id'] == task_id)
            assert file_sha(private_harness(task)) == original['evidence']['harness_sha256']
            with tempfile.TemporaryDirectory(prefix='tc-agent-state-grade-') as tmp:
                work = Path(tmp)/'work'
                work.mkdir()
                restore(work, state, blobs)
                result = grade(work, task, 'private')
                assert result['status'] == 'graded', result
                grades[state_id] = {'task_id': task_id, 'reward': result['reward'],
                    'returncode': result['evidence']['returncode'],
                    'test_results': result['evidence']['test_results'], 'analysis_only': True}
    episode_rows = []
    for e in episodes:
        ss = by_episode[e['episode_id']]
        rows = [r for r in timeline if r['episode_id'] == e['episode_id']]
        edits = [r for r in rows if r['tool'] == 'edit_function' and r['changed']]
        passes = [r['step_id'] for r in rows if r['public_reward'] == 1]
        private_passes = [r['step_id'] for r in rows if grades.get(r['after'], {}).get('reward') == 1]
        repeated_error = sum(r['error'] is not None and any(p['error'] == r['error'] and p['before'] == r['before'] for p in rows[:i]) for i, r in enumerate(rows))
        row = {'episode_id': e['episode_id'], 'task_id': e['task_id'], 'reward': e['reward'],
            'termination': e['termination'], 'decisions': len(ss), 'generated_tokens': e['generated_tokens'],
            'changed_edits': len(edits), 'edit_errors': sum(r['tool'] == 'edit_function' and r['status'] == 'tool_error' for r in rows),
            'parse_errors': sum(r['tool'] == 'parse_failure' for r in rows),
            'public_pass_steps': passes, 'analysis_private_pass_steps': private_passes,
            'repeated_error_same_state': repeated_error,
            'length_limited_steps': [s['step_id'] for s in ss if s['termination_kind'] == 'max_new_tokens'],
            'last_prompt_tokens': len(ss[-1]['prompt_token_ids']),
            'last_action': rows[-1]['tool'], 'last_error': rows[-1]['error'],
            'sequence': ['%s:%s%s%s' % (r['step_id'], r['tool'], '*' if r['changed'] else '', '!'+r['status'] if r['status'] != 'ok' else '') for r in rows]}
        last = ss[-1]
        next_messages = last['context_messages'] + [
            {'role': 'assistant', 'content': tokenizer.decode(last['generated_token_ids'], skip_special_tokens=True)},
            last['observation_message']]
        row['next_prompt_tokens_reconstructed'] = len(tokenizer.apply_chat_template(next_messages, tokenize=True, add_generation_prompt=True))
        row['next_prompt_plus_reserved_768'] = row['next_prompt_tokens_reconstructed']+768
        if grades:
            row['terminal_reward_reproduced'] = grades[rows[-1]['after']]['reward'] == e['reward']
            results = grades[rows[-1]['after']]['test_results'] or {}
            row['analysis_terminal_failure_tail'] = [message.splitlines()[-1] for _, message in
                (results.get('errors', []) + results.get('failures', []))][:8]
        episode_rows.append(row)
    categories = {}
    for name in sorted({r['category'] for r in errors}):
        members = [r for r in errors if r['category'] == name]
        eps = {r['episode_id'] for r in members}
        categories[name] = {'errors': len(members), 'episodes': sorted(eps),
            'budget_exhausted_episodes': sum(e['episode_id'] in eps and e['termination'] != 'actor_finish' for e in episodes),
            'length_limited_errors': sum(r['termination_kind'] == 'max_new_tokens' for r in members)}
    groups = defaultdict(list)
    for s in steps:
        groups[s['environment_only_sha256']].append(s)
    match_steps = [s for group in groups.values() if len(group) >= 2 for s in group]
    exhausted = [r for r in episode_rows if r['termination'] != 'actor_finish']
    parse_groups = defaultdict(list)
    for r in timeline:
        if r['tool'] == 'parse_failure':
            parse_groups[(r['raw_action'], r['error'])].append([r['episode_id'], r['step_id']])
    initial_by_task = {s['task_id']: s['environment_only_sha256'] for s in steps if s['step_id'] == 0}
    last_next_errors = []
    for e in episodes:
        ss = by_episode[e['episode_id']]
        for previous, current in zip(ss, ss[1:]):
            if previous['tool_output_evidence'][0]['status'] in ('tool_error', 'invalid_action'):
                last_next_errors.append({'same_state': previous['environment_only_sha256'] == current['environment_only_sha256'],
                    'next_failed': current['tool_output_evidence'][0]['status'] in ('tool_error', 'invalid_action')})
    result = {'schema': 'tc-agent-design-audit-v1', 'archive_sha256': SHA,
        'source_commit': '93de390320fe88edf91d6ebbf85124c881433508',
        'analysis_script_sha256': file_sha(Path(__file__)), 'tokenizer_sha256': tokenizer_identity,
        'analysis_only': True, 'historical_rewards_modified': False, 'new_actor_samples': 0,
        'episodes': len(episodes), 'decisions': len(steps), 'edit_error_count': len(errors),
        'tool_status_counts': [{'tool': k[0], 'status': k[1], 'count': v, 'unchanged_state': unchanged[k]} for k, v in sorted(statuses.items())],
        'edit_error_categories': categories, 'edit_error_ledger': errors,
        'edit_error_diagnostic_groups': list(diagnostic_groups.values()),
        'parse_failure_patterns': [{'raw_action': k[0], 'error': k[1], 'decisions': v} for k, v in parse_groups.items()],
        'budget_exhaustion_summary': {'episodes': len(exhausted), 'private_state_check_performed': regrade,
            'no_changed_edit': [r['episode_id'] for r in exhausted if not r['changed_edits']],
            'changed_edit_but_never_private_pass': [r['episode_id'] for r in exhausted if r['changed_edits'] and not r['analysis_private_pass_steps']] if regrade else None,
            'ever_private_pass': [r['episode_id'] for r in exhausted if r['analysis_private_pass_steps']] if regrade else None,
            'repeated_same_error_same_state': [r['episode_id'] for r in exhausted if r['repeated_error_same_state']],
            'public_pass': [r['episode_id'] for r in exhausted if r['public_pass_steps']]},
        'all_episode_summaries': episode_rows, 'all_decision_timeline': timeline,
        'local_replay': {'enabled': replay, 'parser_checked': len(steps) if replay else 0,
            'parser_mismatches': parser_mismatches, 'edit_dispatches': replay_results},
        'analysis_private_state_grades': grades,
        'private_state_regrade_performed': regrade,
        'reference_action_sizes': reference_sizes(tasks, tokenizer),
        'unique_states': len(states), 'all_terminal_rewards_reproduced': all(r.get('terminal_reward_reproduced', False) for r in episode_rows) if regrade else None,
        'matched_environment_decisions': len(match_steps),
        'matched_state_preceded_by': dict(Counter(('initial_decision' if s['step_id'] == 0 else
            (by_episode[s['episode_id']][s['step_id']-1]['actual_tool_arguments'] or {}).get('name', 'parse_failure') + ':' +
            by_episode[s['episode_id']][s['step_id']-1]['tool_output_evidence'][0]['status']) for s in match_steps)),
        'matched_initial_environment_decisions': sum(s['environment_only_sha256'] == initial_by_task[s['task_id']] for s in match_steps),
        'post_error_transitions': {'count': len(last_next_errors), 'same_state': sum(r['same_state'] for r in last_next_errors),
            'next_also_failed': sum(r['next_failed'] for r in last_next_errors)},
        'budget_metrics': {'length_limited_decisions': sum(s['termination_kind'] == 'max_new_tokens' for s in steps),
            'maximum_episode_generated_tokens': max(e['generated_tokens'] for e in episodes),
            'tool_stdout_truncations': sum(r['stdout_truncated'] for r in timeline),
            'max_step_generated_tokens': max(len(s['generated_token_ids']) for s in steps),
            'budget_visible_in_messages': any('decisions_remaining' in m['content'] or 'episode_generated_tokens_remaining' in m['content']
                for s in steps for m in s['context_messages'])},
        'context_limit_projection': [{k: r[k] for k in ('episode_id', 'generated_tokens',
            'next_prompt_tokens_reconstructed', 'next_prompt_plus_reserved_768')} for r in episode_rows if r['termination'] == 'context_limit'],
        'source_code_sha256': {name: file_sha(ROOT/'actor'/name) for name in
            ('repo_environment.py', 'multistep.py', 'ab_v2_private_harness.py', 'ab_v2_public_harness.py')},
        'saved_gigpo_statistics': gigpo['statistics'],
        'input_sources_unchanged': file_sha(archive_path) == SHA}
    assert len(errors) == 117 and len(episodes) == 32 and len(steps) == 349
    assert not parser_mismatches
    assert all(r['status_match'] and r['after_files_match'] for r in replay_results)
    if regrade:
        assert result['all_terminal_rewards_reproduced']
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--replay', action='store_true')
    p.add_argument('--regrade-states', action='store_true')
    args = p.parse_args()
    result = audit(args.archive, replay=args.replay, regrade=args.regrade_states)
    write_new(args.output, result)
    print(json.dumps({k: result[k] for k in ('episodes', 'decisions', 'edit_error_count',
        'edit_error_categories',
        'budget_exhaustion_summary', 'unique_states', 'all_terminal_rewards_reproduced',
        'matched_state_preceded_by', 'matched_initial_environment_decisions', 'budget_metrics', 'post_error_transitions',
        'reference_action_sizes', 'context_limit_projection')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
