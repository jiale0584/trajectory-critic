"""CPU-only audit of a rejected formal batch; no sampling/regrading/training."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re

from actor.schema import file_sha, validate, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    folder = args.round
    steps_path = folder / 'steps.jsonl'
    before = file_sha(steps_path)
    steps = [json.loads(line) for line in steps_path.open()]
    for step in steps:
        validate(step)
    episodes = json.loads((folder / 'episodes.json').read_text())
    gigpo = json.loads((folder / 'gigpo-audit.json').read_text())
    tools, statuses, errors, edits, examples = Counter(), Counter(), Counter(), [], []
    for s in steps:
        action, result = s['actual_tool_arguments'], s['tool_output_evidence'][0]
        name = action['name'] if action else 'parse_failure'
        tools[name] += 1
        statuses[result['status']] += 1
        if name == 'edit_function':
            edits.append({'episode_id': s['episode_id'], 'step_id': s['step_id'],
                'status': result['status'], 'changed_files': result['changed_files'],
                'generation_termination': s['termination_kind']})
        if result['status'] not in ('invalid_action', 'tool_error'):
            continue
        category = 'parse_failure' if action is None else 'other_tool_error'
        if action and name == 'edit_function':
            content = action['arguments']['content']
            fence = re.fullmatch(r'```(?:python)?\s*\n(.*?)\n```', content.strip(), re.S)
            if content[:1] in ('\n', '\r') and fence:
                try:
                    parsed = ast.parse(fence.group(1))
                except SyntaxError:
                    pass
                else:
                    if (len(parsed.body) == 1 and isinstance(parsed.body[0], (ast.FunctionDef, ast.AsyncFunctionDef))
                        and not parsed.body[0].decorator_list
                        and parsed.body[0].name == action['arguments']['symbol'].split('.')[-1]
                        and 'invalid syntax' in result['stderr']):
                        category = 'blank_line_before_single_source_fence'
            if re.search(r'(?m)^\s*(EDIT\s+\S+|TEST|FINISH)\s*', content):
                category = 'multiple_actions_in_edit'
            if category == 'other_tool_error' and s['termination_kind'] == 'max_new_tokens':
                category = 'length_limited_edit_tool_error'
        errors[category] += 1
        if sum(e['category'] == category for e in examples) < 2:
            examples.append({'category': category, 'episode_id': s['episode_id'], 'step_id': s['step_id'],
                'raw_assistant_text': s['raw_assistant_text'], 'original_error': result['stderr'],
                'diagnostic_only_no_execution': True})
    tasks = {}
    for task in sorted({e['task_id'] for e in episodes}):
        members = [e for e in episodes if e['task_id'] == task]
        tasks[task] = {'episodes': len(members), 'successes': sum(e['reward'] for e in members),
            'rewards': [e['reward'] for e in members],
            'terminations': dict(Counter(e['termination'] for e in members))}
    generated = sum(len(s['generated_token_ids']) for s in steps)
    generation_seconds = sum(s['execution_cost']['generation_wall_seconds'] for s in steps)
    result = {'scope': 'rejected A initial batch; no B experiment or policy-learning result',
        'source_steps_sha256': before, 'episodes': len(episodes), 'decisions': len(steps),
        'generated_tokens': generated, 'successes': sum(e['reward'] for e in episodes),
        'task_results': tasks, 'tools': dict(tools), 'tool_statuses': dict(statuses),
        'terminal_suites': [{'episode_id': e['episode_id'], 'task_id': e['task_id'],
            'reward': e['reward'], 'status': e['status'],
            'harness_sha256': e['evidence']['harness_sha256'],
            'returncode': e['evidence']['returncode'],
            'test_results': e['evidence']['test_results']} for e in episodes],
        'error_categories': dict(errors), 'error_examples': examples,
        'successful_file_modifying_edits': sum(e['status'] == 'ok' and bool(e['changed_files']) for e in edits),
        'underlying_read_operations': sum((1 if s['actual_tool_arguments']['name'] == 'read_file' else
            len(s['actual_tool_arguments']['arguments'].get('reads', [])))
            for s in steps if s['actual_tool_arguments'] and s['actual_tool_arguments']['name'] in ('read_file', 'read_files')),
        'public_test_results': dict(Counter('pass' if s['tool_output_evidence'][0]['exit_code'] == 0 else 'fail'
            for s in steps if s['actual_tool_arguments'] and s['actual_tool_arguments']['name'] == 'run_tests')),
        'edit_outcomes': edits,
        'generation_seconds': generation_seconds, 'generation_tokens_per_second': generated / generation_seconds,
        'summed_episode_wall_seconds': sum(e['elapsed_seconds'] for e in episodes),
        'episode_termination_counts': dict(Counter(e['termination'] for e in episodes)),
        'action_generation_termination_counts': dict(Counter(s['termination_kind'] for s in steps)),
        'max_prompt_tokens': max(len(s['prompt_token_ids']) for s in steps),
        'max_actual_sequence_tokens': max(len(s['input_ids']) for s in steps),
        'peak_episode_allocated_bytes': max(e.get('peak_allocated_bytes', 0) for e in episodes),
        'peak_episode_reserved_bytes': max(e.get('peak_reserved_bytes', 0) for e in episodes),
        'gigpo_statistics': gigpo['statistics'],
        'local_contributions': gigpo['scopes']['paper_environment']['contributions'],
        'noninitial_groups': [{k: g[k] for k in ('anchor', 'size', 'episode_occurrences', 'distinct_actions',
            'return_mean', 'return_variance', 'statistics')} for g in gigpo['scopes']['noninitial_environment']['groups']],
        'optimizer_steps': 0, 'consumed_round_checkpoint_exists': (folder / 'checkpoint/manifest.json').exists(),
        'historical_actions_probabilities_rewards_modified': False}
    if file_sha(steps_path) != before:
        raise RuntimeError('historical batch changed')
    write_new(args.output, result)
    print(json.dumps({k: result[k] for k in ('episodes', 'decisions', 'generated_tokens', 'successes',
        'task_results', 'tool_statuses', 'error_categories', 'successful_file_modifying_edits',
        'generation_tokens_per_second', 'summed_episode_wall_seconds', 'max_actual_sequence_tokens',
        'peak_episode_allocated_bytes', 'peak_episode_reserved_bytes', 'gigpo_statistics')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
