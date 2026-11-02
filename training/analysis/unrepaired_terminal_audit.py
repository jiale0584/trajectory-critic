"""Analyze immutable 002 outcomes after Critic selection; no sampling or training."""
import argparse
import ast
from collections import Counter, defaultdict
import difflib
import json
from pathlib import Path
import textwrap

import numpy as np

from actor.schema import digest, file_sha, write_new
from .action_conditional_probe import predict
from .unrepaired_critic import example, operator_features


def analyze(root, patches):
    controls = json.loads((root / 'inputs/controls.json').read_text())
    runtime_controls = json.loads((root / 'controlled-002/runtime-controls.json').read_text())
    results = json.loads((root / 'controlled-002/results.json').read_text())
    selection_path = root / 'terminal-selection-002.json'
    selection = json.loads(selection_path.read_text())
    assert selection['endpoint'] == 'terminal_7b_continuation_Q'
    assert results['completed'] and results['continuations'] == 24
    states = {s['id']: s for s in controls['states']}
    frozen = json.loads((root / 'inputs/source-freeze.json').read_text())
    tasks = {t['task_id']: t for t in frozen['tasks']}
    counts, statuses, terminations = Counter(), Counter(), Counter()
    groups = defaultdict(list)
    branches, support = [], []
    observed = set()
    patches.mkdir(parents=True, exist_ok=False)
    for result in results['results']:
        state = states[result['state_id']]
        index, candidate = next((i, c) for i, c in enumerate(state['candidates'])
                                if c['action_sha256'] == result['action_sha256'])
        directory = root / 'controlled-002' / f"{state['id']}-r{result['seed']}-a{index}"
        anchor = json.loads((directory / 'initial-anchor.json').read_text())
        assert anchor == state['anchor'] and digest(anchor) == result['initial_anchor_sha256']
        steps = [json.loads(line) for line in (directory / 'continuation.jsonl').read_text().splitlines()]
        assert steps[0]['intervention_index'] and all(not s['intervention_index'] for s in steps[1:])
        assert all(s['origin'] == 'actor_sampled' for s in steps[1:])
        key = (state['id'], result['seed'], result['action_sha256'])
        assert key not in observed
        observed.add(key)
        assert result['status'] == 'graded' and result['reward'] in (0, 1)
        runtime_state = next(s for s in runtime_controls['states'] if s['id'] == state['id'])
        assert steps[0]['generated_token_ids'] == runtime_state['candidates'][index]['token_ids']
        assert steps[0]['raw_assistant_text'] == candidate['raw_text']
        left = state['anchor']['budget']['episode_generated_tokens_remaining']
        for i, step in enumerate(steps):
            assert step['budget_before']['episode_generated_tokens_remaining'] == left
            assert step['budget_before']['decisions_remaining'] == state['anchor']['budget']['decisions_remaining'] - i
            assert len(step['generated_token_ids']) <= min(left, state['anchor']['budget']['max_new_tokens'])
            assert step['environment_before'] == (state['anchor']['environment']['worktree'] if i == 0 else steps[i-1]['environment_after'])
            left -= len(step['generated_token_ids'])
        assert result['repair_validation']['pre']['reward'] == 0
        immediate = result['repair_validation']['injected']['reward']
        reward = result['reward']
        kind = candidate['source_locator']['kind']
        groups[(state['id'], result['task_id'], kind, result['action_sha256'])].append(result)
        counts['continuations'] += 1
        counts['terminal_successes'] += int(reward == 1)
        counts['immediate_successes'] += int(immediate == 1)
        counts['immediate_correct_terminal_correct'] += int(immediate == 1 and reward == 1)
        counts['immediate_correct_terminal_failed'] += int(immediate == 1 and reward == 0)
        counts['immediate_wrong_actor_suffix_success'] += int(immediate == 0 and reward == 1)
        counts['immediate_wrong_terminal_failed'] += int(immediate == 0 and reward == 0)
        counts['verified_identical_initial_anchors'] += 1
        counts['applied_changing_interventions'] += int(result['intervention_status'] == 'ok' and result['intervention_changed_files'])
        counts['all_decisions'] += len(steps)
        counts['intervention_tokens'] += len(steps[0]['generated_token_ids'])
        counts['actor_generated_tokens'] += sum(len(s['generated_token_ids']) for s in steps[1:])
        counts['actor_generated_decisions'] += len(steps) - 1
        terminations[result['termination']] += 1
        same_tree = steps[0]['environment_after'] == steps[-1]['environment_after']
        counts['terminal_tree_identical_to_injected'] += int(same_tree)
        patch_paths = []
        for label, before, after in [
            ('intervention', steps[0]['environment_before'], steps[0]['environment_after']),
            ('actor-suffix', steps[0]['environment_after'], steps[-1]['environment_after'])]:
            parts = []
            for relative in sorted(set(before['files']) | set(after['files'])):
                a, b = before['files'].get(relative), after['files'].get(relative)
                if a == b:
                    continue
                def content(entry):
                    if entry is None:
                        return []
                    path = directory / 'blobs' / entry['sha256']
                    return path.read_text().splitlines(keepends=True)
                parts.extend(difflib.unified_diff(content(a), content(b), fromfile='a/' + relative, tofile='b/' + relative))
            dest = patches / (directory.name + '-' + label + '.patch')
            dest.write_text(''.join(parts))
            patch_paths.append({'file': dest.name, 'sha256': file_sha(dest)})
        branches.append({'branch': directory.name, 'state_id': state['id'], 'task_id': result['task_id'],
            'kind': kind, 'seed': result['seed'], 'action_sha256': result['action_sha256'],
            'initial_anchor_sha256': result['initial_anchor_sha256'], 'immediate_reward': immediate,
            'terminal_reward': reward, 'terminal_tree_identical_to_injected': same_tree,
            'termination': result['termination'], 'patches': patch_paths})
        task = tasks[result['task_id']]
        for step in steps[1:]:
            action = step['actual_tool_arguments']
            statuses[step['tool_output_evidence'][0]['status']] += 1
            eligible = bool(action and action['name'] == 'edit_function'
                and action['arguments'].get('path') in task['editable_paths']
                and action['arguments'].get('symbol') == task['target_symbol'])
            if eligible:
                try:
                    tree = ast.parse(textwrap.dedent(action['arguments']['content']))
                    eligible = (len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
                        and tree.body[0].name == task['target_symbol'].split('.')[-1])
                except (SyntaxError, ValueError):
                    eligible = False
            if not eligible:
                continue
            row = example({'id': step['environment_state_id'], 'task_id': step['task_id'],
                'anchor': {'budget': step['budget_before'], 'visible': {'messages': step['context_messages']}}},
                {'action': action, 'action_sha256': digest(action)}, None, 'support-audit')
            q = float(predict(selection['models'][selection['selected']], [row], feature_fn=operator_features)[0])
            v = float(predict(selection['models']['state_only'], [row], feature_fn=operator_features)[0])
            support.append({'branch': directory.name, 'step_id': step['step_id'], 'task_id': step['task_id'],
                'research_split': state['research_split'], 'action_sha256': digest(action),
                'tokens': len(step['generated_token_ids']), 'q': q, 'v': v, 'q_minus_v': q-v,
                'tool_status': step['tool_output_evidence'][0]['status']})
    assert len(observed) == 24 and len(groups) == 12
    assert all(len(rows) == 2 for rows in groups.values())
    action_groups = []
    for (state_id, task_id, kind, action_sha), rows in groups.items():
        action_groups.append({'state_id': state_id, 'task_id': task_id, 'kind': kind,
            'action_sha256': action_sha, 'n': len(rows), 'successes': sum(r['reward'] for r in rows),
            'empirical_q': float(np.mean([r['reward'] for r in rows])),
            'immediate_reward': rows[0]['repair_validation']['injected']['reward'],
            'seed_rewards': {str(r['seed']): r['reward'] for r in rows}})
    contrasts = []
    for state in controls['states']:
        local = [r for r in action_groups if r['state_id'] == state['id']]
        reference = next(r for r in local if r['kind'] == 'upstream_reference')
        for other in local:
            if other is reference:
                continue
            contrasts.append({'state_id': state['id'], 'task_id': state['task_id'],
                'negative_kind': other['kind'], 'reference_minus_other_empirical_q': reference['empirical_q']-other['empirical_q'],
                'paired_seed_differences': {seed: reference['seed_rewards'][seed]-other['seed_rewards'][seed]
                                          for seed in reference['seed_rewards']}})
    return {'counts': dict(counts), 'terminal_success_rate': counts['terminal_successes']/24,
        'actions': action_groups, 'reference_contrasts': contrasts, 'branches': branches,
        'actor_tool_statuses': dict(statuses), 'terminations': dict(terminations),
        'states_with_terminal_action_difference': sum(len({r['empirical_q'] for r in action_groups if r['state_id']==s}) > 1 for s in states),
        'actor_support': {'eligible_decisions': len(support), 'eligible_tokens': sum(r['tokens'] for r in support),
            'nonzero_q_minus_v_decisions': sum(abs(r['q_minus_v']) > 1e-8 for r in support), 'rows': support,
            'interpretation': 'Structural scoring coverage only, on Actor-generated suffix actions following externally supplied interventions. Nonzero scores do not verify action values or authorize B/C.'},
        'selection_sha256': file_sha(selection_path), 'optimizer_steps': 0,
        'independence': 'Four tasks/states; two paired continuation seeds per action. Candidates are externally constructed, not autonomous Actor discoveries. Pair counts share actions/states.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--patches', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args.root, args.patches)
    write_new(args.output, result)
    print(json.dumps({k: result[k] for k in ('counts', 'terminal_success_rate', 'states_with_terminal_action_difference')}, indent=2))


if __name__ == '__main__':
    main()
