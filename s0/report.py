"""Read-only revalidation of frozen runs; writes derived reports, never outcomes."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, variance

from .contract import ROOT, clean_message, digest, file_sha, parse
from .experiment import RUN, audit


def anchor_inventory():
    source = ROOT / 'data/0b543e15ef46e1a5/continuations.jsonl'
    strict, visible, suffix = defaultdict(list), defaultdict(list), defaultdict(set)
    decisions = 0
    # Only suffix-generated actions are observations; inherited prefix actions
    # are never counted again as new environment interactions.
    with source.open() as stream:
        for line in stream:
            r = json.loads(line)
            strict[r['state_id']].append((r['action_id'], r['terminal_reward']))
            context = list(r['decision_context'])
            visible[digest([clean_message(m) for m in context])].append(r['sample_id'])
            started = False
            for m in r['suffix_messages']:
                if not started and m['role'] != 'assistant':
                    continue  # context already contains pre-first-response messages
                started = True
                if m['role'] == 'assistant':
                    decisions += 1
                    key = digest({'task': r['task_id'], 'model': r['model'],
                        'context': [clean_message(x) for x in context]})
                    suffix[key].add(r['sample_id'])
                context.append(m)
    repeated = [g for g in strict.values() if len(g) >= 2]
    diverse = [g for g in repeated if len({a for a, y in g}) >= 2]
    informative = [g for g in diverse if len({y for a, y in g}) >= 2]
    return {'source': str(source), 'sha256': file_sha(source),
        'continuation_start_observations': sum(map(len, strict.values())),
        'strict_start_states': len(strict), 'repeated_strict_start_states': len(repeated),
        'start_observations_in_repeated_states': sum(map(len, repeated)),
        'distinct_action_start_states': len(diverse), 'mixed_reward_distinct_action_start_states': len(informative),
        'all_suffix_assistant_decisions': decisions,
        'exact_visible_history_suffix_groups': len(suffix),
        'visible_history_suffix_groups_in_multiple_continuations': sum(len(g) >= 2 for g in suffix.values()),
        'limitations': ['Start anchors were deliberately restored, not natural on-policy revisits.',
            'All-step history matches are only a visible-context upper-bound inventory: later full repository/budget equality is not established.',
            'No old immutable Actor/token behavior probabilities; zero directly trainable CISPO batches.',
            'Grouping is within a future on-policy task/batch; historical pooled coverage is not that coverage.']}


def report(plan):
    rows, files, groups = [], {}, defaultdict(list)
    for row in plan['queue']:
        path = RUN / row['id'] / 'result.json'
        if not path.exists():
            rows.append({'id': row['id'], 'status': 'not_executed'})
            continue
        r = parse(path.read_text())
        files[str(path)] = file_sha(path)
        if r['status'] != 'valid':
            rows.append(r)
            continue
        checked = audit(row, r['summary'], Path(r['rollout_job']), Path(r['regrade_job']))
        for f in checked['files']:
            files[f['path']] = f['sha256']
        for f in r['evidence']['files']:
            assert file_sha(f['path']) == f['sha256'], f['path']
        proof = parse(Path(checked['proof']).read_text())
        trace = parse(Path(checked['trace']).read_text())
        usage = r['summary'].get('incremental_usage')
        phase = parse(next(Path(r['rollout_job']).glob('*/agent/checkpoint-phase.json')).read_text())
        record = {'id': r['id'], 'state_id': row['state_id'], 'task_id': row['task_id'],
            'candidate_id': row['candidate_id'], 'repeat': row['repeat'], 'status': 'valid',
            'checkpoint': row['checkpoint_path'], 'manifest_sha256': row['manifest_sha256'],
            'initial_repository': checked['initial_repository'], 'prefix_hash': checked['prefix_hash'],
            'policy_hash': checked['policy_hash'], 'executable_hash': checked['executable_hash'],
            'commands': [d['arguments']['command'] for d in proof['actual_dispatches']],
            'dispatches': [{'returncode': d['output']['returncode'], 'output_hash': digest(d['output']),
                           'wall_seconds': d['finished'] - d['started']} for d in proof['actual_dispatches']],
            'proof': checked['proof'], 'trajectory': checked['trace'],
            'rollout_job': r['rollout_job'], 'regrade_job': r['regrade_job'],
            'rollout_reward': r['summary']['rollout_reward'], 'regrade_reward': r['reward'],
            'termination_kind': phase['termination_kind'], 'termination_reason': phase['termination_reason'],
            'exit_status': phase['exit_status'], 'patch_sha256': r['summary']['patch_sha256'],
            'model_calls_settled': usage['model_calls'] if usage else None,
            'agent_call_counter_delta': r['summary']['incremental_calls'],
            'agent_reported_model_usd': r['summary']['incremental_cost'],
            'usage_based_estimated_model_usd': sum(float(x['usage'].get('estimated_actual_usd', 0))
                for x in phase['request_budget']['requests'].values() if x['status'] == 'settled'),
            'model_usd_conservative': float(usage['conservative_settled_model_api_usd']) if usage else None,
            'input_tokens': usage['input_tokens'] if usage else None,
            'output_tokens': usage['output_tokens'] if usage else None,
            'sandbox_reference_cny': r['sandbox_reference_cny'],
            'timing': r['summary']['timing'], 'suffix_hash': digest(trace['messages'][proof['prefix_length']:]),
            'historical_critic_prediction': None}
        rows.append(record)
        groups[row['state_id']].append(record)
    state_results = []
    for state, members in sorted(groups.items()):
        for key in ('initial_repository', 'prefix_hash', 'policy_hash'):
            assert len({r[key] for r in members}) == 1, (state, key)
        actions = {}
        for a in ('A', 'B'):
            rr = [r for r in members if r['candidate_id'] == a]
            rewards = [r['regrade_reward'] for r in rr]
            actions[a] = {'n': len(rr), 'rewards': rewards, 'mean': mean(rewards) if rewards else None,
                'sample_variance': variance(rewards) if len(rr) > 1 else None,
                'distinct_suffixes': len({r['suffix_hash'] for r in rr}),
                'distinct_patches': len({r['patch_sha256'] for r in rr}),
                'model_usd': sum(r['model_usd_conservative'] for r in rr)}
        state_results.append({'state_id': state, 'task_id': members[0]['task_id'], 'actions': actions,
            'complete_2x2': all(actions[a]['n'] == 2 for a in actions),
            'observed_B_minus_A': actions['B']['mean'] - actions['A']['mean']
                if actions['B']['n'] and actions['A']['n'] else None})
    valid = [r for r in rows if r['status'] == 'valid']
    result = {'schema': 'tc-s0-controlled-report-v1', 'plan_hash': digest(plan),
        'planned': 16, 'valid_continuations': len(valid),
        'complete_state_2x2_groups': sum(g['complete_2x2'] for g in state_results),
        'paired_state_repeat_contrasts': sum(min(g['actions']['A']['n'], g['actions']['B']['n']) for g in state_results),
        'states_with_observed_reward_difference': sum(g['observed_B_minus_A'] not in (None, 0) for g in state_results),
        'reward_counts': dict(Counter(r['regrade_reward'] for r in valid)),
        'termination_counts': dict(Counter(r['termination_reason'] for r in valid)),
        'agent_reported_model_usd': sum(r['agent_reported_model_usd'] for r in valid),
        'usage_based_estimated_model_usd': sum(r['usage_based_estimated_model_usd'] for r in valid),
        'cost_provenance': 'Agent cumulative LiteLLM cost delta vs request ledger usage x frozen rates vs ledger with 1.10 safety multiplier; none is a provider invoice.',
        'model_usd_conservative': sum(r['model_usd_conservative'] for r in valid),
        'model_calls_settled': sum(r['model_calls_settled'] for r in valid),
        'input_tokens': sum(r['input_tokens'] for r in valid),
        'output_tokens': sum(r['output_tokens'] for r in valid),
        'sandbox_reference_cny': sum(r['sandbox_reference_cny'] for r in valid),
        'sandbox_cost_kind': 'reference .234 CNY/hour, not provider invoice',
        'critic_evaluation': {'status': 'not_identifiable_on_this_pilot',
            'new_frozen_gpu_predictions': 0, 'reason': 'All four states have tied action returns; no discriminative outcome pair. Frozen NF4 inference requires CUDA; GPU is off, no substitute scores fabricated.',
            'historical_evidence': 'training/analysis/FIRST_GPU_OFFLINE_DIAGNOSIS.zh-CN.md'},
        'state_results': state_results, 'rows': rows, 'anchor_inventory': anchor_inventory(),
        'evidence_files': [{'path': p, 'sha256': h} for p, h in sorted(files.items())]}
    for name, value in [('s0-controlled-001.json', result), ('s0-controlled-001-plan.json', plan)]:
        (ROOT / 'reports' / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('rows', 'evidence_files', 'state_results')}, ensure_ascii=False, indent=2))
    for g in state_results:
        print(g['state_id'], {a: g['actions'][a]['rewards'] for a in ('A', 'B')})


if __name__ == '__main__':
    report(parse((RUN / 'plan.json').read_text()))
