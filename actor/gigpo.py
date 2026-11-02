"""GiGPO environment advantages and separate strict comparability diagnostics.

Paper v3 Eq (4)-(8), w/o std: F_norm=1, gamma=1 terminal-only return.
Legacy strict v1 remains available only as an explicitly versioned alternative.
No resampling, reward editing, approximate matching, or optimizer implementation.
"""
import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .anchors import attach, audit_payload
from .schema import digest, file_sha, validate, write_new
from .train_step import episode_advantages

DEFAULT = Path(__file__).with_name('gigpo.json')


def config():
    return json.loads(DEFAULT.read_text())


def strict_config():
    return json.loads(DEFAULT.with_name('gigpo-strict-v1.json').read_text())


def estimate(steps, specification):
    if specification['version'] == 'tc-gigpo-strict-terminal-v1':
        return estimate_strict(steps, specification)
    if (specification['version'] != 'tc-gigpo-environment-terminal-v2'
        or specification['normalization'] != 'mean_centered_F_norm_1_paper_v3_wo_std'
        or specification['gamma'] != 1 or specification['initial_exclusion'] != 'none'
        or specification['grouping'] != 'exact_environment_all_occurrences'
        or not math.isfinite(specification['omega']) or specification['omega'] < 0):
        raise ValueError('unsupported paper-style GiGPO specification')
    # Reuse all existing validation and preserve the historical diagnostic exactly.
    legacy = estimate_strict(steps, {**strict_config(), 'omega': specification['omega']})
    from .gigpo_scopes import compare_scopes
    return compare_scopes(steps, specification, legacy)


def estimate_strict(steps, specification):
    if (specification['version'] != 'tc-gigpo-strict-terminal-v1'
        or specification['normalization'] != 'mean_centered_F_norm_1_paper_v1_wo_std'
        or specification['gamma'] != 1 or specification['initial_exclusion'] !=
            'step_zero_or_environment_equal_to_task_initial'
        or not math.isfinite(specification['omega']) or specification['omega'] < 0):
        raise ValueError('unsupported GiGPO version/normalization/budget')
    if not steps or len({(s['batch_id'], s['behavior_version']) for s in steps}) != 1:
        raise ValueError('exactly one natural on-policy batch/behavior required')
    ae = episode_advantages(steps)
    seen, initial = set(), {}
    for s in steps:
        audit_payload(s)
        identity = (s['episode_id'], s['step_id'])
        if identity in seen:
            raise ValueError('duplicate decision would inflate coverage')
        seen.add(identity)
        if s['step_id'] == 0:
            initial[s['episode_id']] = s['environment_only_sha256']
    if set(initial) != {s['episode_id'] for s in steps}:
        raise ValueError('every episode needs its actual initial state')
    group_initials = defaultdict(set)
    for s in steps:
        if s['step_id'] == 0:
            group_initials[s['task_group_id']].add(s['environment_only_sha256'])
    if any(len(identities) != 1 for identities in group_initials.values()):
        raise ValueError('episode task groups must share the same actual initial environment')
    eligible, excluded_replays = [], []
    for i, s in enumerate(steps):
        if s['step_id'] > 0:
            if s['environment_only_sha256'] == initial[s['episode_id']]:
                excluded_replays.append(i)
            else:
                eligible.append(i)
    local = [0.] * len(steps)
    token_count = sum(len(steps[i]['generated_token_ids']) for i in eligible)

    def summarize(key):
        groups = defaultdict(list)
        for i in eligible:
            groups[steps[i][key]].append(i)
        rows = []
        for anchor, members in sorted(groups.items()):
            episodes = {steps[i]['episode_id'] for i in members}
            actions = Counter(digest(steps[i]['generated_token_ids']) for i in members)
            rewards = [steps[i]['terminal_reward'] for i in members]
            mean = sum(rewards) / len(rewards)
            variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
            cross = len(episodes) >= 2
            valid = cross and len(actions) >= 2 and variance > 0
            cross_pairs = [(a, b) for j, a in enumerate(members) for b in members[j + 1:]
                           if steps[a]['episode_id'] != steps[b]['episode_id']]
            rows.append({'anchor': anchor, 'members': members,
                'decisions': [{'episode_id': steps[i]['episode_id'], 'step_id': steps[i]['step_id']} for i in members],
                'size': len(members), 'episodes': sorted(episodes), 'distinct_actions': len(actions),
                'action_counts': dict(actions), 'same_action_pairs': sum(n * (n - 1) // 2 for n in actions.values()),
                'different_action_pairs': (len(members) * (len(members) - 1) // 2 - sum(n * (n - 1) // 2 for n in actions.values())),
                'cross_episode_same_action_pairs': sum(steps[a]['generated_token_ids'] == steps[b]['generated_token_ids'] for a, b in cross_pairs),
                'cross_episode_different_action_pairs': sum(steps[a]['generated_token_ids'] != steps[b]['generated_token_ids'] for a, b in cross_pairs),
                'returns': rewards, 'return_mean': mean, 'return_variance': variance,
                'cross_episode': cross, 'effective': valid,
                'tokens': sum(len(steps[i]['generated_token_ids']) for i in members)})
            if key == 'decision_anchor_sha256' and valid:
                for i in members:
                    local[i] = float(steps[i]['terminal_reward'] - mean)

        def coverage(selected):
            return {'groups': len(selected), 'decisions': sum(r['size'] for r in selected),
                'tokens': sum(r['tokens'] for r in selected),
                'decision_coverage': sum(r['size'] for r in selected) / len(eligible) if eligible else 0.,
                'token_coverage': sum(r['tokens'] for r in selected) / token_count if token_count else 0.}

        cross = [r for r in rows if r['cross_episode']]
        effective = [r for r in rows if r['effective']]
        return {'group_count': len(rows), 'size_distribution': dict(Counter(r['size'] for r in rows)),
            'singleton_groups': sum(r['size'] == 1 for r in rows),
            'cross_episode_same_action_groups': sum(r['distinct_actions'] == 1 for r in cross),
            'cross_episode_different_action_groups': sum(r['distinct_actions'] > 1 for r in cross),
            'cross_episode': coverage(cross), 'effective': coverage(effective),
            'effective_group_fraction_all': len(effective) / len(rows) if rows else 0.,
            'effective_group_fraction_cross_episode': len(effective) / len(cross) if cross else 0.,
            'groups': rows}

    strict, environment = summarize('decision_anchor_sha256'), summarize('environment_only_sha256')
    combined = [a + specification['omega'] * b for a, b in zip(ae, local)]

    def stats(values):
        return {'min': min(values), 'max': max(values), 'mean': sum(values) / len(values),
                'nonzero_decisions': sum(v != 0 for v in values),
                'nonzero_tokens': sum(len(s['generated_token_ids']) for s, v in zip(steps, values) if v != 0)}

    return {'schema': 'tc-gigpo-audit-v1', 'specification': specification,
        'batch_id': steps[0]['batch_id'], 'behavior_version': steps[0]['behavior_version'],
        'step_file_semantic_hash': digest(steps), 'episodes': len(initial), 'decisions': len(steps),
        'step_zero_excluded': len(initial), 'initial_environment_replays_excluded': len(excluded_replays),
        'initial_replay_indices': excluded_replays, 'eligible_indices': eligible,
        'noninitial_decisions': len(eligible), 'noninitial_tokens': token_count,
        'strict': strict, 'environment_only': environment,
        'environment_groups_never_used_for_advantages': True,
        'A_E': ae, 'A_S': local, 'combined': combined,
        'statistics': {'A_E': stats(ae), 'A_S': stats(local), 'combined': stats(combined)},
        'fallback_exact': combined == ae, 'identities': [
            {k: s[k] for k in ('episode_id', 'step_id', 'decision_anchor_sha256', 'environment_only_sha256')} for s in steps]}


def historical(steps, manifest):
    """Reconstruct missing payloads in a COPY; no prior batch is admitted to update."""
    result = copy.deepcopy(steps)
    tasks = {t['task_id']: t for t in manifest['tasks']}
    initials = {s['episode_id']: s['environment_before'] for s in steps if s['step_id'] == 0}
    runtime = {'executor': 'tc-local-file-rpc-v1', 'protocol': 'tc-file-action-lines-v1',
        'executor_source_sha256': manifest['code_sha256']['actor/multistep.py'],
        'evaluator_source_sha256': manifest['code_sha256']['actor/rewards.py'],
        'python': manifest['python'], 'platform': 'historical_platform_not_recorded',
        'cwd': '$ROLLOUT_ROOT', 'processes': [], 'candidate_environment': 'historical_executor_contract'}
    for s in result:
        validate(s)
        attach(s, task=tasks[s['task_id']], initial=initials[s['episode_id']], runtime=runtime,
               context_limit=manifest['config']['max_context_tokens'])
    return result


def main():
    parser = argparse.ArgumentParser(description='Read-only anchor audit; never train historical tokens')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--legacy-strict', action='store_true', help='Read-only reproduction of the pre-correction diagnostic')
    args = parser.parse_args()
    evidence = args.run / 'evidence-sha256.json'
    expected = json.loads(evidence.read_text()) if evidence.exists() else {}
    if any(file_sha(args.run / name) != sha for name, sha in expected.items()):
        raise ValueError('historical evidence payload SHA mismatch')
    source_names = set(expected) | {'steps.jsonl', 'experiment.json'}
    if evidence.exists():
        source_names.add('evidence-sha256.json')
    source_before = {name: file_sha(args.run / name) for name in sorted(source_names)}
    steps = [json.loads(line) for line in (args.run / 'steps.jsonl').read_text().splitlines()]
    reconstructed = not all('decision_anchor_payload' in s for s in steps)
    if reconstructed:
        steps = historical(steps, json.loads((args.run / 'experiment.json').read_text()))
    audit = estimate(steps, strict_config() if args.legacy_strict else config())
    audit.update(offline_only=True, source_steps_sha256=file_sha(args.run / 'steps.jsonl'),
        optimizer_step=False, new_actor_decisions=0, source_run=str(args.run),
        source_files_verified=len(expected), source_file_hashes=source_before,
        code_sha256={p.name: file_sha(p) for p in (Path(__file__), DEFAULT,
            DEFAULT.with_name('gigpo_scopes.py'), DEFAULT.with_name('gigpo-strict-v1.json'))},
        reconstructed_historical_payload=reconstructed,
        historical_limitations='platform/environment not recorded; assumed uniform executor contract within old batch' if reconstructed else None)
    if source_before != {name: file_sha(args.run / name) for name in source_before}:
        raise RuntimeError('read-only input files changed during audit')
    audit['source_files_unchanged'] = True
    write_new(args.output, audit)
    print(json.dumps({k: audit[k] for k in ('episodes', 'decisions', 'noninitial_decisions', 'statistics', 'fallback_exact')}, indent=2))


if __name__ == '__main__':
    main()
