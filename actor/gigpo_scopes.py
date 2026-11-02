"""Paper Eq (4)-(8) environment grouping; noninitial and strict diagnostics separate.

F_norm=1, gamma=1 terminal-only returns. Group occurrences, NOT unique actions
or unique episodes. Prompt/budget/history are deliberately absent from the
environment key, but remain untouched in the policy logprob/mask data.
"""
from collections import Counter, defaultdict

from .schema import digest


def statistics(steps, values, indices=None):
    indices = list(range(len(steps))) if indices is None else list(indices)
    selected = [values[i] for i in indices]
    return {'decisions': len(indices), 'tokens': sum(len(steps[i]['generated_token_ids']) for i in indices),
        'min': min(selected, default=0.), 'max': max(selected, default=0.),
        'mean': sum(selected) / len(selected) if selected else 0.,
        'nonzero_decisions': sum(v != 0 for v in selected),
        'nonzero_tokens': sum(len(steps[i]['generated_token_ids']) for i in indices if values[i] != 0),
        'sum': sum(selected), 'absolute_sum': sum(abs(v) for v in selected)}


def group_scope(steps, indices, key, initial_flags):
    groups = defaultdict(list)
    for i in indices:
        # A step group is nested inside one episode-level task/initial-state group.
        groups[(steps[i]['task_group_id'], steps[i][key])].append(i)
    local, rows = [0.] * len(steps), []
    for (task, state), members in sorted(groups.items()):
        episodes = Counter(steps[i]['episode_id'] for i in members)
        actions = Counter(digest(steps[i]['generated_token_ids']) for i in members)
        returns = [steps[i]['terminal_reward'] for i in members]
        mean = sum(returns) / len(returns)
        for i in members:
            local[i] = float(steps[i]['terminal_reward'] - mean)
        pairs = [(a, b) for j, a in enumerate(members) for b in members[j + 1:]]
        within = [(a, b) for a, b in pairs if steps[a]['episode_id'] == steps[b]['episode_id']]
        cross = [(a, b) for a, b in pairs if steps[a]['episode_id'] != steps[b]['episode_id']]
        # Equal undiscounted terminal return at every visit within one episode.
        same_episode_return_differences = [abs(steps[a]['terminal_reward'] - steps[b]['terminal_reward']) for a, b in within]
        rows.append({'task_group_id': task, 'anchor': state, 'members': members,
            'decisions': [{'episode_id': steps[i]['episode_id'], 'step_id': steps[i]['step_id']} for i in members],
            'size': len(members), 'episode_occurrences': dict(episodes), 'distinct_actions': len(actions),
            'action_counts': dict(actions), 'returns': returns, 'return_mean': mean,
            'return_variance': sum((r - mean) ** 2 for r in returns) / len(returns),
            'initial_environment': all(initial_flags[i] for i in members),
            'cross_episode': len(episodes) > 1, 'same_episode_revisit': max(episodes.values()) > 1,
            'within_episode_pairs': len(within), 'cross_episode_pairs': len(cross),
            'within_episode_max_return_difference': max(same_episode_return_differences, default=0.),
            'cross_episode_same_action_pairs': sum(steps[a]['generated_token_ids'] == steps[b]['generated_token_ids'] for a, b in cross),
            'cross_episode_different_action_pairs': sum(steps[a]['generated_token_ids'] != steps[b]['generated_token_ids'] for a, b in cross),
            'A_S': [local[i] for i in members], 'statistics': statistics(steps, local, members)})
    matched = [r for r in rows if r['size'] >= 2]
    signal = [r for r in rows if r['statistics']['nonzero_decisions']]
    cross_rows = [r for r in rows if r['cross_episode']]
    single_episode = [r for r in rows if not r['cross_episode']]
    within_matched = [r for r in matched if not r['cross_episode']]
    def subset_stats(selected):
        return statistics(steps, local, [i for r in selected for i in r['members']])
    total = statistics(steps, local, indices)
    total.update(decision_coverage=total['nonzero_decisions'] / len(indices) if indices else 0.,
        token_coverage=total['nonzero_tokens'] / total['tokens'] if total['tokens'] else 0.)
    return {'key': key, 'eligible_indices': list(indices), 'group_count': len(rows),
        'size_distribution': dict(Counter(r['size'] for r in rows)),
        'matched_groups': len(matched), 'matched_size_distribution': dict(Counter(r['size'] for r in matched)),
        'cross_episode_groups': len(cross_rows), 'same_episode_only_matched_groups': len(within_matched),
        'signal_groups': len(signal), 'statistics': total, 'A_S': local,
        'contributions': {
            'step_zero': statistics(steps, local, [i for i in indices if steps[i]['step_id'] == 0]),
            'initial_environment_revisit': statistics(steps, local, [i for i in indices if steps[i]['step_id'] > 0 and initial_flags[i]]),
            'noninitial_environment': statistics(steps, local, [i for i in indices if not initial_flags[i]]),
            'single_episode_groups': subset_stats(single_episode),
            'cross_episode_groups': subset_stats(cross_rows)},
        'within_episode_pairs': sum(r['within_episode_pairs'] for r in rows),
        'cross_episode_pairs': sum(r['cross_episode_pairs'] for r in rows),
        'within_episode_max_return_difference': max((r['within_episode_max_return_difference'] for r in rows), default=0.),
        'attribution': 'single-episode vs cross-episode GROUPS partition decisions; mixed groups can contain within-episode visits; pair counts are not additive advantage sources',
        'groups': rows}


def compare_scopes(steps, specification, legacy):
    initial = {s['episode_id']: s['environment_only_sha256'] for s in steps if s['step_id'] == 0}
    flags = [s['environment_only_sha256'] == initial[s['episode_id']] for s in steps]
    all_indices = list(range(len(steps)))
    noninitial = [i for i, flag in enumerate(flags) if not flag]
    paper = group_scope(steps, all_indices, 'environment_only_sha256', flags)
    noninitial_env = group_scope(steps, noninitial, 'environment_only_sha256', flags)
    strict_all = group_scope(steps, all_indices, 'decision_anchor_sha256', flags)
    # This scope's centered numbers are a diagnostic, NEVER paper B's input.
    strict_all['diagnostic_only'] = True
    strict_all['cross_episode_different_action_positive_variance_groups'] = sum(
        r['cross_episode'] and r['distinct_actions'] > 1 and r['return_variance'] > 0 for r in strict_all['groups'])
    ae, local = legacy['A_E'], paper['A_S']
    combined = [a + specification['omega'] * b for a, b in zip(ae, local)]
    difference = [b - a for a, b in zip(ae, combined)]
    first_groups = defaultdict(list)
    for i, s in enumerate(steps):
        if s['step_id'] == 0:
            signature = digest({k: s[k] for k in ('task_group_id', 'prompt_token_ids',
                'generated_token_ids', 'behavior_token_logprobs', 'sampling', 'behavior_version', 'tokenizer_sha')})
            first_groups[signature].append(i)
    first_cancellation = [{'members': members, 'size': len(members),
        'additional_advantage_sum': sum(difference[i] for i in members),
        'equal_condition_action_behavior_probability': True,
        'extra_CISPO_gradient_cancels_in_exact_arithmetic': sum(difference[i] for i in members) == 0}
        for _, members in sorted(first_groups.items())]
    return {'schema': 'tc-gigpo-scope-audit-v2', 'specification': specification,
        'batch_id': steps[0]['batch_id'], 'behavior_version': steps[0]['behavior_version'],
        'step_file_semantic_hash': digest(steps), 'episodes': legacy['episodes'], 'decisions': len(steps),
        'noninitial_decisions': len(noninitial), 'noninitial_tokens': noninitial_env['statistics']['tokens'],
        'state_equivalence': 'exact environment_only_sha256 inside one task/initial-repository group; full file contents and executor identity; excludes prompt, budget, policy RNG seed and temporary root',
        'scopes': {'paper_environment': paper, 'noninitial_environment': noninitial_env,
                   'strict_all_diagnostic': strict_all},
        'legacy_strict_noninitial': legacy,
        'strict': legacy['strict'],  # Compatible runner diagnostic; not the estimator.
        'A_E': ae, 'A_S': local, 'combined': combined, 'B_minus_A': difference,
        'statistics': {'A_E': statistics(steps, ae), 'A_S': statistics(steps, local),
                       'combined': statistics(steps, combined), 'B_minus_A': statistics(steps, difference)},
        'reweighting': {
            'first_action': statistics(steps, difference, [i for i, s in enumerate(steps) if s['step_id'] == 0]),
            'later_actions': statistics(steps, difference, [i for i, s in enumerate(steps) if s['step_id'] > 0]),
            'first_action_identical_input_action_old_probability_groups': first_cancellation,
            'actual_gradient_recomputed_on_historical_batch': False},
        'fallback_exact': combined == ae, 'noninitial_fallback_exact': noninitial_env['A_S'] == [0.] * len(steps),
        'same_episode_only_groups_zero': all(r['statistics']['nonzero_decisions'] == 0 for r in paper['groups'] if not r['cross_episode'])}
