"""Explainable evidence-gap ranking, without fitted yield predictions or quotas.

Ranks are priorities, not probabilities. Task-level outcomes are a feasibility
hint only; they never make different checkpoints into aligned training pairs.
"""
from collections import defaultdict

POLICY_VERSION = 'evidence-gap-v2'


def group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['state_id']].append(row)
    return dict(groups)


def has_contrast(group):
    return any(a['action_id'] != b['action_id'] for a in group if a['terminal_reward'] == 1
               for b in group if b['terminal_reward'] == 0)


def legacy_candidates(rows):
    """Frozen v1 rules, retained for like-for-like offline comparisons."""
    candidates = []
    for sid, group in group_rows(rows).items():
        rewards = {r['terminal_reward'] for r in group}
        if len(group) < 2 or rewards == {0, 1}:
            r = group[0]
            candidates.append({'state_id': sid, 'checkpoint_path': r['checkpoint_path'],
                               'checkpoint_fingerprint': r['checkpoint_fingerprint'], 'task_id': r['task_id'],
                               'checkpoint_step': r['checkpoint_step'], 'history_count': len(group),
                               'historical_rewards': sorted(rewards), 'budget': r['budget'],
                               'priority': 0 if len(group) < 2 and 1 in rewards else 1 if rewards == {0, 1} else 2})
    return sorted(candidates, key=lambda c: (c['priority'], -c['checkpoint_step'], c['state_id']))


def candidate_pool(rows):
    tasks = defaultdict(list)
    for r in rows:
        tasks[r['task_id']].append(r)
    candidates = []
    for sid, group in group_rows(rows).items():
        r = group[0]
        rewards = {x['terminal_reward'] for x in group}
        actions = defaultdict(set)
        for x in group:
            actions[x['action_id']].add(x['terminal_reward'])
        task_history = tasks[r['task_id']]
        task_rewards = {x['terminal_reward'] for x in task_history}
        ambiguous = sum(v == {0, 1} for v in actions.values())
        paired = has_contrast(group)
        if ambiguous:
            tier, reason, active = 0, 'same_action_opposite_returns', True
        elif paired:
            tier, reason, active = 3, 'contrast_already_observed_no_action_overlap', False
        elif rewards == {0} and 1 in task_rewards:
            tier, reason, active = 1, 'unresolved_failure_with_same_task_success', True
        elif len(group) == 1 and rewards == {1} and 0 in task_rewards:
            tier, reason, active = 2, 'singleton_success_with_same_task_failure', True
        elif rewards == {1}:
            tier, reason, active = 4, 'same_return_success_marginal_value_unproven', False
        else:
            tier, reason, active = 5, 'no_observed_same_task_success', False
        candidates.append({'state_id': sid, 'checkpoint_path': r['checkpoint_path'],
                           'checkpoint_fingerprint': r['checkpoint_fingerprint'], 'task_id': r['task_id'],
                           'checkpoint_step': r['checkpoint_step'], 'history_count': len(group),
                           'historical_rewards': sorted(rewards), 'budget': r['budget'],
                           'priority': tier, 'recommended': active, 'selection_reason': reason,
                           'policy_version': POLICY_VERSION, 'repository': r['repository'],
                           'parent_run_id': r['parent_run_id'],
                           'distinct_first_actions': len(actions), 'ambiguous_first_actions': ambiguous,
                           'existing_contrast': paired,
                           'task_successes': sum(x['terminal_reward'] == 1 for x in task_history),
                           'task_failures': sum(x['terminal_reward'] == 0 for x in task_history),
                           'evidence_sample_ids': sorted(x['sample_id'] for x in group),
                           'evidence_patch_hashes': sorted({x['verification']['patch_sha256'] for x in group}),
                           'comparison_model': r['model'],
                           'marginal_evidence': 'ranking_hypothesis_not_estimated_contrast_probability'})
    return rank_candidates(candidates)


def rank_candidates(candidates):
    """Breadth across tasks then parent prefixes, no per-task/state count caps."""
    result = []
    for tier in sorted({c['priority'] for c in candidates}):
        tasks = defaultdict(lambda: defaultdict(list))
        for c in candidates:
            if c['priority'] == tier:
                tasks[c['task_id']][c['parent_run_id']].append(c)
        streams = {}
        for task, roots in sorted(tasks.items()):
            for group in roots.values():
                # Repeated identical actions and larger existing histories carry
                # more evidence already. Depth has no demonstrated monotonic yield.
                group.sort(key=lambda c: (c['history_count'] - c['distinct_first_actions'],
                                          c['history_count'], c['state_id']))
            stream = []
            while any(roots.values()):
                for root in sorted(roots):
                    if roots[root]:
                        stream.append(roots[root].pop(0))
            streams[task] = stream
        while any(streams.values()):
            for task in sorted(streams):
                if streams[task]:
                    result.append(streams[task].pop(0))
    return result
