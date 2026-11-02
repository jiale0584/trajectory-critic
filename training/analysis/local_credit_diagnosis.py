"""Read frozen v3.1 members once; verify hashes and audit exact state/action/return groups.

No model, reward calls, archive extraction, modified advantages or training.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import tarfile

from actor.anchors import audit_payload
from actor.gigpo_scopes import group_scope
from actor.schema import digest, write_new

PREFIX = 'training/artifacts/local-v31-001-recovery-2/'


def read_members(archive):
    docs, hashes = {}, {}
    selected = {PREFIX + f'{arm}/round-{r:03d}/{name}'
                for arm in ('A', 'B') for r in (0, 1)
                for name in ('steps.jsonl', 'gigpo-audit.json', 'result.json',
                             'gradient-comparison.json') if arm == 'B' or name != 'gradient-comparison.json'}
    selected.add(PREFIX + 'artifact-manifest.json')
    # A single open descriptor remains valid across a rename by storage maintenance.
    with archive.open('rb') as source:
        stat = source.fileno()
        import os
        identity = os.fstat(stat)
        with tarfile.open(fileobj=source, mode='r|gz') as tar:
            for member in tar:
                if member.name not in selected:
                    continue
                assert member.isfile(), member.name
                assert member.name not in docs, 'duplicate selected member'
                raw = tar.extractfile(member).read()
                hashes[member.name] = hashlib.sha256(raw).hexdigest()
                docs[member.name] = ([json.loads(line) for line in raw.splitlines()]
                                     if member.name.endswith('.jsonl') else json.loads(raw))
        assert set(docs) == selected, sorted(selected - set(docs))
    manifest = docs[PREFIX + 'artifact-manifest.json']['files']
    for name, sha in hashes.items():
        if name != PREFIX + 'artifact-manifest.json':
            assert manifest[name[len(PREFIX):]] == sha, name
    return docs, {'archive': str(archive), 'bytes': identity.st_size,
                  'selected_member_sha256': hashes,
                  'verification': 'selected member hashes vs frozen internal manifest; prior whole-archive receipt retained'}


def field_diversity(steps, members):
    payloads = [steps[i]['decision_anchor_payload'] for i in members]
    return {key: len({digest(value(p)) for p in payloads}) for key, value in {
        'environment': lambda p: p['environment'], 'visible': lambda p: p['visible'],
        'messages': lambda p: p['visible']['messages'],
        'prompt_tokens': lambda p: p['visible']['prompt_token_ids'],
        'budget': lambda p: p['budget'], 'behavior': lambda p: p['behavior_version'],
        'sampling': lambda p: p['sampling']}.items()}


def analyze_batch(steps, audit, result, comparison=None):
    for step in steps:
        audit_payload(step)
    initial = {s['episode_id']: s['environment_only_sha256'] for s in steps if s['step_id'] == 0}
    flags = [s['environment_only_sha256'] == initial[s['episode_id']] for s in steps]
    recomputed = group_scope(steps, range(len(steps)), 'environment_only_sha256', flags)
    assert recomputed['A_S'] == audit['A_S'], 'actual GiGPO advantage mismatch'
    assert json.loads(json.dumps(recomputed)) == audit['scopes']['paper_environment'], 'scope audit mismatch'
    valid = {(d['episode_id'], d['step_id']): d['total_tokens'] - d['excluded_tokens']
             for d in result['per_decision']}
    assert sum(valid.values()) == result['valid_tokens_after']
    groups = []
    for row in recomputed['groups']:
        members = row['members']
        if row['size'] == 1:
            reason = 'single_occurrence'
        elif not row['cross_episode']:
            reason = 'same_episode_only_same_return'
        elif row['return_variance'] == 0:
            reason = 'cross_episode_constant_return'
        else:
            reason = 'nonzero_local_advantage'
        pairs = list(itertools.combinations(members, 2))
        different = [(i, j) for i, j in pairs
                     if steps[i]['generated_token_ids'] != steps[j]['generated_token_ids']]
        strict_pairs = [(i, j) for i, j in pairs
                        if steps[i]['decision_anchor_sha256'] == steps[j]['decision_anchor_sha256']]
        # This is diagnosis only. Raw token equality is reported separately from action execution.
        action_fields = ['action_parsing', 'actual_tool_arguments']
        actions = {}
        for i in members:
            s = steps[i]
            key = digest(s['generated_token_ids'])
            actions.setdefault(key, {'occurrences': 0, 'episodes': set(), 'returns': [],
                                     'recorded_action': {k: s[k] for k in action_fields if k in s},
                                     'raw_text_preview': s['raw_assistant_text'][:2000]})
            actions[key]['occurrences'] += 1
            actions[key]['episodes'].add(s['episode_id'])
            actions[key]['returns'].append(s['terminal_reward'])
        for action in actions.values():
            action['episodes'] = sorted(action['episodes'])
        by_episode = {steps[i]['episode_id']: steps[i]['terminal_reward'] for i in members}
        episode_mean = sum(by_episode.values()) / len(by_episode)
        groups.append({
            'task_id': steps[members[0]]['task_id'], 'environment_anchor': row['anchor'],
            'initial_environment': row['initial_environment'], 'reason': reason,
            'occurrences': row['size'], 'episodes': dict(row['episode_occurrences']),
            'decisions': row['decisions'], 'distinct_raw_actions': row['distinct_actions'],
            'actions': actions, 'returns': row['returns'], 'return_variance': row['return_variance'],
            'occurrence_mean': row['return_mean'], 'episode_equal_mean_diagnostic': episode_mean,
            'tokens': sum(len(steps[i]['generated_token_ids']) for i in members),
            'valid_tokens': sum(valid[(steps[i]['episode_id'], steps[i]['step_id'])] for i in members),
            'nonzero_local_decisions': sum(audit['A_S'][i] != 0 for i in members),
            'nonzero_local_valid_tokens': sum(valid[(steps[i]['episode_id'], steps[i]['step_id'])]
                                              for i in members if audit['A_S'][i] != 0),
            'different_action_pairs': len(different),
            'different_action_different_return_pairs': sum(steps[i]['terminal_reward'] != steps[j]['terminal_reward']
                                                           for i, j in different),
            'cross_episode_pairs': row['cross_episode_pairs'],
            'strict_state_pairs': len(strict_pairs),
            'strict_state_different_action_pairs': sum(steps[i]['generated_token_ids'] != steps[j]['generated_token_ids']
                                                       for i, j in strict_pairs),
            'strict_state_different_action_different_return_pairs': sum(
                steps[i]['generated_token_ids'] != steps[j]['generated_token_ids'] and
                steps[i]['terminal_reward'] != steps[j]['terminal_reward'] for i, j in strict_pairs),
            'field_diversity': field_diversity(steps, members),
            'budget_field_diversity': {key: len({digest(steps[i]['decision_anchor_payload']['budget'].get(key))
                                                for i in members})
                for key in steps[members[0]]['decision_anchor_payload']['budget']},
            'distinct_dispatched_arguments': len({digest(steps[i]['actual_tool_arguments']) for i in members
                                                   if steps[i]['actual_tool_arguments'] is not None})})
    summary = {}
    for scope, selected in [('initial', [g for g in groups if g['initial_environment']]),
                            ('noninitial', [g for g in groups if not g['initial_environment']])]:
        reasons = {}
        for reason in sorted({g['reason'] for g in selected}):
            subset = [g for g in selected if g['reason'] == reason]
            reasons[reason] = {'groups': len(subset), 'decisions': sum(g['occurrences'] for g in subset),
                               'tokens': sum(g['tokens'] for g in subset)}
        summary[scope] = {'groups': len(selected), 'matched_groups': sum(g['occurrences'] > 1 for g in selected),
            'cross_episode_groups': sum(len(g['episodes']) > 1 for g in selected),
            'multiple_action_groups': sum(g['distinct_raw_actions'] > 1 for g in selected),
            'multiple_dispatched_argument_groups': sum(g['distinct_dispatched_arguments'] > 1 for g in selected),
            'different_return_groups': sum(g['return_variance'] > 0 for g in selected),
            'decisions': sum(g['occurrences'] for g in selected),
            'tokens': sum(g['tokens'] for g in selected), 'valid_tokens': sum(g['valid_tokens'] for g in selected),
            'nonzero_local_decisions': sum(g['nonzero_local_decisions'] for g in selected),
            'nonzero_local_valid_tokens': sum(g['nonzero_local_valid_tokens'] for g in selected),
            'reasons': reasons,
            **{key: sum(g[key] for g in selected) for key in ('cross_episode_pairs', 'different_action_pairs',
                'different_action_different_return_pairs', 'strict_state_pairs', 'strict_state_different_action_pairs',
                'strict_state_different_action_different_return_pairs')},
            'matched_groups_with_context_or_budget_mismatch': sum(g['occurrences'] > 1 and
                (g['field_diversity']['visible'] > 1 or g['field_diversity']['budget'] > 1) for g in selected)}
    gradient = None
    if comparison:
        assert comparison['comparable'] and comparison['same_B_policy_batch']
        gradient = {k: v for k, v in comparison.items() if k != 'per_step'}
        gradient['projection_by_source'] = {source: sum(v['difference_dot_total_difference']
            for k, v in comparison['category_differences'].items() if k.endswith(':' + source)) /
            comparison['gradient_difference_l2'] ** 2
            for source in ('first_action', 'initial_environment_revisit', 'noninitial_environment')}
    return {'summary': summary, 'groups': groups, 'measured_gradient': gradient,
            'record_keys': sorted(steps[0]), 'advantage_recomputed_exactly': True,
            'initial_budget_examples': [s['decision_anchor_payload']['budget'] for s in steps
                                        if s['step_id'] == 0][:2]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    docs, provenance = read_members(args.archive)
    batches = {}
    for arm in ('A', 'B'):
        for r in (0, 1):
            base = PREFIX + f'{arm}/round-{r:03d}/'
            batches[f'{arm}/{r}'] = analyze_batch(*(docs[base + n] for n in
                ('steps.jsonl', 'gigpo-audit.json', 'result.json')),
                comparison=docs.get(base + 'gradient-comparison.json'))
    out = {'schema': 'tc-local-credit-diagnosis-v1', 'provenance': provenance,
           'historical_rewards_unchanged': True, 'training_or_rollout_calls': 0, 'batches': batches}
    write_new(args.output, out)
    print(json.dumps({key: value['summary'] for key, value in batches.items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
