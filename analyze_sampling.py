"""Offline sampling audit. Uses frozen artifacts; never invokes a model/provider."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import argparse
from pathlib import Path

from critic_data import ROOT, read, write, digest, sha
from adaptive_rollout.checkpoint import load_checkpoint

OUT = ROOT / 'analysis/sampling-v2'


def load_rows():
    current = read(ROOT / 'data/CURRENT.json')
    return current, [json.loads(line) for line in (Path(current['directory']) / 'continuations.jsonl').read_text().splitlines()]


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['state_id']].append(row)
    return dict(groups)


def contrast(group):
    return next(((a, b) for a in group if a['terminal_reward'] == 1
                 for b in group if b['terminal_reward'] == 0 and a['action_id'] != b['action_id']), None)


def source(row):
    return 'night' if '/night-001/' in row['source'] else 'formal' if 'agentic-rl-three-strategy' in row['source'] else 'r3'


def category(group):
    rewards = {r['terminal_reward'] for r in group}
    if contrast(group):
        return 'existing_distinct_action_contrast'
    if rewards == {0, 1}:
        return 'mixed_reward_same_first_action'
    if len(group) == 1:
        return 'singleton_success' if rewards == {1} else 'singleton_failure'
    return 'repeated_success' if rewards == {1} else 'repeated_failure'


def compact(row):
    return {k: row[k] for k in ('sample_id', 'state_id', 'checkpoint_fingerprint', 'checkpoint_path',
                                'checkpoint_step', 'task_id', 'source', 'terminal_reward', 'action_id',
                                'executable_actions', 'termination', 'budget', 'usage', 'lineage')}


def summarize(records, key):
    buckets = defaultdict(list)
    for r in records:
        buckets[str(r[key])].append(r)
    return {k: {'n': len(rs), 'successes': sum(r['reward'] == 1 for r in rs),
                'new_contrasts': sum(r['new_contrast'] for r in rs),
                'new_first_actions': sum(r['new_first_action'] for r in rs)} for k, rs in sorted(buckets.items())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--details', action='store_true')
    args = parser.parse_args()
    current, rows = load_rows()
    historical = [r for r in rows if source(r) != 'night']
    night = [r for r in rows if source(r) == 'night']
    before, after = grouped(historical), grouped(rows)
    ledger = read(ROOT / 'runs/night-001/ledger.json')
    queue = read(ROOT / 'runs/night-001/queue.json')
    by_sample = {r['sample_id']: r for r in rows}
    attempts = {read(a['result'])['sample_id']: a for a in ledger['attempts']}
    records, cases = [], []
    for row in night:
        history = before[row['state_id']]
        pair_new = not contrast(history) and bool(contrast(after[row['state_id']]))
        cp, state = load_checkpoint(row['checkpoint_path'])
        result = read(attempts[row['sample_id']]['result'])
        n_calls = int(row['budget'].get('model_calls', row['budget'].get('remaining_calls', 0)))
        record = {'branch': attempts[row['sample_id']]['id'], 'state_id': row['state_id'],
                  'task': row['task_id'], 'repository': row['repository'], 'reward': row['terminal_reward'],
                  'step': row['checkpoint_step'], 'history_n': len(history),
                  'history_category': category(history), 'history_rewards': ','.join(map(str, sorted({r['terminal_reward'] for r in history}))),
                  'history_actions': len({r['action_id'] for r in history}),
                  'history_source': ','.join(sorted({source(r) for r in history})),
                  'remaining_calls': n_calls, 'wall_seconds': row['budget'].get('wall_seconds'),
                  'cost_usd': row['budget'].get('cost_usd'), 'used_calls': row['usage']['calls'],
                  'prefix_calls': cp['agent']['api_calls'],
                  'prefix_repository_modified': bool((Path(row['checkpoint_path'])/'git_status.txt').read_text().strip()),
                  'new_first_action': row['action_id'] not in {r['action_id'] for r in history},
                  'same_patch_as_history': row['verification']['patch_sha256'] in {r['verification']['patch_sha256'] for r in history},
                  'new_contrast': pair_new, 'termination': row['termination'],
                  'state_aligned': result['matches_historical_decision_state'],
                  'queue_history_count': attempts[row['sample_id']]['candidate']['history_count']}
        records.append(record)
        if pair_new or row['terminal_reward'] == 0:
            cases.append({'branch': record['branch'], 'new': compact(row), 'history': [compact(r) for r in history],
                          'record': record, 'manifest': cp,
                          'new_patch': str(next(Path(row['lineage']['rollout_job']).glob('*/agent/model.patch'))),
                          'history_patches': [str(next(Path(r['lineage']['rollout_job']).glob('*/agent/model.patch'))) for r in history],
                          'new_regrade_files': [str(p) for p in Path(row['lineage']['regrade_job']).glob('*/verifier/*') if p.is_file()]})
    # Scope: comparisons are selection diagnostics, never off-policy yield estimates.
    classifications = Counter(category(g) for g in after.values())
    legacy_ids = {json.loads(line)['state_id'] for line in (Path(current['directory']) / 'candidates.jsonl').read_text().splitlines()}
    new_pair_ids = sorted(s for s,g in after.items() if contrast(g) and not contrast(before.get(s, [])))
    all_pair_alignment = []
    for sid, group in after.items():
        pair = contrast(group)
        if not pair:
            continue
        a, b = pair
        identity_fields = ('checkpoint_fingerprint', 'task_id', 'base_commit', 'model', 'budget', 'decision_context')
        all_pair_alignment.append({'state_id': sid, 'new_in_night': sid in new_pair_ids,
                                   'samples': [a['sample_id'], b['sample_id']],
                                   'identity_fields_equal': {k: a[k] == b[k] for k in identity_fields},
                                   'different_actions': a['action_id'] != b['action_id'],
                                   'opposite_rewards': [a['terminal_reward'], b['terminal_reward']],
                                   'evidence_files_hashes_match': all(sha(f['path']) == f['sha256']
                                       for r in pair for f in r['verification']['files'])})
    task_groups = defaultdict(list)
    for r in historical:
        task_groups[r['task_id']].append(r)
    task_summary = {t: {'rows': len(g), 'states': len({r['state_id'] for r in g}),
                        'successes': sum(r['terminal_reward'] == 1 for r in g),
                        'failures': sum(r['terminal_reward'] == 0 for r in g),
                        'night_rows': sum(r['task'] == t for r in records),
                        'night_failures': sum(r['task'] == t and r['reward'] == 0 for r in records)}
                    for t,g in task_groups.items()}
    summary = {'snapshot': current, 'historical_n': len(historical), 'night_n': len(night),
               'historical_contrasts': sum(bool(contrast(g)) for g in before.values()),
               'new_pair_state_ids': new_pair_ids, 'night_records': records,
               'night_totals': {'successes': sum(r['reward'] == 1 for r in records),
                                'new_actions': sum(r['new_first_action'] for r in records),
                                'same_final_patch': sum(r['same_patch_as_history'] for r in records),
                                'new_contrasts': sum(r['new_contrast'] for r in records)},
               'strata': {key: summarize(records, key) for key in ('repository', 'step', 'history_n', 'history_category',
                          'history_rewards', 'history_actions', 'remaining_calls', 'wall_seconds', 'cost_usd',
                          'history_source', 'used_calls', 'termination', 'new_first_action', 'same_patch_as_history')},
               'current_state_categories': dict(classifications),
               'legacy_458_categories': dict(Counter(category(g) for s,g in after.items() if s in legacy_ids)),
               'historical_pool_categories': dict(Counter(category(g) for g in before.values())),
               'historical_pool_steps': dict(Counter(r['checkpoint_step'] for g in before.values() for r in g[:1])),
               'task_summary_before_night': task_summary,
               'queue_digest': digest(queue), 'ledger_digest': digest(ledger),
               'alignment': all_pair_alignment}
    summary['strata']['prefix_repository_modified'] = summarize(records, 'prefix_repository_modified')
    representative_records = []
    for reason, predicate in (
            ('identical_first_action', lambda r: not r['new_first_action']),
            ('identical_final_patch', lambda r: r['same_patch_as_history']),
            ('task_all_success_despite_novel_actions', lambda r: r['repository'] == 'gravitational__teleport'),
            ('success_at_call_limit', lambda r: r['reward'] == 1 and r['termination'] == 'LimitsExceeded')):
        rec = next(r for r in records if predicate(r))
        a = next(a for a in ledger['attempts'] if a['id'] == rec['branch'])
        row = by_sample[read(a['result'])['sample_id']]
        representative_records.append({'reason': reason, 'record': rec, 'new': compact(row),
                                       'history': [compact(r) for r in before[row['state_id']]]})
    summary['representative_successes'] = representative_records
    write(OUT / 'statistics.json', summary)
    write(OUT / 'cases.json', cases)
    write(OUT / 'representative-successes.json', representative_records)
    print(json.dumps({k: summary[k] for k in ('night_totals', 'current_state_categories', 'legacy_458_categories')}, ensure_ascii=False))
    print('prefix_repository_modified', summary['strata']['prefix_repository_modified'])
    print('representative_successes', [(r['reason'], r['record']['branch']) for r in representative_records])
    if not args.details:
        return
    for c in cases:
        print('CASE', c['branch'], c['new']['task_id'], c['new']['checkpoint_step'], c['new']['terminal_reward'])
        for r in [*c['history'], c['new']]:
            print('ACTION', r['sample_id'], r['terminal_reward'], json.dumps(r['executable_actions'], ensure_ascii=False)[:3500])
        print('PATCHES', c['history_patches'], c['new_patch'])
        print('REGRADE', c['new_regrade_files'])
        row = by_sample[c['new']['sample_id']]
        print('CP_REPO', c['manifest']['repo'])
        for msg in row['suffix_messages']:
            if msg['role'] == 'assistant':
                print('SUFFIX_ACTION', json.dumps(msg.get('tool_calls', []), ensure_ascii=False)[:1100])
            elif msg['role'] == 'tool':
                print('TOOL_END', str(msg.get('content', ''))[-400:])
    for name in ('model', 'budget'):
        print('CONFIGS', name, Counter(json.dumps(r[name], sort_keys=True) for r in rows))


if __name__ == '__main__':
    main()
