"""One-off census of existing metadata/results, not a new evaluation or framework.

No model imports, predictions, fitting, rollout, cold restore or payload rehash.
"""
import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT.parent / 'trajectory-critic/training/artifacts/critic-v1/8702da81749d0851'


def read(path):
    return json.loads(path.read_text())


def inventory():
    summary = read(HISTORY / 'summary.json')
    audit = ROOT / 'training/analysis/strict-pair-audit'
    prior = read(audit / 'summary.json')
    with (audit / 'pairs.csv').open() as f:
        pairs = list(csv.DictReader(f))
    with (audit / 'branches.csv').open() as f:
        branches = {r['sample_id']: r for r in csv.DictReader(f)}
    records, by_split, split_rows = [], {}, {}
    for split in ('train', 'validation', 'test'):
        with (HISTORY / f'{split}.first_action.jsonl').open() as f:
            rows = [json.loads(line) for line in f]
        records.extend(rows)
        split_rows[split] = rows
        selected = [p for p in pairs if p['split'] == split]
        by_split[split] = {'continuations': len(rows), 'paired_states': len(selected),
            'paired_tasks': len({p['task_id'] for p in selected}),
            'paired_repositories': len({p['repository'] for p in selected}),
            'paired_parents': len({p['parent'] for p in selected}),
            'substantive_information_actions': sum(p['category'] == 'substantive' for p in selected),
            'fully_controlled_confirmed_pairs': 0}
    assert len(records) == summary['continuations'] == 855
    assert len(pairs) == prior['pairs'] == 82
    assert all(p['all_pair_conditions_equal'] == 'True' and p['verified_branch_evidence'] == 'True'
               and p['executable_equal'] == 'False' for p in pairs)
    assert all(branches[p['chosen']]['reward'] == '1.0' and branches[p['rejected']]['reward'] == '0.0'
               for p in pairs)
    grouped = defaultdict(list)
    for r in records:
        grouped[r['state_id']].append(r)
    mixed = {s: rows for s, rows in grouped.items() if len({r['label'] for r in rows}) > 1}
    overlaps = {}
    for a, b in itertools.combinations(by_split, 2):
        left, right = split_rows[a], split_rows[b]
        overlaps[a + '__' + b] = {k: len({r[k] for r in left} & {r[k] for r in right})
            for k in ('task_id', 'repository', 'parent_run_id', 'checkpoint_fingerprint', 'state_id')}
    assert all(n == 0 for row in overlaps.values() for n in row.values())
    tasks = []
    for task in sorted({p['task_id'] for p in pairs}):
        ps = [p for p in pairs if p['task_id'] == task]
        sample = next(r for r in records if r['task_id'] == task)
        user = next(m['content'] for m in sample['input']['context'] if m['role'] == 'user')
        title = next((line.strip() for line in user.splitlines() if 'Title:' in line), '')
        tasks.append({'task_id': task, 'repository': ps[0]['repository'], 'split': ps[0]['split'],
            'states': len(ps), 'recorded_issue_title': title,
            'success_patch_paths': sorted({p for row in ps for p in json.loads(row['chosen_patch_files'])})})
    history = {'continuations': 855, 'recorded_states': len(grouped),
        'recorded_environment_checkpoints': summary['checkpoints'],
        'tasks': summary['tasks'], 'repositories': summary['repositories'],
        'states_with_mixed_observed_labels': len(mixed),
        'mixed_label_tasks': len({r['task_id'] for rows in mixed.values() for r in rows}),
        'mixed_label_repositories': len({r['repository'] for rows in mixed.values() for r in rows}),
        'mixed_label_states_without_selected_different_action_pair': sorted(set(mixed)-{p['state_id'] for p in pairs}),
        'unpaired_mixed_state_details': [{'state_id': s, 'task_id': rows[0]['task_id'],
            'distinct_action_ids': len({r['action_id'] for r in rows}),
            'members': [{'sample_id': r['sample_id'], 'action_id': r['action_id'], 'label': r['label']} for r in rows]}
            for s, rows in mixed.items() if s not in {p['state_id'] for p in pairs}],
        'record_matched_different_executable_action_pairs': 82,
        'fully_controlled_confirmed_pairs': 0,
        'fully_controlled_zero_means_unconfirmed_not_proven_invalid': True,
        'selected_action_kind_counts': dict(Counter(p['first_action_kind'] for p in pairs)),
        'pair_splits': by_split, 'identifier_overlap_recount': overlaps,
        'existing_full_evidence_leakage_audit_reused': summary['cross_split_overlap'],
        'tasks_with_pairs': tasks,
        'state_action_repeat_groups': prior['repeated_executable_groups'],
        'conflicting_same_executable_action_groups': prior['conflicting_executable_groups'],
        'source_combinations': prior['selected_source_combinations'],
        'action_dependent_history_compression_pairs': len(prior['encoded_history_different_pairs'])}
    batches, anchors = {}, {}
    for name, control_path, result_path in [
        ('001', 'training/artifacts/local-credit-controls-001/controls.json', 'reports/local-credit-controlled-results-corrected-001.json'),
        ('002', 'training/artifacts/unrepaired-controls-002b/controls.json', 'reports/unrepaired-controlled-results-002.json')]:
        controls, results = read(ROOT/control_path), read(ROOT/result_path)
        local = []
        for s in controls['states']:
            anchors.setdefault(s['anchor_sha256'], []).append({'batch': name, 'state_id': s['id'], 'task_id': s['task_id']})
            outcomes = defaultdict(list)
            for r in results['results']:
                if r['state_id'] == s['id']:
                    assert r['initial_anchor_sha256'] == s['anchor_sha256']
                    outcomes[r['action_sha256']].append(r['reward'])
            actions = [{'action_id': c['action_sha256'], 'kind': c['source_locator'].get('kind', 'historical_actor_intervention'),
                'empirical_q': sum(outcomes[c['action_sha256']])/len(outcomes[c['action_sha256']]),
                'n': len(outcomes[c['action_sha256']])} for c in s['candidates']]
            comparisons = [(a, b) for a, b in itertools.combinations(actions, 2) if a['empirical_q'] != b['empirical_q']]
            local.append({'state_id': s['id'], 'task_id': s['task_id'], 'anchor_sha256': s['anchor_sha256'],
                'split': s.get('research_split'), 'actions': actions, 'non_tied_pairs': len(comparisons),
                'non_tied_pairs_excluding_reference': sum(a['kind'] != 'upstream_reference' and b['kind'] != 'upstream_reference'
                                                        for a, b in comparisons) if name == '002' else None})
        batches[name] = {'states': local, 'non_tied_states': sum(r['non_tied_pairs'] > 0 for r in local),
            'non_tied_pairs': sum(r['non_tied_pairs'] for r in local), 'continuations': results['continuations']}
    terminal = batches['002']['states']
    for split in ('train', 'dev', 'test'):
        subset = [s for s in terminal if s['split'] == split]
        batches['002'].setdefault('splits', {})[split] = {'states': len(subset), 'tasks': len({s['task_id'] for s in subset}),
            'repositories': 1, 'non_tied_pairs': sum(s['non_tied_pairs'] for s in subset),
            'non_tied_pairs_excluding_reference': sum(s['non_tied_pairs_excluding_reference'] for s in subset)}
    non_tied_anchors = {s['anchor_sha256'] for b in batches.values() for s in b['states'] if s['non_tied_pairs']}
    return {'scope': 'Existing metadata/results only; no model evaluation or raw-evidence rehash.',
        'historical': history, 'controlled_batches': batches,
        'controlled_union': {'distinct_full_anchors': len(anchors), 'non_tied_full_anchors': len(non_tied_anchors),
            'tasks': len({s['task_id'] for b in batches.values() for s in b['states']}), 'repositories': 1,
            'registered_within_batch_non_tied_pairs': sum(b['non_tied_pairs'] for b in batches.values()),
            'shared_anchors_across_batches': {h: members for h, members in anchors.items() if len(members) > 1},
            'cross_batch_new_pairs_constructed': False},
        'decision': 'NO-GO', 'next_BC_experiment': None,
        'new_GPU_sessions': 0, 'new_rollouts': 0, 'new_models_trained_or_evaluated': 0,
        'cold_storage_restored': False}


if __name__ == '__main__':
    output = ROOT/'reports/final-action-value-inventory-003.json'
    result = inventory()
    with output.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({'history': {k: result['historical'][k] for k in ('recorded_states', 'states_with_mixed_observed_labels',
        'record_matched_different_executable_action_pairs', 'fully_controlled_confirmed_pairs')},
        'controlled_union': result['controlled_union'], '002_splits': result['controlled_batches']['002']['splits']}, ensure_ascii=False, indent=2))
