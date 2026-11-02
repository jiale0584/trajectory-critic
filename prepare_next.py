"""Freeze and validate counterfactual-002 offline. No provider/model imports."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import json

from analyze_sampling import load_rows, category
from critic_data import ROOT, read, write, digest, sha, message_view
from adaptive_rollout.checkpoint import load_checkpoint
from adaptive_rollout.dataset import checkpoint_fingerprint
from sampling import candidate_pool, legacy_candidates, group_rows, has_contrast, POLICY_VERSION

BATCH = 'counterfactual-002'
PLAN = ROOT / 'plans' / BATCH
RUN = ROOT / 'runs' / BATCH


def describe(candidates):
    return {'n': len(candidates), 'tasks': len({c['task_id'] for c in candidates}),
            'categories': dict(Counter(c.get('selection_reason', str(c['historical_rewards'])) for c in candidates)),
            'historical_rewards': dict(Counter(str(c['historical_rewards']) for c in candidates)),
            'existing_contrasts': sum(c.get('existing_contrast', False) for c in candidates),
            'distinct_actions': dict(Counter(c.get('distinct_first_actions', 1) for c in candidates))}


def freeze(path, value):
    """Repeat generation is idempotent; changed evidence needs a new batch ID."""
    if path.exists():
        previous = read(path)
        if previous != value and path.name in ('config.json', 'acceptance.json'):
            # Add a review boundary to a prepared, never-executed plan only.
            added = set(value) - set(previous)
            assert added <= {'admission_review', 'admission_review_digest'}
            assert {k: value[k] for k in previous} == previous
            assert not read(RUN/'ledger.json')['attempts']
            write(path, value)
        else:
            assert previous == value, f'Frozen batch differs: {path}; create another batch instead'
    else:
        write(path, value)


def validate_queue(queue, rows):
    groups = group_rows(rows)
    assert len({c['state_id'] for c in queue}) == len(queue)
    checks = []
    for c in queue:
        group = groups[c['state_id']]
        assert c['evidence_sample_ids'] == sorted(r['sample_id'] for r in group)
        r = group[0]
        manifest, state = load_checkpoint(c['checkpoint_path'])
        assert manifest['task_id'] == c['task_id']
        assert checkpoint_fingerprint(manifest) == c['checkpoint_fingerprint']
        identity = digest({'fingerprint': c['checkpoint_fingerprint'],
                           'context': [message_view(m) for m in state['messages']],
                           'model': r['model'], 'budget': c['budget']})
        assert identity == c['state_id'], f'Checkpoint is not exact first-decision state: {c["state_id"]}'
        assert c['expected_model_digest'] == digest(r['model'])
        assert r['model']['model_name'] == 'deepseek/deepseek-flash'
        assert r['model']['model_kwargs']['temperature'] == .7
        assert r['model']['model_kwargs']['max_tokens'] == 8192
        assert c['budget'] == {'cost_usd': .025, 'input_tokens': 1000000,
                              'max_output_tokens_per_call': 8192, 'model_calls': 10,
                              'output_tokens': 81920, 'wall_seconds': 1500.0}
        checks.append({'state_id': c['state_id'], 'checkpoint_manifest_sha256': sha(Path(c['checkpoint_path'])/'manifest.json'),
                       'aligned_evidence_samples': len(group)})
    return checks


def offline_comparison(rows, statistics):
    groups = group_rows(rows)
    legacy = legacy_candidates(rows)
    ids = {c['state_id'] for c in legacy}
    new_common = [c for c in candidate_pool(rows) if c['state_id'] in ids]
    old_map = {c['state_id']: c for c in candidate_pool(rows)}
    old_common = [old_map[c['state_id']] for c in legacy]
    # 60 is the existing execution wave, solely an offline ordering diagnostic.
    common = {'pool_n': len(ids), 'old_first_execution_wave': describe(old_common[:60]),
              'new_first_execution_wave': describe(new_common[:60]),
              'first_wave_overlap': len({c['state_id'] for c in old_common[:60]} & {c['state_id'] for c in new_common[:60]}),
              'old_order': [c['state_id'] for c in old_common], 'new_order': [c['state_id'] for c in new_common]}
    history = [r for r in rows if '/night-001/' not in r['source']]
    old_before, new_before = legacy_candidates(history), candidate_pool(history)
    old93 = old_before[:93]
    new93 = [c for c in new_before if c['recommended']][:93]
    observed = {r['state_id']: r for r in statistics['night_records']}
    # Outcome-blind old-task-mixedness diagnostic for the *observed* 93 only.
    profiles = statistics['task_summary_before_night']
    proven_tasks = {r['task'] for r in observed.values()}
    compatible_old_success = [c for c in old_before if c['priority'] == 0 and c['task_id'] in proven_tasks]
    mixed_observed = [r for r in observed.values() if profiles[r['task']]['successes'] and profiles[r['task']]['failures']]
    selected_support = {'old_unfiltered_top93_observed': sum(c['state_id'] in observed for c in old93),
                        'compatible_old_single_success_equals_actual93': {c['state_id'] for c in compatible_old_success} == set(observed),
                        'new_top93_observed': sum(c['state_id'] in observed for c in new93),
                        'new_top93_categories': describe(new93),
                        'observed93_task_mixed_subset': {'n': len(mixed_observed),
                                                       'new_contrasts': sum(r['new_contrast'] for r in mixed_observed)},
                        'warning': 'Unobserved outcomes cannot be imputed. These are selection/support diagnostics, not a policy value estimate.'}
    # Latest observed branch held out per repeated state, *all* heldouts removed
    # before ranking to prevent their labels leaking into ranking features.
    heldouts = {}
    for sid, group in groups.items():
        if len(group) < 2:
            continue
        def started(r):
            trial = next(Path(r['lineage']['rollout_job']).glob('*/result.json'))
            return datetime.fromisoformat(read(trial)['started_at'].replace('Z', '+00:00'))
        heldouts[sid] = max(group, key=started)
    heldout_ids = {r['sample_id'] for r in heldouts.values()}
    training = [r for r in rows if r['sample_id'] not in heldout_ids]
    train_groups = group_rows(training)
    old_rank = legacy_candidates(training)
    new_rank = [c for c in candidate_pool(training) if c['recommended']]
    def replay(rank):
        supported = [c for c in rank if c['state_id'] in heldouts]
        yields = []
        for c in supported:
            sid = c['state_id']
            increment = not has_contrast(train_groups[sid]) and has_contrast(train_groups[sid] + [heldouts[sid]])
            yields.append({'state_id': sid, 'category': category(train_groups[sid]), 'new_contrast': increment})
        return {'ranked_candidates': len(rank), 'observed_support': len(supported),
                'support_by_prior_category': dict(Counter(x['category'] for x in yields)),
                'new_contrasts_on_observed_support': sum(x['new_contrast'] for x in yields),
                'unsupported_candidates': len(rank)-len(supported)}
    return {'common_legacy_pool': common, 'pre_night_support': selected_support,
            'heldout_replay': {'heldout_states': len(heldouts), 'training_rows': len(training),
                               'old': replay(old_rank), 'new': replay(new_rank),
                               'limitation': 'Historical repeat decisions were selected, not randomized. No unbiased comparison on unsupported states.'}}


def main():
    current, rows = load_rows()
    assert current['validated_continuations'] == 729, 'This frozen analysis is for the completed night-001 snapshot'
    statistics = read(ROOT/'analysis/sampling-v2/statistics.json')
    assert statistics['queue_digest'] == digest(read(ROOT/'runs/night-001/queue.json'))
    assert statistics['ledger_digest'] == digest(read(ROOT/'runs/night-001/ledger.json'))
    night = read(ROOT/'runs/night-001/ledger.json')
    proven_tasks = {a['candidate']['task_id'] for a in night['attempts'] if a['status'] == 'completed'}
    pool = candidate_pool(rows)
    recommended = [c for c in pool if c['recommended']]
    queue = []
    for c in recommended:
        if c['task_id'] not in proven_tasks:
            continue  # v8/unproven template dependencies are listed separately.
        c = dict(c)
        c['expected_model_digest'] = digest(c.pop('comparison_model'))
        c['template_compatibility'] = 'same_task_completed_night001_full_chain'
        queue.append(c)
    checks = validate_queue(queue, rows)
    comparison = offline_comparison(rows, statistics)
    config = {'schema_version': 'trajectory-critic-batch-v1', 'batch_id': BATCH,
              'experiment_identity': 'trajectory-critic-' + BATCH, 'status': 'prepared_not_started',
              'policy_version': POLICY_VERSION, 'source_snapshot': current['directory'],
              'source_samples_digest': digest(sorted(r['sample_id'] for r in rows)),
              'queue_digest': digest(queue), 'queue_size': len(queue),
              'concurrency': night['concurrency'], 'sandbox_provider': 'alibaba-e2b',
              'model': 'deepseek/deepseek-flash', 'sampling': {'temperature': .7, 'max_tokens': 8192},
              'execution_entrypoint': './run.sh night --batch ' + BATCH,
              'reused_execution': 'collect.py + ARE run_checkpoint_continuation, per-batch paths only',
              'batch_time_limit': None, 'batch_spend_limit': None, 'per_checkpoint_sample_cap': None,
              'review_policy': 'Review after observed task/prefix coverage; re-rank from settled results before more collection. No inferred unobserved rewards.',
              'prior_chain_acceptance_sha256': sha(ROOT/'runs/night-001/recovery-acceptance.json')}
    task_count = len({c['task_id'] for c in queue})
    config['admission_review'] = {'kind': 'first_task_coverage',
                                 'state_ids': [c['state_id'] for c in queue[:task_count]],
                                 'basis': 'Task coverage derived from eligible evidence; later candidates await settled-result analysis, not a fixed sample quota.'}
    acceptance = {'status': 'offline_validated', 'batch_id': BATCH, 'queue_digest': digest(queue),
                  'checkpoint_states_verified': len(checks), 'model_calls': 0, 'sandbox_creates': 0,
                  'reused_chain_acceptance': str(ROOT/'runs/night-001/recovery-acceptance.json'),
                  'prior_chain_acceptance_sha256': config['prior_chain_acceptance_sha256'],
                  'checks_digest': digest(checks)}
    acceptance['admission_review_digest'] = digest(config['admission_review'])
    freeze(PLAN/'queue.json', queue)
    freeze(PLAN/'config.json', config)
    freeze(PLAN/'acceptance.json', acceptance)
    freeze(RUN/'queue.json', queue)
    freeze(RUN/'config.json', config)
    freeze(RUN/'acceptance.json', acceptance)
    if not (RUN/'ledger.json').exists():
        write(RUN/'ledger.json', {'experiment': config['experiment_identity'], 'batch_id': BATCH,
                                 'collection_policy_version': 3, 'concurrency': night['concurrency'],
                                 'sampling_policy_version': POLICY_VERSION, 'queue_digest': digest(queue), 'attempts': []})
    assert not read(RUN/'ledger.json')['attempts'], 'Preparation must not touch an executed batch'
    frozen = {'queue': describe(queue), 'recommended_before_technical_filter': describe(recommended),
              'deferred_by_reason': dict(Counter(c['selection_reason'] for c in pool if not c['recommended'])),
              'technical_hold': [{'state_id': c['state_id'], 'task_id': c['task_id'],
                                  'reason': 'not_in_night001_validated_template_task_set'}
                                 for c in recommended if c['task_id'] not in proven_tasks],
              'queue_digest': digest(queue), 'offline_acceptance': acceptance,
              'first_priority_task_coverage_round_size': len({c['task_id'] for c in queue if c['priority'] == queue[0]['priority']})}
    write(ROOT/'analysis/sampling-v2/candidate-classification.json', pool)
    write(ROOT/'analysis/sampling-v2/offline-comparison.json', comparison)
    write(ROOT/'analysis/sampling-v2/checkpoint-checks.json', checks)
    # Compact, reviewable metrics can be committed; raw trajectories stay ignored.
    compact_comparison = json.loads(json.dumps(comparison))
    compact_comparison['common_legacy_pool'].pop('old_order')
    compact_comparison['common_legacy_pool'].pop('new_order')
    write(ROOT/'reports/sampling-v2-summary.json', {'night_totals': statistics['night_totals'],
          'strata': statistics['strata'], 'current_state_categories': statistics['current_state_categories'],
          'legacy_458_categories': statistics['legacy_458_categories'],
          'alignment': statistics['alignment'], 'plan': frozen, 'comparison': compact_comparison})
    assert statistics['queue_digest'] == digest(read(ROOT/'runs/night-001/queue.json'))
    assert statistics['ledger_digest'] == digest(read(ROOT/'runs/night-001/ledger.json'))
    assert read(ROOT/'data/CURRENT.json') == current
    print(json.dumps({'queue': frozen['queue'], 'technical_hold': len(frozen['technical_hold']),
                      'initial_task_coverage': task_count, 'backlog_after_review': len(queue)-task_count,
                      'acceptance': acceptance, 'comparison': compact_comparison}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
