"""Offline verification and empirical collection comparison; never runs agents."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import time
import math
from datetime import datetime

from critic_data import ROOT, read, write, validate, sha
from recovery import safe_setup_failure
from sampling import group_rows, has_contrast
from verify_collection import peak


def inspect(batch):
    run = ROOT/'runs'/batch
    ledger = read(run/'ledger.json')
    errors = []
    for attempt in ledger['attempts']:
        if attempt['status'] == 'completed':
            continue
        job = run/'harbor/jobs'/f'trajectory-critic-{batch}-{attempt["id"]}'
        records = list(job.glob('*/result.json'))
        trial = read(records[0]) if len(records) == 1 else {}
        error = trial.get('exception_info') or {}
        errors.append({'id': attempt['id'], 'ledger_status': attempt['status'],
                       'safe_setup_retry': safe_setup_failure(job) is not None,
                       'error_type': error.get('exception_type'), 'error': error.get('exception_message'),
                       'environment_setup': trial.get('environment_setup'), 'agent_setup': trial.get('agent_setup'),
                       'agent_execution': trial.get('agent_execution'), 'agent_result': trial.get('agent_result'),
                       'finished_at': trial.get('finished_at'),
                       'agent_files': [str(p.relative_to(job)) for p in job.glob('*/agent/**/*') if p.is_file()],
                       'state_exists': (run/'states'/f'{attempt["id"]}.json').exists()})
    report = {'epoch': time.time(), 'batch': batch,
              'ledger_counts': dict(Counter(a['status'] for a in ledger['attempts'])),
              'unclaimed': len(read(run/'queue.json'))-len(ledger['attempts']),
              'failure_types': dict(Counter(e['error_type'] for e in errors)),
              'failures_with_agent_execution': [e['id'] for e in errors if e['agent_execution'] is not None],
              'failures_with_paid_artifacts': [e['id'] for e in errors if any('trajectory' in p or 'checkpoint-phase' in p for p in e['agent_files'])],
              'safe_setup_retry_count': sum(e['safe_setup_retry'] for e in errors),
              'completed_branch_rewards': {a['id']: read(a['result'])['observation']['reward'] for a in ledger['attempts'] if a['status'] == 'completed'},
              'failures': errors}
    archive = run/'audit-infrastructure-before-recovery.json'
    if not archive.exists():
        write(archive, report)
    write(run/'inspection-current.json', report)
    print(json.dumps({k:v for k,v in report.items() if k != 'failures'}, ensure_ascii=False))
    for e in errors:
        print(e['id'], e['error_type'], e['error'], 'setup=', bool(e['agent_setup']),
              'execution=', bool(e['agent_execution']), 'files=', e['agent_files'])


def live_acceptance(batch):
    run = ROOT/'runs'/batch
    ledger = read(run/'ledger.json')
    for attempt in ledger['attempts']:
        if attempt['status'] != 'completed':
            continue
        result = read(attempt['result'])
        if result['observation']['reward'] != 1:
            continue
        row = validate(result['observation'], attempt['result'], result['budget'])
        assert row['state_id'] == attempt['candidate']['state_id']
        report = {'passed': True, 'epoch': time.time(), 'branch': attempt['id'],
                  'reward': row['terminal_reward'], 'state_id': row['state_id'],
                  'result': attempt['result'], 'result_sha256': sha(attempt['result']),
                  'restore_prefix_aligned': row['verification']['restored_prefix_matches'],
                  'patch_sha256': row['verification']['patch_sha256'],
                  'pristine_regrade': result['observation']['regrade_job'],
                  'model_calls': row['usage']['calls'], 'model_cost_usd': result['model_cost_usd']}
        path = run/'live-acceptance.json'
        if not path.exists():
            write(path, report)
        print(json.dumps(report, ensure_ascii=False))
        return
    raise RuntimeError('No validated reward=1 full chain has landed yet')


def trial(job):
    paths = list(job.glob('*/result.json'))
    return read(paths[0]) if len(paths) == 1 else None


def timestamp(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def aggregate(records):
    calls = sum(r['calls'] for r in records)
    cost = math.fsum(r['model_usd'] for r in records)
    pairs = sum(r['new_strict_contrast'] for r in records)
    host_seconds = math.fsum(r['rollout_wall_seconds'] + r['regrade_wall_seconds'] for r in records)
    return {'valid_continuations': len(records), 'successes': sum(r['reward'] == 1 for r in records),
            'failures': sum(r['reward'] == 0 for r in records), 'new_strict_contrasts': pairs,
            'new_first_actions_exact': sum(r['new_first_action'] for r in records),
            'different_patch_hashes': sum(r['different_patch'] for r in records),
            'model_calls': calls, 'model_usd': cost,
            'mean_model_usd_per_recorded_call': cost/calls if calls else None,
            'mean_model_usd_per_valid_continuation': cost/len(records) if records else None,
            'model_usd_per_new_strict_contrast': cost/pairs if pairs else None,
            'model_calls_per_new_strict_contrast': calls/pairs if pairs else None,
            'summed_harbor_wall_seconds': host_seconds,
            'harbor_wall_seconds_per_new_strict_contrast': host_seconds/pairs if pairs else None,
            'sandbox_reference_cny': .234*host_seconds/3600,
            'sandbox_reference_cny_per_new_strict_contrast': .234*host_seconds/3600/pairs if pairs else None,
            'failure_primary_reasons': dict(Counter(r['failure_reason'] for r in records if r['reward'] == 0)),
            'failed_at_call_budget': sum(r['reward'] == 0 and r['calls'] >= r['call_budget'] for r in records),
            'failed_with_empty_patch': sum(r['reward'] == 0 and r['patch_bytes'] == 0 for r in records),
            'termination_counts': dict(Counter(r['termination'] for r in records)),
            'contrast_rate_per_valid_continuation': pairs/len(records) if records else None}


def measure(batch, baseline_rows, frozen_rows=None):
    run = ROOT/'runs'/batch
    ledger, queue = read(run/'ledger.json'), read(run/'queue.json')
    histories = group_rows(baseline_rows)
    assert len({a['id'] for a in ledger['attempts']}) == len(ledger['attempts'])
    by_id = {r['sample_id']: r for r in frozen_rows or []}
    records, rollout_intervals, regrade_intervals, active_trial_intervals = [], [], [], []
    infrastructure = []
    infrastructure_trial_seconds = 0.0
    for index, attempt in enumerate(ledger['attempts']):
        assert attempt['candidate'] == queue[index]
        assert attempt['id'] == f'cf-{index:03d}'
        for h in attempt.get('infrastructure_history', []):
            infrastructure.append({'id': attempt['id'], 'kind': h.get('kind', 'template'),
                                   'error_type': h['proof'].get('error_type'),
                                   'model_retry_calls': h['proof'].get('model_calls', h['proof'].get('model_retry_calls'))})
            archived_trial = trial(Path(h['archive'])/'job')
            if archived_trial and archived_trial.get('finished_at'):
                infrastructure_trial_seconds += timestamp(archived_trial['finished_at'])-timestamp(archived_trial['started_at'])
            if batch == 'counterfactual-002':
                assert h['proof']['model_calls'] == 0
                assert not list(Path(h['archive']).glob('job/*/agent/checkpoint-phase.json'))
        if attempt['status'] != 'completed':
            continue
        result = read(attempt['result'])
        row = by_id.get(result['sample_id']) if frozen_rows is not None else validate(
            result['observation'], attempt['result'], result['budget'])
        assert row is not None
        assert row['state_id'] == attempt['candidate']['state_id']
        history = histories[row['state_id']]
        job, regrade = (Path(row['lineage'][k]) for k in ('rollout_job', 'regrade_job'))
        phase_paths = list(job.glob('*/agent/checkpoint-phase.json'))
        assert len(phase_paths) == 1, 'Ambiguous paid rollout artifacts'
        raw_output_paths = list(regrade.glob('*/verifier/output.json'))
        tests = read(raw_output_paths[0]).get('tests', []) if raw_output_paths else []
        failed_tests = [t['name'] for t in tests if t.get('status') in ('FAILED', 'ERROR')]
        patch = next(job.glob('*/agent/model.patch'))
        patch_bytes = patch.stat().st_size
        stdout = '\n'.join(p.read_text(errors='replace') for p in regrade.glob('*/verifier/run-script-*.txt'))
        if row['terminal_reward'] == 1:
            reason = None
        elif not patch_bytes:
            reason = 'no_patch'
        elif failed_tests:
            reason = 'implementation_test_failure_or_regression'
        elif any(s in stdout for s in ('[build failed]', 'undefined:', 'SyntaxError', 'compilation failed')):
            reason = 'implementation_compile_failure'
        else:
            reason = 'other_unresolved_verifier_failure'
        timing = result['observation']['timing']
        record = {'id': attempt['id'], 'sample_id': row['sample_id'], 'state_id': row['state_id'],
                  'checkpoint_fingerprint': row['checkpoint_fingerprint'], 'task_id': row['task_id'],
                  'repository': row['repository'], 'checkpoint_step': row['checkpoint_step'],
                  'parent_run_id': row['parent_run_id'], 'reward': row['terminal_reward'],
                  'historical_rewards': sorted({r['terminal_reward'] for r in history}),
                  'historical_branch_count': len(history),
                  'new_strict_contrast': not has_contrast(history) and has_contrast(history + [row]),
                  'new_first_action': row['action_id'] not in {r['action_id'] for r in history},
                  'different_patch': row['verification']['patch_sha256'] not in {r['verification']['patch_sha256'] for r in history},
                  'patch_bytes': patch_bytes, 'termination': row['termination'],
                  'calls': result['observation']['incremental_calls'], 'call_budget': row['budget']['model_calls'],
                  'model_usd': result['model_cost_usd'],
                  'rollout_wall_seconds': timing['rollout_wall_seconds'], 'regrade_wall_seconds': timing['regrade_wall_seconds'],
                  'failure_reason': reason, 'failed_tests': failed_tests,
                  'result': attempt['result'], 'result_sha256': sha(attempt['result']),
                  'state_sha256': sha(run/'states'/f'{attempt["id"]}.json'),
                  'regrade_only_retry': result['observation']['regrade_only_retry']}
        records.append(record)
        rt, gt = trial(job), trial(regrade)
        for t, intervals in ((rt, rollout_intervals), (gt, regrade_intervals)):
            if t and t.get('agent_execution') and t['agent_execution'].get('finished_at'):
                start = timestamp(t['agent_execution']['started_at'])
                # Regrade scope includes independent verifier execution.
                end = timestamp((t.get('verifier') or t['agent_execution'])['finished_at'])
                intervals.append((start, end))
            if t and t.get('finished_at'):
                active_trial_intervals.append((timestamp(t['started_at']), timestamp(t['finished_at'])))
        if batch == 'counterfactual-002':
            for archived in (run/'history').glob(attempt['id']+'-*/job'):
                assert not list(archived.glob('*/agent/mini-swe-agent.trajectory.json')), 'Duplicate model execution artifacts'
    strata = {}
    for key in ('task_id', 'repository', 'checkpoint_step', 'parent_run_id'):
        groups = defaultdict(list)
        for r in records:
            groups[str(r[key])].append(r)
        strata[key] = {k: aggregate(v) for k,v in groups.items()}
    if batch == 'night-001' and (run/'history/cf-006-original-failure.json').exists():
        prior = read(run/'history/cf-006-original-failure.json')
        infrastructure.append({'id': 'cf-006', 'kind': 'prior_regrade_timeout', 'error_type': 'regrade_failure',
                               'model_retry_calls': 0})
        infrastructure_trial_seconds += prior.get('partial_accounting', {}).get('regrade_wall_seconds', 0)
    summary = aggregate(records)
    summary.update(batch=batch, queue_size=len(queue), admitted=len(ledger['attempts']),
                   unclaimed=len(queue)-len(ledger['attempts']),
                   unresolved_execution_failures=sum(a['status'] == 'failed' for a in ledger['attempts']),
                   unsettled=sum(a['status'] in ('running', 'retry_pending', 'uncertain') for a in ledger['attempts']),
                   tasks_covered=len(strata['task_id']), parent_prefixes_covered=len(strata['parent_run_id']),
                   historical_infrastructure_failure_events=len(infrastructure),
                   infrastructure_trial_wall_seconds=infrastructure_trial_seconds,
                   total_recorded_wall_seconds_with_infrastructure=summary['summed_harbor_wall_seconds']+infrastructure_trial_seconds,
                   total_reference_cny_with_infrastructure_wall_proxy=.234*(summary['summed_harbor_wall_seconds']+infrastructure_trial_seconds)/3600,
                   recovered_infrastructure_types=dict(Counter(i['error_type'] or i['kind'] for i in infrastructure)),
                   actual_rollout_execution_peak=peak(rollout_intervals),
                   actual_pristine_regrade_peak=peak(regrade_intervals),
                   actual_harbor_trial_peak_including_setup=peak(active_trial_intervals),
                   resource_scope='Model USD from recorded runner/phase increments; Harbor wall durations include overhead. Failed pre-agent trials are included separately. Sandbox CNY from wall times is a reference proxy (including network waits), not provider invoice.',
                   concurrency_scope='Agent/tool/verifier intervals, not simultaneous model HTTP requests; trial peak includes setup.',
                   causal_scope='Exact command/patch differences are not semantic policy differences; suffix rewards are not causal first-action labels.')
    return {'summary': summary, 'strata': strata, 'records': records, 'infrastructure': infrastructure}


def final_report(batch):
    run = ROOT/'runs'/batch
    config = read(run/'config.json')
    baseline = [json.loads(line) for line in (Path(config['source_snapshot'])/'continuations.jsonl').read_text().splitlines()]
    original = [r for r in baseline if '/night-001/' not in r['source']]
    old = measure('night-001', original, frozen_rows=baseline)
    new = measure(batch, baseline)
    total = len(read(run/'queue.json'))
    acceptance = {'epoch': time.time(), 'batch': batch,
                  'passed': new['summary']['valid_continuations'] == total,
                  'queue_size': total, 'validated_completed': new['summary']['valid_continuations'],
                  'strict_state_aligned': len(new['records']),
                  'canonical_paid_rollout_sets': len(new['records']),
                  'canonical_valid_regrade_sets': len(new['records']),
                  'archived_model_rollout_sets': 0,
                  'baseline_contrasts': sum(has_contrast(g) for g in group_rows(baseline).values()),
                  'new_strict_contrasts': new['summary']['new_strict_contrasts'],
                  'snapshot': read(ROOT/'data/CURRENT.json'),
                  'live_chain_acceptance': read(run/'live-acceptance.json'),
                  'remaining_not_validated': total-len(new['records'])}
    report = {'acceptance': acceptance, 'night_001': old['summary'], 'counterfactual_002': new['summary'],
              'strata': new['strata'],
              'comparison_limit': 'Different candidate distributions and nonrandom selection; descriptive yield differences do not identify causal strategy improvement.'}
    write(run/'final-verification.json', {**new, 'acceptance': acceptance})
    write(ROOT/'reports/counterfactual-002-results.json', report)
    print(json.dumps({'acceptance': acceptance, 'night_001': old['summary'], 'counterfactual_002': new['summary'],
                      'tasks': {t: {k:v for k,v in s.items() if k in ('valid_continuations', 'successes', 'new_strict_contrasts', 'model_usd', 'failure_primary_reasons')}
                                for t,s in new['strata']['task_id'].items()}}, ensure_ascii=False, indent=2))


def details(batch):
    """Read the settled audit, without repeating its full artifact validation."""
    run = ROOT/'runs'/batch
    saved = read(run/'final-verification.json')
    for step, s in saved['strata']['checkpoint_step'].items():
        print('STEP', step, s['valid_continuations'], s['successes'], s['new_strict_contrasts'])
    parent_classes = Counter('all_failure' if s['successes'] == 0 else 'all_success' if s['failures'] == 0 else 'mixed'
                             for s in saved['strata']['parent_run_id'].values())
    print('PARENT_CLASSES', dict(parent_classes))
    for r in saved['records']:
        if r['reward'] == 1 and not r['new_strict_contrast']:
            result = read(r['result'])
            row = validate(result['observation'], r['result'], result['budget'])
            config = read(run/'config.json')
            baseline = [json.loads(line) for line in (Path(config['source_snapshot'])/'continuations.jsonl').read_text().splitlines()]
            history = [x for x in baseline if x['state_id'] == r['state_id']]
            print('SUCCESS_WITHOUT_NEW_PAIR', json.dumps({'record': r, 'new_first_action': row['executable_actions'],
                  'history': [{'sample_id': h['sample_id'], 'reward': h['terminal_reward'], 'first_action': h['executable_actions']} for h in history]}, ensure_ascii=False))
        if r['failure_reason'] == 'implementation_compile_failure':
            result = read(r['result'])
            path = Path(result['observation']['regrade_job'])
            print('COMPILE_FAILURE', r['id'], [str(p) for p in path.glob('*/verifier/run-script-stderr.txt')])
            for p in path.glob('*/verifier/run-script-stderr.txt'):
                print(p.read_text(errors='replace')[:2500])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', default='counterfactual-002')
    parser.add_argument('--accept-live', action='store_true')
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--details', action='store_true')
    args = parser.parse_args()
    if args.details:
        details(args.batch)
    elif args.final:
        final_report(args.batch)
    elif args.accept_live:
        live_acceptance(args.batch)
    else:
        inspect(args.batch)
