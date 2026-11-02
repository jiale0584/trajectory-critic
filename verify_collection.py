"""Final acceptance from persisted artifacts, without executing any workload."""
from collections import Counter
from datetime import datetime
import json
import time

from critic_data import ROOT, read, write, validate, sha
from adaptive_rollout.runner import _validate_regrade_replay

RUN = ROOT / 'runs/night-001'


def peak(intervals):
    events = []
    for start, end in intervals:
        events.extend([(start, 1), (end, -1)])
    count, maximum, at = 0, 0, None
    for instant, delta in sorted(events):
        count += delta
        if count > maximum:
            maximum, at = count, instant
    return {'peak': maximum, 'at_epoch': at, 'intervals': len(intervals)}


def main():
    ledger, queue = read(RUN / 'ledger.json'), read(RUN / 'queue.json')
    assert len(queue) == 93
    assert len(ledger['attempts']) == 93
    assert len({a['id'] for a in ledger['attempts']}) == 93
    baseline = read(RUN / 'audit-before-recovery.json')
    original_completed = {k for k,v in baseline['actual_phases'].items() if v == 'completed'}
    proof, outcomes, rollout_intervals, verifier_intervals = [], Counter(), [], []
    for i, attempt in enumerate(ledger['attempts']):
        branch = attempt['id']
        assert branch == f'cf-{i:03d}'
        assert attempt['candidate'] == queue[i]
        assert attempt['status'] == 'completed', branch
        result_path = RUN / 'results' / (branch + '.json')
        result = read(result_path)
        row = validate(result['observation'], str(result_path), result['budget'])
        assert row['state_id'] == attempt['candidate']['state_id'], branch
        assert row['sample_id'] == result['sample_id'], branch
        outcomes[str(row['terminal_reward'])] += 1
        job = RUN / 'harbor/jobs' / ('trajectory-critic-night-001-' + branch)
        phases = list(job.glob('*/agent/checkpoint-phase.json'))
        assert len(phases) == 1, branch
        # Every archived rollout must be the pre-agent 409 with zero model use.
        archived_phases = list((RUN / 'history').glob(branch + '-*/job/*/agent/checkpoint-phase.json'))
        assert not archived_phases, f'Duplicate paid rollout evidence: {branch}'
        state_path = RUN / 'states' / (branch + '.json')
        for history in attempt.get('infrastructure_history', []):
            if history.get('kind') == 'regrade_provisioning':
                assert sha(state_path) == history['proof']['rollout_state_sha256'], branch
                assert result['observation']['patch_sha256'] == history['proof']['patch_sha256'], branch
                assert result['observation']['regrade_only_retry'], branch
                assert history['proof']['model_retry_calls'] == 0
            else:
                assert history['proof']['model_calls'] == 0
        regrade = job.with_name(job.name + '-regrade')
        assert _validate_regrade_replay(regrade) == row['terminal_reward']
        # Archived regrades must never contain a valid scored replay.
        archives = list((RUN / 'history').glob(branch + '-*/job'))
        archives += list((RUN / 'harbor/jobs').glob(job.name + '-regrade-*'))
        for archived in archives:
            if 'regrade' not in str(archived):
                continue
            try:
                _validate_regrade_replay(archived)
            except Exception:
                pass
            else:
                raise AssertionError(f'Duplicate valid regrade: {archived}')
        for trial_path in job.glob('*/result.json'):
            execution = read(trial_path).get('agent_execution')
            if execution and execution.get('finished_at'):
                rollout_intervals.append(tuple(datetime.fromisoformat(execution[k].replace('Z', '+00:00')).timestamp()
                                               for k in ('started_at', 'finished_at')))
        for trial_path in regrade.glob('*/result.json'):
            trial = read(trial_path)
            if trial.get('agent_execution') and trial.get('verifier'):
                verifier_intervals.append((datetime.fromisoformat(trial['agent_execution']['started_at'].replace('Z', '+00:00')).timestamp(),
                                           datetime.fromisoformat(trial['verifier']['finished_at'].replace('Z', '+00:00')).timestamp()))
        proof.append({'id': branch, 'result_sha256': sha(result_path),
                      'state_sha256': sha(state_path), 'patch_sha256': row['verification']['patch_sha256'],
                      'reward': row['terminal_reward'], 'strict_state_aligned': True,
                      'paid_rollout_artifact_sets': len(phases), 'valid_regrade_sets': 1,
                      'regrade_only_retry': result['observation']['regrade_only_retry']})
    report = {'epoch': time.time(), 'passed': True, 'queue_size': len(queue), 'completed': len(proof),
              'newly_completed_since_recovery': len(proof) - len(original_completed),
              'unresolved_environment_failures': 0, 'remaining_candidates': 0,
              'outcomes': dict(outcomes), 'strict_state_aligned': len(proof),
              'paid_rollout_artifact_sets': sum(r['paid_rollout_artifact_sets'] for r in proof),
              'valid_regrade_sets': sum(r['valid_regrade_sets'] for r in proof),
              'duplicate_paid_rollout_artifact_sets': 0, 'duplicate_valid_regrades': 0,
              'recovered_template_409': sum(sum(h.get('kind') != 'regrade_provisioning' for h in a.get('infrastructure_history', [])) for a in ledger['attempts']),
              'recovered_regrade_provisioning': sum(sum(h.get('kind') == 'regrade_provisioning' for h in a.get('infrastructure_history', [])) for a in ledger['attempts']),
              'observed_rollout_agent_execution_concurrency': peak(rollout_intervals),
              'observed_this_recovery_rollout_execution_concurrency': peak([
                  interval for interval in rollout_intervals if interval[0] >= baseline['epoch']]),
              'observed_pristine_regrade_execution_concurrency': peak(verifier_intervals),
              'concurrency_measurement_scope': 'actual Harbor agent/tool execution intervals, not simultaneous model HTTP requests',
              'branches': proof}
    write(RUN / 'recovery-acceptance.json', report)
    print(json.dumps({k:v for k,v in report.items() if k != 'branches'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
