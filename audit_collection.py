"""Read-only Harbor/ledger audit and empirical training-value report."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import time

import httpx
from critic_data import ROOT, read, write
from recovery import safe_template_failure

RUN = ROOT / 'runs/night-001'


def trials(job):
    return [read(p) for p in job.glob('*/result.json')]


def phase(attempt, alive):
    if attempt['status'] == 'completed':
        return 'completed'
    job = RUN / 'harbor/jobs' / ('trajectory-critic-night-001-' + attempt['id'])
    if safe_template_failure(job):
        return 'infrastructure_template_pre_agent'
    regrade = job.with_name(job.name + '-regrade')
    if attempt['status'] == 'failed':
        records = trials(regrade)
        if records and (records[0].get('exception_info') or {}).get('exception_type') == 'RewardFileNotFoundError':
            return 'infrastructure_verifier_no_reward'
    if attempt['status'] != 'running':
        return attempt['status']
    if not alive:
        return 'orphaned_requires_reconciliation'
    if regrade.exists():
        return 'regrade'
    records = trials(job)
    trial = records[0] if records else {}
    if trial.get('agent_execution'):
        return 'model_execution_and_tools'
    if trial.get('agent_setup'):
        return 'checkpoint_restore_or_agent_setup'
    if (RUN / 'states' / (attempt['id'] + '.json')).exists():
        return 'rollout_complete_regrade_pending'
    log = job / 'job.log'
    if log.exists():
        text = log.read_text()
        if 'adaptive_rollout.sandbox_runner resume' in text:
            return 'continuation_execution_restore_or_model'
        if 'using preinstalled mini-swe-agent' in text:
            return 'sandbox_ready_agent_setup'
    return 'sandbox_creation_or_template_wait'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--output', default='audit-current.json')
    args = parser.parse_args()
    ledger = read(RUN / 'ledger.json')
    status = read(RUN / 'status.json')
    processes = subprocess.check_output(['ps', '-axo', 'pid=,ppid=,command='], text=True)
    live = [line.strip() for line in processes.splitlines()
            if ('collect.py' in line or ('harbor' in line and 'trajectory-critic-night-001' in line))
            and ' -c ' not in line]
    alive = any(line.split()[0] == str(status['pid']) for line in live)
    with httpx.Client(base_url=os.environ['E2B_API_URL'],
                      headers={'X-API-Key': os.environ['E2B_API_KEY']},
                      timeout=30, trust_env=False) as client:
        response = client.get('/templates')
        response.raise_for_status()
        templates = response.json()
    failures = []
    original = RUN / 'history/ledger-before-resume-v3.json'
    old_completed = {a['id'] for a in read(original)['attempts'] if a['status'] == 'completed'}
    for a in ledger['attempts']:
        job = RUN / 'harbor/jobs' / ('trajectory-critic-night-001-' + a['id'])
        proof = safe_template_failure(job)
        if proof:
            # Recover alias via same task's successful builder log, not guessed task-name hashes.
            task = a['candidate']['task_id']
            aliases = set()
            for other in ledger['attempts']:
                if other['candidate']['task_id'] != task:
                    continue
                log = RUN / 'harbor/jobs' / ('trajectory-critic-night-001-' + other['id']) / 'job.log'
                if log.exists():
                    for line in log.read_text().splitlines():
                        if line.startswith('Creating template '):
                            aliases.add(line.split()[-1])
            relevant = [t for t in templates if aliases.intersection(t.get('aliases', []))]
            failures.append({'id': a['id'], 'task_id': task, **proof,
                             'templates': relevant})
    current = read(ROOT / 'data/CURRENT.json')
    rows = [json.loads(line) for line in (Path(current['directory']) / 'continuations.jsonl').read_text().splitlines()]
    def group_stats(key):
        groups = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row)
        details = []
        for identity, group in groups.items():
            actions = {r['action_id'] for r in group}
            rewards = {r['terminal_reward'] for r in group}
            if len(group) > 1:
                details.append({'id': identity, 'samples': len(group), 'actions': len(actions),
                                'states': len({r['state_id'] for r in group}),
                                'successes': sum(r['terminal_reward'] == 1 for r in group),
                                'failures': sum(r['terminal_reward'] == 0 for r in group),
                                'mixed_outcomes': rewards == {0, 1},
                                'different_action_contrast': any(g['action_id'] != b['action_id']
                                    for g in group if g['terminal_reward'] == 1
                                    for b in group if b['terminal_reward'] == 0)})
        return {'total_groups': len(groups), 'repeated_groups': len(details),
                'mixed_outcome_groups': sum(d['mixed_outcomes'] for d in details),
                'distinct_action_mixed_groups': sum(d['different_action_contrast'] for d in details),
                'action_count_distribution': dict(Counter(len({r['action_id'] for r in g}) for g in groups.values())),
                'details': details}
    phases = {a['id']: phase(a, alive) for a in ledger['attempts']}
    completed = [a for a in ledger['attempts'] if a['status'] == 'completed']
    outcomes = Counter(str(read(a['result'])['observation']['reward']) for a in completed)
    report = {'epoch': time.time(), 'collector_alive': alive, 'processes': live,
              'ledger_status_counts': dict(Counter(a['status'] for a in ledger['attempts'])),
              'actual_phase_counts': dict(Counter(phases.values())), 'actual_phases': phases,
              'post_v3_admitted': len([a for a in ledger['attempts'] if a['id'] not in old_completed]),
              'queue_size': len(read(RUN / 'queue.json')),
              'unclaimed': len(read(RUN / 'queue.json')) - len(ledger['attempts']),
              'remaining_not_completed': len(read(RUN / 'queue.json')) - len(completed),
              'completed_rewards': dict(outcomes),
              'template_failures': failures,
              'historical_recovered_template_failures': sum(sum(h.get('kind') != 'regrade_provisioning' for h in a.get('infrastructure_history', [])) for a in ledger['attempts']),
              'historical_regrade_provisioning_failures': sum(sum(h.get('kind') == 'regrade_provisioning' for h in a.get('infrastructure_history', [])) for a in ledger['attempts']),
              'training': {'summary': current, 'checkpoint_groups': group_stats('checkpoint_fingerprint'),
                           'strict_state_groups': group_stats('state_id'),
                           'aligned_night_results': sum(read(a['result'])['matches_historical_decision_state'] for a in completed),
                           'distinct_actions_global': len({r['action_id'] for r in rows})}}
    write(RUN / ('audit-before-recovery.json' if args.baseline else args.output), report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('training', 'template_failures', 'actual_phases', 'processes')}, ensure_ascii=False))
    print('training', json.dumps({k: {x:y for x,y in v.items() if x != 'details'} if isinstance(v, dict) else v
                                  for k,v in report['training'].items()}, ensure_ascii=False))
    for failure in failures:
        print('409', failure['id'], failure['occurred_at'], failure['error'],
              [(t['templateID'], t['aliases'], t['buildStatus'], t['createdAt'], t['updatedAt']) for t in failure['templates']])


if __name__ == '__main__':
    main()
