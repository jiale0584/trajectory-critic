"""Bounded, frozen S0 development experiment. No automatic paid retries."""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

from .contract import ROOT, ARE, Checkpoint, FrozenAction, digest, file_sha, parse, write_new

RUN = ROOT / 'runs/s0-controlled-001'
POLICY = {'model': 'deepseek/deepseek-flash', 'sampling': {'temperature': .7, 'max_tokens': 8192},
          'decision_slots': 8, 'remaining_cost_usd': .025, 'hard_cost_limit_usd': .05,
          'request_input_token_limit': 65536, 'remaining_wall_seconds': 900,
          'total_wall_seconds': 1200, 'injection_model_calls': 0,
          'injection_decision_slots': 1, 'continuation_model_call_limit': 7,
          'provider': 'alibaba-e2b', 'retry': False,
          'scope': 'result-exposed development mechanism pilot, not policy improvement'}


def prepare():
    plan = parse((ROOT / 's0/development.json').read_text())
    states = [s for s in plan['states'] if s['stage'] == 'information']
    assert len(states) == 4 and len({s['task_id'] for s in states}) == 4
    queue = []
    for repeat, order in [(1, ['A', 'B']), (2, ['B', 'A'])]:
        for candidate_id in order:
            for s in states:
                cp = Checkpoint.load(s['checkpoint_path'], expected_manifest_sha=s['manifest_sha256'],
                                     expected_task=s['task_id'])
                candidate = next(c for c in s['candidates'] if c['candidate_id'] == candidate_id)
                action = FrozenAction(candidate['raw_message'])
                assert action.executable_hash == candidate['executable_hash']
                queue.append({'id': f"{s['state_id']}-{candidate_id}-r{repeat}",
                    'state_id': s['state_id'], 'task_id': s['task_id'], 'parent': s['parent'],
                    'checkpoint_path': str(cp.path), 'manifest_sha256': cp.manifest_sha,
                    'checkpoint_fingerprint': cp.fingerprint, 'step': cp.manifest['step'],
                    'candidate_id': candidate_id, 'repeat': repeat, 'candidate': candidate,
                    'control': {'remote_checkpoint': '/tmp/adaptive-rollout/checkpoint',
                        'manifest_sha256': cp.manifest_sha, 'raw_message': action.raw,
                        'executable_hash': action.executable_hash}})
    RUN.mkdir(exist_ok=False)
    (RUN / 'harbor').mkdir()
    (RUN / 'harbor/v2').symlink_to(ARE.parent / 'SWE-bench_Pro-os/v2', target_is_directory=True)
    write_new(RUN / 'plan.json', {'policy': POLICY, 'queue': queue, 'queue_hash': digest(queue),
        'development_plan_sha256': file_sha(ROOT / 's0/development.json'),
        'created': time.time(), 'proposal_cost_usd': 0, 'proposal_source': 'previously authored frozen candidates'})
    for row in queue:
        directory = RUN / row['id']
        directory.mkdir()
        write_new(directory / 'control.json', row['control'])
    print(f'Prepared {len(queue)} runs; max configured model liability USD {16 * POLICY["hard_cost_limit_usd"]:.2f}')


def audit(row, summary, job, regrade):
    proofs = list(job.glob('*/agent/s0-execution.json'))
    if len(proofs) != 1:
        raise ValueError('missing/ambiguous actual action execution proof')
    proof = parse(proofs[0].read_text())
    trace_path = next(job.glob('*/agent/mini-swe-agent.trajectory.json'))
    trace = parse(trace_path.read_text())
    phase_path = next(job.glob('*/agent/checkpoint-phase.json'))
    phase = parse(phase_path.read_text())
    # A predefined budget guard stop is an endpoint, not a provider/tool crash.
    # Preserve its truncation and reason; reject every uncontrolled failure.
    if phase.get('termination_kind') not in ('completed', 'controlled_guard_stop'):
        raise ValueError('uncontrolled Agent/environment failure, not task failure')
    if phase.get('exit_status') in ('RepeatedFormatError',):
        raise ValueError('damaged continuation format')
    cp = Checkpoint.load(row['checkpoint_path'], expected_manifest_sha=row['manifest_sha256'], expected_task=row['task_id'])
    n = len(cp.agent['messages'])
    if proof['status'] != 'executed' or trace['messages'][:n] != cp.agent['messages']:
        raise ValueError('action/prefix acceptance failed')
    action = FrozenAction(row['candidate']['raw_message'])
    if trace['messages'][n] != action.message or proof['executable_hash'] != action.executable_hash:
        raise ValueError('frozen action differs from trace/execution')
    if trace['messages'][n + 1:n + 1 + len(proof['feedback'])] != proof['feedback']:
        raise ValueError('tool feedback differs from trace')
    dispatches = proof['actual_dispatches']
    if [{'name': 'bash', 'arguments': {'command': d['arguments']['command']}} for d in dispatches
        if 'output' in d] != action.executable:
        raise ValueError('actual dispatch mismatch')
    if not regrade or summary['regrade_reward'] not in (0, 1):
        raise ValueError('no independent valid reward')
    from adaptive_rollout.runner import _validate_regrade_replay, _validate_rollout_artifacts
    if _validate_regrade_replay(regrade) != summary['regrade_reward']:
        raise ValueError('independent regrade differs from summary')
    if _validate_rollout_artifacts(job)['patch_sha256'] != summary['patch_sha256']:
        raise ValueError('final patch differs from summary')
    for other in RUN.glob('*/result.json'):
        prior = parse(other.read_text())
        if prior.get('status') == 'valid' and prior['state_id'] == row['state_id']:
            for key, value in [('initial_repository', proof['repository_snapshot']),
                               ('prefix_hash', proof['prefix_hash']), ('policy_hash', proof['policy_hash'])]:
                if prior['evidence'][key] != value:
                    raise ValueError(f'paired state mismatch: {key}')
    paths = [proofs[0], trace_path, Path(row['checkpoint_path']) / 'manifest.json']
    for directory in (job, regrade):
        paths.extend(p for p in directory.rglob('*') if p.is_file() and
                     (p.suffix in ('.json', '.patch', '.txt') or p.name.startswith('reward')))
    return {'proof': str(proofs[0]), 'trace': str(trace_path),
        'initial_repository': proof['repository_snapshot'], 'prefix_hash': proof['prefix_hash'],
        'policy_hash': proof['policy_hash'], 'executable_hash': proof['executable_hash'],
        'termination_kind': phase['termination_kind'], 'termination_reason': phase['termination_reason'],
        'dispatch_returncodes': [d['output']['returncode'] for d in dispatches],
        'files': [{'path': str(p), 'sha256': file_sha(p)} for p in sorted(set(paths))]}


def execute(row):
    from adaptive_rollout import runner
    directory = RUN / row['id']
    if (directory / 'admission.json').exists():
        if (directory / 'result.json').exists():
            return parse((directory / 'result.json').read_text())
        raise RuntimeError('uncertain existing admission; never automatically replay')
    write_new(directory / 'admission.json', {'row_hash': digest(row), 'policy': POLICY, 'started': time.time()})
    os.environ.update(TC_RUN_DIR=str(RUN), PYTHONDONTWRITEBYTECODE='1',
        ARE_SANDBOX_TIMEOUT_SECONDS='1500', LITELLM_LOCAL_MODEL_COST_MAP='true')
    os.environ['PYTHONPATH'] = f'{ROOT}:{ARE}/src:{ARE.parent}/SWE-bench_Pro-os/v2/tooling'
    os.environ['PATH'] = '/Users/Apple/.local/bin:' + os.environ['PATH']
    runner.HARBOR_ENVIRONMENTS['alibaba-e2b'] = 'template_ready:ReadyAlibabaEnvironment'
    original = runner._run_harbor

    def launch(**kwargs):
        if kwargs['agent'] == 'adaptive_rollout.harbor_agent:CheckpointHarborAgent':
            kwargs['agent'] = 's0.harbor_agent:ControlledHarborAgent'
            kwargs['agent_kwargs'] = kwargs['agent_kwargs'] + [f's0_control={directory / "control.json"}']
        return original(**kwargs)

    start = time.time()
    result = {'id': row['id'], 'state_id': row['state_id'], 'candidate_id': row['candidate_id'],
              'repeat': row['repeat'], 'reward': None, 'automatic_retry': False}
    try:
        cp = Checkpoint.load(row['checkpoint_path'], expected_manifest_sha=row['manifest_sha256'], expected_task=row['task_id'])
        with patch.object(runner, '_run_harbor', launch):
            summary, job, regrade = runner.run_checkpoint_continuation(
                task_id=row['task_id'], model=POLICY['model'], job_name='tc-s0-controlled-001',
                branch_id=row['id'], checkpoint_path=cp.path, checkpoint_step=row['step'],
                checkpoint_manifest=cp.manifest, swebench_root=RUN / 'harbor',
                out_root=RUN / 'records', run_root=RUN / 'records', env=os.environ.copy(),
                agent_env=['DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}'], sampling_config=POLICY['sampling'],
                budget_config={**POLICY, 'remaining_api_calls': POLICY['decision_slots']},
                continuation_state_path=directory / 'rollout-state.json',
                experiment_identity='tc-s0-controlled-001', checkpoint_fingerprint=cp.fingerprint,
                sandbox_provider=POLICY['provider'])
        result.update(summary=summary, rollout_job=str(job), regrade_job=str(regrade))
        proof = audit(row, summary, job, regrade)
        usage = summary.get('incremental_usage')
        result.update(status='valid', reward=summary['regrade_reward'], evidence=proof,
            model_cost_usd=float(usage['conservative_settled_model_api_usd']) if usage else summary['incremental_cost'],
            model_calls=usage['model_calls'] if usage else summary['incremental_calls'],
            sandbox_reference_cny=.234 / 3600 * (summary['timing']['rollout_wall_seconds'] + summary['timing']['regrade_wall_seconds']))
    except Exception as exc:
        result.update(status='invalid_execution_or_environment', stage=getattr(exc, 'stage', 'acceptance'),
            error_type=type(exc).__name__, error=str(exc), partial_accounting=getattr(exc, 'partial', {}))
    result['wall_seconds'] = time.time() - start
    write_new(directory / 'result.json', result)
    print(json.dumps({k: result.get(k) for k in ('id', 'status', 'reward', 'model_cost_usd', 'stage') }), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'acceptance', 'batch', 'attempt', 'report', 'repair-prelaunch', 'cloud'])
    parser.add_argument('--id')
    args = parser.parse_args()
    if args.mode == 'prepare':
        return prepare()
    plan = parse((RUN / 'plan.json').read_text())
    assert plan['queue_hash'] == digest(plan['queue']) and plan['policy'] == POLICY
    if args.mode == 'cloud':
        import httpx
        sessions = {p.parent.name + '__env' for p in (RUN / 'harbor/jobs').glob('*/*/config.json')}
        with httpx.Client(base_url=os.environ['E2B_API_URL'], trust_env=False,
                          headers={'X-API-Key': os.environ['E2B_API_KEY']}, timeout=30) as client:
            response = client.get('/sandboxes')
            response.raise_for_status()
            found = [s for s in response.json() if s.get('metadata', {}).get('session_id') in sessions]
        result = {'epoch': time.time(), 'operation': 'GET /sandboxes',
            'matching_sandbox_count': len(found), 'matched_by': 'recorded Harbor trial session IDs',
            'remaining_ids': [s['sandboxID'] for s in found]}
        (ROOT / 'reports/s0-controlled-001-cloud.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result))
        return
    if args.mode == 'repair-prelaunch':
        row = next(r for r in plan['queue'] if r['id'] == args.id)
        directory = RUN / row['id']
        previous = parse((directory / 'result.json').read_text())
        # Explicit repair only with positive pre-launch evidence: Harbor never
        # created a job/trial, no rollout state, schema rejected s0_control.
        assert previous['status'] == 'invalid_execution_or_environment'
        assert 'No such file or directory' in previous['partial_accounting']['artifact_failure']
        assert not (RUN / 'harbor/jobs' / ('tc-s0-controlled-001-' + row['id'])).exists()
        assert not (directory / 'rollout-state.json').exists()
        history = directory / 'prelaunch-schema-rejection'
        history.mkdir(exist_ok=False)
        for filename in ('admission.json', 'result.json'):
            (directory / filename).rename(history / filename)
        write_new(history / 'repair.json', {'reason': 'Harbor option schema rejected before job creation',
            'model_calls': 0, 'model_cost_usd': 0, 'automatic': False, 'time': time.time()})
        return
    if args.mode == 'report':
        from .report import report
        return report(plan)
    if args.mode == 'attempt':
        return execute(next(r for r in plan['queue'] if r['id'] == args.id))
    with (RUN / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == 'acceptance':
            result = execute(plan['queue'][0])
            if result['status'] != 'valid':
                raise SystemExit('Live acceptance failed; batch blocked')
            write_new(RUN / 'acceptance.json', {'id': result['id'], 'status': 'valid',
                'result_sha256': file_sha(RUN / result['id'] / 'result.json')})
        else:
            acceptance = parse((RUN / 'acceptance.json').read_text())
            assert acceptance['status'] == 'valid'
            assert acceptance['result_sha256'] == file_sha(RUN / acceptance['id'] / 'result.json')
            # Processes isolate adapters; a wave completes before admitting the next.
            for offset in range(1, 16, 3):
                with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
                    results = list(pool.map(execute, plan['queue'][offset:offset + 3]))
                if any(r['status'] != 'valid' for r in results):
                    raise SystemExit('Invalid execution/environment; stop for inspection')


if __name__ == '__main__':
    main()
