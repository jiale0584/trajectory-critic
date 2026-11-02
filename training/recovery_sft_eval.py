"""Use existing root-rollout, bash tools, Sandbox and pristine Regrade unchanged."""
import argparse
import json
import os
from pathlib import Path
import time
from urllib.parse import urlparse

from training.recovery_sft import ROOT, OUT, read, write, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--endpoint', required=True)
    p.add_argument('--task-index', type=int)
    p.add_argument('--score-exported-timeouts', action='store_true',
                   help='Independently score an existing complete post-timeout export; never rerun Actor')
    a = p.parse_args()
    from adaptive_rollout import runner
    from adaptive_rollout.ingest import find_trial
    frozen = read(OUT / 'freeze.json')
    run = OUT / 'evaluation'
    harbor = run / 'harbor'
    harbor.mkdir(parents=True, exist_ok=True)
    if not (harbor / 'v2').exists():
        try:
            (harbor / 'v2').symlink_to(ROOT.parent / 'SWE-bench_Pro-os/v2', target_is_directory=True)
        except FileExistsError:
            assert (harbor / 'v2').resolve() == ROOT.parent / 'SWE-bench_Pro-os/v2'
    os.environ.update(TC_RUN_DIR=str(run), PYTHONDONTWRITEBYTECODE='1',
        ARE_SANDBOX_TIMEOUT_SECONDS='2100', ARE_CONTROLLER_EXPERIMENT_ID='tc-failure-aware-sft-v2-001')
    os.environ['PYTHONPATH'] = f'{ROOT}:{ROOT.parent}/adaptive-rollout-engine/src:{ROOT.parent}/SWE-bench_Pro-os/v2/tooling'
    os.environ['PATH'] = '/Users/Apple/.local/bin:' + os.environ['PATH']
    runner.HARBOR_ENVIRONMENTS['alibaba-e2b'] = 'template_ready:ReadyAlibabaEnvironment'
    # Existing runner pins a DeepSeek allow-host. Add the current authenticated
    # Qwen bridge host to that command; task/tool/scoring implementations unchanged.
    original_run = runner.subprocess.run
    def allow_bridge(command, *args, **kwargs):
        if isinstance(command, list) and command[:2] == ['harbor', 'run']:
            command = command + ['--allow-agent-host', urlparse(a.endpoint).hostname]
        return original_run(command, *args, **kwargs)
    runner.subprocess.run = allow_bridge
    token = os.environ['SFT_BRIDGE_TOKEN']
    env = os.environ.copy()
    env['OPENAI_API_KEY'] = token
    for index, task in enumerate(frozen['evaluation_tasks']):
        if a.task_index is not None and index != a.task_index:
            continue
        order = ['base', 'A', 'B']
        order = order[index % 3:] + order[:index % 3]
        for arm in order:
            ident = f't{index:02d}-{arm.lower()}'
            target = run / 'results' / f'{ident}.json'
            if target.exists():
                previous = read(target)
                if previous['status'] == 'completed':
                    continue
                if a.score_exported_timeouts and previous['status'] == 'blocked':
                    job = harbor/'jobs'/f'tc-failure-aware-sft-v2-001-{ident}'
                    trial = find_trial(job)
                    phase = read(trial/'agent/checkpoint-phase.json')
                    provenance = phase['artifact_provenance']
                    patch = trial/'agent/model.patch'
                    assert provenance['status'] == 'completed'
                    assert provenance['source'] == 'live_repository_after_agent_exit'
                    assert provenance['sha256'] == sha(patch) and provenance['bytes'] == patch.stat().st_size
                    # No budget fields are reconstructed or edited in the source
                    # phase result. Grade the actual fully exported terminal tree.
                    write(run/'incidents/exported-timeouts'/f'{ident}.json', previous)
                    began = time.time()
                    regrade_name = f'tc-failure-aware-sft-v2-001-{ident}-exported-timeout-regrade'
                    regrade = runner._run_harbor(swebench_root=harbor, env=env,
                        task_id=task['task_id'], model='replay', job_name=regrade_name,
                        agent='patch_replay:PatchReplayAgent',
                        agent_kwargs=[f'source_job=jobs/{job.name}'],
                        sandbox_provider='alibaba-e2b', timeout_seconds=1800)
                    reward = runner._validate_regrade_replay(regrade)
                    raw = trial/'agent/mini-swe-agent.trajectory.json'
                    messages = read(raw)['messages']
                    write(target, {'status': 'completed', 'task_id': task['task_id'],
                        'repository': task['repository'], 'arm': arm, 'reward': reward,
                        'raw_trajectory': str(raw), 'regrade_job': str(regrade),
                        'tool_calls': sum(len(m.get('tool_calls', [])) for m in messages),
                        'infrastructure_interrupted': True, 'original_blocked_result': previous,
                        'summary': {'termination_reason': 'InfrastructureTimeoutExportedPatch',
                            'incremental_calls': sum(m['role'] == 'assistant' for m in messages),
                            'call_count_kind': 'completed responses observed in preserved transcript; transport attempts in GPU ledger',
                            'artifact_provenance': provenance,
                            'timing': {'rollout_wall_seconds': previous['seconds'],
                                       'regrade_wall_seconds': time.time()-began}},
                        'seconds': previous['seconds']+time.time()-began})
                    print(f'SCORED EXPORTED TIMEOUT {ident} reward={reward}', flush=True)
                    continue
                raise SystemExit(f'Existing admission: {target}; inspect before resuming')
            write(target, {'status': 'admitted', 'task_id': task['task_id'], 'arm': arm, 'epoch': time.time()})
            started = time.time()
            try:
                summary, job, regrade = runner.run_root_rollout(task_id=task['task_id'],
                    model='openai/' + arm, run_id=ident, job_name='tc-failure-aware-sft-v2-001',
                    swebench_root=harbor, out_root=run/'records', run_root=run/'records',
                    env=env, agent_env=['OPENAI_API_KEY=${OPENAI_API_KEY}'],
                    sampling_config={'temperature': 0., 'max_tokens': frozen['evaluation_max_new_tokens'],
                                     'api_base': a.endpoint.rstrip('/') + '/v1'},
                    budget_config={'remaining_api_calls': frozen['evaluation_max_calls'],
                                   'remaining_wall_seconds': 1500, 'total_wall_seconds': 1800},
                    rollout_state_path=run/'states'/f'{ident}.json',
                    experiment_identity='tc-failure-aware-sft-v2-001', sandbox_provider='alibaba-e2b')
                assert regrade is not None
                raw = find_trial(job) / 'agent/mini-swe-agent.trajectory.json'
                messages = read(raw)['messages']
                result = {'status': 'completed', 'task_id': task['task_id'], 'repository': task['repository'],
                    'arm': arm, 'reward': summary['regrade_reward'], 'summary': summary,
                    'raw_trajectory': str(raw), 'regrade_job': str(regrade),
                    'tool_calls': sum(len(m.get('tool_calls', [])) for m in messages),
                    'seconds': time.time()-started}
            except Exception as exc:
                result = {'status': 'blocked', 'task_id': task['task_id'], 'arm': arm, 'reward': None,
                    'error_type': type(exc).__name__, 'error': str(exc), 'seconds': time.time()-started}
                write(target, result)
                raise
            write(target, result)
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
