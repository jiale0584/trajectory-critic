"""v2-002: existing checkpoints, aligned native example, unchanged frozen tasks."""
import argparse
import json
import os
from pathlib import Path
import time
from urllib.parse import urlparse

from training.recovery_sft import ROOT, read, write, sha

OUT = ROOT/'runs/failure-aware-sft-v2-002'
OLD = ROOT/'runs/failure-aware-sft-v2-001'
EXPERIMENT = 'tc-failure-aware-sft-v2-002'


def freeze():
    assert not (OUT/'freeze.json').exists()
    original = read(OLD/'freeze.json')
    write(OUT/'freeze.json', {'parent_commit': '41c435b', 'epoch': time.time(),
        'original_freeze_sha256': sha(OLD/'freeze.json'),
        'tasks': original['evaluation_tasks'], 'evaluation_repositories': original['evaluation_repositories'],
        'checkpoint_sha256': {a: sha(OLD/a/'checkpoint/adapter_model.safetensors') for a in ('A','B')},
        'model_revision': original['revision'], 'max_calls': 20, 'max_new_tokens': 2048,
        'temperature': 0., 'actor_wall_seconds': 1500, 'total_wall_seconds': 1800,
        'protocol_fix': 'aligned example plus mandatory sole-bash native schema prefix; map complete JSON independent of terminal presentation closing tag',
        'probe': 'separately numbered first-task execution probes, excluded from performance denominators',
        'execution': 'sequential on shared GPU to remove queue contention; task-internal arm rotation unchanged',
        'transport': 'JSON whitespace heartbeat; identical request SHA cache on server; no outcome-dependent Actor reruns',
        'training_or_collection': False})


def configure(endpoint, *, output_dir=None, experiment=None):
    """Shared project-one execution setup; defaults retain frozen SFT runs."""
    from adaptive_rollout import runner
    output = Path(output_dir) if output_dir is not None else OUT
    identity = experiment if experiment is not None else EXPERIMENT
    os.environ.update(TC_RUN_DIR=str(output), PYTHONDONTWRITEBYTECODE='1',
        ARE_SANDBOX_TIMEOUT_SECONDS='2100', ARE_CONTROLLER_EXPERIMENT_ID=identity)
    os.environ['PYTHONPATH'] = f'{ROOT}:{ROOT.parent}/adaptive-rollout-engine/src:{ROOT.parent}/SWE-bench_Pro-os/v2/tooling'
    os.environ['PATH'] = '/Users/Apple/.local/bin:'+os.environ['PATH']
    runner.HARBOR_ENVIRONMENTS['alibaba-e2b'] = 'template_ready:ReadyAlibabaEnvironment'
    base_run = getattr(runner.subprocess.run, '_tc_bridge_original', runner.subprocess.run)
    def allow_bridge(command, *args, **kwargs):
        if isinstance(command,list) and command[:2] == ['harbor','run']:
            # Optional native mini-SWE configuration, shared by roots and restores.
            # No parser or execution loop is replaced.
            agent_config = os.environ.get('TC_MINI_SWE_CONFIG')
            if agent_config:
                command = [('config_file=' + agent_config) if value == 'config_file=v2/tooling/configs/mini_toolcall.yaml' else value
                           for value in command]
            command = command+['--allow-agent-host',urlparse(endpoint).hostname]
        return base_run(command,*args,**kwargs)
    allow_bridge._tc_bridge_original = base_run
    runner.subprocess.run = allow_bridge
    env = os.environ.copy()
    env['OPENAI_API_KEY'] = env['SFT_BRIDGE_TOKEN']
    harbor = output/'harbor'
    harbor.mkdir(parents=True,exist_ok=True)
    if not (harbor/'v2').exists():
        (harbor/'v2').symlink_to(ROOT.parent/'SWE-bench_Pro-os/v2',target_is_directory=True)
    return runner,env,harbor


def execute(runner,env,harbor,endpoint,task,index,arm,probe,probe_id='probe',probe_calls=1):
    from adaptive_rollout.ingest import find_trial
    ident = f'{probe_id}-{arm.lower()}' if probe else f't{index:02d}-{arm.lower()}'
    result_path = OUT/('probes' if probe else 'results')/f'{ident}.json'
    if result_path.exists():
        row = read(result_path)
        assert row['status']=='completed', f'Inspect incomplete admission {result_path}'
        return row
    started = time.time()
    write(result_path,{'status':'admitted','arm':arm,'task_id':task['task_id'],'epoch':started})
    try:
        summary,job,regrade = runner.run_root_rollout(task_id=task['task_id'], model='openai/'+arm,
            run_id=ident,job_name=EXPERIMENT,swebench_root=harbor,out_root=OUT/'records',
            run_root=OUT/'records',env=env,agent_env=['OPENAI_API_KEY=${OPENAI_API_KEY}'],
            sampling_config={'temperature':0.,'max_tokens':2048,'api_base':endpoint.rstrip('/')+'/v1',
                             'user':EXPERIMENT+':'+ident},
            budget_config={'remaining_api_calls':probe_calls if probe else 20,
                           'remaining_wall_seconds':180 if probe else 1500,
                           'total_wall_seconds':300 if probe else 1800},
            rollout_state_path=OUT/'states'/f'{ident}.json',experiment_identity=EXPERIMENT,
            sandbox_provider='alibaba-e2b',disable_rollout_verification=probe,
            regrade_nonempty_patch_only=probe)
        raw_path = find_trial(job)/'agent/mini-swe-agent.trajectory.json'
        raw = read(raw_path)
        messages = raw['messages']
        calls = {c['id'] for m in messages for c in m.get('tool_calls',[])}
        feedback = [m for m in messages if m['role']=='tool' and m.get('tool_call_id') in calls]
        row = {'status':'completed','arm':arm,**task,'probe':probe,'summary':summary,
            'reward':None if probe else summary['regrade_reward'],
            'raw_trajectory':str(raw_path),'regrade_job':str(regrade) if regrade else None,
            'model_calls':summary['incremental_calls'],'tool_calls':len(calls),
            'paired_tool_responses':len(feedback),'seconds':time.time()-started}
    except Exception as exc:
        row = {'status':'blocked','arm':arm,**task,'probe':probe,'reward':None,
            'error_type':type(exc).__name__,'error':str(exc),
            'partial':getattr(exc,'partial',{}),'seconds':time.time()-started}
    write(result_path,row)
    print(json.dumps(row),flush=True)
    return row


def main():
    global OUT,EXPERIMENT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['freeze','probe','evaluate'])
    p.add_argument('--endpoint')
    p.add_argument('--probe-id',default='probe')
    p.add_argument('--probe-calls',type=int,default=1)
    p.add_argument('--run-id',choices=['002','003'],default='002')
    a=p.parse_args()
    OUT=ROOT/f'runs/failure-aware-sft-v2-{a.run_id}'
    EXPERIMENT=f'tc-failure-aware-sft-v2-{a.run_id}'
    if a.command=='freeze':
        freeze();return
    runner,env,harbor=configure(a.endpoint)
    frozen=read(OUT/'freeze.json')
    if a.command=='probe':
        results=[execute(runner,env,harbor,a.endpoint,frozen['tasks'][0],0,arm,True,a.probe_id,a.probe_calls)
                 for arm in ('base','A','B')]
        passed=all(r['status']=='completed' and r['tool_calls']>=a.probe_calls and r['paired_tool_responses']>=a.probe_calls for r in results)
        write(OUT/f'{a.probe_id}-summary.json',{'passed':passed,'arms':results,
            'required_consecutive_rounds':a.probe_calls,
            'interpretation':'interface execution check only; no task success claims'})
        return
    assert read(OUT/'mapped-summary.json')['passed'], 'Real tool execution still blocked; do not launch a performance comparison'
    for i,task in enumerate(frozen['tasks']):
        order=['base','A','B'];order=order[i%3:]+order[:i%3]
        for arm in order:
            row=execute(runner,env,harbor,a.endpoint,task,i,arm,False)
            if row['status']!='completed':
                raise SystemExit('Infrastructure interruption retained; inspect export/regrade evidence before further admissions')


if __name__=='__main__':
    main()
