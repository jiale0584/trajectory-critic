"""Minimal native-4B adapter for existing ARE restore/resume and Verified grading.

prepare/check/local/report are offline. ONLY `run-one` uses an already supplied
model endpoint and the existing paid Sandbox backend; it never starts a GPU.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, variance
import tarfile
import time

from s0.contract import ROOT, Checkpoint, FrozenAction, action_from_commands, closed_boundary, digest, file_sha, write_new

RUN = ROOT/'runs/mini-coder-agentic-rl-004'
OLD = ROOT/'reports/mini-coder-agentic-rl-004'
OUT = ROOT/'reports/controlled-continuation'
VERSION = 'tc-controlled-verified-v1'
BUDGET = dict(decision_slots=12, model_calls=11, tool_calls=12, wall_seconds=900,
              tool_timeout=60, context_tokens=65536, output_tokens=4096)
SOURCES = [
    ('D1','B-3-django__django-14539-s1',20,True),
    ('D2','B-3-django__django-14539-s3',22,False),
    ('S1','B-3-sympy__sympy-21596-s1',17,False),
    ('S2','B-3-sympy__sympy-21596-s3',17,True),
]


def load(path):
    return json.loads(Path(path).read_text())


def new_output(path):
    path = Path(path).resolve()
    if not path.is_relative_to(OUT.resolve()) or path==OUT.resolve():
        raise ValueError('Output must be a NEW child of reports/controlled-continuation/')
    path.mkdir(parents=True,exist_ok=False)
    return path


def projection(path):
    from training.agentic_rl_rollout import repository_projection
    return repository_projection(Path(path))[0]


def native_action(action):
    """Reuse S0 executable identity, but preserve 4B's native Bash text protocol."""
    command = action.executable[0]['arguments']['command']
    if len(action.executable)!=1:
        raise ValueError('One controlled first action must occupy one Bash decision')
    return dict(role='assistant',content='THOUGHT: Execute the frozen candidate action.\n```bash\n'+command+'\n```',
                extra={'actions':[{'command':command}], 'origin':'controlled_first_action',
                       'executable_hash':action.executable_hash, 'cost':0})


def verify_model_archive(identity):
    """Read only the selected manifest/LoRA/config members; no tensor loading."""
    audit = load(OLD/'offline-archive-audit.json')['gpu-B-evidence.tar.gz']
    path = RUN/'gpu-B-evidence.tar.gz'
    m = audit['checkpoint_manifests']['B-2-checkpoint/manifest.json']
    if m['actor_version']!=identity['actor_version']:
        raise ValueError('Archived policy differs')
    targets = {'B-2-checkpoint/manifest.json':None,
        **{'B-2-checkpoint/'+n:sha for n,sha in m['files'].items()
           if n in ('adapters/adapter_model.safetensors','adapters/adapter_config.json')}}
    verified = {}
    with tarfile.open(path, mode='r|gz') as archive:
        for member in archive:
            if member.name not in targets:
                continue
            raw = archive.extractfile(member).read()
            sha = hashlib.sha256(raw).hexdigest()
            if targets[member.name] and targets[member.name]!=sha:
                raise ValueError('Archived LoRA file hash mismatch')
            if member.name.endswith('/manifest.json') and json.loads(raw)!=m:
                raise ValueError('Archived model manifest differs from prior audit')
            verified[member.name] = sha
            if len(verified)==len(targets):
                break
    if len(verified)!=len(targets):
        raise ValueError('Selected model payload missing')
    return dict(archive=str(path), archive_bytes=path.stat().st_size,
        prior_full_archive_sha256=audit['sha256'], current_selected_member_sha256=verified,
        full_archive_rehashed_this_round=False, manifest=m,
        base_weights_remote_path='/workspace/models/mini-coder-4b-c87892d',
        stopped_gpu_disk_not_contacted=True)


def candidate_commands(task):
    if task.startswith('django'):
        return [('A','execute_public_reproducer',
            "python3 -c \"from django.utils.html import urlize; print(repr(urlize('Search for google.com/?q=1&lt! and see.')))\""),
            ('B','inspect_modified_implementation', "sed -n '240,310p' django/utils/html.py")]
    return [('A','repair_reproducer_name_binding',
        "python3 -c \"from pathlib import Path; p=Path('reproduce_issue.py'); s=p.read_text(); p.write_text(s.replace('from sympy import S, I, imageset, Lambda', 'from sympy import S, I, imageset, Lambda, symbols\\nn = symbols(\\\"n\\\", integer=True)', 1))\""),
        ('B','inspect_intersection_implementation', "sed -n '240,310p' sympy/sets/handlers/intersection.py")]


def prepare(path):
    out = new_output(path)
    policy = load(OLD/'B-2-checkpoint-identity.json')
    public = {t['instance_id']:t for t in load(RUN/'frozen-agent-data.json')}
    inventory, selected, inputs = [], [], {}
    for sid,episode,step,use in SOURCES:
        cpdir = RUN/'rollouts'/episode/'sandbox/checkpoints'/f'query-{step:03d}'
        row = dict(id=sid,episode=episode,step=step,checkpoint=str(cpdir),selected=use)
        try:
            manifest = load(cpdir/'manifest.json')
            cp = Checkpoint.load(cpdir,expected_manifest_sha=file_sha(cpdir/'manifest.json'),expected_task=manifest['task_id'])
            state = cp.agent
            if state['info']['tc_sampling']['policy_identity']!=policy:
                raise ValueError('Source policy differs from frozen B-2 identity')
            if cp.manifest['step']<=0:
                raise ValueError('Not a noninitial decision boundary')
            row.update(valid=True,manifest_sha256=cp.manifest_sha,checkpoint_fingerprint=cp.fingerprint,
                prefix_hash=digest(state['messages']),messages=len(state['messages']),
                repository_projection=projection(cpdir), source_budget=state['info']['tc_budget'],
                changed_repository_files=(cpdir/'git_status.txt').read_text().splitlines(),
                feedback=state['messages'][-1]['content'][:1800],full_process_snapshot=False)
            for name in ('manifest.json',*cp.manifest['files']):
                inputs[str(cpdir/name)] = file_sha(cpdir/name)
            if use:
                task = public[cp.manifest['task_id']]
                cached_template_path=ROOT/'runs/mini-coder-verified-aliyun-003/preparation'/task['instance_id']/'template-ready.json'
                cached=load(cached_template_path)
                source_env=state['info']['config']['environment']
                if (cached['template_id'],cached['build_id'])!=(source_env['template_id'],source_env['build_id']):
                    raise ValueError('Cached template/build differs from checkpoint source')
                inputs[str(cached_template_path)]=file_sha(cached_template_path)
                candidates = []
                for aid,kind,command in candidate_commands(task['instance_id']):
                    action = action_from_commands([command])
                    candidates.append(dict(id=aid,meaning=kind,raw_message=action.raw,
                        executable_hash=action.executable_hash,native_message=native_action(action)))
                selected.append(dict(**row, task=task, candidates=candidates,
                    controlled_state_id=digest(dict(checkpoint=cp.fingerprint,policy=policy['actor_version'],budget=BUDGET,task=task['instance_id'])),
                    template_admission=dict(alias=cached['alias'],template_id=cached['template_id'],build_id=cached['build_id'],
                        status=cached['status'],build={'buildID':cached['build_id']}),
                    critic_split='validation' if task['repo']=='django/django' else 'train',
                    source_environment=state['info']['config']['environment'],
                    source_prompt_tokens=load_lines(RUN/'rollouts'/episode/'generations.jsonl')[step]['prompt_tokens_preflight']))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            row.update(valid=False,error=str(exc))
        inventory.append(row)
    archive = verify_model_archive(policy)
    launch = load(RUN/'inference-B-3-1793348977277071000.json')
    ready = load(RUN/'inference-ready-B-3-1793348977277071000.json')
    queue = []
    for repeat,order in ((1,('A','B')),(2,('B','A'))):
        for aid in order:
            for s in selected:
                seed = int(digest([VERSION,s['id'],repeat])[:8],16)
                queue.append(dict(id=f"{s['id']}-{aid}-r{repeat}",state_id=s['id'],action_id=aid,
                                  repeat=repeat,seed=seed,critic_split=s['critic_split']))
    plan = dict(schema=VERSION,experiment_id='tc-controlled-verified-001',source_inventory=inventory,
        states=selected,policy=policy,model_archive=archive,queue=queue,queue_hash=digest(queue),
        budget=BUDGET,sampling=dict(temperature=.7,top_p=.8,top_k=20,max_new_tokens=4096),
        source_sampling_turn_preserved=True,seed_pairing='same suffix root seed within state/repeat, independent across repeats',
        test_in_loop=False,automatic_retries=False,independent_grading=True,
        source_public_tasks_sha256=file_sha(RUN/'frozen-agent-data.json'),
        source_verifier_tasks_sha256=file_sha(RUN/'frozen-evaluation-data.json'),
        verifier_tasks_path=str(RUN/'frozen-evaluation-data.json'),
        declared_minimum_exploratory_runs=2*len(selected),planned_runs=len(queue),
        model_requests_max=len(queue)*BUDGET['model_calls'],
        source_snapshot_scope='Git tracked/nonignored untracked files and full recorded messages; not OS/process state')
    for name in ('s0/contract.py','s0/verified_continuation.py','training/aliyun_verified_backend.py',
                 'training/verified_swebench.py'):
        inputs[str(ROOT/name)] = file_sha(ROOT/name)
    for path in (OLD/'B-2-checkpoint-identity.json',OLD/'offline-archive-audit.json',
                 RUN/'frozen-agent-data.json',RUN/'frozen-evaluation-data.json',
                 RUN/'inference-B-3-1793348977277071000.json',RUN/'inference-ready-B-3-1793348977277071000.json'):
        inputs[str(path)]=file_sha(path)
    for s in selected:
        base=RUN/'rollouts'/s['episode']
        for name in ('generations.jsonl','sandbox/sandbox-stop-request.json','verifier/sandbox/sandbox-stop-request.json'):
            inputs[str(base/name)]=file_sha(base/name)
    write_new(out/'plan.json',plan)
    write_new(out/'plan-sha256.json',{'sha256':file_sha(out/'plan.json')})
    write_new(out/'template-admission.json',dict(templates=[s['template_admission'] for s in selected]))
    inputs[str(out/'template-admission.json')]=file_sha(out/'template-admission.json')
    write_new(out/'inputs.json',inputs)
    write_new(out/'pending-statistics.json',summarize(plan,[]))
    write_new(out/'server-command.json',dict(command=launch['command'],identity=policy,
        action='manual only after resource authorization; no launch performed'))
    costs = estimate_costs(selected,ready['epoch']-launch['epoch'])
    write_new(out/'cost-estimate.json',costs)
    write_new(out/'status.json',dict(frozen=True,paid_runs_executed=0,
        scoped_checkpoints_inspected=len(inventory),valid=sum(r.get('valid',False) for r in inventory),
        selected=len(selected),planned_runs=len(queue),missing_resources=['running GPU/model endpoint and verified serving identity','authorized fresh execution/verifier Sandboxes'],
        global_checkpoint_inventory_claimed=False))
    print(json.dumps(load(out/'status.json'),ensure_ascii=False,indent=2))


def load_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def estimate_costs(states,startup):
    details=[]
    for s in states:
        root=RUN/'rollouts'/s['episode']
        g=load_lines(root/'generations.jsonl');window=g[s['step']:s['step']+BUDGET['model_calls']]
        actor=load(root/'sandbox/sandbox-stop-request.json');verifier=load(root/'verifier/sandbox/sandbox-stop-request.json')
        boot=g[0]['started_epoch']-(actor['epoch']-actor['seconds'])
        elapsed=window[-1]['ended_epoch']-window[0]['started_epoch']
        details.append(dict(state_id=s['id'],source_episode=s['episode'],observed_requests=len(window),
            sum_request_latency_seconds=sum(x['seconds'] for x in window),suffix_window_seconds=elapsed,
            source_setup_proxy_seconds=boot,verifier_seconds=verifier['seconds'],
            sequential_gpu_held_proxy_seconds=boot+elapsed+verifier['seconds'],
            sandbox_actor_plus_verifier_proxy_seconds=boot+elapsed+verifier['seconds']))
    gpu=startup+sum(d['sequential_gpu_held_proxy_seconds']*4 for d in details)
    sandbox=sum(d['sandbox_actor_plus_verifier_proxy_seconds']*4 for d in details)
    return dict(method='historical 11-query windows, setup and verifier lifetimes; 4 repeats/state including both actions; sequential GPU held during grading',
        sources=details,startup_seconds=startup,gpu_reference_cny_per_hour=3.8,sandbox_reference_cny_per_hour=.36,
        planned_gpu_held_proxy_seconds=gpu,planned_sandbox_proxy_seconds=sandbox,
        planned_gpu_reference_cny=gpu/3600*3.8,planned_sandbox_reference_cny=sandbox/3600*.36,
        sum_reference_cny=gpu/3600*3.8+sandbox/3600*.36,
        is_invoice=False,is_guaranteed_ceiling=False,
        excluded='new checkpoint restore/proof overhead, changed suffix behavior, queueing, disk retention, image/template builds and provider billing granularity',
        model_api_usd=None)


def check_plan(path):
    path=Path(path).resolve();plan=load(path)
    if (file_sha(path)!=load(path.parent/'plan-sha256.json')['sha256']
            or plan['schema']!=VERSION or plan['queue_hash']!=digest(plan['queue'])):
        raise ValueError('Frozen plan/queue mismatch')
    for name,sha in load(path.parent/'inputs.json').items():
        if file_sha(name)!=sha:
            raise ValueError('Frozen input changed: '+name)
    return plan


def continue_agent(agent,cp,action,budget,directory):
    """Thin S0 first-action hook around existing CheckpointAgent.resume()."""
    from s0.live_agent import save_proof
    from minisweagent.exceptions import LimitsExceeded
    cp.revalidate()
    state=cp.agent
    agent.restore_state(copy.deepcopy(state))
    closed_boundary(agent.messages)
    prefix=digest(agent.messages);before_calls=agent.n_calls;before_cost=agent.cost
    agent.config.step_limit=before_calls+budget['model_calls']
    agent.config.wall_time_limit_seconds=budget['wall_seconds']
    agent.config.cost_limit=0
    agent._start_time=time.time()
    proof=dict(schema=VERSION,status='admitted',checkpoint=cp.fingerprint,prefix_hash=prefix,
        executable_hash=action.executable_hash,initial_budget=budget,source_model_calls=before_calls,
        actual_dispatches=[],injected_model_calls=0)
    proof_path=directory/'execution-proof.json'
    write_new(proof_path.with_suffix('.admitted.json'),dict(checkpoint=cp.fingerprint,action=action.executable_hash))
    execute=agent.env.execute
    started=time.monotonic()
    phase='forced_first_action'
    def dispatch(arguments,cwd='',*,timeout=None):
        remaining=budget['wall_seconds']-(time.monotonic()-started)
        if len(proof['actual_dispatches'])>=budget['tool_calls'] or remaining<=0:
            raise LimitsExceeded({'role':'exit','content':'ControlledBudget','extra':{'exit_status':'LimitsExceeded','submission':''}})
        row=dict(phase=phase,arguments=copy.deepcopy(arguments),started_epoch=time.time())
        proof['actual_dispatches'].append(row);save_proof(proof_path,proof)
        try:
            result=execute(arguments,cwd,timeout=min(timeout or budget['tool_timeout'],remaining))
            row['output']=copy.deepcopy(result)
            return result
        finally:
            row['ended_epoch']=time.time();save_proof(proof_path,proof)
    agent.env.execute=dispatch
    prior_env={k:os.environ.get(k) for k in ('ARE_CHECKPOINT_EVERY','ARE_AGENT_EXECUTION_PROFILE')}
    os.environ.update(ARE_CHECKPOINT_EVERY='0',ARE_AGENT_EXECUTION_PROFILE='')
    try:
        message=native_action(action)
        agent.add_messages(message);agent.execute_actions(message)
        closed_boundary(agent.messages)
        if agent.n_calls!=before_calls or agent.cost!=before_cost:
            raise ValueError('Forced action unexpectedly charged a model call')
        proof.update(status='first_action_executed',first_action_feedback=copy.deepcopy(agent.messages[len(state['messages'])+1:]))
        if proof['actual_dispatches'][0]['arguments']['command']!=action.executable[0]['arguments']['command']:
            raise ValueError('Actual action mismatch')
        phase='fixed_policy_suffix'
        try:
            info=agent.resume()
        except RuntimeError as exc:
            if not str(exc).startswith('ContextExhausted:'):
                raise
            info=dict(exit_status='ContextExhausted',submission='',truncated=True)
        proof.update(status='completed',exit=info,agent_counter_delta=agent.n_calls-before_calls,
                     elapsed_seconds=time.monotonic()-started)
        return proof
    except Exception as exc:
        proof.update(status='invalid_execution',error_type=type(exc).__name__)
        raise
    finally:
        agent.env.execute=execute
        for key,value in prior_env.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
        save_proof(proof_path,proof);agent.save(directory/'trajectory.json')


def run_one(plan_path,attempt_id,endpoint,identity_path,output):
    """PAID execution, explicit command only. No GPU acquisition/start or retry."""
    plan=check_plan(plan_path);entry=next(r for r in plan['queue'] if r['id']==attempt_id)
    identity_document=load(identity_path)
    identity=identity_document.get('identity',identity_document)
    if identity!=plan['policy']:
        raise ValueError('Serving identity is not the frozen B-2 policy')
    directory=new_output(output)
    claims=Path(plan_path).resolve().parent/'attempt-admissions'
    claims.mkdir(exist_ok=True)
    write_new(claims/(attempt_id+'.json'),dict(plan_sha256=file_sha(plan_path),attempt=entry,output=str(directory),
        automatic_retry=False,created_epoch=time.time()))
    write_new(directory/'admission.json',dict(plan_sha256=file_sha(plan_path),entry=entry,
        serving_identity_file_sha256=file_sha(identity_path),endpoint=endpoint,automatic_retry=False))
    from training.agentic_rl import configure_shared
    configure_shared()
    from training import verified_swebench as native
    from training.aliyun_verified_backend import AliyunBash,independent_verify
    from adaptive_rollout.checkpoint_agent import CheckpointAgent
    def event(kind,**fields):
        with (directory/'events.jsonl').open('a') as f:f.write(json.dumps(dict(kind=kind,**fields))+'\n')
    native.event=event
    native.RUN=directory.parent
    native.OUT=directory
    os.environ.update(ARE_CONTROLLER_EXPERIMENT_ID=plan['experiment_id'],TC_RUN_DIR=str(directory.parent),
        TC_EXISTING_TEMPLATES_ONLY='1',TC_TEMPLATE_ADMISSION_PATH=str(Path(plan_path).resolve().parent/'template-admission.json'))
    import template_ready
    template_ready.RUN=directory
    s=next(s for s in plan['states'] if s['id']==entry['state_id'])
    a=next(a for a in s['candidates'] if a['id']==entry['action_id'])
    cp=Checkpoint.load(s['checkpoint'],expected_manifest_sha=s['manifest_sha256'],expected_task=s['task']['instance_id'])
    env=None
    result=dict(schema=VERSION,experiment_id=plan['experiment_id'],plan_sha256=file_sha(plan_path),
        **entry,task_id=s['task']['instance_id'],repository=s['task']['repo'],policy=identity,
        controlled_state_id=s['controlled_state_id'],
        checkpoint_fingerprint=cp.fingerprint,budget=plan['budget'],reward=None,
        label_kind='controlled_fixed_policy_terminal_return_exploratory',synthetic=False)
    began=time.time()
    try:
        env=AliyunBash(s['task'],plan['experiment_id']+'-'+attempt_id,directory/'sandbox')
        if env.template['template_id']!=s['source_environment']['template_id'] or env.template['build_id']!=s['source_environment']['build_id']:
            raise ValueError('Task template/build differs from source checkpoint')
        state=env.restore(cp.path)
        restored=env.snapshot(state,cp.manifest['step'],'restored-before-action')
        if projection(restored)!=s['repository_projection'] or digest(state['messages'])!=s['prefix_hash']:
            raise ValueError('Restored repository/context differs')
        write_new(directory/'restoration.json',dict(repository_projection=projection(restored),prefix_hash=digest(state['messages']),
            checkpoint_fingerprint=cp.fingerprint,policy=identity,budget=plan['budget'],seed=entry['seed']))
        # Reuse the captured model's parser/observation templates, not a freshly
        # rebuilt task prompt or a potentially changed upstream builtin YAML.
        model=native.make_model(cp.agent['info']['config']['model'],directory,endpoint,entry['seed'],policy_model=identity['served_name'],top_logprobs=0)
        model.turn=cp.agent['info']['tc_sampling']['next_turn']
        agent=CheckpointAgent(model,env,**{k:v for k,v in cp.agent['info']['config']['agent'].items() if k!='output_path'},
            output_path=directory/'trajectory.json',mode='yolo',confirm_exit=False,checkpoint_every=0)
        proof=continue_agent(agent,cp,FrozenAction(a['raw_message']),plan['budget'],directory)
        patch=env.export_patch();(directory/'terminal.patch').write_text(patch)
        env.cleanup()
        if file_sha(plan['verifier_tasks_path'])!=plan['source_verifier_tasks_sha256']:
            raise ValueError('Frozen verifier data changed')
        full=next(t for t in load(plan['verifier_tasks_path']) if t['instance_id']==s['task']['instance_id'])
        evaluation=independent_verify(full,patch,directory/'verifier')
        result.update(status='scored' if evaluation['valid'] else 'unscored_verifier',reward=evaluation['reward'],
            evaluation=evaluation,execution_proof_sha256=file_sha(directory/'execution-proof.json'),
            initial_repository=s['repository_projection'],prefix_hash=proof['prefix_hash'],
            executable_hash=a['executable_hash'],terminal_patch_sha256=file_sha(directory/'terminal.patch'),
            trajectory=str(directory/'trajectory.json'),exit=proof['exit'])
    except Exception as exc:
        result.update(status='unscored_execution_or_infrastructure',error_type=type(exc).__name__,error=str(exc))
    finally:
        if env is not None and env.env is not None:env.cleanup()
    generations=load_lines(directory/'generations.jsonl') if (directory/'generations.jsonl').exists() else []
    result.update(model_requests=len(generations),sum_request_latency_seconds=sum(g['seconds'] for g in generations),
        elapsed_seconds=time.time()-began,api_model_usd=None,
        costs={name:load(directory/name) for name in ('sandbox/sandbox-stop-request.json','verifier/sandbox/sandbox-stop-request.json') if (directory/name).exists()})
    write_new(directory/'result.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


def summarize(plan,results):
    groups=[]
    for state in plan['states']:
        actions={}
        for a in state['candidates']:
            rr=[r for r in results if r['state_id']==state['id'] and r['action_id']==a['id']]
            valid=[r['reward'] for r in rr if r.get('status')=='scored' and r.get('reward') in (0,1)]
            actions[a['id']]=dict(attempts=len(rr),valid_returns=valid,n_valid=len(valid),
                Q_mean=mean(valid) if valid else None,sample_variance=variance(valid) if len(valid)>1 else None)
        groups.append(dict(state_id=state['id'],critic_split=state['critic_split'],actions=actions,
            observed_B_minus_A=actions['B']['Q_mean']-actions['A']['Q_mean'] if all(actions[k]['n_valid'] for k in ('A','B')) else None,
            stable_causal_effect_claimed=False))
    return dict(schema=VERSION,results=len(results),groups=groups,critic_training_executed=False)


def report(plan_path,result_paths,output):
    plan=check_plan(plan_path);results=[load(p) for p in result_paths]
    bound=[];inputs=[];by_state={s['id']:s for s in plan['states']}
    for r,p in zip(results,result_paths):
        entry=next(e for e in plan['queue'] if e['id']==r['id'])
        s=by_state[r['state_id']];a=next(a for a in s['candidates'] if a['id']==r['action_id'])
        if r.get('synthetic') or r['plan_sha256']!=file_sha(plan_path) or r['policy']!=plan['policy'] or r['budget']!=plan['budget']:
            raise ValueError('Mixed/foreign result')
        if r['seed']!=entry['seed'] or r['checkpoint_fingerprint']!=s['checkpoint_fingerprint']:
            raise ValueError('State/seed binding differs')
        if r.get('status')=='scored':
            cp=Checkpoint.load(s['checkpoint'],expected_manifest_sha=s['manifest_sha256'],expected_task=s['task']['instance_id'])
            proof=load(Path(p).parent/'execution-proof.json')
            restored=load(Path(p).parent/'restoration.json')
            if (file_sha(Path(p).parent/'execution-proof.json')!=r['execution_proof_sha256']
                    or proof['prefix_hash']!=s['prefix_hash'] or proof['executable_hash']!=a['executable_hash']
                    or restored['repository_projection']!=s['repository_projection'] or restored['budget']!=plan['budget']):
                raise ValueError('Execution proof differs')
            from training.data import visible
            inp=visible(dict(decision_context=cp.agent['messages'],action=a['native_message'],
                             suffix_messages=[],budget=plan['budget']),'first_action')
            inputs.append(dict(sample_id=r['id'],input=inp,label=r['reward'],sample_weight=1.,
                split=s['critic_split'],state_id=s['id'],action_id=a['id'],repeat=r['repeat'],
                controlled_state_id=s['controlled_state_id'],
                policy=plan['policy']['actor_version'],source=str(p),label_kind=r['label_kind']))
        bound.append(r)
    if len({r['id'] for r in bound})!=len(bound):raise ValueError('Duplicate attempts')
    out=new_output(output);write_new(out/'summary.json',summarize(plan,bound))
    with (out/'critic-first-action.jsonl').open('x') as f:
        for row in inputs:f.write(json.dumps(row,ensure_ascii=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    for mode in ('prepare','local'):
        q=sub.add_parser(mode);q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('check');q.add_argument('--plan',type=Path,required=True)
    q=sub.add_parser('run-one',help='PAID: existing endpoint + new execution/verifier Sandbox, no automatic GPU start')
    q.add_argument('--plan',type=Path,required=True);q.add_argument('--attempt',required=True)
    q.add_argument('--endpoint',required=True);q.add_argument('--identity',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('report');q.add_argument('--plan',type=Path,required=True)
    q.add_argument('--results',type=Path,nargs='*',default=[]);q.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.output)
    elif a.mode=='check':
        plan=check_plan(a.plan);print(json.dumps(dict(valid=True,states=len(plan['states']),queue=len(plan['queue']),paid_execution=False)))
    elif a.mode=='local':
        from s0.verified_tests import local_acceptance
        local_acceptance(a.output)
    elif a.mode=='run-one':run_one(a.plan,a.attempt,a.endpoint,a.identity,a.output)
    else:report(a.plan,a.results,a.output)


if __name__=='__main__':main()
