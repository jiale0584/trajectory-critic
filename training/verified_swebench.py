"""Bounded single-rollout Verified runner using native mini-SWE-agent components.

Inference uses one SSH-forwarded vLLM service. Docker sandboxes contain no host
mounts or credentials. Reference/test patches are opened only by the verifier.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import traceback

os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ['NO_PROXY']=os.environ.get('NO_PROXY','')+',127.0.0.1,localhost'

from training.verified_calibration import ROOT, OUT, MODEL, sha, write_new

RUN = ROOT / 'runs/mini-coder-verified-002'
LOCK = threading.Lock()
STOP = threading.Event()
VERIFY_LOCK = threading.Lock()


def event(kind, **kwargs):
    row = {'epoch':time.time(), 'event':kind,
        'gpu_window_estimated_cny':max(0,time.time()-1793209166.4029481)/3600*3.8, **kwargs}
    with LOCK, (RUN/'progress.jsonl').open('a') as stream:
        stream.write(json.dumps(row)+'\n')
        path=OUT/'rollout-progress.json'
        summary=json.loads(path.read_text()) if path.exists() else {'completed':0,'successes':0,'model_requests':0,'completion_tokens':0}
        if kind=='task_complete':
            summary['completed']+=1
            summary['successes']+=kwargs.get('reward')==1
        if kind=='model_request_complete':
            summary['model_requests']+=1
            summary['completion_tokens']+=kwargs.get('completion_tokens',0)
        summary.update(last_event=row,frozen_tasks=12)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(summary,indent=2))
        tmp.replace(path)


def docker(*args, timeout=120, check=True, binary=False):
    return subprocess.run(['docker', *args], capture_output=True, text=not binary,
                          timeout=timeout, check=check)


def image_name(iid):
    return 'docker.io/swebench/sweb.eval.x86_64.' + iid.replace('__', '_1776_').lower() + ':latest'


def pull(iid):
    image = image_name(iid)
    target = RUN/'images'/iid
    target.mkdir(parents=True,exist_ok=True)
    if (target/'identity.json').exists():
        return json.loads((target/'identity.json').read_text())
    # Per-instance images are retained until verification completes, then only
    # images pulled by this run may be removed. No global Docker prune.
    assert shutil.disk_usage(ROOT).free > 20_000_000_000, 'Local disk reserve exhausted'
    event('image_pull_start', instance_id=iid)
    with (target/'pull.log').open('w') as log:
        subprocess.run(['docker','pull','--platform','linux/amd64',image],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
    identity = json.loads(docker('image','inspect',image).stdout)[0]
    record = {k:identity[k] for k in ('Id','RepoDigests','Architecture','Os','Size')}
    assert record['Architecture']=='amd64'
    record['image'] = image
    record['immutable_image'] = record['RepoDigests'][0]
    (target/'identity.json').write_text(json.dumps(record,indent=2))
    event('image_pull_complete', instance_id=iid, image_bytes=record['Size'])
    return record


def native_config():
    import yaml
    from minisweagent.config import builtin_config_dir
    source = builtin_config_dir/'benchmarks/swebench_backticks.yaml'
    # Upstream's text-based SWE-bench config, using the Bash fence seen in the
    # model's training trajectories; no new action parser or tool framework.
    text = source.read_text().replace('mswea_bash_command','bash')
    config = yaml.safe_load(text)
    config['agent'].update(step_limit=60,cost_limit=0,wall_time_limit_seconds=3600)
    config['model'].update(action_regex=r'```bash\s*\n(.*?)\n```',cost_tracking='ignore_errors',
        model_name='hosted_vllm/'+MODEL)
    config['environment'].pop('environment_class',None)
    config['environment'].update(interpreter=['bash','-c'],container_timeout='75m',
        run_args=['--rm','--platform','linux/amd64','--network','none','--memory','1400m','--cpus','2',
                  '--label','trajectory-critic=verified-002'],pull_timeout=900)
    config['environment']['env']['BASH_ENV']='/root/.bashrc'
    return config, {'upstream_path':str(source),'upstream_sha256':sha(source),
                    'bash_fence_substitution':True,'effective_config':config}


def make_model(config, directory, endpoint, seed, *, policy_model=MODEL, top_logprobs=0):
    import litellm
    import requests
    from minisweagent.exceptions import FormatError
    from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel

    class RecordedModel(LitellmTextbasedModel):
        def __init__(self):
            super().__init__(**config)
            self.turn = 0

        def query(self, messages, **kwargs):
            prepared = self._prepare_messages_for_api(messages)
            turn_seed = int(hashlib.sha256(f'{seed}:{self.turn}'.encode()).hexdigest()[:8],16)
            self.turn += 1
            payload = {'model':policy_model,'messages':prepared,'max_tokens':4096,
                'temperature':0.7,'top_p':0.8,'top_k':20,'seed':turn_seed,
                'logprobs':True,'top_logprobs':top_logprobs,'return_tokens_as_token_ids':True}
            started = time.time()
            with (directory/'request-intents.jsonl').open('a') as stream:
                stream.write(json.dumps({'epoch':started,'turn':self.turn,'request':payload})+'\n')
            # Stop instead of silently trimming history or shortening context.
            tokenized = requests.post(endpoint+'/tokenize',json={'model':policy_model,'messages':prepared,
                'add_generation_prompt':True},timeout=120)
            tokenized.raise_for_status()
            count = tokenized.json()['count']
            if count+4096>65536:
                write_new(directory/'context-exhausted.json',{'epoch':time.time(),'prompt_tokens':count,'limit':65536,'reserved_generation':4096})
                raise RuntimeError('ContextExhausted: full history plus generation exceeds 65536')
            # Never retry a completed/non-idempotent generation after transport loss.
            response = requests.post(endpoint+'/v1/chat/completions',json=payload,timeout=(15,1200))
            raw = response.json()
            row = {'started_epoch':started,'ended_epoch':time.time(),'seconds':time.time()-started,
                'http_status':response.status_code,'request':payload,'response':raw,
                'prompt_tokens_preflight':count,'prompt_token_ids':tokenized.json().get('tokens'),
                'local_gpu_api_fee_cny':0}
            with (directory/'generations.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')
            event('model_request_complete',directory=str(directory.relative_to(RUN)),
                completion_tokens=raw.get('usage',{}).get('completion_tokens',0),seconds=row['seconds'])
            response.raise_for_status()
            parsed = litellm.ModelResponse(**raw)
            try:
                actions = self._parse_actions(parsed)
            except FormatError as exc:
                exc.messages[0].setdefault('extra',{}).update(response=raw,cost=0)
                raise
            message = parsed.choices[0].message.model_dump()
            message['extra']={'actions':actions,'response':raw,'cost':0,'timestamp':time.time()}
            return message

    return RecordedModel()


def environment(config, directory, image):
    from minisweagent.environments.docker import DockerEnvironment

    class RecordedEnvironment(DockerEnvironment):
        calls = 0

        def execute(self, action, cwd='', *, timeout=None):
            assert self.calls < 60, 'ToolCallLimit'
            self.calls += 1
            started = time.time()
            row = {'call':self.calls,'started_epoch':started,'action':action}
            try:
                result = super().execute(action,cwd,timeout=timeout)
                row['result']=result
                return result
            except Exception as exc:
                row['exception_type']=type(exc).__name__
                row['exception']=str(exc)
                raise
            finally:
                row['ended_epoch']=time.time()
                with (directory/'tools.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
                checkpoint=directory/'checkpoints'/f'{self.calls:03d}'
                checkpoint.mkdir(parents=True,exist_ok=False)
                # Exact changed tracked bytes plus untracked bytes and native
                # trajectory form a boundary against the immutable image.
                patch=docker('exec','-w','/testbed',self.container_id,'git','diff','--binary','HEAD').stdout
                (checkpoint/'worktree.patch').write_text(patch)
                command='git ls-files --others --exclude-standard -z | tar --null -T - -czf -'
                archive=docker('exec','-w','/testbed',self.container_id,'bash','-c',command,binary=True)
                (checkpoint/'untracked.tar.gz').write_bytes(archive.stdout)
                (checkpoint/'boundary.json').write_text(json.dumps({'tool_call':self.calls,
                    'epoch':time.time(),'immutable_image':image,'worktree_patch_sha256':sha(checkpoint/'worktree.patch'),
                    'untracked_archive_sha256':sha(checkpoint/'untracked.tar.gz')}))

        def cleanup(self):
            if getattr(self,'container_id',None):
                docker('rm','-f',self.container_id,check=False)
                self.container_id=None

    return RecordedEnvironment(image=image,**config)


def verify(iid, patch, image, directory):
    """Pristine image, official test script and official SWE-bench grading."""
    import docker as docker_sdk
    from swebench.harness.test_spec.test_spec import make_test_spec
    from swebench.harness.grading import get_eval_report
    rows=json.loads((RUN/'frozen-evaluation-data.json').read_text())
    task=next(x for x in rows if x['instance_id']==iid)
    spec=make_test_spec(task,namespace='swebench')
    spec.arch='x86_64'
    verifier=directory/'verifier'
    verifier.mkdir(exist_ok=False)
    (verifier/'eval.sh').write_text(spec.eval_script)
    (verifier/'patch.diff').write_text(patch)
    cid=docker('run','-d','--rm','--platform','linux/amd64','--network','none','--memory','2g',
        '--label','trajectory-critic=verified-002',image,'sleep','30m').stdout.strip()
    started=time.time()
    try:
        docker('cp',str(verifier/'patch.diff'),cid+':/tmp/model.patch')
        docker('cp',str(verifier/'eval.sh'),cid+':/eval.sh')
        if patch.strip():
            apply=docker('exec','-w','/testbed',cid,'git','apply','--verbose','/tmp/model.patch',check=False)
            (verifier/'apply.log').write_text(apply.stdout+apply.stderr)
            if apply.returncode:
                return {'reward':0,'valid':True,'reason':'patch_application_failed','seconds':time.time()-started}
        # No reference model patch is applied. Test patch is confined to this
        # fresh container, which is never reachable by the actor.
        with (verifier/'test_output.txt').open('w') as log:
            completed=subprocess.run(['docker','exec',cid,'/bin/bash','/eval.sh'],stdout=log,
                stderr=subprocess.STDOUT,timeout=1200)
        pred={'instance_id':iid,'model_name_or_path':MODEL,'model_patch':patch}
        report=get_eval_report(spec,pred,verifier/'test_output.txt',include_tests_status=True)
        (verifier/'report.json').write_text(json.dumps(report,indent=2))
        return {'reward':int(report[iid]['resolved']),'valid':True,'report':report[iid],
                'eval_returncode':completed.returncode,'seconds':time.time()-started}
    except subprocess.TimeoutExpired:
        return {'reward':None,'valid':False,'reason':'verifier_timeout','seconds':time.time()-started}
    finally:
        docker('rm','-f',cid,check=False)


def run_task(task, endpoint):
    from minisweagent.agents.default import DefaultAgent
    if STOP.is_set():
        raise RuntimeError('BatchStoppedBeforeAdmission')
    iid=task['instance_id']
    directory=RUN/'tasks'/iid
    directory.mkdir(parents=True,exist_ok=False)
    started=time.time()
    event('task_start',instance_id=iid)
    env=None
    image=None
    try:
        image=pull(iid)
        config,_=native_config()
        env=environment(config['environment'],directory,image['immutable_image'])
        seed=int(hashlib.sha256(('2026102902:'+iid).encode()).hexdigest()[:8],16)
        model=make_model(config['model'],directory,endpoint,seed)

        class CheckpointAgent(DefaultAgent):
            def save(self,path,*extra):
                data=super().save(path,*extra)
                # Preserve native messages and budget at every tool boundary.
                if env.calls:
                    boundary=directory/'checkpoints'/f'{env.calls:03d}'/'trajectory.json'
                    if not boundary.exists():
                        boundary.write_text(json.dumps(data))
                (directory/f'model-checkpoint-{self.n_calls:03d}.json').write_text(json.dumps(data))
                return data

        agent=CheckpointAgent(model,env,output_path=directory/'trajectory.json',**config['agent'])
        try:
            info=agent.run(task['problem_statement'])
        except Exception as exc:
            info={'exit_status':type(exc).__name__,'error':str(exc)}
            (directory/'exception.txt').write_text(traceback.format_exc())
        # Score terminal tracked+new source patch even on budget/context exit.
        # Existing native final submission remains independently preserved.
        docker('exec','-w','/testbed',env.container_id,'git','add','-N','--','.')
        patch=docker('exec','-w','/testbed',env.container_id,'git','diff','--binary','HEAD').stdout
        (directory/'terminal.patch').write_text(patch)
        (directory/'exit.json').write_text(json.dumps(info,indent=2))
        env.cleanup()
        if info.get('error') and not info['error'].startswith('ContextExhausted:'):
            raise RuntimeError('Actor infrastructure exception; no retry or fabricated failure reward: '+info['exit_status'])
        # One 2GB verifier at a time keeps the existing 8GB Docker VM within
        # capacity while four independent agent workers remain in the pool.
        with VERIFY_LOCK:
            evaluation=verify(iid,patch,image['immutable_image'],directory)
        result={'instance_id':iid,'repo':task['repo'],'exit':info,'tools':env.calls,
            'context_exhausted':(directory/'context-exhausted.json').exists(),
            'started_epoch':started,'ended_epoch':time.time(),'seconds':time.time()-started,
            'terminal_patch_sha256':sha(directory/'terminal.patch'),'evaluation':evaluation}
        write_new(directory/'result.json',result)
        event('task_complete',instance_id=iid,reward=evaluation['reward'],seconds=result['seconds'])
        return result
    except Exception as exc:
        STOP.set()
        (directory/'infrastructure-exception.txt').write_text(traceback.format_exc())
        result={'instance_id':iid,'repo':task['repo'],'evaluation':{'reward':None,'valid':False,
            'reason':type(exc).__name__},'seconds':time.time()-started}
        write_new(directory/'result.json',result)
        event('task_exception',instance_id=iid,error_type=type(exc).__name__)
        raise
    finally:
        if env is not None:
            env.cleanup()
        if image is not None and (directory/'result.json').exists():
            # These exact instance tags were absent at this session's Docker
            # admission and pulled by this run. Keep shared/active layers.
            removed=docker('image','rm',image['image'],check=False)
            (directory/'image-cleanup.json').write_text(json.dumps({'epoch':time.time(),
                'image':image['image'],'returncode':removed.returncode,
                'stdout':removed.stdout,'stderr':removed.stderr}))


def smoke(endpoint):
    """Four native agents in four disposable Verified containers, synthetic task."""
    from minisweagent.agents.default import DefaultAgent
    barrier=threading.Barrier(4,timeout=180)
    tasks=json.loads((RUN/'frozen-agent-data.json').read_text())[:4]

    def worker(index):
        directory=RUN/'smoke'/f'worker-{index}'
        directory.mkdir(parents=True,exist_ok=False)
        image=pull(tasks[index]['instance_id'])
        config,_=native_config()
        config['agent'].update(step_limit=4,wall_time_limit_seconds=180)
        env=environment(config['environment'],directory,image['immutable_image'])
        cid=env.container_id
        try:
            model=make_model(config['model'],directory,endpoint,2026102990+index)
            agent=DefaultAgent(model,env,output_path=directory/'trajectory.json',**config['agent'])
            barrier.wait()
            started=time.time()
            info=agent.run('Infrastructure acceptance only. Do NOT investigate or repair source code. '
                f"First execute `printf 'worker-{index}\\n' > /tmp/tc-worker` in one Bash action. "
                'Then submit an empty patch using `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`. '
                'This is a synthetic acceptance check, not a SWE-bench task.')
            marker=docker('exec',cid,'cat','/tmp/tc-worker').stdout.strip()
            assert marker==f'worker-{index}',marker
            result={'worker':index,'container_id':cid,'started_epoch':started,'ended_epoch':time.time(),
                    'tool_calls':env.calls,'marker':marker,'exit_status':info['exit_status']}
            write_new(directory/'result.json',result)
            return result
        finally:
            env.cleanup()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(worker,range(4)))
    assert len({r['container_id'] for r in results})==4
    assert max(r['started_epoch'] for r in results)<min(r['ended_epoch'] for r in results)
    generations=[]
    for path in (RUN/'smoke').glob('*/generations.jsonl'):
        generations.extend(json.loads(line) for line in path.read_text().splitlines())
    timeline=sorted([(r['started_epoch'],1) for r in generations]+[(r['ended_epoch'],-1) for r in generations])
    active=peak=0
    for _,delta in timeline:
        active+=delta
        peak=max(peak,active)
    assert peak==4, f'Observed inference overlap {peak}, expected four requests'
    ready=json.loads((OUT/'server-ready.json').read_text())
    assert ready['context']==65536 and ready['64k_usage']['total_tokens']==65536
    write_new(OUT/'gpu-acceptance.json',{'epoch':time.time(),'workers':results,
        'independent_sandboxes':4,'observed_overlapping_inference_requests':peak,
        'server':ready,'benchmark_rollouts_in_acceptance':0,'training':False})
    event('gpu_acceptance_passed',workers=4,context=65536)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prefetch','smoke','run'])
    parser.add_argument('--endpoint',default='http://127.0.0.1:18002')
    args=parser.parse_args()
    freeze=json.loads((OUT/'freeze.json').read_text())
    assert sha(RUN/'frozen-agent-data.json')==freeze['agent_data_sha256']
    assert sha(RUN/'frozen-evaluation-data.json')==freeze['evaluation_data_sha256']
    tasks=json.loads((RUN/'frozen-agent-data.json').read_text())
    if args.command=='prefetch':
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(pull,[x['instance_id'] for x in tasks[:4]]))
        event('prefetch_complete')
        return
    if args.command=='smoke':
        smoke(args.endpoint)
        return
    assert (OUT/'gpu-acceptance.json').exists(), 'Actual 64K/four-sandbox acceptance required'
    _,identity=native_config()
    write_new(OUT/'native-agent-config.json',identity)
    results=[]
    failures=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(run_task,t,args.endpoint):t['instance_id'] for t in tasks}
        for future in concurrent.futures.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({'instance_id':futures[future],'type':type(exc).__name__})
                STOP.set()
                for pending in futures:
                    pending.cancel()
    write_new(OUT/'batch-results.json',{'epoch':time.time(),'results':results,'training':False})
    if failures:
        write_new(OUT/'batch-failure.json',{'epoch':time.time(),'failures':failures})
        raise RuntimeError('Batch stopped after infrastructure exception; see compact failure summary')
    event('batch_complete',tasks=len(results))


if __name__=='__main__':
    main()
