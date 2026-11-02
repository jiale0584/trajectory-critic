"""Four native mini-SWE workers; task-local infrastructure failures stay local."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import threading
import time
import traceback

from training.aliyun_verified import configure,OUT,RUN,OLD_RUN
from training.aliyun_verified_backend import AliyunBash,independent_verify
from training.verified_calibration import sha,write_new

LOCK=threading.Lock()


def event(kind,**fields):
    row={'epoch':time.time(),'event':kind,**fields}
    with LOCK:
        with (RUN/'progress.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        p=OUT/'progress-summary.json'
        summary=json.loads(p.read_text()) if p.exists() else {'model_requests':0,'completion_tokens':0,'scored':0,'successes':0}
        if kind=='model_request_complete':
            summary['model_requests']+=1;summary['completion_tokens']+=fields.get('completion_tokens',0)
        if kind=='rollout_scored':
            summary['scored']+=1;summary['successes']+=fields['reward']==1
        summary.update(last_event=row,frozen_rollouts=24)
        tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(summary,indent=2));tmp.replace(p)


def worker(entry,endpoint):
    from minisweagent.agents.default import DefaultAgent
    from training import verified_swebench as native
    directory=RUN/'rollouts'/entry['run_id']
    directory.mkdir(parents=True,exist_ok=False)
    env=None;began=time.time()
    admission=RUN/'admission'/entry['instance_id']/'result.json'
    base={'run_id':entry['run_id'],'task_id':entry['instance_id'],'root_seed':entry['root_seed'],
          'cohort':entry['cohort'],'started_epoch':began,'reward':None}
    try:
        if not admission.exists() or not json.loads(admission.read_text())['passed']:
            result={**base,'status':'not_admitted','reason':'official environment equivalence control not passed'}
            write_new(directory/'result.json',result)
            event('rollout_not_admitted',run_id=entry['run_id'])
            return result
        write_new(directory/'admission.json',{**base,'template_admission_sha256':sha(admission),
            'freeze_sha256':sha(OUT/'freeze.json'),'model_request_issued':False})
        config,_=native.native_config()
        env=AliyunBash(entry,entry['run_id'],directory/'sandbox')
        model=native.make_model(config['model'],directory,endpoint,entry['root_seed'])

        class NativeCheckpointAgent(DefaultAgent):
            def snapshot(self,name=None):
                state=self.serialize()
                state['info']['tc_budget']={'model_calls_used':self.n_calls,'tool_calls_used':env.calls,
                    'model_calls_max':60,'tool_calls_max':60,'context_tokens_max':65536,'generation_tokens_max':4096,
                    'wall_seconds_limit':3600,'elapsed_wall_seconds':int(time.time()-self._start_time)}
                state['info']['tc_sampling']={'root_seed':entry['root_seed'],'next_turn':model.turn,
                    'revision':'c87892d046a62415a349a6b3aa244bb630fb7417'}
                return env.snapshot(state,self.n_calls,name)

            def query(self):
                if self.n_calls<60:
                    self.snapshot()
                return super().query()

        agent=NativeCheckpointAgent(model,env,output_path=directory/'trajectory.json',**config['agent'])
        actor_error=None
        try:info=agent.run(entry['problem_statement'])
        except Exception as exc:
            actor_error=exc
            info={'exit_status':type(exc).__name__,'error':str(exc)}
            (directory/'actor-exception.txt').write_text(traceback.format_exc())
        # Persist the terminal messages even if exporting remote state fails.
        agent.save(directory/'trajectory.json')
        (directory/'exit.json').write_text(json.dumps(info,indent=2))
        agent.snapshot('terminal')
        patch=env.export_patch()
        (directory/'terminal.patch').write_text(patch)
        env.cleanup()
        if actor_error and not str(actor_error).startswith('ContextExhausted:'):
            raise RuntimeError('Actor infrastructure exception; generation not repeated: '+type(actor_error).__name__)
        full_task=next(t for t in json.loads((OLD_RUN/'frozen-evaluation-data.json').read_text()) if t['instance_id']==entry['instance_id'])
        evaluation=independent_verify(full_task,patch,directory/'verifier')
        result={**base,'status':'scored' if evaluation['valid'] else 'verifier_infrastructure_failure',
            'reward':evaluation['reward'],'evaluation':evaluation,'exit':info,'tool_calls':env.calls,
            'model_calls':agent.n_calls,'ended_epoch':time.time(),'seconds':time.time()-began,
            'terminal_patch_sha256':sha(directory/'terminal.patch'),
            'context_exhausted':(directory/'context-exhausted.json').exists()}
        write_new(directory/'result.json',result)
        event('rollout_scored' if result['reward'] is not None else 'rollout_unscored',
            run_id=entry['run_id'],reward=result['reward'])
        return result
    except Exception as exc:
        (directory/'infrastructure-exception.txt').write_text(traceback.format_exc())
        result={**base,'status':'infrastructure_failure','error_type':type(exc).__name__,
            'error':str(exc)[:1500],'ended_epoch':time.time(),'seconds':time.time()-began}
        if not (directory/'result.json').exists():write_new(directory/'result.json',result)
        event('rollout_infrastructure_failure',run_id=entry['run_id'],error_type=type(exc).__name__)
        return result
    finally:
        if env is not None:env.cleanup()


def run(endpoint):
    from training import verified_swebench as native
    # Reuse the already verified native text model, sampling and token recorder.
    # Redirect only evidence destinations/event sink in this new process.
    native.RUN=RUN;native.OUT=OUT;native.event=event
    entries=json.loads((RUN/'frozen-rollouts.json').read_text())
    frozen=json.loads((OUT/'freeze.json').read_text())
    assert sha(RUN/'frozen-rollouts.json')==frozen['rollouts_sha256']
    assert json.loads((OUT/'checkpoint-restore-admission.json').read_text())['passed']
    results=[]
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures={executor.submit(worker,e,endpoint):e['run_id'] for e in entries}
        for future in as_completed(futures):
            # Individual failures are already durable and never cancel healthy
            # futures or replace frozen tasks/seeds.
            results.append(future.result())
    write_new(OUT/'batch-results.json',{'epoch':time.time(),'results':results,'training_steps':0})
    event('batch_finished',scored=sum(x['reward'] is not None for x in results))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint',default='http://127.0.0.1:18003')
    args=parser.parse_args()
    configure()
    run(args.endpoint)
