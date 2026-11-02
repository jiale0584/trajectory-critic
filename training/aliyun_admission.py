"""No-GPU official verifier and project-one checkpoint/restore admission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from training.aliyun_verified import configure,OUT,RUN,OLD_RUN
from training.aliyun_verified_backend import AliyunBash,independent_verify
from training.verified_calibration import sha,write_new


def admit(iid):
    rows=json.loads((OLD_RUN/'frozen-evaluation-data.json').read_text())
    task=next(t for t in rows if t['instance_id']==iid)
    directory=RUN/'admission'/iid
    directory.mkdir(parents=True,exist_ok=False)
    # Both controls use pristine *independent* sandboxes. Reference/test patches
    # are never uploaded to an actor or to the read-only environment definition.
    baseline=independent_verify(task,'',directory/'baseline')
    positive=independent_verify(task,task['patch'],directory/'positive')
    passed=baseline['valid'] and baseline['reward']==0 and positive['valid'] and positive['reward']==1
    result={'epoch':time.time(),'instance_id':iid,'base_commit':task['base_commit'],
        'baseline':baseline,'positive_control':positive,'passed':passed,
        'model_calls':0,'gpu_started':False,'official_test_patch_isolated':True}
    write_new(directory/'result.json',result)
    print(json.dumps({'task':iid,'admitted':passed,'baseline_reward':baseline['reward'],'positive_reward':positive['reward']}),flush=True)
    return result


def restore_canary(iid):
    task=next(t for t in json.loads((OLD_RUN/'frozen-agent-data.json').read_text()) if t['instance_id']==iid)
    directory=RUN/'checkpoint-canary'
    directory.mkdir(exist_ok=False)
    source=AliyunBash(task,'checkpoint-source',directory/'source')
    restored=None
    try:
        # Real harmless repository edit and real feedback, no synthetic reward
        # or extra Actor generation. Preserve tracked and untracked bytes.
        command="printf '\n# tc-checkpoint-canary\n' >> sympy/combinatorics/permutations.py; printf 'checkpoint-sidecar\\n' > tc-canary.txt"
        feedback=source.execute({'command':command})
        assert feedback['returncode']==0
        state={'messages':[{'role':'system','content':'Synthetic no-model checkpoint admission'},
            {'role':'assistant','content':command},{'role':'user','content':feedback['output']}],
            'info':{'model_stats':{'api_calls':0},'budget':{'tool_calls':1,'max_tool_calls':60}},
            'provenance':{'sandbox_id':source.sandbox_id,'task_id':iid,'base_commit':task['base_commit']}}
        checkpoint=source.snapshot(state,1)
        source_patch=source.export_patch()
        restored=AliyunBash(task,'checkpoint-restore',directory/'restored')
        restored_state=restored.restore(checkpoint)
        restored_patch=restored.export_patch()
        assert source.sandbox_id!=restored.sandbox_id and restored_state==state and restored_patch==source_patch
        result={'epoch':time.time(),'task_id':iid,'passed':True,'source_sandbox':source.sandbox_id,
            'restored_sandbox':restored.sandbox_id,'manifest_sha256':sha(checkpoint/'manifest.json'),
            'agent_state_sha256':sha(checkpoint/'agent_state.json'),'restored_patch_sha256':hashlib.sha256(restored_patch.encode()).hexdigest(),
            'equal_repository_patch_and_new_file_bytes':True,'agent_messages_and_tool_feedback_equal':True,
            'model_calls':0,'gpu_started':False,'native_vm_snapshot_claimed':False}
        write_new(OUT/'checkpoint-restore-admission.json',result)
        print(json.dumps({'checkpoint_restore_passed':True,'model_calls':0}),flush=True)
    finally:
        if restored is not None:restored.cleanup()
        source.cleanup()


def quota_canary():
    """Four simultaneously live independent sandboxes; no extra model calls."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    task=next(t for t in json.loads((OLD_RUN/'frozen-agent-data.json').read_text()) if t['instance_id']=='sympy__sympy-12481')
    barrier=threading.Barrier(4,timeout=120)
    def worker(index):
        env=AliyunBash(task,f'quota-worker-{index}',RUN/'quota-canary'/str(index))
        try:
            barrier.wait()
            result=env.execute({'command':f"printf 'quota-worker-{index}\\n'"})
            assert result['returncode']==0 and f'quota-worker-{index}' in result['output']
            return {'worker':index,'sandbox_id':env.sandbox_id,'bash_verified':True}
        finally:env.cleanup()
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(worker,range(4)))
    assert len({r['sandbox_id'] for r in rows})==4
    result={'epoch':time.time(),'passed':True,'simultaneously_live_independent_sandboxes':4,
        'workers':rows,'model_calls':0,'gpu_started':False,
        'account_global_maximum_quota':None,'meaning':'observed minimum available concurrency, not an inferred unlimited quota'}
    write_new(OUT/'sandbox-concurrency-admission.json',result)
    print(json.dumps({'simultaneous_sandboxes_verified':4,'model_calls':0}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['admit','checkpoint','quota'])
    p.add_argument('--task',default='sympy__sympy-12481')
    a=p.parse_args()
    configure()
    os.environ['ARE_SANDBOX_TIMEOUT_SECONDS']='1800'
    if a.command=='admit':admit(a.task)
    elif a.command=='checkpoint':restore_canary(a.task)
    else:quota_canary()
