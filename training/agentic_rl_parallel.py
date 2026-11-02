"""Optional two-resource adapter around the unchanged RL004 training functions.

No new rollout queue/trainer: each process runs the existing experiment with one
arm, one GPU lock, one inference port and the same frozen common checkpoint.
Activation is deferred until mechanism acceptance and staging; serial has priority.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from training.agentic_rl import ROOT,RUN,OUT,load,configure_shared,event
from training.verified_calibration import write_new,sha
from training.verified_platform import api,records,TARGET

PRIMARY=TARGET


def copy_result(path):
    from training.agentic_rl_session import durable
    if path.exists():durable(OUT/path.name,load(path))


def configure_secondary_platform():
    from training import verified_platform as platform
    iid=load(OUT/'second-gpu.json')['instance_id']
    assert iid!=PRIMARY and load(OUT/'second-gpu.json')['role']=='B'
    directory=OUT/'gpu-B';directory.mkdir(exist_ok=True)
    resource=directory/'resource-control.json'
    if not resource.exists():write_new(resource,dict(mode='manual',instance_id=iid,shutdown_owner='user_console',automatic_start=False,automatic_stop=False))
    platform.TARGET=iid;platform.RESOURCE_CONTROL=resource;platform.MANUAL_SSH=RUN/'manual-ssh-B.json'
    return platform


def configure_secondary(*,manual=False):
    from training import agentic_rl_session as session
    owned=load(OUT/'second-gpu.json');iid=owned['instance_id']
    assert iid!=PRIMARY and owned['role']=='B'
    directory=OUT/'gpu-B';directory.mkdir(exist_ok=True)
    for name in ('protocol.json','mechanism-acceptance.json'):
        session.durable(directory/name,load(OUT/name))
    # Resource metadata is separate; scientific B-* artifacts retain original IDs.
    session.TARGET=iid;session.OUT=directory;session.ENDPOINT='http://127.0.0.1:18005'
    if manual:
        platform=configure_secondary_platform()
        session.RESOURCE_CONTROL=platform.RESOURCE_CONTROL;session.MANUAL_SSH=platform.MANUAL_SSH
    def acquire_b_once():
        from training.verified_platform import sanitized
        record=next(r for r in records() if r['UHostId']==iid)
        assert record['GPU']==1 and record['GpuType']=='4090_48G' and record['Memory']==92160
        if record['State']=='Stopped':
            api().invoke('StartCompShareInstance',{k:record[k] for k in ('Region','Zone','UHostId')})
        deadline=time.monotonic()+300
        while time.monotonic()<deadline:
            record=next(r for r in records() if r['UHostId']==iid)
            if record['State']=='Running':
                write_new(directory/('gpu-takeover-'+str(time.time_ns())+'.json'),dict(epoch=time.time(),instance=sanitized(record)))
                return record
            threading.Event().wait(5)
        raise RuntimeError('B unavailable after one Start; preserve single-GPU fallback rather than wait repeatedly')
    if not manual:session.acquire=acquire_b_once
    def arm_b_lease():
        payload=dict(Action='StopCompShareInstance',UHostId=iid,Region=owned['Region'],Zone=owned['Zone'])
        payload['Signature']=api().client.ucompshare().credential.verify_ac(payload)
        script=(ROOT/'training/agentic_rl_lease.py').read_text().replace(PRIMARY,iid)
        code='''import json,os,subprocess,sys,time
from pathlib import Path
r=Path(ROOT);r.mkdir(exist_ok=True);(r/'.stop-capability.json').write_text(CAP);os.chmod(r/'.stop-capability.json',0o600)
(r/'controller-lease.json').write_text(json.dumps({'deadline':time.time()+600,'disabled':False}));(r/'secondary-lease.py').write_text(SCRIPT)
p=r/'secondary-lease-pid.json';old=json.loads(p.read_text()) if p.exists() else {};pid=old.get('pid');cmd=Path('/proc/'+str(pid)+'/cmdline')
if not cmd.exists() or b'secondary-lease.py' not in cmd.read_bytes():
 log=(r/'secondary-lease.log').open('a');proc=subprocess.Popen([sys.executable,str(r/'secondary-lease.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);p.write_text(json.dumps({'pid':proc.pid,'instance_id':IID,'stop_only':True}))
print('SECONDARY_STOP_ONLY_LEASE_READY')
'''.replace('ROOT',repr(session.REMOTE)).replace('CAP',repr(json.dumps(payload))).replace('SCRIPT',repr(script)).replace('IID',repr(iid))
        assert 'SECONDARY_STOP_ONLY_LEASE_READY' in session.remote(iid,code,timeout=60,idempotent=True)
        session.LEASE_ACTIVE.set()
    if not manual:session.arm_lease=arm_b_lease
    write_new(directory/('owner-'+str(time.time_ns())+'.json'),dict(pid=os.getpid(),instance_id=iid,arm='B'))
    # ensure_tunnel uses this process's owner record, not the primary's PID.
    launch=directory/'launch.json'
    if launch.exists():launch.rename(directory/('launch-history-'+str(time.time_ns())+'.json'))
    write_new(launch,dict(pid=os.getpid(),instance_id=iid,arm='B',epoch=time.time()))
    original_train=session.train;original_evaluate=session.evaluate
    def train(*args,**kwargs):
        result=original_train(*args,**kwargs)
        for path in directory.glob('B-*-*.json'):
            if path.name.endswith(('-update.json','-identity.json')):copy_result(path)
        return result
    def evaluate(*args,**kwargs):
        result=original_evaluate(*args,**kwargs)
        for path in directory.glob('evaluation-B-*.json'):copy_result(path)
        return result
    session.train=train;session.evaluate=evaluate
    return session


def stage_observer(arm):
    def observer(stage,effective,policies):
        from training.agentic_rl_session import durable
        durable(OUT/f'parallel-{arm}-stage-{stage}.json',dict(stage=stage,arm=arm,
            effective_updates=effective[arm],policy=policies[arm]))
    return observer


def extension_gate(stage,effective):
    # Extension decisions use effective-gradient counts only, never test rewards.
    deadline=time.monotonic()+6*3600
    while time.monotonic()<deadline:
        if any((RUN/('parallel-'+arm+'-exception.txt')).exists() for arm in ('A','B')):
            raise RuntimeError('Peer arm paused with an actual exception; stop this GPU rather than idle or change paired budgets')
        paths=[OUT/f'parallel-{arm}-stage-{stage}.json' for arm in ('A','B')]
        if all(p.exists() for p in paths):
            return min(load(p)['effective_updates'] for p in paths)<2
        threading.Event().wait(20)
    raise RuntimeError('Paired extension decision unavailable; no unilateral extra rollout budget')


def run_arm_b(*,manual=False):
    with (RUN/'gpu-B.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'formal-B-completion.json').exists() and (OUT/'gpu-B-export-verification.json').exists():return
        session=configure_secondary(manual=manual)
        stale=RUN/'parallel-B-exception.txt'
        if stale.exists():stale.rename(RUN/('parallel-B-exception-history-'+str(time.time_ns())+'.txt'))
        os.environ['TC_SSH_CONTROL_PATH']=str(Path.home()/'.ssh/tc-rl004-%C')
        threading.Thread(target=session.renew_lease_loop,daemon=True).start()
        guard=tunnel=None
        try:
            if manual:
                session.acquire()
                from training.agentic_rl_staging import prepare_secondary
                prepare_secondary(session)
            guard,tunnel,common=session.open_gpu()
            assert common['actor_version']==load(OUT/'common-identity.json')['actor_version'],'B must use original common, never mechanism/A weights'
            if not (session.OUT/'formal-B-completion.json').exists():
                session.experiment(common,phase='formal',arms=('B',),
                    stage_observer=stage_observer('B'),extension_gate=extension_gate)
            copy_result(session.OUT/'formal-B-completion.json')
            session.export_gpu(tag='B')
            for name in ('gpu-B-export-receipt.json','gpu-B-export-verification.json'):copy_result(session.OUT/name)
        except BaseException:
            import traceback
            (RUN/'parallel-B-exception.txt').write_text(traceback.format_exc());raise
        finally:
            try:
                if session.LEASE_ACTIVE.is_set() or session.MANUAL_ACTIVE.is_set():session.stop_inference()
            finally:
                session.stop_gpu()
                for path in session.OUT.glob('shutdown-*.json'):copy_result(path)
                if guard is not None:guard.terminate()
                if tunnel is not None:tunnel.terminate()
        if manual:
            from training.agentic_rl_manual_parallel import join_results
            join_results()


def run_pair():
    from training import agentic_rl_session as session
    with (RUN/'session.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert load(OUT/'mechanism-acceptance.json')['passed']
        assert (OUT/'second-gpu-runtime-ready.json').exists()
        previous=load(OUT/'launch.json');history=OUT/'history'/('parallel-owner-'+str(time.time_ns()));history.mkdir(parents=True)
        (OUT/'launch.json').rename(history/'launch.json')
        write_new(OUT/'launch.json',dict(**{k:v for k,v in previous.items() if k not in ('pid','epoch')},
            pid=os.getpid(),epoch=time.time(),execution_mode='two-independent-48GB-GPUs'))
        session.wait_preparation()
        os.environ['TC_SSH_CONTROL_PATH']=str(Path.home()/'.ssh/tc-rl004-%C')
        # Same literal common identity for both arms, before either arm updates.
        ready=load(OUT/'second-gpu-runtime-ready.json')
        assert ready['actor_version']==load(OUT/'common-identity.json')['actor_version']
        stale=RUN/'parallel-A-exception.txt'
        if stale.exists():stale.rename(RUN/('parallel-A-exception-history-'+str(time.time_ns())+'.txt'))
        def monitor():
            from training.agentic_rl_report import snapshot
            while True:
                try:
                    value=snapshot();value['execution_mode']='two-independent-GPUs'
                    value['resource_status']={arm:load(directory/'session-status.json')
                        for arm,directory in [('A',OUT),('B',OUT/'gpu-B')] if (directory/'session-status.json').exists()}
                    temp=OUT/'live-status.tmp';temp.write_text(json.dumps(value,indent=2));temp.replace(OUT/'live-status.json')
                except Exception:pass
                threading.Event().wait(30)
        threading.Thread(target=monitor,daemon=True).start()
        child=None
        if not ((OUT/'formal-B-completion.json').exists() and (OUT/'gpu-B-export-verification.json').exists()):
            child=subprocess.Popen([sys.executable,'-u','-B','-m','training.agentic_rl_parallel','B'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=(RUN/'parallel-B.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
            write_new(OUT/('parallel-B-launch-'+str(time.time_ns())+'.json'),dict(pid=child.pid,instance_id=ready['instance_id']))
        threading.Thread(target=session.renew_lease_loop,daemon=True).start()
        guard=tunnel=None
        fallback=False
        try:
            guard,tunnel,common=session.open_gpu()
            if (OUT/'formal-A-completion.json').exists():
                pass  # Resume export/join only; do not replay A's completed work.
            elif (RUN/'parallel-B-exception.txt').exists() and not list((RUN/'rollouts').glob('B-*')):
                fallback=True
                write_new(OUT/'parallel-single-fallback.json',dict(epoch=time.time(),
                    reason='Secondary startup unavailable before any B rollout; use original serial A/B on primary',
                    frozen_protocol_unchanged=True))
                session.experiment(common,phase='formal')
            else:
                session.experiment(common,phase='formal',arms=('A',),
                    stage_observer=stage_observer('A'),extension_gate=extension_gate)
            session.export_gpu()
        except BaseException:
            import traceback
            (RUN/'parallel-A-exception.txt').write_text(traceback.format_exc());raise
        finally:
            try:
                if session.LEASE_ACTIVE.is_set():session.stop_inference()
            finally:
                session.stop_gpu()
                if guard is not None:guard.terminate()
                if tunnel is not None:tunnel.terminate()
        # A is stopped while B finishes; no second-card wait billed to A.
        if fallback:
            if child is not None:child.wait(timeout=300)
            session.finalize_report()
            return
        if child is not None:
            code=child.wait()
            assert code==0,'Secondary arm failed; evidence retained, no report fabricated'
        a=load(OUT/'formal-A-completion.json');b=load(OUT/'formal-B-completion.json')
        assert a['formal_stages']==b['formal_stages']
        session.durable(OUT/'formal-completion.json',dict(epoch=time.time(),
            policies={**a['policies'],**b['policies']},effective_updates={**a['effective_updates'],**b['effective_updates']},
            formal_stages=a['formal_stages'],mechanism_accepted=True,parallel_gpus=2,
            intended_minimum_formal_rollouts=256,intended_maximum_formal_rollouts=384))
        session.finalize_report()


def switch_when_ready():
    """Read-only watcher until a natural stopped-GPU mechanism boundary."""
    while True:
        if (OUT/'dual-gpu-runtime-deferred.json').exists() and not (OUT/'second-gpu-runtime-ready.json').exists():
            event('parallel_deferred_for_network_configuration',primary_serial_has_priority=True)
            return
        if list((RUN/'rollouts').glob('A-*')) or (OUT/'formal-completion.json').exists():
            write_new(OUT/'parallel-deferred.json',dict(reason='Serial formal work already started; do not delay or repeat it'))
            return
        if (OUT/'mechanism-acceptance.json').exists() and (OUT/'second-gpu-runtime-ready.json').exists():
            primary=next(r for r in records() if r['UHostId']==PRIMARY)
            if primary['State']=='Stopped':break
        threading.Event().wait(30)
    previous=load(OUT/'launch.json');pid=previous['pid']
    command=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout
    if 'training.agentic_rl_session' in command:
        os.kill(pid,signal.SIGTERM)
        for _ in range(30):
            if not subprocess.run(['ps','-p',str(pid)],capture_output=True).returncode:threading.Event().wait(1)
            else:break
    # Lock acquisition in run_pair is the final single-owner gate.
    write_new(OUT/'parallel-activation.json',dict(epoch=time.time(),primary=PRIMARY,
        secondary=load(OUT/'second-gpu.json')['instance_id'],mechanism_weights_excluded=True,
        protocol_sha256=sha(OUT/'protocol.json'),same_tasks_seeds_and_budgets=True))
    run_pair()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['watch','A+B','B'])
    args=parser.parse_args()
    if args.command=='watch':
        with (RUN/'parallel-watch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            switch_when_ready()
    elif args.command=='B':run_arm_b()
    else:run_pair()
