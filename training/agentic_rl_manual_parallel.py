"""Manual two-GPU ownership, adopting the live Base only at its completed boundary.

All rollouts, updates and evaluation use the original RL004 functions. The
primary never waits for secondary staging and never executes arm B.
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
import traceback

from training.agentic_rl import ROOT,RUN,OUT,load,event
from training.verified_calibration import sha,write_new


def join_results():
    from training import agentic_rl_session as session
    with (RUN/'parallel-finalize.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not all((OUT/name).exists() for name in ('formal-A-completion.json','formal-B-completion.json',
            'gpu-export-verification.json','gpu-B-export-verification.json')):return
        a=load(OUT/'formal-A-completion.json');b=load(OUT/'formal-B-completion.json')
        assert a['formal_stages']==b['formal_stages']
        session.durable(OUT/'formal-completion.json',dict(epoch=time.time(),
            policies={**a['policies'],**b['policies']},effective_updates={**a['effective_updates'],**b['effective_updates']},
            formal_stages=a['formal_stages'],mechanism_accepted=True,parallel_gpus=2,
            intended_minimum_formal_rollouts=256,intended_maximum_formal_rollouts=384))
        session.finalize_report()


def adopt_primary_owner():
    previous=load(OUT/'launch.json')
    history=OUT/'history'/('manual-parallel-A-'+str(time.time_ns()));history.mkdir(parents=True)
    (OUT/'launch.json').rename(history/'launch.json')
    names=list(previous['source_sha256'])+['training/agentic_rl_manual_parallel.py','training/agentic_rl_parallel.py','training/agentic_rl_staging.py']
    names=list(dict.fromkeys(names))
    snapshot=RUN/('execution-source-'+str(time.time_ns()));snapshot.mkdir()
    for name in names:
        target=snapshot/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
    write_new(OUT/'launch.json',dict(**{k:v for k,v in previous.items() if k not in ('pid','epoch','source_sha256','source_snapshot','execution_mode','arms')},
        pid=os.getpid(),epoch=time.time(),source_sha256={n:sha(ROOT/n) for n in names},source_snapshot=str(snapshot),
        execution_mode='manual-two-GPU-A-only',arms=['A']))


def run_primary():
    from training import agentic_rl_session as session
    from training.agentic_rl_parallel import stage_observer,extension_gate
    with (RUN/'session.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert session.manual_control() and load(OUT/'mechanism-acceptance.json')['passed']
        assert (OUT/'evaluation-Base.json').exists(),'Never take over an unfinished Base evaluation'
        adopt_primary_owner();session.wait_preparation()
        os.environ['TC_SSH_CONTROL_PATH']=str(Path.home()/'.ssh/tc-rl004-%C')
        def monitor():
            from training.agentic_rl_report import snapshot
            while True:
                try:
                    value=snapshot();value['execution_mode']='manual-two-independent-GPUs'
                    value['resource_status']={arm:load(directory/'session-status.json') for arm,directory in
                        [('A',OUT),('B',OUT/'gpu-B')] if (directory/'session-status.json').exists()}
                    temp=OUT/'live-status.tmp';temp.write_text(json.dumps(value,indent=2));temp.replace(OUT/'live-status.json')
                except Exception:pass
                threading.Event().wait(30)
        threading.Thread(target=monitor,daemon=True).start()
        guard=tunnel=None
        try:
            guard,tunnel,common=session.open_gpu()
            # Base is complete. Release only its inference engine, not the GPU.
            session.stop_inference()
            if not (OUT/'formal-A-completion.json').exists():
                session.experiment(common,phase='formal',arms=('A',),
                    stage_observer=stage_observer('A'),extension_gate=extension_gate)
            session.export_gpu()
        except BaseException:
            (RUN/'parallel-A-exception.txt').write_text(traceback.format_exc())
            session.status('parallel_A_blocked',exception_path=str(RUN/'parallel-A-exception.txt'))
            raise
        finally:
            try:
                if session.MANUAL_ACTIVE.is_set():session.stop_inference()
            finally:
                session.stop_gpu()
                if tunnel is not None:tunnel.terminate()
        join_results()


def handoff_after_base():
    with (RUN/'parallel-handoff.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        original=load(OUT/'launch.json');pid=original['pid']
        assert 'A' not in original.get('arms',[]),'A-only owner already adopted'
        event('parallel_handoff_waiting_completed_Base',owner_pid=pid,primary_arm='A',secondary_arm='B',
            primary_waits_for_secondary=False)
        def base_complete():
            try:return bool(load(OUT/'evaluation-Base.json')['rows'])
            except (FileNotFoundError,json.JSONDecodeError,KeyError):return False
        # write_new creates the pathname before json.dump finishes. Existence
        # alone is not a safe handoff boundary; require a complete JSON receipt.
        while not base_complete():
            command=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout
            assert 'training.agentic_rl_session' in command,'Original Base owner exited; retain all incomplete data for review'
            threading.Event().wait(.1)
        # The evaluation file is written only after all collect workers and their
        # cleanup have returned. Never signal the live owner before this boundary.
        os.kill(pid,signal.SIGSTOP)
        try:
            assert not list((RUN/'rollouts').glob('[AB]-*/admission.json')),'Formal rollout already admitted; refuse interrupting it'
            base=load(OUT/'evaluation-Base.json')
            evidence={str(p.relative_to(ROOT)):sha(p) for pattern in ('eval-Base-*/result.json','eval-Base-*/generations.jsonl')
                for p in (RUN/'rollouts').glob(pattern)}
            write_new(OUT/'parallel-base-handoff.json',dict(epoch=time.time(),previous_pid=pid,
                base_summary_sha256=sha(OUT/'evaluation-Base.json'),base_rows=len(base['rows']),
                retained_files_sha256=evidence,Base_recollected=False,primary_arm='A',secondary_arm='B'))
            os.kill(pid,signal.SIGTERM)
        finally:
            os.kill(pid,signal.SIGCONT)
        for _ in range(100):
            if not subprocess.run(['ps','-p',str(pid)],capture_output=True).returncode:threading.Event().wait(.1)
            else:break
        run_primary()


def launch_handoff():
    with (RUN/'parallel-handoff-launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=OUT/'parallel-handoff-owner.json'
        if path.exists():
            pid=load(path)['pid'];command=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout
            assert 'training.agentic_rl_manual_parallel' not in command,'Handoff/A owner already alive'
            path.rename(path.with_name('parallel-handoff-owner-history-'+str(time.time_ns())+'.json'))
        with (RUN/'manual-parallel-A.log').open('a') as log:
            process=subprocess.Popen([sys.executable,'-u','-B','-m','training.agentic_rl_manual_parallel','handoff'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_new(path,dict(epoch=time.time(),pid=process.pid,Base_interrupted=False,primary_arm='A'))
        subprocess.Popen(['caffeinate','-i','-w',str(process.pid)],stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=process.pid,status='Waiting for completed Base; primary A-only, no secondary readiness gate')))


def launch_secondary():
    with (RUN/'parallel-B-launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=OUT/'manual-parallel-B-owner.json'
        if path.exists():
            pid=load(path)['pid'];command=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout
            assert 'training.agentic_rl_manual_parallel' not in command,'B owner already alive'
            path.rename(path.with_name('manual-parallel-B-owner-history-'+str(time.time_ns())+'.json'))
        with (RUN/'manual-parallel-B.log').open('a') as log:
            process=subprocess.Popen([sys.executable,'-u','-B','-m','training.agentic_rl_manual_parallel','B'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_new(path,dict(epoch=time.time(),pid=process.pid,instance_id=load(OUT/'second-gpu.json')['instance_id'],arm='B'))
        subprocess.Popen(['caffeinate','-i','-w',str(process.pid)],stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=process.pid,status='B-only owner: independent bootstrap then frozen formal training')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['launch-handoff','launch-B','handoff','A','B','B-ssh'])
    parser.add_argument('--ssh-command')
    args=parser.parse_args()
    if args.command=='launch-handoff':launch_handoff()
    elif args.command=='launch-B':launch_secondary()
    elif args.command=='handoff':handoff_after_base()
    elif args.command=='A':run_primary()
    elif args.command=='B-ssh':
        from training.agentic_rl_parallel import configure_secondary_platform
        from training import verified_platform as platform
        configure_secondary_platform();platform.install_manual_ssh(args.ssh_command)
        print(json.dumps(dict(instance_id=platform.TARGET,status='B SSH endpoint registered; pending real verification')))
    else:
        from training.agentic_rl_parallel import run_arm_b
        run_arm_b(manual=True)
