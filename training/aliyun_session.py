"""Finite unattended continuation after real Alibaba canary/environment admission.

GPU start is strictly after preparation. This controller can start the existing
target once, never restarts it, and closes resources even after task exceptions.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request

from training.aliyun_verified import ROOT,P1,OUT,RUN,OLD,EXPERIMENT
from training.verified_platform import api,records,remote,ssh_args,TARGET,sanitized
from training.verified_calibration import sha,write_new

PY=str(ROOT/'.venv-verified/bin/python')


def status(phase,**fields):
    row={'epoch':time.time(),'phase':phase,**fields}
    path=OUT/'session-status.json';tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,indent=2));tmp.replace(path)
    with (RUN/'session-events.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')


def wait_preparation():
    # Long preparation is an ordinary background program, with no GPU billing.
    deadline=time.monotonic()+4*3600
    while time.monotonic()<deadline:
        canary=OUT/'canary-result.json'
        if canary.exists() and not json.loads(canary.read_text())['passed']:
            raise RuntimeError('Real Verified canary failed; GPU remains off')
        if (OUT/'template-admission-results.json').exists():
            assert canary.exists() and json.loads(canary.read_text())['passed']
            assert json.loads((OUT/'checkpoint-restore-admission.json').read_text())['passed']
            entries=json.loads((RUN/'frozen-rollouts.json').read_text())
            admitted=[]
            for entry in entries:
                p=RUN/'admission'/entry['instance_id']/'result.json'
                if p.exists() and json.loads(p.read_text())['passed']:admitted.append(entry['run_id'])
            assert admitted,'No equivalent admitted environment; GPU remains off'
            write_new(OUT/'execution-admission.json',{'epoch':time.time(),'admitted_run_ids':admitted,
                'frozen_total':24,'unavailable_tasks_remain_unscored':True,'no_task_or_seed_replacement':True})
            return
        threading.Event().wait(20)
    raise TimeoutError('Finite preparation deadline; GPU remains off')


def stop_guard(deadline):
    threading.Event().wait(max(0,deadline-time.time()))
    attempts=[];stopped=False
    for attempt in range(3):
        try:
            if next(x for x in records() if x['UHostId']==TARGET)['State']=='Stopped':
                stopped=True;break
            result=api().client.ucompshare().invoke('StopCompShareInstance',
                {'Region':'cn-sh2','Zone':'cn-sh2-03','UHostId':TARGET})
            attempts.append({'attempt':attempt+1,'RetCode':result.get('RetCode')})
            threading.Event().wait(5)
        except Exception as exc:attempts.append({'attempt':attempt+1,'error_type':type(exc).__name__})
    if not stopped:
        try:stopped=next(x for x in records() if x['UHostId']==TARGET)['State']=='Stopped'
        except Exception:pass
    write_new(OUT/'emergency-stop-request.json',{'epoch':time.time(),'attempts':attempts,'stopped_confirmed':stopped,
        'action':'stop_only','automatic_restart':False})
    if not stopped:subprocess.run(['osascript','-e','display notification "GPU stop could not be confirmed; check gpu-instance-38e4d58d now." with title "Trajectory Critic exception"'],capture_output=True)


def start_service():
    subprocess.run([PY,'-B','-m','training.aliyun_admission','quota'],check=True,timeout=300)
    helper=Path.home()/'gpu-autostart/gpu_watch.py'
    subprocess.run([sys.executable,str(helper),'stop'],check=True,capture_output=True)
    auto=subprocess.check_output([sys.executable,str(helper),'status'],text=True)
    assert 'launchd：未加载' in auto and '后台进程：未运行' in auto
    write_new(OUT/'autostart-disabled.json',{'epoch':time.time(),'launchd_loaded':False,'monitor_running':False})
    a=api()
    quote=a.client.ucompshare().invoke('GetCompShareInstanceUserPrice',{'Region':'cn-sh2','Zone':'cn-sh2-03',
        'ChargeType':'Postpay','Cpu':'20','Memory':'92160','Gpu':'1','GpuType':'4090_48G',
        'CompShareImageId':'compshareImage-1t1vuerl80np','Disks':[{'IsBoot':True,'Size':50,'Type':'CVolume'}]})
    hourly=quote['PriceDetails'][0]['Instance']
    prior=json.loads((OUT/'budget-admission.json').read_text())['previous_accounted_plus_reserves_cny']
    reserved=prior+hourly*6+21.6+7.2+15
    assert hourly>0 and reserved<=200,'Current quote exceeds cumulative budget; do not start GPU'
    write_new(OUT/'execution-budget-admission.json',{'epoch':time.time(),'gpu_cny_hour':hourly,
        'actor_and_verifier_ttl_reserve_cny':21.6,'preparation_reserve_cny':7.2,
        'registry_and_other_reserve_cny':15,'prior_accounted_plus_reserves_cny':prior,
        'cumulative_reserved_cny':reserved,'limit_cny':200,'gpu_hours_cap':6})
    before=next(x for x in records() if x['UHostId']==TARGET)
    assert before['State']=='Stopped','Unexpected running target: do not take over unrelated work'
    started=time.time()
    write_new(OUT/'gpu-start-intent.json',{'epoch':started,'instance_id':TARGET,'before_state':'Stopped',
        'maximum_hours':6,'start_count_max':1,'automatic_restarts_allowed':False})
    # Independent process: survives an exception or loss of the rollout worker.
    guard=subprocess.Popen([sys.executable,'-B','-m','training.aliyun_session','--stop-guard',str(started+6*3600)],
        cwd=ROOT,stdin=subprocess.DEVNULL,stdout=(RUN/'stop-guard.log').open('x'),stderr=subprocess.STDOUT,start_new_session=True)
    write_new(OUT/'stop-guard-launch.json',{'pid':guard.pid,'deadline':started+6*3600,'stop_only':True})
    subprocess.Popen(['caffeinate','-i','-w',str(guard.pid)],stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    result=api().invoke('StartCompShareInstance',{'Region':'cn-sh2','Zone':'cn-sh2-03','UHostId':TARGET})
    assert result.get('RetCode')==0
    write_new(OUT/'gpu-start.json',{'epoch':started,'instance_id':TARGET,'RetCode':0,'maximum_hours':6,
        'start_count':1,'automatic_restarts_allowed':False})
    deadline=time.monotonic()+180
    while time.monotonic()<deadline:
        try:
            remote(TARGET,'print("SSH_READY")',timeout=30,read_only=True)
            break
        except Exception:threading.Event().wait(5)
    else:raise TimeoutError('Finite original-instance boot deadline')
    return launch_inference_service(started)


def launch_inference_service(started):
    """Launch inference on an already reachable GPU; performs no instance Start."""
    manifest=json.loads((OLD/'migration-verification.json').read_text())['files']
    code='''import hashlib,json,os,subprocess,threading,time,urllib.request
from pathlib import Path
r=Path('/workspace/mini-coder-verified-aliyun-003');r.mkdir(exist_ok=False);o=r/'evidence';o.mkdir()
model=Path('/workspace/models/mini-coder-4b-c87892d')
for name,expected in MANIFEST.items():
 with (model/name).open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
 assert digest==expected['sha256'] and (model/name).stat().st_size==expected['bytes'],name
(o/'model-reverification.json').write_text(json.dumps({'files':MANIFEST,'all_sha256_equal':True,'revision':'c87892d046a62415a349a6b3aa244bb630fb7417'}))
cmd=json.loads(Path('/workspace/mini-coder-verified-002/evidence/vllm-0-launch.json').read_text())['command']
cmd[cmd.index('--port')+1]='8003'
assert cmd[cmd.index('--max-model-len')+1]=='65536' and cmd[cmd.index('--dtype')+1]=='bfloat16'
(r/'serve.py').write_text(SOURCE)
p=subprocess.Popen(['/workspace/verified-vllm-venv/bin/python','-u',str(r/'serve.py')],env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','VLLM_NO_USAGE_STATS':'1'},stdin=subprocess.DEVNULL,stdout=(o/'controller.log').open('x'),stderr=subprocess.STDOUT,start_new_session=True)
(o/'launch.json').write_text(json.dumps({'pid':p.pid,'command':cmd}))
(r/'command.json').write_text(json.dumps(cmd))
print(json.dumps({'controller_pid':p.pid,'context':65536,'dtype':'bfloat16','model_reverified':True}))
'''
    source='''import importlib.util,json,subprocess,threading,time,urllib.request
from pathlib import Path
r=Path('/workspace/mini-coder-verified-aliyun-003');o=r/'evidence'
spec=importlib.util.spec_from_file_location('old_serve','/workspace/mini-coder-verified-002/serve.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.OUT=o
stop=threading.Event();threading.Thread(target=m.sample,args=(stop,),daemon=True).start()
deadline=time.monotonic()+10
while not (r/'command.json').exists():
 assert time.monotonic()<deadline;stop.wait(.1)
cmd=json.loads((r/'command.json').read_text())
with (o/'vllm.log').open('x') as log:
 server=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 (o/'server-process.json').write_text(json.dumps({'pid':server.pid,'command':cmd}))
 deadline=time.monotonic()+600
 while time.monotonic()<deadline:
  assert server.poll() is None,'vLLM exited'
  try:
   with urllib.request.urlopen('http://127.0.0.1:8003/v1/models',timeout=5) as response:models=json.load(response)
   assert models['data'][0]['max_model_len']==65536
   (o/'server-ready.json').write_text(json.dumps({'epoch':time.time(),'pid':server.pid,'models':models,'context':65536,'dtype':'bfloat16'}))
   break
  except Exception:stop.wait(3)
 else:raise TimeoutError('vLLM finite readiness')
 server.wait();stop.set()
'''
    receipt=remote(TARGET,code.replace('MANIFEST',repr(manifest)).replace('SOURCE',repr(source)),timeout=180)
    write_new(OUT/'gpu-service-launch.json',json.loads(receipt))
    args=ssh_args(TARGET)
    tunnel=subprocess.Popen(args[:1]+['-N','-o','ExitOnForwardFailure=yes','-L','127.0.0.1:18003:127.0.0.1:8003']+args[1:],
        stdin=subprocess.DEVNULL,stdout=(RUN/'ssh-tunnel.log').open('x'),stderr=subprocess.STDOUT,start_new_session=True)
    write_new(OUT/'tunnel-launch.json',{'pid':tunnel.pid,'local_only':True})
    deadline=time.monotonic()+660
    while time.monotonic()<deadline:
        try:
            with urllib.request.urlopen('http://127.0.0.1:18003/v1/models',timeout=5) as response:data=json.load(response)
            assert data['data'][0]['id']=='ricdomolm/mini-coder-4b' and data['data'][0]['max_model_len']==65536
            write_new(OUT/'inference-admission.json',{'epoch':time.time(),'models':data,'context':65536,'dtype':'bfloat16',
                'agent_workers':4,'minimum_acceptance':'existing full 64K generation/4-worker proof plus new real Alibaba scoring/restore controls; no repeated synthetic rollout'})
            return started
        except Exception:threading.Event().wait(5)
    raise TimeoutError('Private inference service unavailable; no restart')


def export_and_stop(stop_after_verified_export=False):
    adopted=(OUT/'gpu-adoption.json').exists()
    gpu_started=(OUT/'gpu-start.json').exists() or adopted
    start_intended=(OUT/'gpu-start-intent.json').exists() or adopted
    try:
        if gpu_started:
            receipt=json.loads(remote(TARGET,'''import hashlib,json,os,signal,tarfile,threading
from pathlib import Path
r=Path('/workspace/mini-coder-verified-aliyun-003');o=r/'evidence';p=o/'server-process.json'
if p.exists():
 pid=json.loads(p.read_text())['pid'];cmd=Path(f'/proc/{pid}/cmdline')
 if cmd.exists() and b'vllm.entrypoints.openai.api_server' in cmd.read_bytes():os.killpg(pid,signal.SIGTERM);threading.Event().wait(5)
files={}
for p in r.rglob('*'):
 if p.is_file() and p.name!='payload-manifest.json':
  with p.open('rb') as f:files[str(p.relative_to(r))]={'sha256':hashlib.file_digest(f,'sha256').hexdigest(),'bytes':p.stat().st_size}
(r/'payload-manifest.json').write_text(json.dumps(files))
a=Path('/workspace/mini-coder-verified-aliyun-003-evidence.tar.gz')
with tarfile.open(a,'x:gz') as t:
 for n in files:t.add(r/n,arcname=n)
 t.add(r/'payload-manifest.json',arcname='payload-manifest.json')
with a.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps({'sha256':digest,'files':files}))
''',timeout=120))
            write_new(OUT/'gpu-export-receipt.json',receipt)
            archive=RUN/'gpu-evidence.tar.gz'
            with archive.open('xb') as stream:
                proc=subprocess.run(ssh_args(TARGET)+['cat /workspace/mini-coder-verified-aliyun-003-evidence.tar.gz'],stdout=stream,stderr=subprocess.PIPE,timeout=180)
            assert proc.returncode==0 and sha(archive)==receipt['sha256']
            seen=set()
            with tarfile.open(archive) as tar:
                for member in tar:
                    assert member.isfile() and not member.name.startswith('/') and '..' not in Path(member.name).parts
                    assert member.name not in seen;seen.add(member.name)
                    if member.name!='payload-manifest.json':
                        assert hashlib.sha256(tar.extractfile(member).read()).hexdigest()==receipt['files'][member.name]['sha256']
                assert seen==set(receipt['files'])|{'payload-manifest.json'}
                tar.extractall(RUN/'gpu',filter='data')
            write_new(OUT/'gpu-export-verification.json',{'sha256_equal':True,'members_verified':len(seen),'archive_sha256':receipt['sha256']})
    finally:
        if stop_after_verified_export and gpu_started and not (OUT/'gpu-export-verification.json').exists():
            write_new(OUT/'gpu-retained-for-data-recovery.json',{'epoch':time.time(),
                'reason':'GPU export not verified; retain running instance and original disk',
                'automatic_restart':False})
            raise RuntimeError('GPU retained: export verification required before shutdown')
        # Always stop owned compute; keep the persistent disk on export failure.
        if start_intended:
            current=next(x for x in records() if x['UHostId']==TARGET)
            if current['State']!='Stopped':
                a=api();r=a.client.ucompshare().invoke('StopCompShareInstance',{'Region':'cn-sh2','Zone':'cn-sh2-03','UHostId':TARGET})
                assert r.get('RetCode')==0
        deadline=time.monotonic()+180
        while time.monotonic()<deadline:
            observed=records();target=next(x for x in observed if x['UHostId']==TARGET)
            if target['State']=='Stopped':break
            threading.Event().wait(5)
        else:raise RuntimeError('Stopped not confirmed')
        write_new(OUT/'shutdown-confirmation.json',{'epoch':time.time(),'instances':[sanitized(x) for x in observed],
            'owned_gpu_started':(OUT/'gpu-start.json').exists(),'owned_gpu_start_intended':start_intended,
            'gpu_adopted_from_user':adopted,
            'ambiguous_start_response':start_intended and not gpu_started,'automatic_restart':False})
        for name in ('tunnel-launch.json','stop-guard-launch.json'):
            p=OUT/name
            if p.exists():
                try:os.kill(json.loads(p.read_text())['pid'],signal.SIGTERM)
                except ProcessLookupError:pass


def main():
    os.chdir(ROOT);error=None
    from training.aliyun_report import source_snapshot,report,package
    source_snapshot()
    try:
        status('preparing_sandboxes_gpu_off')
        wait_preparation()
        status('starting_existing_gpu_once')
        started=start_service()
        status('collecting_frozen_rollouts',gpu_started=True)
        with (RUN/'rollouts.log').open('x') as log:
            proc=subprocess.Popen([PY,'-u','-B','-m','training.aliyun_rollouts'],stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:assert proc.wait(timeout=max(1,started+6*3600-time.time()-600))==0
            except BaseException:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=30)
                raise
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc)
        (RUN/'session-exception.txt').write_text(traceback.format_exc())
        status('exception',error=error)
        preparer=OUT/'preparation-launch.json'
        if preparer.exists():
            pid=json.loads(preparer.read_text())['pid']
            command=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout
            if 'training.aliyun_canary' in command:
                try:os.killpg(pid,signal.SIGTERM)
                except ProcessLookupError:pass
    finally:
        from training.aliyun_verified import configure
        configure()
        from adaptive_rollout.sandbox_lifecycle import cleanup_alibaba_sandboxes
        for attempt in range(3):
            cleanup=cleanup_alibaba_sandboxes(EXPERIMENT,dict(os.environ))
            if cleanup.get('remaining')==0:break
            if attempt<2:threading.Event().wait(5)
        if cleanup.get('remaining')!=0:
            error=(error+'; ' if error else '')+'Sandbox cleanup not confirmed'
        write_new(OUT/'sandbox-cleanup.json',{'epoch':time.time(),**cleanup})
        try:export_and_stop()
        except Exception as exc:
            error=(error+'; ' if error else '')+'closeout: '+type(exc).__name__
            (RUN/'closeout-exception.txt').write_text(traceback.format_exc())
    subprocess.run([PY,'-B','-m','training.aliyun_credit_diagnostics','analyze'],check=True)
    write_new(OUT/'session-result.json',{'epoch':time.time(),'error':error,'gpu_start_count':int((OUT/'gpu-start.json').exists()),
        'training_steps':0,'sandbox_cleanup':cleanup})
    report()
    package()
    status('closed_with_exception' if error else 'collection_finished',error=error)
    subprocess.run(['osascript','-e','on run argv\ndisplay notification (item 1 of argv) with title "Trajectory Critic"\nend run',
        '采集与关机已收尾，请查看 003 报告。' if not error else '003 出现异常并已执行收尾，请查看报告。'],capture_output=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stop-guard',type=float)
    args=parser.parse_args()
    if args.stop_guard:stop_guard(args.stop_guard)
    else:main()
