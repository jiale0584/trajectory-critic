"""Durable preparation -> acquisition -> mechanism -> paired on-policy RL.

Uses only the existing instance. All GPU phases are serialized; each trainer
invocation is a fresh process that restores the previous full checkpoint.
"""
import argparse
import base64
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request

from training.agentic_rl import ROOT, RUN, OUT, CACHE, load, event, configure_shared
from training.verified_calibration import sha, write_new
from training.verified_platform import TARGET, api, records, sanitized, ssh_args, SSHTransportError, manual_control, RESOURCE_CONTROL, MANUAL_SSH, install_manual_ssh, remote as _platform_remote

REMOTE = '/workspace/mini-coder-agentic-rl-004'
PY = '/workspace/verified-vllm-venv/bin/python'
ENDPOINT = 'http://127.0.0.1:18004'
LEASE_ACTIVE=threading.Event()
MANUAL_ACTIVE=threading.Event()


def remote(iid, code, timeout=120, read_only=False, *, idempotent=False):
    """Bounded reconnect for reads and explicitly phase-keyed bootstrap only.

    Generations/non-idempotent actions are never replayed by this wrapper.
    Boot/migration SSH closes must not immediately cancel a healthy GPU job.
    """
    attempts=3 if read_only or idempotent else 1
    for attempt in range(attempts):
        try:return _platform_remote(iid,code,timeout=timeout,read_only=read_only)
        except Exception as exc:
            text=str(exc).lower()
            transport=getattr(exc,'code',None)=='NETWORK' or isinstance(exc,(subprocess.TimeoutExpired,SSHTransportError)) or any(term in text for term in
                ('connection closed','connection reset','connection refused','connection timed out','broken pipe','kex_exchange_identification','network is unreachable'))
            if not transport or attempt+1==attempts:raise
            event('bounded_network_reconnect',instance_id=iid,attempt=attempt+1,
                failure_type='management_api' if getattr(exc,'code',None)=='NETWORK' else 'ssh_transport',
                remote_action_replayed=bool(idempotent),read_only=read_only)
            threading.Event().wait(5*(attempt+1))


def status(phase, **fields):
    value = event('session_progress', phase=phase, **fields)
    target = OUT / 'session-status.json'
    tmp = target.with_suffix('.tmp'); tmp.write_text(json.dumps(value, indent=2)); tmp.replace(target)


def durable(path, value):
    if path.exists():
        from actor.schema import digest
        # JSON object keys are strings on disk. Normalize before sorting/hashing
        # so integer histogram keys retain their exact JSON meaning on resume.
        normalized=json.loads(json.dumps(value,allow_nan=False))
        assert digest(load(path)) == digest(normalized), 'Immutable completed boundary differs: '+str(path)
    else:
        write_new(path,value)


def cloud():
    return next(r for r in records() if r['UHostId'] == TARGET)


def acquire():
    if manual_control():
        status('waiting_manual_gpu_and_ssh',instance_id=TARGET,automatic_start=False,
            automatic_stop=False,ssh_descriptor_file=str(MANUAL_SSH),shutdown_owner='user_console')
        deadline=time.monotonic()+48*3600
        while not MANUAL_SSH.exists():
            if time.monotonic()>deadline:raise TimeoutError('Manual console/SSH handoff deadline expired; no Start submitted')
            threading.Event().wait(5)
        return
    # Reuse the existing resource-shortage/rate-limit/unknown-result policies.
    api()  # imports the established external helper, without creating resources
    from gpu_watch import APIError, error_policy
    statefile = OUT / 'acquisition.json'
    state = load(statefile) if statefile.exists() else {}
    network_failures=0
    while True:
        delay = state.get('next_check_epoch', 0)-time.time()
        if delay > 0:
            status('waiting_gpu_capacity', next_check_epoch=state['next_check_epoch'])
            threading.Event().wait(delay)
        try:
            record = cloud()
            network_failures=0
            assert record['GPU'] == 1 and record['GpuType'] == '4090_48G'
            assert record['CPU'] == 20 and record['Memory'] == 92160
            if record['State'] == 'Running':
                state.update(phase='running_confirmed',next_check_epoch=0)
                statefile.write_text(json.dumps(state,indent=2))
                write_new(OUT / ('gpu-takeover-'+str(time.time_ns())+'.json'), dict(epoch=time.time(), instance=sanitized(record),
                    action='observe_running_after_accepted_Start' if state.get('phase')=='waiting_running' else 'adopt_running_without_Start_or_restart'))
                return record
            state.update(next_check_epoch=time.time()+600, cloud_state=record['State'])
            if record['State'] == 'Stopped':
                if state.get('phase') in ('waiting_running','start_intent'):
                    raise RuntimeError('Prior Start accepted or result unknown; observed Stopped, refuse repeated Start')
                state.update(next_check_epoch=time.time()+900, phase='start_intent')
                statefile.write_text(json.dumps(state, indent=2))
                status('starting_existing_gpu', instance_id=TARGET)
                result = api().invoke('StartCompShareInstance', {k: record[k] for k in ('Region','Zone','UHostId')})
                assert result.get('RetCode', 0) == 0
                state.update(phase='waiting_running', next_check_epoch=time.time()+30)
            elif record['State'] not in ('Starting','Stopping','Install','Rebooting','Migrating'):
                raise RuntimeError('Unknown target cloud state: ' + record['State'])
        except APIError as exc:
            if exc.code=='NETWORK':
                network_failures+=1
                if network_failures>=3:raise
            delay, reason = error_policy(exc)
            if state.get('phase') == 'start_intent' and exc.code == 'NETWORK':
                delay = max(delay, 900)
            state.update(next_check_epoch=time.time()+delay, error_code=exc.code, reason=reason)
        statefile.write_text(json.dumps(state, indent=2))


def send_archive(files, destination=REMOTE):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name); info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    code = 'import sys,tarfile,pathlib; p=pathlib.Path('+repr(destination)+'); p.mkdir(parents=True,exist_ok=True); t=tarfile.open(fileobj=sys.stdin.buffer,mode="r|gz"); t.extractall(p,filter="data")'
    for attempt in range(3):
        result = subprocess.run(ssh_args(TARGET)+['/usr/local/miniconda3/envs/py312/bin/python -B -c '+shlex.quote(code)],
            input=buffer.getvalue(), capture_output=True, timeout=180)
        if not result.returncode:return
        if result.returncode!=255 or attempt==2:
            raise RuntimeError('Code/data transfer failed: ' + result.stderr.decode(errors='replace')[-1000:])
        threading.Event().wait(5*(attempt+1))


def execute(command, label, timeout=7200):
    path = RUN / 'gpu-logs' / (label+'.log'); path.parent.mkdir(exist_ok=True)
    # Detached, phase-keyed runner survives SSH/Mac loss. A resumed coordinator
    # observes the same PID/receipt rather than executing another optimizer step.
    code='''import fcntl,json,os,subprocess,sys
from pathlib import Path
r=Path(ROOT)/'phases';r.mkdir(exist_ok=True);p=r/(LABEL+'.json')
with (r/(LABEL+'.lock')).open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if p.exists() and not (r/(LABEL+'.done.json')).exists():
  old=json.loads(p.read_text());cmd=Path('/proc/'+str(old['pid'])+'/cmdline')
  boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
  if old.get('boot_id')!=boot or not cmd.exists() or b'subprocess.run' not in cmd.read_bytes():
   p.rename(r/(LABEL+'.interrupted-'+str(__import__('time').time_ns())+'.json'))
 if not p.exists():
  source="import json,subprocess,time;from pathlib import Path;r=subprocess.run("+repr(COMMAND)+",shell=True);Path("+repr(str(r/(LABEL+'.done.json')))+").write_text(json.dumps({'returncode':r.returncode,'ended_epoch':time.time()}))"
  log=(r/(LABEL+'.log')).open('a')
  proc=subprocess.Popen([sys.executable,'-u','-c',source],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  p.write_text(json.dumps({'pid':proc.pid,'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip()}))
print(p.read_text())
'''.replace('ROOT',repr(REMOTE)).replace('LABEL',repr(label)).replace('COMMAND',repr(command))
    remote(TARGET,code,timeout=60,idempotent=True)
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        result=json.loads(remote(TARGET,'''import json
from pathlib import Path
r=Path(ROOT)/'phases';p=r/(LABEL+'.done.json');log=r/(LABEL+'.log');text=''
s=json.loads((r/(LABEL+'.json')).read_text());cmd=Path('/proc/'+str(s['pid'])+'/cmdline')
alive=cmd.exists() and b'subprocess.run' in cmd.read_bytes() and s.get('boot_id')==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
if log.exists():
 with log.open('rb') as f:f.seek(max(0,log.stat().st_size-8192));text=f.read().decode(errors='replace')
print(json.dumps({'done':json.loads(p.read_text()) if p.exists() else None,'alive':alive,'log':text}))
'''.replace('ROOT',repr(REMOTE)).replace('LABEL',repr(label)),timeout=45,read_only=True))
        path.write_text(result['log'])
        if result['done']:
            if result['done']['returncode']:raise RuntimeError('GPU phase failed: '+label+'; inspect '+str(path))
            return
        if not result['alive']:raise RuntimeError('Remote phase exited without completion receipt: '+label)
        threading.Event().wait(20)
    raise TimeoutError('Persistent GPU phase deadline: '+label)


def fetch_json(name):
    return json.loads(remote(TARGET, 'from pathlib import Path; print((Path('+repr(REMOTE)+')/'+repr(name)+').read_text())', read_only=True))


def ensure_tunnel():
    """Repair only the SSH subordinate; never create another GPU controller."""
    from urllib.parse import urlparse
    port=urlparse(ENDPOINT).port
    forward=f'127.0.0.1:{port}:127.0.0.1:8004'
    receipt=OUT/'tunnel-process.json'
    if receipt.exists():
        pid=load(receipt)['pid']
        command=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout
        if forward in command and 'ssh ' in command:
            return None
    args=ssh_args(TARGET)
    proc=subprocess.Popen(args[:-1]+['-N','-o','ExitOnForwardFailure=yes','-L',forward,args[-1]],
        stdin=subprocess.DEVNULL,stdout=(RUN/'tunnel.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    value=dict(pid=proc.pid,owner_pid=load(OUT/'launch.json')['pid'],epoch=time.time(),forward=forward)
    temporary=receipt.with_suffix('.tmp');temporary.write_text(json.dumps(value));temporary.replace(receipt)
    return proc


def arm_lease():
    payload=dict(Action='StopCompShareInstance',UHostId=TARGET,Region='cn-sh2',Zone='cn-sh2-03')
    payload['Signature']=api().client.ucompshare().credential.verify_ac(payload)
    # A signed exact Stop request cannot be changed into Start/Describe and
    # carries no private signing key. Never print or archive this capability.
    files={'training/agentic_rl_lease.py':(ROOT/'training/agentic_rl_lease.py').read_bytes(),
        '.stop-capability.json':json.dumps(payload).encode()}
    expected={name:hashlib.sha256(value).hexdigest() for name,value in files.items()}
    matches=json.loads(remote(TARGET,'''import hashlib,json,time
from pathlib import Path
r=Path(ROOT);r.mkdir(exist_ok=True);p=r/'controller-lease.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'deadline':time.time()+600,'disabled':False}));t.replace(p)
print(json.dumps(all((r/n).exists() and hashlib.sha256((r/n).read_bytes()).hexdigest()==d for n,d in EXPECTED.items())))
'''.replace('ROOT',repr(REMOTE)).replace('EXPECTED',repr(expected)),idempotent=True))
    if not matches:send_archive(files)
    result=remote(TARGET,'''import json,os,subprocess,sys,time
from pathlib import Path
r=Path(ROOT);os.chmod(r/'.stop-capability.json',0o600);p=r/'lease-guard.json'
(r/'controller-lease.json').write_text(json.dumps({'deadline':time.time()+600,'disabled':False}))
old=json.loads(p.read_text()) if p.exists() else {};pid=old.get('pid');cmd=Path('/proc/'+str(pid)+'/cmdline')
if not cmd.exists() or b'agentic_rl_lease.py' not in cmd.read_bytes():
 log=(r/'lease-guard.log').open('a')
 proc=subprocess.Popen([sys.executable,'-u',str(r/'training/agentic_rl_lease.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 pid=proc.pid;p.write_text(json.dumps({'pid':pid,'stop_only':True}))
print(json.dumps({'pid':pid,'stop_only':True,'lease_seconds':600,'private_key_transferred':False}))
'''.replace('ROOT',repr(REMOTE)),timeout=60,idempotent=True)
    event('remote_stop_only_lease_armed',**json.loads(result))
    LEASE_ACTIVE.set()


def renew_lease_loop():
    while True:
        if LEASE_ACTIVE.is_set():
            try:
                remote(TARGET,'''import json,time
from pathlib import Path
p=Path(ROOT)/'controller-lease.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'deadline':time.time()+600,'disabled':False}));t.replace(p)
'''.replace('ROOT',repr(REMOTE)),timeout=45)
            except Exception:
                # The REMOTE guard enforces expiry independently of Mac/network.
                pass
        threading.Event().wait(60)


def deploy():
    names = ['actor/'+n+'.py' for n in ('__init__','checkpoint','schema','transport','sampling_policy',
             'model_identity','train_step','cispo','numeric_filter')]
    names += ['training/__init__.py','training/agentic_rl_gpu.py','training/agentic_rl_lease.py']
    files = {name: (ROOT/name).read_bytes() for name in names}
    model = load(ROOT / 'reports/mini-coder-calibration-001/model-manifest.json')
    protocol = load(OUT / 'protocol.json')
    config = {**model, **protocol['optimizer'], **protocol['cispo'], 'seed':2026103104,
        'lora_r':16, 'lora_alpha':32, 'lora_dropout':0., 'target_modules':protocol['lora']['target_modules'],
        'max_context_tokens':65536, 'sampling':{**protocol['sampling'], 'max_new_tokens':4096},
        'logit_chunk_tokens':16, 'bf16_logprob_parity_atol':.1, 'fp32_logprob_parity_atol':.001}
    files['actor-config.json'] = json.dumps(config).encode()
    deployed = dict(files={n:hashlib.sha256(v).hexdigest() for n,v in files.items()})
    matches=json.loads(remote(TARGET,'''import hashlib,json
from pathlib import Path
r=Path(ROOT)
print(json.dumps(all((r/n).exists() and hashlib.sha256((r/n).read_bytes()).hexdigest()==d for n,d in EXPECTED.items())))
'''.replace('ROOT',repr(REMOTE)).replace('EXPECTED',repr(deployed['files'])),read_only=True))
    if not matches:send_archive(files)
    current_manifest=OUT/'deployed-source.json'
    if current_manifest.exists() and load(current_manifest)!=deployed:
        previous=load(current_manifest)
        assert previous['files']['actor-config.json']==deployed['files']['actor-config.json'],'Frozen model/optimizer configuration must not change'
        history=OUT/'history'/('gpu-source-repair-'+str(time.time_ns()));history.mkdir(parents=True)
        current_manifest.rename(history/'deployed-source-before.json')
        write_new(history/'repair.json',dict(epoch=time.time(),
            reason='User-authorized durable network recovery and per-batch trainer ownership; frozen training configuration retained',
            previous=previous,current=deployed,checkpoint_payloads_changed=False))
    durable(OUT / 'deployed-source.json', deployed)
    exists = json.loads(remote(TARGET, 'import json;from pathlib import Path;print(json.dumps((Path('+repr(REMOTE)+')/"common/manifest.json").exists()))',read_only=True))
    if exists:
        identity = fetch_json('common-identity.json')
        durable(OUT / 'common-identity.json',identity)
        return identity
    execute(PY+' -m pip install --no-deps peft==0.17.1 accelerate==1.10.1', 'trainer-dependencies', timeout=600)
    execute('env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH='+REMOTE+' '+PY+' -B -m training.agentic_rl_gpu init', 'common-init')
    identity = fetch_json('common-identity.json')
    durable(OUT / 'common-identity.json', identity)
    return identity


def stop_inference():
    result = remote(TARGET, '''import json,os,signal,time,subprocess
from pathlib import Path
p=Path(ROOT)/'inference-process.json'
if p.exists():
 s=json.loads(p.read_text());cmd=Path('/proc/'+str(s['pid'])+'/cmdline')
 if cmd.exists() and b'vllm.entrypoints.openai.api_server' in cmd.read_bytes():
  os.killpg(s['pid'],signal.SIGTERM)
  for _ in range(60):
   state=Path('/proc/'+str(s['pid'])+'/stat')
   if not state.exists() or state.read_text().split()[2]=='Z':break
   time.sleep(1)
  else:raise RuntimeError('vLLM did not exit')
for _ in range(60):
 r=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
 if not r.stdout.strip():break
 time.sleep(1)
else:raise RuntimeError('CUDA process remains after inference shutdown')
print(json.dumps({'inference_released':True,'epoch':time.time()}))
'''.replace('ROOT',repr(REMOTE)), timeout=150,idempotent=True)
    event('inference_released', **json.loads(result))


def start_inference(identity, checkpoint_path, label):
    label = label+'-'+str(time.time_ns())
    status('loading_inference_policy', label=label, policy=identity['actor_version'])
    result = remote(TARGET, '''import importlib.metadata,json,os,subprocess,time,sys
from pathlib import Path
assert subprocess.check_output([PY,'-c','import importlib.metadata; print(importlib.metadata.version("vllm"))'],text=True).strip()=='0.11.0'
r=Path(ROOT); model='/workspace/models/mini-coder-4b-c87892d'
receipt=r/'inference-process.json'
if receipt.exists():
 old=json.loads(receipt.read_text());c=Path('/proc/'+str(old['pid'])+'/cmdline')
 if c.exists() and b'vllm.entrypoints.openai.api_server' in c.read_bytes():
  assert old['identity']==IDENTITY,'Another policy already owns inference'
  print(json.dumps(old));sys.exit(0)
cmd=[PY,'-m','vllm.entrypoints.openai.api_server','--model',model,'--served-model-name','ricdomolm/mini-coder-4b',
 '--host','127.0.0.1','--port','8004','--dtype','bfloat16','--max-model-len','65536',
 '--max-num-seqs','4','--gpu-memory-utilization','.90','--max-num-batched-tokens','4096',
 '--enable-chunked-prefill','--enable-prefix-caching','--enforce-eager','--generation-config','vllm',
 '--enable-lora','--max-lora-rank','16','--lora-modules',NAME+'='+str(r/CHECKPOINT/'adapters'),
 '--logprobs-mode','processed_logprobs']
log=(r/('inference-'+LABEL+'.log')).open('x')
p=subprocess.Popen(cmd,env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
 'VLLM_NO_USAGE_STATS':'1','VLLM_USE_V1':'1','VLLM_USE_FLASHINFER_SAMPLER':'0'},stdin=subprocess.DEVNULL,
 stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result={'epoch':time.time(),'pid':p.pid,'command':cmd,'identity':IDENTITY}
(r/'inference-process.json').write_text(json.dumps(result));print(json.dumps(result))
'''.replace('ROOT',repr(REMOTE)).replace('PY',repr(PY)).replace('NAME',repr(identity['served_name']))
        .replace('CHECKPOINT',repr(checkpoint_path)).replace('LABEL',repr(label)).replace('IDENTITY',repr(identity)),idempotent=True)
    write_new(RUN / ('inference-'+label+'.json'), json.loads(result))
    deadline = time.monotonic()+900
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(ENDPOINT+'/v1/models', timeout=5) as response:
                models = json.load(response)
            assert identity['served_name'] in {m['id'] for m in models['data']}
            assert models['data'][0]['max_model_len'] == 65536
            write_new(RUN / ('inference-ready-'+label+'.json'), dict(epoch=time.time(), models=models, identity=identity))
            return
        except Exception:
            ensure_tunnel()
            threading.Event().wait(5)
    raise TimeoutError('Inference policy failed to load: '+label)


def entries(tasks, batch, count):
    return [dict(instance_id=iid, batch_id=batch, run_id=f'{batch}-{iid}-s{seed}',
        root_seed=int(hashlib.sha256(f'tc-rl004:{batch}:{iid}:{seed}'.encode()).hexdigest()[:8],16))
        for iid in tasks for seed in range(count)]


def train(entries_, identity, previous, destination, arm, cursor):
    from training.agentic_rl_rollout import export_steps, advantages
    if (OUT/(destination+'-update.json')).exists():
        serving=json.loads(remote(TARGET,'''import json
from pathlib import Path
p=Path(ROOT)/'inference-process.json';s=json.loads(p.read_text()) if p.exists() else {};c=Path('/proc/'+str(s.get('pid'))+'/cmdline')
print(json.dumps(bool(c.exists() and b'vllm.entrypoints.openai.api_server' in c.read_bytes())))
'''.replace('ROOT',repr(REMOTE)),read_only=True))
        if serving:stop_inference()
        result=load(OUT/(destination+'-update.json'))
        next_identity=load(OUT/(destination+'-identity.json'))
        assert result['actor_version_before'] == identity['actor_version']
        return next_identity,result
    steps, excluded = export_steps(entries_, identity)
    if not steps:
        raise RuntimeError('No genuine scored token-aligned episodes available')
    values, diagnostic = advantages(steps, arm)
    step_path=RUN/(destination+'-steps.jsonl')
    if step_path.exists():
        from actor.schema import digest
        assert digest([json.loads(line) for line in step_path.read_text().splitlines()]) == digest(steps), 'Saved token batch content differs'
    else:
        with step_path.open('x') as stream:
            for step in steps:stream.write(json.dumps(step, allow_nan=False)+'\n')
    durable(RUN / (destination+'-advantages.json'), dict(excluded_episodes=excluded, **diagnostic))
    job = dict(input=previous, output=destination, identity=identity, steps=steps,
        advantages=values, served_name='tc-'+destination, cursor=cursor)
    encoded = json.dumps(job, allow_nan=False).encode()
    durable(RUN / (destination+'-job-receipt.json'), dict(sha256=hashlib.sha256(encoded).hexdigest(),
        bytes=len(encoded), episodes=len({s['episode_id'] for s in steps}), decisions=len(steps),
        tokens=sum(len(s['generated_token_ids']) for s in steps)))
    # Public token records and reward only. Verifier task records remain local.
    matches=json.loads(remote(TARGET,'''import hashlib,json
from pathlib import Path
p=Path(ROOT)/'jobs'/NAME
print(json.dumps(p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==EXPECTED))
'''.replace('ROOT',repr(REMOTE)).replace('NAME',repr(destination+'.json')).replace('EXPECTED',repr(hashlib.sha256(encoded).hexdigest())),read_only=True))
    if not matches:send_archive({'jobs/'+destination+'.json':encoded})
    active=json.loads(remote(TARGET,'''import json
from pathlib import Path
r=Path(ROOT);p=r/'phases'/PHASE
s=json.loads(p.read_text()) if p.exists() else {};cmd=Path('/proc/'+str(s.get('pid'))+'/cmdline')
print(json.dumps(bool(cmd.exists() and b'subprocess.run' in cmd.read_bytes() and s.get('boot_id')==Path('/proc/sys/kernel/random/boot_id').read_text().strip())))
'''.replace('ROOT',repr(REMOTE)).replace('PHASE',repr(destination+'-train.json')),read_only=True))
    if not active:stop_inference()
    status('training', arm=arm, checkpoint=destination, episodes=len({s['episode_id'] for s in steps}), decisions=len(steps))
    remote_completed=json.loads(remote(TARGET, 'import json;from pathlib import Path;print(json.dumps((Path('+repr(REMOTE)+')/'+repr(destination)+'/"update-result.json").exists()))',read_only=True))
    if not remote_completed:
        committed=json.loads(remote(TARGET,"import json;from pathlib import Path;r=Path("+repr(REMOTE)+");print(json.dumps((r/"+repr(destination)+"/'manifest.json').exists() and (r/"+repr(destination+'.computed.json')+").exists()))",read_only=True))
        label=destination+('-restore-exact' if committed and not active else '-train')
        execute('env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH='+REMOTE+' '+PY+
            ' -u -B -m training.agentic_rl_gpu train --job '+REMOTE+'/jobs/'+destination+'.json',
            label, timeout=24*3600)
    result = fetch_json(destination+'/update-result.json')
    next_identity = fetch_json(destination+'/identity.json')
    durable(OUT / (destination+'-identity.json'), next_identity)
    durable(OUT / (destination+'-update.json'), result)
    event('training_boundary', arm=arm, checkpoint=destination, status=result['status'],
        optimizer_step=result['optimizer_step'], valid_tokens=result.get('valid_tokens'),
        gradient_l2=result.get('gradient_l2_before_clip'), lora_delta_l2=result.get('parameter_delta_l2'),
        gpu_seconds=result['gpu_seconds'], policy=next_identity['actor_version'])
    return next_identity, result


def evaluate(tasks, identity, label):
    from training.agentic_rl_rollout import collect
    if (OUT/('evaluation-'+label+'.json')).exists():
        assert load(OUT/('evaluation-'+label+'.json'))['identity'] == identity
        return
    # Paired fixed seeds shared across policies/stages; run IDs remain distinct.
    batch = entries(tasks, 'eval-'+label, 1)
    for entry in batch:
        entry['root_seed'] = int(hashlib.sha256(('tc-rl004-eval:'+entry['instance_id']).encode()).hexdigest()[:8],16)
    rows = collect(batch, ENDPOINT, identity)
    valid = [r for r in rows if r['reward'] is not None]
    summary = dict(label=label, identity=identity, frozen_tasks=len(tasks), valid=len(valid),
        successes=sum(r['reward'] == 1 for r in valid), rows=rows)
    summary['pass_at_1_scored'] = summary['successes']/len(valid) if valid else None
    write_new(OUT / ('evaluation-'+label+'.json'), summary)
    event('evaluation_finished', label=label, successes=summary['successes'], valid=len(valid), frozen=len(tasks))


def experiment(common, *, phase='all', arms=('A','B'), stage_observer=None, extension_gate=None):
    from training.agentic_rl_rollout import collect
    protocol = load(OUT / 'protocol.json')
    identity, previous, effective = common, 'common', 0
    mechanism_tasks = ['sympy__sympy-12481','sympy__sympy-23950']
    for iteration in (range(1,9) if phase!='formal' and not (OUT/'mechanism-acceptance.json').exists() else []):
        label = f'M-{iteration}'
        batch = entries(mechanism_tasks, label, 4)
        if not all((RUN/'rollouts'/entry['run_id']/'result.json').exists() for entry in batch):
            start_inference(identity, previous, label)
            collect(batch, ENDPOINT, identity)
        if effective >= 2:
            # This fresh post-update rollout is also the weight-load + real
            # Sandbox + official verifier acceptance, after two real updates.
            rows = [load(RUN / 'rollouts' / e['run_id'] / 'result.json') for e in batch]
            if not any(r['reward'] is not None for r in rows):
                raise RuntimeError('Updated policy has no independently scored Sandbox result')
            stop_inference()
            durable(OUT / 'mechanism-acceptance.json', dict(passed=True, effective_steps=effective,
                updated_policy=identity, post_update_rows=rows, official_scores=True,
                common_initialization_for_formal_arms='common; mechanism weights excluded'))
            break
        destination = label+'-checkpoint'
        identity, result = train(batch, identity, previous, destination, 'A', dict(phase='mechanism', iteration=iteration))
        effective += bool(result['optimizer_step'])
        previous = destination
    if not (OUT/'mechanism-acceptance.json').exists():
        raise RuntimeError('Mechanism acceptance incomplete; formal training prohibited')
    if phase=='mechanism':return
    status('mechanism_accepted_starting_formal_AB', effective_steps=load(OUT/'mechanism-acceptance.json')['effective_steps'], formal_rollouts=256)
    # Both start from the exact same common checkpoint, never from mechanism/A.
    if 'A' in arms and not (OUT/'evaluation-Base.json').exists():
        start_inference(common, 'common', 'Base')
        evaluate(protocol['evaluation_tasks'], common, 'Base')
        stop_inference()
    policies = {arm:dict(identity=common, checkpoint='common') for arm in arms}
    effective = {arm:0 for arm in arms}
    for stage in range(1, 7):
        if stage > 4:
            extend=extension_gate(stage-1,effective) if extension_gate else min(effective.values())<2
            if not extend:break
        tasks = protocol['batches'][(stage-1) % 4]
        # Counterbalanced wall-time order; frozen schedule within each arm equal.
        for arm in (('A','B') if stage % 2 else ('B','A')):
            if arm not in arms:continue
            current = policies[arm]
            label = f'{arm}-{stage}'
            start_inference(current['identity'], current['checkpoint'], label)
            batch = entries(tasks, label, 4)
            # Pair root seeds across arms; policies themselves remain independent.
            for e in batch:
                e['root_seed'] = int(hashlib.sha256(f"tc-rl004-train:{stage}:{e['instance_id']}:{e['run_id'].rsplit('s',1)[1]}".encode()).hexdigest()[:8],16)
            collect(batch, ENDPOINT, current['identity'])
            destination = label+'-checkpoint'
            next_identity, result = train(batch, current['identity'], current['checkpoint'], destination, arm,
                                           dict(phase='formal', stage=stage, arm=arm))
            policies[arm] = dict(identity=next_identity, checkpoint=destination)
            effective[arm] += bool(result['optimizer_step'])
            start_inference(next_identity, destination, label+'-eval')
            evaluate(protocol['evaluation_tasks'], next_identity, label)
            stop_inference()
        if stage_observer:stage_observer(stage,effective,policies)
    assert min(effective.values()) >= 2, 'Formal arms lack multiple effective updates after 384 fresh rollouts'
    marker='formal-completion.json' if len(arms)==2 else 'formal-'+arms[0]+'-completion.json'
    write_new(OUT / marker, dict(epoch=time.time(), policies=policies,
        mechanism_accepted=True, formal_stages=max(int(p['identity']['served_name'].split('-')[2]) for p in policies.values()),
        effective_updates=effective, intended_minimum_formal_rollouts=256, intended_maximum_formal_rollouts=384))


def stop_gpu():
    if manual_control():
        LEASE_ACTIVE.clear()
        value=dict(epoch=time.time(),instance_id=TARGET,shutdown_owner='user_console',
            automatic_stop_submitted=False,ssh_connected=MANUAL_ACTIVE.is_set(),
            action='In CompShare console select '+TARGET+' and Stop; do not delete the instance or disk')
        path=OUT/'manual-shutdown-required.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)
        status('manual_shutdown_required' if MANUAL_ACTIVE.is_set() else 'manual_handoff_blocked',**value)
        try:
            subprocess.run(['osascript','-e','display notification '+json.dumps('RL004 已完成或遇到阻塞。如实例已开机，请在控制台停止 '+TARGET+'；不要删除实例或磁盘。',ensure_ascii=False)+' with title "RL004：需要人工关机"'],
                capture_output=True,timeout=10)
        except (OSError,subprocess.TimeoutExpired):pass
        return
    LEASE_ACTIVE.clear()
    helper = Path.home() / 'gpu-autostart/gpu_watch.py'
    helper_python = Path.home() / 'gpu-autostart/.venv/bin/python'
    subprocess.run([str(helper_python),str(helper),'stop'],check=True,capture_output=True)
    record = cloud()
    if record['State'] != 'Stopped':
        result=api().client.ucompshare().invoke('StopCompShareInstance', {k:record[k] for k in ('Region','Zone','UHostId')})
        assert result.get('RetCode')==0
    deadline = time.monotonic()+300
    while time.monotonic() < deadline:
        record = cloud()
        if record['State'] == 'Stopped':
            write_new(OUT / ('shutdown-'+str(time.time_ns())+'.json'), dict(epoch=time.time(), instance=sanitized(record),
                stop_only=True, restart_disabled=True))
            return
        threading.Event().wait(10)
    raise RuntimeError('Cloud Stopped state not confirmed')


def export_gpu(tag=None):
    from training.verified_calibration import verify_archive
    status('exporting_checkpoints_and_gpu_evidence')
    receipt = json.loads(remote(TARGET, '''import hashlib,json,tarfile
from pathlib import Path
r=Path(ROOT); files={}
a=r.parent/ARCHIVE
if a.exists():
 with tarfile.open(a,'r:gz') as t:files=json.load(t.extractfile('payload-manifest.json'))
else:
 for p in sorted(r.rglob('*')):
  if not p.is_file() or p.is_symlink() or '__pycache__' in p.parts or p.name in ('payload-manifest.json','.stop-capability.json','controller-lease.json','controller-lease.tmp'):continue
  with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
  files[str(p.relative_to(r))]={'sha256':digest,'bytes':p.stat().st_size}
 m=r/'payload-manifest.json';m.write_text(json.dumps(files,indent=2));partial=a.with_suffix('.partial')
 with tarfile.open(partial,'w:gz') as t:
  for name in files:t.add(r/name,arcname=name)
  t.add(m,arcname='payload-manifest.json')
 partial.replace(a)
with a.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps({'files':files,'archive_sha256':digest,'archive_bytes':a.stat().st_size}))
'''.replace('ROOT', repr(REMOTE)).replace('ARCHIVE',repr('mini-coder-agentic-rl-004'+('-'+tag if tag else '')+'-evidence.tar.gz')), timeout=1800))
    prefix='gpu-'+tag if tag else 'gpu'
    durable(OUT / (prefix+'-export-receipt.json'), receipt)
    target = RUN / (prefix+'-evidence.tar.gz')
    if target.exists() and sha(target)==receipt['archive_sha256']:
        verification=verify_archive(target,receipt['files'],'payload-manifest.json',receipt['archive_sha256'])
        durable(OUT/(prefix+'-export-verification.json'),verification)
        return
    if target.exists() and target.stat().st_size>receipt['archive_bytes']:
        history=RUN/'partial-downloads';history.mkdir(exist_ok=True)
        target.rename(history/(str(time.time_ns())+'-'+target.name))
    for attempt in range(3):
        offset=target.stat().st_size if target.exists() else 0
        if offset==receipt['archive_bytes']:break
        code = 'import shutil,sys; f=open('+repr('/workspace/mini-coder-agentic-rl-004'+('-'+tag if tag else '')+'-evidence.tar.gz')+',"rb"); f.seek('+str(offset)+'); shutil.copyfileobj(f,sys.stdout.buffer)'
        try:
            with target.open('ab') as stream:
                result = subprocess.run(ssh_args(TARGET)+['/usr/local/miniconda3/envs/py312/bin/python -c '+shlex.quote(code)],
                    stdout=stream,stderr=subprocess.PIPE,timeout=1800)
            if result.returncode not in (0,255):raise RuntimeError('Evidence export failed: '+result.stderr.decode(errors='replace')[-1000:])
        except subprocess.TimeoutExpired:
            pass  # Already downloaded bytes are immutable and retained.
        if target.stat().st_size==receipt['archive_bytes']:break
        if attempt==2:raise RuntimeError('Evidence transport exhausted; partial archive retained: '+str(target))
        threading.Event().wait(5*(attempt+1))
    verification = verify_archive(target, receipt['files'], 'payload-manifest.json', receipt['archive_sha256'])
    durable(OUT / (prefix+'-export-verification.json'), verification)


def finalize_report():
    from training.agentic_rl_report import report
    if not (OUT/'evidence-sha256.json').exists():report()


def wait_preparation():
    while not (OUT/'preparation-status.json').exists():
        status('waiting_cpu_preparation_after_mechanism',gpu_started=False)
        threading.Event().wait(60)
    # Apply the frozen admission threshold to saved real receipts immediately.
    # Failed frozen environments remain unscored; never rerun broad preparation.
    protocol=load(OUT/'protocol.json');public={t['instance_id']:t for t in load(RUN/'frozen-agent-data.json')}
    admitted={iid for iid in public if (CACHE/'admission'/iid/'result.json').exists() and load(CACHE/'admission'/iid/'result.json')['passed']}
    train_admitted=set(protocol['train_tasks'])&admitted;eval_admitted=set(protocol['evaluation_tasks'])&admitted
    assert len(train_admitted)>=30 and len(eval_admitted)>=8 and len({public[iid]['repo'] for iid in eval_admitted})==4,'Insufficient frozen task admissions'
    durable(OUT/'preparation-admission.json',dict(train_admitted=sorted(train_admitted),evaluation_admitted=sorted(eval_admitted),
        unavailable_frozen_tasks=sorted(set(public)-admitted),failed_tasks_are_not_reward_zero=True))
    legacy=ROOT/'reports/mini-coder-verified-aliyun-003/preparation-progress.json'
    if legacy.exists() and load(legacy).get('epoch',0)>=protocol['created_epoch'] and load(legacy).get('task') in public:
        durable(OUT/'legacy-preparation-progress-captured.json',load(legacy))
        legacy.write_bytes(subprocess.check_output(['git','show','f6bea11:reports/mini-coder-verified-aliyun-003/preparation-progress.json'],cwd=ROOT))


def open_gpu():
    acquire()
    deadline=time.monotonic()+300
    while True:
        try:remote(TARGET,'print("SSH_READY")',timeout=30,read_only=True);break
        except Exception:
            if time.monotonic()>=deadline:raise
            threading.Event().wait(10)
    guard=None
    if manual_control():
        # First operation after verified SSH disables any old stop-only owner.
        receipt=json.loads(remote(TARGET,'''import json,os,signal,time
from pathlib import Path
r=Path(ROOT);r.mkdir(exist_ok=True)
for name,value in [('resource-control.json',{'mode':'manual'}),('controller-lease.json',{'disabled':True,'deadline':0})]:
 p=r/name;t=p.with_suffix('.manual.tmp');t.write_text(json.dumps(value));t.replace(p)
stopped=[]
for name,signature in [('lease-guard.json',b'agentic_rl_lease.py'),('secondary-lease-pid.json',b'secondary-lease.py')]:
 p=r/name;old=json.loads(p.read_text()) if p.exists() else {};pid=old.get('pid');cmd=Path('/proc/'+str(pid)+'/cmdline')
 if cmd.exists() and signature in cmd.read_bytes():
  try:os.kill(pid,signal.SIGTERM);stopped.append(pid)
  except ProcessLookupError:pass
print(json.dumps({'epoch':time.time(),'old_remote_lease_disabled':True,'old_guard_pids':stopped,'shutdown_owner':'user_console'}))
'''.replace('ROOT',repr(REMOTE)),idempotent=True))
        MANUAL_ACTIVE.set()
        write_new(OUT/('manual-ssh-takeover-'+str(time.time_ns())+'.json'),receipt)
        write_new(OUT/('gpu-takeover-'+str(time.time_ns())+'.json'),dict(epoch=time.time(),instance_id=TARGET,observation='SSH verified; manual console ownership'))
        descriptor=load(MANUAL_SSH);descriptor.update(verified=True,verified_epoch=time.time())
        temp=MANUAL_SSH.with_suffix('.tmp');temp.write_text(json.dumps(descriptor));temp.chmod(0o600);temp.replace(MANUAL_SSH)
    else:
        arm_lease()
        guard=subprocess.Popen([sys.executable,'-B','-m','training.agentic_rl_session','--stop-guard',str(time.time()+48*3600)],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=(RUN/'stop-guard.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
        write_new(OUT/('stop-guard-'+str(time.time_ns())+'.json'),dict(pid=guard.pid,stop_only=True,maximum_hours=48,automatic_restart=False))
    tunnel=ensure_tunnel()
    configure_shared()
    return guard,tunnel,deploy()


def run():
    os.environ['TC_SSH_CONTROL_PATH']=str(Path.home()/'.ssh/tc-rl004-%C')
    with (RUN / 'session.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT/'formal-completion.json').exists() and (OUT/'gpu-export-verification.json').exists():
            if not (OUT/'results.json').exists():finalize_report()
            return
        def monitor():
            from training.agentic_rl_report import snapshot
            while True:
                try:
                    current = snapshot()
                    if (OUT/'session-status.json').exists():current['session']=load(OUT/'session-status.json')
                    tmp=OUT/'live-status.tmp';tmp.write_text(json.dumps(current,indent=2));tmp.replace(OUT/'live-status.json')
                except Exception:
                    pass  # Progress reporting cannot mutate or repeat execution.
                threading.Event().wait(30)
        threading.Thread(target=monitor,daemon=True).start()
        if not (OUT / 'execution-addendum.json').exists():
            write_new(OUT / 'execution-addendum.json', dict(epoch=time.time(), before_any_new_policy_rollout=True,
                behavior_logprob_source='vLLM 0.11.0 --logprobs-mode processed_logprobs; actual temperature/top-k/top-p distribution',
                sampler='PyTorch native (VLLM_USE_FLASHINFER_SAMPLER=0)',
                environment_admission=dict(target=44, minimum_train_tasks=30, minimum_evaluation_tasks=8,
                    minimum_evaluation_repositories=4, failed_frozen_tasks_remain_unscored=True,
                    replacement_tasks_allowed=False, all_cpu_preparation_attempts_before_gpu=True),
                conditional_extension=dict(maximum_formal_rollouts=384, maximum_stages=6,
                    trigger='either formal arm has fewer than two effective updates after stage4 or5',
                    extra_tasks='repeat frozen task batches 1 then 2, fresh stage-specific seeds and each arm current policy',
                    arms_extend_together=True),
                planned_incremental_cost_estimate=dict(gpu_hours_range=[12,36],gpu_hourly_cny=3.8,
                    gpu_cny_range=[45.6,136.8],sandbox_cny_range=[15,45],
                    total_cny_range=[60.6,181.8],kind='planning estimate; measured throughput updates required'),
                training_tokens='all generated action tokens with valid numerical alignment; equal allocated per-rollout and per-batch budgets; actual token counts and coverage reported'))
        # Only the two ALREADY admitted mechanism environments gate the early
        # phase. The original preparation process retains its PID and queue.
        for iid in ('sympy__sympy-12481','sympy__sympy-23950'):
            assert load(CACHE/'admission'/iid/'result.json')['passed']
        status('mechanism_ready_parallel_preparation',gpu_started=False)
        launch=load(OUT/'launch.json')
        assert all(sha(ROOT/name)==expected for name,expected in launch['source_sha256'].items()), 'Execution source changed during CPU preparation; preserve freeze and reconcile before GPU Start'
        helper = Path.home() / 'gpu-autostart/gpu_watch.py'
        helper_python = Path.home() / 'gpu-autostart/.venv/bin/python'
        subprocess.run([str(helper_python),str(helper),'stop'],check=True,capture_output=True)
        helper_state = subprocess.check_output([str(helper_python),str(helper),'status'],text=True)
        assert 'launchd：未加载' in helper_state and '后台进程：未运行' in helper_state
        write_new(OUT / ('external-autostart-disabled-'+str(time.time_ns())+'.json'),dict(epoch=time.time(),status=helper_state))
        tunnel = guard = None
        threading.Thread(target=renew_lease_loop,daemon=True).start()
        try:
            if (OUT/'mechanism-acceptance.json').exists():wait_preparation()
            guard,tunnel,common=open_gpu()
            if not (OUT/'formal-completion.json').exists():
                experiment(common,phase='mechanism')
                if not (OUT/'preparation-status.json').exists():
                    stop_inference();stop_gpu();guard.terminate()
                    if tunnel is not None:tunnel.terminate()
                    guard=tunnel=None
                    wait_preparation()
                    guard,tunnel,common=open_gpu()
                else:wait_preparation()
                experiment(common,phase='formal')
            status('formal_training_finished')
            export_gpu()
        except BaseException:
            (RUN / 'session-exception.txt').write_text(traceback.format_exc())
            status('blocked_with_evidence', exception_path=str(RUN/'session-exception.txt'))
            raise
        finally:
            try:
                if LEASE_ACTIVE.is_set() or MANUAL_ACTIVE.is_set():stop_inference()
            finally:
                stop_gpu()
                if guard is not None:guard.terminate()
                if tunnel is not None:tunnel.terminate()
        finalize_report()


def launch(*, resume=False, manual=False):
    if (OUT/'launch.json').exists():
        assert resume,'Session already launched; inspect actual status rather than duplicate it'
        previous=load(OUT/'launch.json')
        command=subprocess.run(['ps','-p',str(previous['pid']),'-o','command='],capture_output=True,text=True).stdout
        assert not any(name in command for name in ('training.agentic_rl_session','training.agentic_rl_manual_parallel','training.agentic_rl_parallel')),'Existing GPU owner still alive; refuse a second owner'
        for path in OUT.glob('stop-guard-*.json'):
            pid=load(path)['pid']
            command=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout
            if 'training.agentic_rl_session --stop-guard' in command:
                os.kill(pid,signal.SIGTERM)
        history=OUT/'history'/('controller-'+str(time.time_ns()));history.mkdir(parents=True)
        (OUT/'launch.json').rename(history/'launch.json')
        write_new(history/'amendment.json',dict(epoch=time.time(),reason='User-authorized mechanism/preparation parallel scheduling and persistent stop-only lease',
            frozen_protocol_sha256=sha(OUT/'protocol.json'),completed_rollouts_repeated=False,preparation_process_replaced=False))
    if manual:
        value=dict(epoch=time.time(),mode='manual',instance_id=TARGET,shutdown_owner='user_console',
            automatic_start=False,automatic_stop=False,secondary_instance_untouched=True)
        temp=RESOURCE_CONTROL.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(RESOURCE_CONTROL)
    source_names=['actor/schema.py','actor/train_step.py','actor/transport.py','actor/sampling_policy.py',
        'actor/cispo.py','actor/checkpoint.py','actor/numeric_filter.py','actor/model_identity.py',
        'training/aliyun_verified_backend.py',
        'training/aliyun_preparation_support.py',
        'training/verified_platform.py',
        'actor/gigpo_scopes.py','training/verified_swebench.py','training/agentic_rl.py',
        'training/agentic_rl_gpu.py','training/agentic_rl_rollout.py','training/agentic_rl_session.py','training/agentic_rl_lease.py',
        'training/agentic_rl_report.py','training/test_agentic_rl.py','docs/AGENTIC_RL_004.zh-CN.md']
    frozen_source={name:sha(ROOT/name) for name in source_names}
    categories=[('ORM/数据访问',['queryset','database','migration','sql ','foreignkey']),
        ('数学/数值语义',['matrix','permutation','integral','symbolic','numeric','expression']),
        ('序列化/解析',['pickle','serialization','serialize','json','parsing','parser','date format']),
        ('绘图/显示',['plot','axes','figure','render','subplot','legend']),
        ('错误处理/验证',['exception','traceback','valueerror','typeerror','validation']),
        ('API/参数行为',['keyword','argument','parameter','api ','deprecated'])]
    annotations={t['instance_id']:next((label for label,keywords in categories
        if any(word in t['problem_statement'].lower() for word in keywords)),'其他行为修复')
        for t in load(RUN/'frozen-agent-data.json')}
    if not (OUT/'task-type-annotations.json').exists():
        write_new(OUT/'task-type-annotations.json',dict(method='Outcome-blind keyword heuristic on public issue description; not curated ground-truth defect types',
            categories=categories,tasks=annotations))
    snapshot=RUN/('execution-source-'+str(time.time_ns()));snapshot.mkdir(exist_ok=False)
    for name in source_names:
        target=snapshot/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
    with (RUN/'session.log').open('a') as log:
        proc=subprocess.Popen([sys.executable,'-u','-B','-m','training.agentic_rl_session'],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write_new(OUT/'launch.json',dict(epoch=time.time(),pid=proc.pid,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256=frozen_source,automatic_expansion=True,source_snapshot=str(snapshot)))
    subprocess.Popen(['caffeinate','-i','-w',str(proc.pid)],stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    print(json.dumps(dict(pid=proc.pid,status='CPU preparation followed automatically by mechanism and formal AB',
        live_status=str(OUT/'live-status.json')),ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stop-guard', type=float)
    parser.add_argument('--launch',action='store_true')
    parser.add_argument('--resume-controller',action='store_true')
    parser.add_argument('--manual-gpu',action='store_true')
    parser.add_argument('--manual-ssh-command')
    args = parser.parse_args()
    if args.manual_ssh_command:
        install_manual_ssh(args.manual_ssh_command)
        print(json.dumps(dict(status='console_endpoint_saved_pending_real_SSH_verification',instance_id=TARGET)))
    elif args.stop_guard:
        threading.Event().wait(max(0, args.stop_guard-time.time()))
        stop_gpu()
    elif args.launch or args.resume_controller:
        launch(resume=args.resume_controller,manual=args.manual_gpu)
    else:
        run()
