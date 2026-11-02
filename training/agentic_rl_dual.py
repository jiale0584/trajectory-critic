"""One-shot authorization/capacity admission for an optional second RL004 GPU.

No retry of Create, no modification of primary rollout/checkpoint queues. The
provider's one create transaction is the authoritative permission/quota check;
the installed SDK exposes no separate CompShare GPU quota endpoint.
"""
import argparse
import base64
import fcntl
import json
import os
from pathlib import Path
import secrets
import shlex
import subprocess
import sys
import threading
import time

from training.agentic_rl import ROOT, OUT, RUN, load
from training.verified_calibration import write_new,sha
from training.verified_platform import api, records, TARGET, sanitized,ssh_args,remote

NAME='tc-rl004-B48'


def create_once():
    from ucloud.core import exc
    with (RUN/'second-gpu-create.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'second-gpu-create-intent.json').exists():
            raise RuntimeError('Create was already attempted; reconcile inventory, never blindly retry')
        original=next(r for r in records() if r['UHostId']==TARGET)
        assert not any(r.get('Name')==NAME for r in records()), 'Matching name already exists; reconcile rather than duplicate'
        a=api();client=a.client.ucompshare()
        base={k:original[k] for k in ('Region','Zone')}
        stock=client.invoke('DescribeAvailableCompShareInstanceTypes',base)
        matching=[r for r in stock.get('AvailableInstanceTypes',[]) if r.get('Name')=='4090_48G']
        quote_params=dict(**base,ChargeType='Postpay',Cpu=str(original['CPU']),Memory=str(original['Memory']),
            Gpu='1',GpuType='4090_48G',CompShareImageId=original['CompShareImageId'],
            Disks=[dict(IsBoot=True,Size=50,Type='CVolume')])
        quote=client.invoke('GetCompShareInstanceUserPrice',quote_params)
        account=a.client.ubill().invoke('GetBalance',{})['AccountInfo']
        price=next(r['Instance'] for r in quote['PriceDetails'] if r['ChargeType']=='Postpay')
        preflight=dict(epoch=time.time(),credential_authenticated=True,original_instance=sanitized(original),
            matching_stock=matching,price_cny_per_hour=price,
            available_balance_cny=float(account['AmountAvailable']),
            quota_preflight='No separate documented quota API in installed SDK; single Create transaction validates quota and create permission',
            create_attempts_max=1,authorized_additional_instances=1,charge_type='Postpay')
        write_new(OUT/'second-gpu-preflight.json',preflight)
        if not matching or matching[0]['Status']!='Normal' or price<=0:
            write_new(OUT/'second-gpu-unavailable.json',dict(reason='4090_48G not currently saleable or valid quote missing',retry=False))
            return
        if preflight['available_balance_cny']<=price:
            write_new(OUT/'second-gpu-unavailable.json',dict(reason='Balance cannot cover the first additional GPU hour',retry=False))
            return
        # The password never enters Git, stdout, raw API logs, or the GPU corpus.
        private=Path.home()/'.config/trajectory-critic'
        private.mkdir(mode=0o700,exist_ok=True)
        password=secrets.token_urlsafe(24)+'Aa9!'
        secret_path=private/'rl004-secondary-login.json'
        fd=os.open(secret_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w') as stream:
            json.dump(dict(instance_name=NAME,password=password,created_epoch=time.time()),stream)
        params=dict(**base,CPU=original['CPU'],Memory=original['Memory'],GPU=1,GpuType='4090_48G',
            MachineType='G',CompShareImageId=original['CompShareImageId'],ChargeType='Postpay',LoginMode='Password',
            Disks=[dict(IsBoot=True,Size=50,Type='CVolume')],Name=NAME,
            Password=base64.b64encode(password.encode()).decode())
        public={k:v for k,v in params.items() if k!='Password'}
        write_new(OUT/'second-gpu-create-intent.json',dict(epoch=time.time(),parameters=public,
            private_login_file=str(secret_path),maximum_attempts=1,
            authorization='User explicitly authorized one additional pay-as-you-go 48GB GPU for parallel A/B'))
        try:
            result=client.create_comp_share_instance(params,max_retries=0)
        except exc.RetCodeException as error:
            message=error.message.replace(password,'[redacted]').replace(params['Password'],'[redacted]')
            record=dict(epoch=time.time(),RetCode=error.code,message=message,retry=False,
                primary_experiment_unchanged=True)
            write_new(OUT/'second-gpu-unavailable.json',record)
            print(json.dumps(record,ensure_ascii=False))
            return
        except Exception as error:
            # A timeout is an uncertain transaction, never permission to retry.
            write_new(OUT/'second-gpu-create-uncertain.json',dict(epoch=time.time(),error_type=type(error).__name__,
                instance_name=NAME,retry=False,reconcile_by_exact_name=True))
            raise RuntimeError('Create outcome uncertain; reconcile exact name, no second Create') from None
        ids=result['UHostIds']
        assert len(ids)==1 and ids[0]!=TARGET
        record=dict(epoch=time.time(),instance_id=ids[0],instance_name=NAME,role='B',
            **base,
            charge_type='Postpay',gpu_type='4090_48G',gpu_count=1,price_cny_per_hour=price,
            checkpoint_namespace='B-*',primary_instance=TARGET,formal_training_enabled=False)
        write_new(OUT/'second-gpu.json',record)
        # No idle second GPU while the primary mechanism is still pending. API
        # stop needs neither SSH nor a new control architecture; disk is retained.
        guard=subprocess.Popen([sys.executable,'-u','-B','-m','training.agentic_rl_dual','stop-new'],
            cwd=RUN.parents[1],stdin=subprocess.DEVNULL,stdout=(RUN/'second-gpu-stop.log').open('a'),
            stderr=subprocess.STDOUT,start_new_session=True)
        write_new(OUT/'second-gpu-stop-owner.json',dict(pid=guard.pid,instance_id=ids[0],stop_only=True))
        print(json.dumps(record,ensure_ascii=False))


def stop_new(after=0):
    threading.Event().wait(after)
    with (RUN/'second-gpu-stop.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        owned=load(OUT/'second-gpu.json');iid=owned['instance_id']
        assert iid!=TARGET and owned['role']=='B'
        deadline=time.monotonic()+300;requested=False
        while time.monotonic()<deadline:
            record=next((r for r in records() if r['UHostId']==iid),None)
            if record and record['State']=='Stopped':
                receipt=dict(epoch=time.time(),instance=sanitized(record),stop_confirmed=True,
                    reason='No idle second GPU before runtime staging and mechanism acceptance')
                write_new(OUT/('second-gpu-shutdown-'+str(time.time_ns())+'.json'),receipt)
                if not (OUT/'second-gpu-initial-stop.json').exists():write_new(OUT/'second-gpu-initial-stop.json',receipt)
                return
            if record and record['State']=='Running' and not requested:
                result=api().client.ucompshare().invoke('StopCompShareInstance',{k:record[k] for k in ('Region','Zone','UHostId')})
                assert result.get('RetCode')==0;requested=True
            threading.Event().wait(5)
        raise RuntimeError('Secondary initial stop not confirmed; inspect exact owned instance in console')


def provision():
    """Stage exact existing runtime/base/common; no HF download or actor rollout."""
    import hashlib
    import paramiko
    from urllib.parse import urlparse
    owned=load(OUT/'second-gpu.json');iid=owned['instance_id']
    assert iid!=TARGET and owned['role']=='B'
    os.environ['TC_SSH_CONTROL_PATH']=str(Path.home()/'.ssh/tc-rl004-%C')
    with (RUN/'gpu-B.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'second-gpu-runtime-ready.json').exists():return
        source=next(r for r in records() if r['UHostId']==TARGET)
        if source['State']!='Running':
            write_new(OUT/('secondary-staging-deferred-'+str(time.time_ns())+'.json'),dict(reason='Primary disk not reachable; do not block M-1 or idle B'))
            return
        guard=subprocess.Popen([sys.executable,'-u','-B','-m','training.agentic_rl_dual','stop-new','--after','1800'],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=(RUN/'second-gpu-stop.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
        client=None;renew=None;stop=threading.Event()
        def remote_b(code,timeout=120):
            return remote(iid,code,timeout=timeout,read_only=True)
        try:
            record=next(r for r in records() if r['UHostId']==iid)
            if record['State']=='Stopped':
                api().invoke('StartCompShareInstance',{k:record[k] for k in ('Region','Zone','UHostId')})
            deadline=time.monotonic()+300
            while time.monotonic()<deadline:
                record=next(r for r in records() if r['UHostId']==iid)
                if record['State']=='Running':break
                threading.Event().wait(5)
            else:raise RuntimeError('Secondary boot deadline; no repeated Start')
            args=shlex.split(record['SshLoginCommand']);host=args[-1].split('@')[-1]
            port=int(args[args.index('-p')+1]) if '-p' in args else 22
            password=base64.b64decode(record['Password']).decode() if record.get('Password') else load(Path.home()/'.config/trajectory-critic/rl004-secondary-login.json')['password']
            client=paramiko.SSHClient();client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(host,port=port,username='root',password=password,allow_agent=False,look_for_keys=False,
                timeout=30,auth_timeout=30,banner_timeout=30)
            public=(Path.home()/'.ssh/id_ed25519.pub').read_text().strip()
            code="from pathlib import Path;import os;p=Path('/root/.ssh');p.mkdir(mode=0o700,exist_ok=True);f=p/'authorized_keys';s=f.read_text() if f.exists() else '';key="+repr(public)+";f.write_text(s if key in s else s+'\\n'+key+'\\n');os.chmod(f,0o600)"
            _,stdout,stderr=client.exec_command('/usr/local/miniconda3/envs/py312/bin/python -c '+shlex.quote(code))
            assert stdout.channel.recv_exit_status()==0,'Secondary public-key installation failed'
            client.close();client=None
            # Separate stop capability, exact secondary target, no private key.
            root='/workspace/mini-coder-agentic-rl-004'
            payload=dict(Action='StopCompShareInstance',UHostId=iid,Region=owned['Region'],Zone=owned['Zone'])
            payload['Signature']=api().client.ucompshare().credential.verify_ac(payload)
            script=(ROOT/'training/agentic_rl_lease.py').read_text().replace(TARGET,iid)
            code='''import json,os,subprocess,sys,time
from pathlib import Path
r=Path(ROOT);r.mkdir(exist_ok=True);(r/'.stop-capability.json').write_text(CAP);os.chmod(r/'.stop-capability.json',0o600)
(r/'secondary-lease.py').write_text(SCRIPT);(r/'controller-lease.json').write_text(json.dumps({'deadline':time.time()+600,'disabled':False}))
log=(r/'secondary-lease.log').open('a');p=subprocess.Popen([sys.executable,str(r/'secondary-lease.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(r/'secondary-lease-pid.json').write_text(json.dumps({'pid':p.pid,'instance_id':IID,'stop_only':True}));print('STOP_ONLY_GUARD_READY')
'''.replace('ROOT',repr(root)).replace('CAP',repr(json.dumps(payload))).replace('SCRIPT',repr(script)).replace('IID',repr(iid))
            assert 'STOP_ONLY_GUARD_READY' in remote(iid,code,timeout=60)
            def heartbeat():
                while not stop.is_set():
                    try:remote_b("import json,time;from pathlib import Path;p=Path("+repr(root)+")/'controller-lease.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'deadline':time.time()+600,'disabled':False}));t.replace(p)")
                    except Exception:pass
                    stop.wait(60)
            renew=threading.Thread(target=heartbeat,daemon=True);renew.start()
            # Existing source bytes only, streamed through SSH; no local model
            # copy, Hugging Face request, image rebuild, or actor model update.
            items=['verified-vllm-venv','models/mini-coder-4b-c87892d',
                'mini-coder-agentic-rl-004/common','mini-coder-agentic-rl-004/common-identity.json',
                'mini-coder-agentic-rl-004/actor-config.json','mini-coder-agentic-rl-004/actor',
                'mini-coder-agentic-rl-004/training']
            for index,item in enumerate(items):
                marker=f'copy-part-{index}.json'
                exists=json.loads(remote_b("import json;from pathlib import Path;print(json.dumps((Path("+repr(root)+")/"+repr(marker)+").exists()))"))
                if exists:continue
                source_root='/workspace';destination_root='/workspace';members=[item]
                if item=='models/mini-coder-4b-c87892d':
                    expected_model=load(ROOT/'reports/mini-coder-verified-002/migration-verification.json')['files']
                    missing=json.loads(remote_b('''import hashlib,json
from pathlib import Path
p=Path('/workspace/models/mini-coder-4b-c87892d');p.mkdir(parents=True,exist_ok=True);missing=[]
for name,info in EXPECTED.items():
 f=p/name
 if not f.exists() or f.stat().st_size!=info['bytes']:missing.append(name);continue
 with f.open('rb') as stream:
  if hashlib.file_digest(stream,'sha256').hexdigest()!=info['sha256']:missing.append(name)
print(json.dumps(missing))
'''.replace('EXPECTED',repr(expected_model)),timeout=180))
                    source_root=destination_root='/workspace/models/mini-coder-4b-c87892d';members=missing
                if not members:
                    remote_b("import json,time;from pathlib import Path;(Path("+repr(root)+")/"+repr(marker)+").write_text(json.dumps({'completed_epoch':time.time(),'existing_sha256_reused':True}))")
                    continue
                with (RUN/'second-gpu-transfer.log').open('ab') as log:
                    # Reuse the project's validated GPU-to-GPU transport. Agent
                    # forwarding is session-local; no private key leaves Mac.
                    # Bulk bytes do not traverse the Mac's dorm uplink.
                    target_args=shlex.split(record['SshLoginCommand'])
                    target_args=target_args[:1]+['-o','BatchMode=yes','-o','ConnectTimeout=20','-o','StrictHostKeyChecking=accept-new']+target_args[1:]
                    transfer='set -o pipefail; tar --exclude=__pycache__ -C '+shlex.quote(source_root)+' -cf - '+' '.join(shlex.quote(x) for x in members)+' | '+shlex.join(target_args+["tar -C "+shlex.quote(destination_root)+' -xf -'])
                    source_args=ssh_args(TARGET);plain=[source_args[0],'-A'];position=1
                    while position<len(source_args):
                        if source_args[position]=='-o' and position+1<len(source_args) and source_args[position+1].startswith(('ControlMaster=','ControlPersist=','ControlPath=')):
                            position+=2;continue
                        plain.append(source_args[position]);position+=1
                    result=subprocess.run(plain+['bash -lc '+shlex.quote(transfer)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,timeout=1200)
                assert result.returncode==0,'Direct existing-runtime transfer interrupted; completed parts retained'
                remote_b("import json,time;from pathlib import Path;(Path("+repr(root)+")/"+repr(marker)+").write_text(json.dumps({'completed_epoch':time.time()}))")
            expected=load(ROOT/'reports/mini-coder-verified-002/migration-verification.json')['files']
            result=json.loads(remote_b('''import hashlib,json,subprocess
from pathlib import Path
r=Path('/workspace/mini-coder-agentic-rl-004');m=Path('/workspace/models/mini-coder-4b-c87892d')
for name,info in EXPECTED.items():
 with (m/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==info['sha256'],name
manifest=json.loads((r/'common/manifest.json').read_text())
for name,digest in manifest['files'].items():
 with (r/'common'/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
probe="import json,torch,transformers,peft,importlib.metadata; x=torch.ones((32,32),device='cuda',dtype=torch.bfloat16); y=x@x; torch.cuda.synchronize(); assert torch.isfinite(y).all();print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'transformers':transformers.__version__,'peft':peft.__version__,'vllm':importlib.metadata.version('vllm'),'gpu':torch.cuda.get_device_name(0)}))"
runtime=json.loads(subprocess.check_output(['/workspace/verified-vllm-venv/bin/python','-c',probe],text=True))
print(json.dumps({'model_files_sha256_verified':True,'common_checkpoint_sha256_verified':True,'actor_version':manifest['actor_version'],'runtime':runtime}))
'''.replace('EXPECTED',repr(expected)),timeout=300))
            assert result['actor_version']==load(OUT/'common-identity.json')['actor_version']
            write_new(OUT/'second-gpu-runtime-ready.json',dict(epoch=time.time(),instance_id=iid,**result,
                hf_model_downloads=0,mechanism_weights_used=False,formal_training_enabled=False))
        except Exception as error:
            write_new(OUT/('secondary-staging-failure-'+str(time.time_ns())+'.json'),dict(epoch=time.time(),
                error_type=type(error).__name__,message=str(error)[:300],primary_experiment_unchanged=True,
                manual_step='If SSH authentication failed, add ~/.ssh/id_ed25519.pub to the new instance root authorized_keys in console'))
            raise
        finally:
            stop.set()
            if client is not None:client.close()
            try:stop_new()
            finally:guard.terminate()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['create-once','stop-new','provision'])
    parser.add_argument('--after',type=float,default=0)
    args=parser.parse_args()
    if args.command=='create-once':create_once()
    elif args.command=='stop-new':stop_new(args.after)
    else:provision()
