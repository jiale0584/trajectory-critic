"""Secondary-only resumable bootstrap: public downloads + exact small common copy.

Never transfers the runtime or base weights through the Mac or between GPUs.
The original immutable common (including optimizer/RNG) is copied byte-for-byte.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time
import urllib.request


def file_sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def download_ranges(model,name,expected,config):
    """Fixed-size HTTP ranges, individually resumable; final full SHA is mandatory."""
    segment=16*1024*1024;parts=model/'.segments'/name;parts.mkdir(parents=True,exist_ok=True)
    prefix=model/(name+'.partial')
    ranges=[(index,start,min(start+segment,expected['bytes'])-1)
        for index,start in enumerate(range(0,expected['bytes'],segment))]
    # Preserve and reuse bytes already received from the original pinned URL.
    if prefix.exists():
        with prefix.open('rb') as source:
            for index,start,end in ranges:
                if start>=prefix.stat().st_size:break
                path=parts/str(index)
                if not path.exists():
                    source.seek(start);path.write_bytes(source.read(end-start+1))
    def receive(item):
        index,start,end=item;path=parts/str(index);length=end-start+1
        for attempt in range(4):
            offset=path.stat().st_size if path.exists() else 0
            if offset==length:return
            assert offset<length
            endpoint=('https://huggingface.co','https://hf-mirror.com')[attempt%2]
            url=endpoint+'/'+config['model_id']+'/resolve/'+config['revision']+'/'+name
            request=urllib.request.Request(url,headers={'Range':f'bytes={start+offset}-{end}','Accept-Encoding':'identity'})
            try:
                began=time.monotonic()
                with urllib.request.urlopen(request,timeout=30) as response:
                    assert response.status==206 and response.headers.get('Content-Range')==f'bytes {start+offset}-{end}/{expected["bytes"]}','Server must honor exact byte range'
                    with path.open('ab') as stream:
                        while path.stat().st_size<length:
                            block=response.read(min(1024*1024,length-path.stat().st_size))
                            if not block:break
                            stream.write(block);stream.flush()
                            if time.monotonic()-began>240:break
                if path.stat().st_size==length:
                    print(json.dumps(dict(phase='model_range_received',name=name,index=index,bytes=length,epoch=time.time())),flush=True);return
            except Exception as error:
                print(json.dumps(dict(phase='model_range_retry',name=name,index=index,attempt=attempt+1,error_type=type(error).__name__)),flush=True)
            time.sleep(2*(attempt+1))
        raise RuntimeError('Bounded range transfer failed; all completed ranges retained: '+name+':'+str(index))
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(receive,ranges))
    assembled=model/(name+'.assembled')
    with assembled.open('wb') as destination:
        for index,start,end in ranges:
            with (parts/str(index)).open('rb') as source:
                while block:=source.read(1024*1024):destination.write(block)
    assert assembled.stat().st_size==expected['bytes'] and file_sha(assembled)==expected['sha256'],'Full downloaded model SHA256 mismatch'
    assembled.replace(model/name)
    print(json.dumps(dict(phase='model_file_verified',name=name,bytes=expected['bytes'],transport='resumable_verified_HTTP_ranges',epoch=time.time())),flush=True)
    # Only this bootstrap's verified, now-redundant temporary ranges are removed.
    for index,start,end in ranges:(parts/str(index)).unlink()
    parts.rmdir()


def remote_bootstrap():
    root=Path('/workspace/mini-coder-agentic-rl-004')
    config=json.loads((root/'staging-config.json').read_text())
    model=Path('/workspace/models/mini-coder-4b-c87892d');model.mkdir(parents=True,exist_ok=True)
    def download(item):
        name,expected=item;target=model/name;partial=target.with_suffix(target.suffix+'.partial')
        if target.exists() and file_sha(target)==expected['sha256']:return
        if target.exists():target.rename(target.with_name(target.name+'.preserved-'+str(time.time_ns())))
        if partial.exists() and partial.stat().st_size==expected['bytes'] and file_sha(partial)==expected['sha256']:
            partial.replace(target);return
        if expected['bytes']>64*1024*1024:
            download_ranges(model,name,expected,config);return
        # HF's single long-lived CDN stream can stall on this network. Reuse
        # the installed hub/Xet parallel range downloader before curl fallback.
        python=Path('/workspace/verified-vllm-venv/bin/python')
        if python.exists():
            source='from huggingface_hub import hf_hub_download;hf_hub_download(repo_id='+repr(config['model_id'])+',revision='+repr(config['revision'])+',filename='+repr(name)+',local_dir='+repr(str(model))+',token=False)'
            try:
                result=subprocess.run([str(python),'-c',source],env={**os.environ,'HF_ENDPOINT':'https://huggingface.co',
                    'HF_XET_HIGH_PERFORMANCE':'1','HF_HUB_ETAG_TIMEOUT':'20','HF_HUB_DOWNLOAD_TIMEOUT':'30'},timeout=1800)
                if result.returncode==0 and target.exists() and file_sha(target)==expected['sha256']:
                    print(json.dumps(dict(phase='model_file_verified',name=name,bytes=expected['bytes'],transport='huggingface_hub_xet',epoch=time.time())),flush=True);return
            except subprocess.TimeoutExpired:pass
        for endpoint in ('https://hf-mirror.com','https://huggingface.co'):
            url=endpoint+'/'+config['model_id']+'/resolve/'+config['revision']+'/'+name
            result=subprocess.run(['curl','--fail','--location','--silent','--show-error','--retry','2','--retry-delay','3',
                '--connect-timeout','15','--speed-time','30','--speed-limit','16384','--max-time','1800','--continue-at','-','--output',str(partial),url])
            if result.returncode==0 and partial.stat().st_size==expected['bytes'] and file_sha(partial)==expected['sha256']:
                partial.replace(target);print(json.dumps(dict(phase='model_file_verified',name=name,bytes=expected['bytes'],epoch=time.time())),flush=True);return
        raise RuntimeError('Pinned model download incomplete; resumable partial retained: '+name)
    def runtime():
        venv=Path('/workspace/verified-vllm-venv');python=venv/'bin/python'
        if not python.exists():
            if venv.exists():venv.rename(venv.with_name(venv.name+'.preserved-'+str(time.time_ns())))
            subprocess.run([sys.executable,'-m','venv',str(venv)],check=True)
        probe='import json,importlib.metadata;print(json.dumps({n:importlib.metadata.version(n) for n in '+repr(list(config['packages']))+'}))'
        checked=subprocess.run([str(python),'-c',probe],capture_output=True,text=True)
        if checked.returncode or json.loads(checked.stdout)!=config['packages']:
            subprocess.run([str(python),'-m','pip','install','--force-reinstall','--cache-dir','/workspace/pip-cache',
                '--index-url','https://pypi.tuna.tsinghua.edu.cn/simple','--retries','2','--timeout','30',
                *[name+'=='+version for name,version in config['packages'].items()]],check=True,timeout=5400)
        assert json.loads(subprocess.check_output([str(python),'-c',probe],text=True))==config['packages']
        print(json.dumps(dict(phase='runtime_versions_verified',packages=config['packages'],epoch=time.time())),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        future=pool.submit(runtime)
        for item in config['files'].items():download(item)
        future.result()
    manifest=json.loads((root/'common/manifest.json').read_text())
    assert manifest['actor_version']==config['actor_version'] and manifest['update_index']==0
    for name,digest in manifest['files'].items():assert file_sha(root/'common'/name)==digest,name
    check='import json,torch; x=torch.ones((16,16),device="cuda",dtype=torch.bfloat16);assert torch.isfinite(x@x).all();print(json.dumps({"torch":torch.__version__,"gpu":torch.cuda.get_device_name(0)}))'
    gpu=json.loads(subprocess.check_output(['/workspace/verified-vllm-venv/bin/python','-c',check],text=True))
    result=dict(epoch=time.time(),instance_id=config['instance_id'],actor_version=manifest['actor_version'],
        common_checkpoint_sha256_verified=True,model_files_sha256_verified=True,runtime=gpu,
        packages=config['packages'],mechanism_weights_used=False,common_optimizer_and_rng_copied_exactly=True)
    temporary=root/'staging-ready.tmp';temporary.write_text(json.dumps(result,indent=2));temporary.replace(root/'staging-ready.json')
    print(json.dumps(result),flush=True)


def prepare_secondary(session):
    from training.agentic_rl import ROOT,RUN,OUT,load
    from training.verified_platform import connection_args
    from training.verified_calibration import write_new
    # Disable both historical remote guard types before any lengthy staging.
    code='''import json,os,signal
from pathlib import Path
r=Path(ROOT);r.mkdir(exist_ok=True)
for n,v in [('resource-control.json',{'mode':'manual'}),('controller-lease.json',{'disabled':True,'deadline':0})]:
 p=r/n;t=p.with_suffix('.manual.tmp');t.write_text(json.dumps(v));t.replace(p)
for n,sig in [('lease-guard.json',b'agentic_rl_lease.py'),('secondary-lease-pid.json',b'secondary-lease.py')]:
 p=r/n;s=json.loads(p.read_text()) if p.exists() else {};pid=s.get('pid');c=Path('/proc/'+str(pid)+'/cmdline')
 if c.exists() and sig in c.read_bytes():
  try:os.kill(pid,signal.SIGTERM)
  except ProcessLookupError:pass
print('B_MANUAL_OWNERSHIP_READY')
'''.replace('ROOT',repr(session.REMOTE))
    session.remote(session.TARGET,code,idempotent=True);session.MANUAL_ACTIVE.set()
    session.status('secondary_staging',instance_id=session.TARGET,strategy='Independent pinned runtime/model downloads; small exact common via resumable Mac relay')
    primary_args=connection_args(load(RUN/'manual-ssh.json')['console_args'])
    archive='/workspace/rl004-original-common.tar.gz'
    code='''import hashlib,json,tarfile
from pathlib import Path
r=Path('/workspace/mini-coder-agentic-rl-004');p=Path(ARCHIVE)
if not p.exists():
 t=p.with_suffix('.partial')
 with tarfile.open(t,'w:gz') as a:
  for n in ('common','common-identity.json','actor-config.json'):a.add(r/n,arcname=n)
 t.replace(p)
with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps({'bytes':p.stat().st_size,'sha256':digest}))
'''.replace('ARCHIVE',repr(archive))
    def primary(code,timeout=180):
        result=subprocess.run(primary_args+['/usr/local/miniconda3/envs/py312/bin/python -c '+shlex.quote(code)],capture_output=True,text=True,timeout=timeout)
        if result.returncode:raise RuntimeError('Read-only original-common export failed: '+result.stderr[-800:])
        return result.stdout
    receipt_path=RUN/'original-common-for-B-receipt.json'
    if receipt_path.exists():receipt=load(receipt_path)
    else:
        receipt=json.loads(primary(code));write_new(receipt_path,receipt)
    local=RUN/'original-common-for-B.tar.gz'
    for attempt in range(3):
        offset=local.stat().st_size if local.exists() else 0
        if offset==receipt['bytes'] and file_sha(local)==receipt['sha256']:break
        assert offset<receipt['bytes'],'Existing local common archive requires integrity review'
        code='import shutil,sys;f=open('+repr(archive)+',"rb");f.seek('+str(offset)+');shutil.copyfileobj(f,sys.stdout.buffer)'
        with local.open('ab') as stream:
            result=subprocess.run(primary_args+['/usr/local/miniconda3/envs/py312/bin/python -c '+shlex.quote(code)],stdout=stream,stderr=subprocess.PIPE,timeout=600)
        if result.returncode not in (0,255):raise RuntimeError('Common download failed')
    assert file_sha(local)==receipt['sha256']
    destination=session.REMOTE+'/original-common.tar.gz'
    for attempt in range(3):
        offset=json.loads(session.remote(session.TARGET,'import json;from pathlib import Path;p=Path('+repr(destination)+');print(json.dumps(p.stat().st_size if p.exists() else 0))',read_only=True))
        if offset==receipt['bytes']:break
        assert offset<receipt['bytes']
        code='import sys,shutil;from pathlib import Path;p=Path('+repr(destination)+');assert (p.stat().st_size if p.exists() else 0)=='+str(offset)+';f=p.open("ab");shutil.copyfileobj(sys.stdin.buffer,f);f.close()'
        with local.open('rb') as stream:
            stream.seek(offset)
            result=subprocess.run(session.ssh_args(session.TARGET)+['/usr/local/miniconda3/envs/py312/bin/python -c '+shlex.quote(code)],stdin=stream,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=600)
        if result.returncode not in (0,255):raise RuntimeError('Common upload failed')
    session.remote(session.TARGET,'''import hashlib,tarfile
from pathlib import Path
p=Path(ARCHIVE)
with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==EXPECTED
r=Path(ROOT)
if not (r/'common/manifest.json').exists():
 with tarfile.open(p,'r:gz') as t:t.extractall(r,filter='data')
print('EXACT_COMMON_READY')
'''.replace('ARCHIVE',repr(destination)).replace('EXPECTED',repr(receipt['sha256'])).replace('ROOT',repr(session.REMOTE)),idempotent=True)
    manifest=load(ROOT/'reports/mini-coder-verified-002/migration-verification.json')
    common=load(OUT/'common-identity.json')
    config=dict(instance_id=session.TARGET,model_id=common['model_id'],revision=common['revision'],
        actor_version=common['actor_version'],files=manifest['files'],
        packages={'torch':'2.8.0','transformers':'4.56.1','peft':'0.17.1','accelerate':'1.10.1','vllm':'0.11.0'})
    session.send_archive({'training/agentic_rl_staging.py':(ROOT/'training/agentic_rl_staging.py').read_bytes(),
        'staging-config.json':json.dumps(config).encode()})
    ready=json.loads(session.remote(session.TARGET,'import json;from pathlib import Path;print(json.dumps((Path('+repr(session.REMOTE)+')/"staging-ready.json").exists()))',read_only=True))
    if not ready:
        session.execute('/usr/local/miniconda3/envs/py312/bin/python -u '+session.REMOTE+'/training/agentic_rl_staging.py --remote-bootstrap',
            'manual-B-bootstrap-'+str(time.time_ns()),timeout=3*3600)
    value=session.fetch_json('staging-ready.json')
    assert value['actor_version']==common['actor_version']
    session.durable(OUT/'second-gpu-runtime-ready.json',value)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--remote-bootstrap',action='store_true')
    if parser.parse_args().remote_bootstrap:remote_bootstrap()
