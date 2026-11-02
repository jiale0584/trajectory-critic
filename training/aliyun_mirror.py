"""Project-one Skopeo mirror recipe executed inside existing Alibaba templates.

Transport only: no benchmark rollout, no local Docker execution, no GPU start.
Registry authentication is ephemeral in /dev/shm and never part of evidence.
"""
import asyncio
import base64
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from training.aliyun_verified import configure,OUT,RUN,OLD_RUN,EXPERIMENT,image_name,prepare_template
from training.verified_calibration import write_new


def resolve(iid):
    source=image_name(iid)
    raw=subprocess.check_output(['docker','buildx','imagetools','inspect','--format','{{json .Manifest}}',source],timeout=90)
    data=json.loads(raw)
    child=next((x['digest'] for x in data.get('manifests',[]) if x.get('platform',{}).get('architecture')=='amd64'),data['digest'])
    old=OLD_RUN/'images'/iid/'identity.json'
    if old.exists():
        assert json.loads(old.read_text())['immutable_image'].split('@')[1] in (data['digest'],child)
    destination=os.environ['ARE_ALIBABA_IMAGE_REGISTRY']+'/swe-bench_pro-v2:tc-verified-'+child.split(':')[1][:24]
    return {'source':source,'source_manifest':{'manifest_sha256':data['digest'],'amd64_manifest_digest':child,'raw':data},
            'destination':destination}


async def carrier(index,queue):
    from e2b import AsyncSandbox
    from e2b.sandbox.sandbox_api import SandboxLifecycle,SandboxQuery
    from adaptive_rollout.sandbox_lifecycle import create_sandbox_reconciled
    metadata={'are_experiment_id':EXPERIMENT,'role':'image-transport','worker':str(index)}
    started=time.time()
    sandbox=await create_sandbox_reconciled(AsyncSandbox,query=SandboxQuery(metadata=metadata),create_kwargs={
        'template':'are-7d3af21e-7e59a669-v7','metadata':metadata,'timeout':4500,
        'lifecycle':SandboxLifecycle(on_timeout='kill',auto_resume=False),'allow_internet_access':True})
    directory=RUN/f'cloud-mirror-{index}'
    directory.mkdir(exist_ok=False)
    write_new(directory/'source.json',{'sandbox_id':sandbox.sandbox_id,'started_epoch':started,'metadata':metadata})
    async def command(cmd,timeout=600):
        try:
            result=await sandbox.commands.run(cmd,user='root',timeout=timeout)
            return {'stdout':result.stdout,'stderr':result.stderr,'exit_code':result.exit_code}
        except Exception as exc:
            # SDK command-exit exception exposes tool output, not credentials.
            if hasattr(exc,'exit_code'):
                return {'stdout':getattr(exc,'stdout',''),'stderr':getattr(exc,'stderr',''),'exit_code':exc.exit_code}
            raise
    try:
        await sandbox.files.write('/tmp/tc-regctl',(RUN/'tooling/regctl-linux-amd64').read_bytes())
        setup=await command('id; uname -m; chmod 700 /tmp/tc-regctl; /tmp/tc-regctl version',30)
        write_new(directory/'setup.json',setup)
        assert setup['exit_code']==0,'Transport template cannot run pinned static OCI copier'
        registry=os.environ['ARE_ALIBABA_IMAGE_REGISTRY'].split('/')[0]
        await sandbox.files.write('/dev/shm/tc-registry-password',os.environ['ARE_TEMPLATE_REGISTRY_PASSWORD'])
        await sandbox.files.write('/dev/shm/tc-registry-user',os.environ['ARE_TEMPLATE_REGISTRY_USERNAME'])
        import shlex
        login=await command('/tmp/tc-regctl registry login '+shlex.quote(registry)+' --user "$(cat /dev/shm/tc-registry-user)" --pass-stdin < /dev/shm/tc-registry-password',60)
        assert login['exit_code']==0,'Cloud registry login failed; credentials omitted'
        while not queue.empty():
            item=await queue.get()
            iid=item['instance_id'];info=item['image'];target=RUN/'preparation'/iid
            target.mkdir(parents=True,exist_ok=True)
            try:
                import shlex
                pinned=info['source'].rsplit(':',1)[0]+'@'+info['source_manifest']['amd64_manifest_digest']
                cmd='/tmp/tc-regctl image copy '+shlex.quote(pinned)+' '+shlex.quote(info['destination'])
                began=time.time();result=await command(cmd,600)
                write_new(target/'cloud-copy-result.json',{'started_epoch':began,'ended_epoch':time.time(),**result})
                assert result['exit_code']==0,'Cloud registry copy failed'
                check=await command('/tmp/tc-regctl image digest '+shlex.quote(info['destination']),60)
                assert check['exit_code']==0 and check['stdout'].strip()==info['source_manifest']['amd64_manifest_digest']
                write_new(target/'mirror-identity.json',{'epoch':time.time(),**info,'destination_manifest':{'manifest_sha256':check['stdout'].strip()},
                    'same_amd64_image':True,'credentials_persisted':False,'transport':'project-one exact OCI mirror recipe; pinned static regctl transport avoids apt dependency downloads'})
                print(json.dumps({'event':'cloud_mirror_complete','task':iid}),flush=True)
            except Exception as exc:
                write_new(target/'cloud-copy-failure.json',{'epoch':time.time(),'type':type(exc).__name__,'error':str(exc)[:1000]})
                print(json.dumps({'event':'cloud_mirror_failure','task':iid,'type':type(exc).__name__}),flush=True)
            finally:queue.task_done()
    finally:
        try:await sandbox.commands.run('rm -f /dev/shm/tc-registry-password /dev/shm/tc-registry-user /root/.regctl/config.json',user='root',timeout=20)
        finally:await sandbox.kill()
        write_new(directory/'lifecycle.json',{'sandbox_id':sandbox.sandbox_id,'started_epoch':started,'ended_epoch':time.time(),
            'seconds':time.time()-started,'kill_completed':True,'estimated_cny':(time.time()-started)/3600*.36})


async def main():
    tools=RUN/'tooling'
    tools.mkdir(exist_ok=True)
    binary=tools/'regctl-linux-amd64'
    if not binary.exists():
        subprocess.run(['gh','release','download','v0.8.3','--repo','regclient/regclient',
            '--pattern','regctl-linux-amd64','--dir',str(tools)],check=True,timeout=180)
    from training.verified_calibration import sha
    write_new(tools/'provenance.json',{'source':'https://github.com/regclient/regclient/releases/tag/v0.8.3',
        'filename':binary.name,'sha256':sha(binary),'bytes':binary.stat().st_size})
    tasks=json.loads((RUN/'frozen-rollouts.json').read_text())
    ids=list(dict.fromkeys(t['instance_id'] for t in tasks))
    ids=[iid for iid in ids if not (RUN/'preparation'/iid/'mirror-identity.json').exists()]
    queue=asyncio.Queue()
    for iid in ids:
        await queue.put({'instance_id':iid,'image':await asyncio.to_thread(resolve,iid)})
    carrier_results=await asyncio.gather(*(carrier(i,queue) for i in range(min(2,len(ids)))),return_exceptions=True)
    results={}
    for iid in ids:
        if (RUN/'preparation'/iid/'mirror-identity.json').exists():
            try:results[iid]=await prepare_template(iid)
            except Exception as exc:results[iid]={'status':'blocked','type':type(exc).__name__,'error':str(exc)[:1000]}
        else:results[iid]={'status':'mirror_blocked'}
    write_new(OUT/'cloud-preparation-results.json',{'epoch':time.time(),'tasks':results,'gpu_started':False,
        'transport_errors':[{'type':type(x).__name__,'error':str(x)[:500]} for x in carrier_results if isinstance(x,BaseException)]})


if __name__=='__main__':
    configure()
    asyncio.run(main())
