"""One real Verified canary, then optional finite batch preparation; GPU stays off.

Reuse project-one's local pull/tag/push transport, its Alibaba template adapter,
and its repository checkpoint/restore code. Local Docker is transport only.
"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import traceback

from training.aliyun_verified import configure,OUT,RUN,prepare_template
from training.aliyun_mirror import resolve
from training.aliyun_admission import admit,restore_canary
from training.verified_calibration import sha,write_new

LOCK=threading.Lock()


def progress(phase,iid=None,**fields):
    row={'epoch':time.time(),'phase':phase,'task':iid,'gpu_started':False,**fields}
    with LOCK:
        with (RUN/'preparation-events.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        path=OUT/'preparation-progress.json'
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2));tmp.replace(path)
    print(json.dumps(row),flush=True)


def command(args,env,log,timeout):
    result=subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
    if result.returncode:raise RuntimeError('Image transport command failed: '+args[1]+'; inspect task-local log')


def local_mirror(iid):
    target=RUN/'preparation'/iid
    target.mkdir(parents=True,exist_ok=True)
    existing=target/'mirror-identity.json'
    if existing.exists():return json.loads(existing.read_text())
    info=resolve(iid)
    source=info['source'].rsplit(':',1)[0]+'@'+info['source_manifest']['amd64_manifest_digest']
    destination=info['destination']
    buildx=str(Path.home()/'.docker/cli-plugins/docker-buildx')
    host=subprocess.check_output(['docker','context','inspect','--format','{{.Endpoints.docker.Host}}'],text=True,timeout=15).strip()
    before=subprocess.run(['docker','image','inspect',source],capture_output=True,timeout=15).returncode==0
    with tempfile.TemporaryDirectory(prefix='tc-local-mirror-',dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
        env={**os.environ,'DOCKER_CONFIG':tmp,'DOCKER_HOST':host}
        login=subprocess.run(['docker','login',os.environ['ARE_ALIBABA_IMAGE_REGISTRY'].split('/')[0],
            '--username',os.environ['ARE_TEMPLATE_REGISTRY_USERNAME'],'--password-stdin'],
            input=os.environ['ARE_TEMPLATE_REGISTRY_PASSWORD'],capture_output=True,text=True,env=env,timeout=60)
        assert login.returncode==0,'Registry authentication rejected; no credential details logged'
        with (target/'local-pull-push.log').open('a') as log:
            descriptor=subprocess.run([buildx,'imagetools','inspect','--format','{{json .Manifest}}',destination],
                env=env,capture_output=True,text=True,timeout=90)
            if descriptor.returncode:
                progress('pulling_one_official_image',iid)
                command(['docker','pull','--platform','linux/amd64',source],env,log,1800)
                command(['docker','tag',source,destination],env,log,30)
                progress('pushing_one_acr_image',iid)
                command(['docker','push',destination],env,log,1800)
                descriptor=subprocess.run([buildx,'imagetools','inspect','--format','{{json .Manifest}}',destination],
                    env=env,capture_output=True,text=True,check=True,timeout=90)
            else:progress('verifying_existing_pushed_image',iid,no_pull_or_push_repeated=True)
            meta=json.loads(descriptor.stdout)
            child=next((x['digest'] for x in meta.get('manifests',[]) if x.get('platform',{}).get('architecture')=='amd64'),meta['digest'])
            target_ref=destination.rsplit(':',1)[0]+'@'+child
            raw_source=json.loads(subprocess.check_output([buildx,'imagetools','inspect','--raw',source],env=env,timeout=90))
            raw_target=json.loads(subprocess.check_output([buildx,'imagetools','inspect','--raw',target_ref],env=env,timeout=90))
            assert raw_source['config']['digest']==raw_target['config']['digest']
            assert len(raw_source['layers'])==len(raw_target['layers'])
            compressed_layers_equal=[x['digest'] for x in raw_source['layers']]==[x['digest'] for x in raw_target['layers']]
            result={'epoch':time.time(),**info,'destination_manifest':{'manifest_sha256':child,'raw':raw_target},
                'source_amd64_manifest':raw_source,'same_amd64_image':True,
                'same_config_digest_and_bound_uncompressed_rootfs_diff_ids':True,
                'same_compressed_layer_digests':compressed_layers_equal,
                'manifest_digest_identical':child==info['source_manifest']['amd64_manifest_digest'],
                'credentials_persisted':False,'transport':'project-one pull/tag/push recipe on reachable local network; no local benchmark execution',
                'image_config_digest':raw_target['config']['digest'],
                'equivalence_note':'Docker transport may recompress layers/change manifest media type; identical config binds identical ordered uncompressed rootfs DiffIDs. Official baseline/positive scoring still required.'}
            write_new(existing,result)
            progress('acr_image_verified',iid,image_config_and_uncompressed_rootfs_equal=True)
            # Only this run's temporary destination tag and newly pulled source.
            subprocess.run(['docker','image','rm',destination],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=60)
            if not before:subprocess.run(['docker','image','rm',source],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=60)
            return result


def prepare_one(iid):
    try:
        local_mirror(iid)
        ready=RUN/'preparation'/iid/'template-ready.json'
        if not ready.exists():
            progress('building_aliyun_template',iid)
            asyncio.run(prepare_template(iid))
        admission=RUN/'admission'/iid/'result.json'
        progress('independent_official_scoring_controls',iid)
        result=json.loads(admission.read_text()) if admission.exists() else admit(iid)
        progress('verified_task_admitted' if result['passed'] else 'verified_task_blocked',iid,
            baseline_reward=result['baseline']['reward'],positive_reward=result['positive_control']['reward'])
        return result
    except Exception as exc:
        target=RUN/'preparation'/iid
        target.mkdir(parents=True,exist_ok=True)
        (target/'local-preparation-exception.txt').write_text(traceback.format_exc())
        result={'task':iid,'passed':False,'error_type':type(exc).__name__,'error':str(exc)[:800]}
        write_new(target/'local-preparation-failure.json',result)
        progress('task_preparation_blocked',iid,error_type=type(exc).__name__)
        return result


def main(batch):
    iid='sympy__sympy-12481'
    result=prepare_one(iid)
    if not result['passed']:
        write_new(OUT/'canary-result.json',{'epoch':time.time(),'passed':False,'result':result,'gpu_started':False})
        return
    progress('real_checkpoint_restore_canary',iid)
    restore_canary(iid)
    write_new(OUT/'canary-result.json',{'epoch':time.time(),'passed':True,'result':result,
        'checkpoint_restore_passed':True,'gpu_started':False,'model_calls':0})
    if batch:
        ids=list(dict.fromkeys(e['instance_id'] for e in json.loads((RUN/'frozen-rollouts.json').read_text()) if e['instance_id']!=iid))
        with ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(prepare_one,ids))
        write_new(OUT/'template-admission-results.json',{'epoch':time.time(),'canary_task':iid,
            'tasks':results,'gpu_started':False,'task_local_failures_cancel_others':False})
        progress('finite_template_preparation_finished',admitted=1+sum(r['passed'] for r in results),total=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-after-pass',action='store_true')
    args=parser.parse_args()
    configure()
    os.environ['ARE_SANDBOX_TIMEOUT_SECONDS']='1800'
    main(args.batch_after_pass)
