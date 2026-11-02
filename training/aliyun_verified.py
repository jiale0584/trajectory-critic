"""Verified continuation preparation; reuse project-one's Alibaba/Harbor stack.

No GPU Start operation exists in this module. Credentials stay in ~/secrets.env.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

from training.verified_calibration import ROOT, sha, write_new

P1=ROOT.parent/'adaptive-rollout-engine'
OLD=ROOT/'reports/mini-coder-verified-002'
OLD_RUN=ROOT/'runs/mini-coder-verified-002'
OUT=ROOT/'reports/mini-coder-verified-aliyun-003'
RUN=ROOT/'runs/mini-coder-verified-aliyun-003'
EXPERIMENT='tc-mini-coder-verified-aliyun-003'


def configure():
    from dotenv import dotenv_values
    values=dotenv_values(Path.home()/'secrets.env',interpolate=False)
    for name in ('E2B_API_KEY','E2B_API_URL','E2B_DOMAIN','E2B_ENVD_ACCESS_TOKEN',
                 'ARE_ALIBABA_IMAGE_REGISTRY','ARE_TEMPLATE_REGISTRY_USERNAME','ARE_TEMPLATE_REGISTRY_PASSWORD'):
        if values.get(name):os.environ[name]=values[name]
    sys.path.insert(0,str(P1/'src'))
    sys.dont_write_bytecode=True
    os.environ.update(ARE_CONTROLLER_EXPERIMENT_ID=EXPERIMENT,ARE_SANDBOX_TIMEOUT_SECONDS='4500',
                      TC_RUN_DIR=str(RUN),PYTHONDONTWRITEBYTECODE='1')
    RUN.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)


def freeze():
    parent=json.loads((OLD/'freeze.json').read_text())
    assert sha(OLD_RUN/'frozen-agent-data.json')==parent['agent_data_sha256']
    assert sha(OLD_RUN/'frozen-evaluation-data.json')==parent['evaluation_data_sha256']
    results=json.loads((OLD/'results.json').read_text())
    tasks=json.loads((OLD_RUN/'frozen-agent-data.json').read_text())
    valid={x['instance_id']:x for x in results['rows'] if x['evaluation'].get('valid')}
    assert len(valid)==4 and sum(x['evaluation']['reward'] for x in valid.values())==2
    entries=[]
    for t in tasks:
        if t['instance_id'] not in valid:
            seed=int(hashlib.sha256(f"{parent['root_seed']}:{t['instance_id']}".encode()).hexdigest()[:8],16)
            entries.append({'run_id':'resume-'+t['instance_id'],'cohort':'verified_remaining_eight',
                **t,'root_seed':seed,'historical_rollout_repeated':False})
    selected=['sympy__sympy-12481','sympy__sympy-23950']
    for index,iid in enumerate(selected):
        assert valid[iid]['evaluation']['reward']==1
        task=next(t for t in tasks if t['instance_id']==iid)
        for offset in range(8):
            entries.append({'run_id':f'sympy-{index+1}-seed-{offset+1:02d}',
                'cohort':'targeted_sympy_multiseed',**task,'root_seed':2026103001+8*index+offset,
                'historical_rollout_repeated':False})
    assert len(entries)==24 and len({e['root_seed'] for e in entries[8:]})==16
    protocol={k:parent[k] for k in ('model_id','revision','dtype','max_model_len','max_new_tokens',
        'temperature','top_p','top_k','agent_workers','max_tool_calls')}
    write_new(RUN/'frozen-rollouts.json',entries)
    result={'experiment_id':EXPERIMENT,'epoch':time.time(),'parent_freeze_sha256':sha(OLD/'freeze.json'),
        'parent_results_sha256':sha(OLD/'results.json'),'rollouts_sha256':sha(RUN/'frozen-rollouts.json'),
        'rollouts':[{k:v for k,v in e.items() if k!='problem_statement'} for e in entries],
        'protocol':protocol,'turn_seed_derivation':'sha256(root_seed:zero_based_turn)[:8], integer',
        'initial_agent_state':'native verified-002 system + instance templates; no prior rollout messages',
        'independent_pristine_sandbox_per_rollout':True,'verifier':'official swebench 3.0.15 make_test_spec/get_eval_report on separate pristine sandbox',
        'targeted_selection_bias':'two tasks selected because historical reward=1; excluded from unbiased Verified rate',
        'new_seeds_per_selected_task':8,'outcome_dependent_resampling':False,'training_steps':0,
        'gpu_instance_id':'gpu-instance-38e4d58d','gpu_start_requires_all_needed_templates_admitted':True,
        'per_task_infrastructure_failure_cancels_other_tasks':False,
        'same_environment_state_is_not_same_full_agent_decision_state':True}
    write_new(OUT/'freeze.json',result)
    print(json.dumps({'frozen_continuations':8,'frozen_new_sympy_rollouts':16,'freeze_sha256':sha(OUT/'freeze.json')}))


def audit():
    import httpx
    import importlib.metadata as metadata
    before=subprocess.check_output(['git','status','--porcelain'],cwd=P1,text=True)
    source_names=['alibaba_e2b.py','alibaba_images.py','sandbox_lifecycle.py','checkpoint.py','restore.py']
    result={'epoch':time.time(),'project1_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=P1,text=True).strip(),
        'project1_worktree_status_sha256':hashlib.sha256(before.encode()).hexdigest(),
        'reused_sources':{n:sha(P1/'src/adaptive_rollout'/n) for n in source_names},
        'versions':{n:metadata.version(n) for n in ('harbor','e2b')},
        'credential_presence':{n:bool(os.environ.get(n)) for n in ('E2B_API_KEY','E2B_API_URL',
            'ARE_ALIBABA_IMAGE_REGISTRY','ARE_TEMPLATE_REGISTRY_USERNAME','ARE_TEMPLATE_REGISTRY_PASSWORD')},
        'api_hostname':urlsplit(os.environ.get('E2B_API_URL','')).hostname,
        'gpu_instances':json.loads(subprocess.check_output([
            str(Path.home()/'gpu-autostart/.venv/bin/python'),'-c',
            'import json;from training.verified_platform import records,sanitized;print(json.dumps([sanitized(x) for x in records()]))'],cwd=ROOT,text=True))}
    assert all(x['State']=='Stopped' for x in result['gpu_instances'])
    with httpx.Client(base_url=os.environ['E2B_API_URL'],headers={'X-API-Key':os.environ['E2B_API_KEY']},
                      timeout=40,trust_env=False) as client:
        for route in ('/templates','/sandboxes'):
            response=client.get(route)
            info={'http_status':response.status_code}
            if response.is_success:
                data=response.json()
                info.update(response_type=type(data).__name__,count=len(data) if isinstance(data,list) else None)
                if route=='/templates' and isinstance(data,list):
                    write_new(RUN/'existing-template-index.json',[
                        {k:t.get(k) for k in ('templateID','aliases','builds','cpuCount','memoryMB')} for t in data])
            result[route]=info
    assert subprocess.check_output(['git','status','--porcelain'],cwd=P1,text=True)==before
    result['project1_unchanged']=True
    write_new(OUT/'provider-audit.json',result)
    print(json.dumps(result,indent=2))


def image_name(iid):
    from training.verified_swebench import image_name as original
    return original(iid)


def make_environment(iid,session,directory):
    from template_ready import ReadyAlibabaEnvironment
    from harbor.models.task.config import EnvironmentConfig,NetworkPolicy,NetworkMode
    from harbor.models.trial.paths import TrialPaths
    definition=RUN/'environment-definitions'/iid
    definition.mkdir(parents=True,exist_ok=True)
    dockerfile=definition/'Dockerfile'
    content='FROM '+image_name(iid)+'\nWORKDIR /testbed\n'
    if dockerfile.exists():assert dockerfile.read_text()==content
    else:dockerfile.write_text(content)
    environment=ReadyAlibabaEnvironment(environment_dir=definition,environment_name=iid,session_id=session,
        trial_paths=TrialPaths(trial_dir=directory),task_env_config=EnvironmentConfig(
            docker_image=image_name(iid),cpus=1,memory_mb=4096,workdir='/testbed'),
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),enable_environment_dir_upload=False)
    # The existing ACR credential grants the existing repository, not arbitrary
    # new per-instance repositories. Change only image-reference mapping; retain
    # project-one's template build, reconciliation, exec and transfer methods.
    identity=RUN/'preparation'/iid/'mirror-identity.json'
    if identity.exists():
        destination=json.loads(identity.read_text())['destination']
        environment.task_env_config.docker_image=destination
        environment.__dict__.pop('environment_id',None)
        environment._template_name=f"are-{environment.environment_id[:8]}-{hashlib.sha256(destination.encode()).hexdigest()[:8]}-v7"
    return environment


def mirror(iid):
    directory=RUN/'preparation'/iid
    directory.mkdir(parents=True,exist_ok=True)
    buildx=str(Path.home()/'.docker/cli-plugins/docker-buildx')
    source=image_name(iid)
    def manifest(ref,env=None):
        response=subprocess.run([buildx,'imagetools','inspect','--format','{{json .Manifest}}',ref],env=env,
            capture_output=True,check=True,timeout=120)
        data=json.loads(response.stdout)
        child=next((r['digest'] for r in data.get('manifests',[]) if r.get('platform',{}).get('architecture')=='amd64'),None)
        return {'manifest_sha256':data['digest'],
                'amd64_manifest_digest':child,'raw':data}
    initial=manifest(source)
    historical=OLD_RUN/'images'/iid/'identity.json'
    if historical.exists():
        expected=json.loads(historical.read_text())['immutable_image'].rsplit('@',1)[1]
        assert expected in (initial['manifest_sha256'],initial['amd64_manifest_digest']), 'Historical image drift'
    task_root=RUN/'mirror-input/v2/tasks'/iid
    task_root.mkdir(parents=True,exist_ok=True)
    (task_root/'task.toml').write_text('[environment]\ndocker_image = '+json.dumps(source)+'\n')
    prefix=os.environ['ARE_ALIBABA_IMAGE_REGISTRY']
    source_digest=initial['amd64_manifest_digest'] or initial['manifest_sha256']
    destination=prefix+'/swe-bench_pro-v2:tc-verified-'+source_digest.split(':')[1][:24]
    with tempfile.TemporaryDirectory(prefix='tc-verified-acr-',dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
        env={**os.environ,'DOCKER_CONFIG':tmp}
        with (directory/'mirror.log').open('a') as log:
            auth=subprocess.run(['docker','login',prefix.split('/')[0],'--username',os.environ['ARE_TEMPLATE_REGISTRY_USERNAME'],
                '--password-stdin'],input=os.environ['ARE_TEMPLATE_REGISTRY_PASSWORD'],env=env,text=True,
                stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60)
            assert auth.returncode==0,'Registry login rejected; credential contents omitted'
            # Same registry-copy mechanism as project-one alibaba_images.py,
            # with the small required destination-repository compatibility map.
            # Copy the exact amd64 child, not an attestation/unknown platform.
            pinned_source=source.rsplit(':',1)[0]+'@'+source_digest
            subprocess.run([buildx,'imagetools','create','--prefer-index=false','--tag',destination,pinned_source],env=env,
                stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
        target=manifest(destination,env)
        assert source_digest==(target['amd64_manifest_digest'] or target['manifest_sha256']),'Mirror child digest mismatch'
    result={'epoch':time.time(),'source':source,'source_manifest':initial,'destination':destination,
            'destination_manifest':target,'same_amd64_image':True,'credentials_persisted':False}
    write_new(directory/'mirror-identity.json',result)
    print(json.dumps({'event':'mirror_complete','task':iid,'same_amd64_image':True}),flush=True)
    return result


async def prepare_template(iid):
    import httpx
    from template_ready import template_info,wait_ready
    directory=RUN/'preparation'/iid
    directory.mkdir(parents=True,exist_ok=True)
    env=make_environment(iid,'prepare-'+iid,directory)
    with_identity=directory/'mirror-identity.json'
    assert with_identity.exists()
    async with httpx.AsyncClient(base_url=os.environ['E2B_API_URL'],headers={'X-API-Key':os.environ['E2B_API_KEY']},
                                  timeout=40,trust_env=False) as client:
        async def probe():return await template_info(client,env._template_name)
        info=await probe()
        if info is None:await asyncio.wait_for(env._create_template(),timeout=1200)
        info=await asyncio.wait_for(wait_ready(probe,env._event),timeout=1200)
        write_new(directory/'template-ready.json',info)
        print(json.dumps({'event':'template_ready','task':iid,'alias':info['alias'],'template_id':info['template_id']}),flush=True)
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['freeze','audit','prepare'])
    p.add_argument('--task')
    args=p.parse_args()
    configure()
    if args.command=='prepare':
        assert args.task in {e['instance_id'] for e in json.loads((RUN/'frozen-rollouts.json').read_text())}
        mirror(args.task)
        asyncio.run(prepare_template(args.task))
    else:{'freeze':freeze,'audit':audit}[args.command]()
