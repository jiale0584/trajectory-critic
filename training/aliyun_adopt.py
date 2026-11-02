"""Adopt the user-started 003 GPU. No instance Start operation is used here."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

from training.aliyun_verified import ROOT,RUN,OUT,OLD,configure
from training.verified_calibration import sha,write_new
from training.verified_platform import records,remote,TARGET,sanitized


def archive_prior_closeout():
    directory=OUT/'history/before-manual-gpu-adoption';directory.mkdir(parents=True,exist_ok=False)
    for name in ('session-result.json','shutdown-confirmation.json','sandbox-cleanup.json',
                 'credit-diagnostics.json','continuation-candidates.json','experiment-results.json',
                 'local-evidence-manifest.json','local-evidence-verification.json','REPORT.zh-CN.md'):
        path=OUT/name
        if path.exists():path.rename(directory/name)
    previous=RUN/'state-action-evidence.json'
    if previous.exists():previous.rename(RUN/'history/pre-adoption-state-action-evidence.json')
    snapshot=RUN/'source-snapshot/manual-gpu-adoption';snapshot.mkdir()
    paths=list((ROOT/'training').glob('aliyun_*.py'))+[ROOT/'training/verified_session.py']
    for path in paths:(snapshot/path.name).write_bytes(path.read_bytes())
    write_new(OUT/'adoption-source-manifest.json',{'epoch':time.time(),
        'files':{str(p.relative_to(ROOT)):sha(p) for p in paths},
        'parent_native_model_source_sha256':sha(ROOT/'training/verified_swebench.py'),
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})


def check_admission():
    freeze=json.loads((OUT/'freeze.json').read_text())
    assert sha(RUN/'frozen-rollouts.json')==freeze['rollouts_sha256']
    entries=json.loads((RUN/'frozen-rollouts.json').read_text())
    assert len(entries)==24 and not list((RUN/'rollouts').glob('*/admission.json'))
    for iid in dict.fromkeys(e['instance_id'] for e in entries):
        assert json.loads((RUN/'preparation'/iid/'template-ready.json').read_text())['status']=='ready'
        result=json.loads((RUN/'admission'/iid/'result.json').read_text())
        assert result['passed'] and result['baseline']['reward']==0 and result['positive_control']['reward']==1
    assert json.loads((OUT/'sandbox-concurrency-admission.json').read_text())['passed']
    assert json.loads((OUT/'checkpoint-restore-admission.json').read_text())['passed']


def publish():
    def git(*args,check=True):
        return subprocess.run(['git',*args],cwd=ROOT,capture_output=True,text=True,check=check)
    manifest=json.loads((OUT/'adoption-source-manifest.json').read_text())
    for name,digest in manifest['files'].items():assert sha(ROOT/name)==digest,name
    assert git('rev-parse','HEAD').stdout.strip()==manifest['source_commit']
    assert git('diff','--cached','--quiet',check=False).returncode==0
    write_new(RUN/'adoption-publication-review.json',{'status':git('status','--short').stdout,
        'diff':git('diff').stdout,'log':git('log','--oneline','-10').stdout})
    paths=[str(p.relative_to(ROOT)) for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.json','.md') and p.stat().st_size<2_000_000]
    paths+=['training/aliyun_adopt.py','training/aliyun_session.py','training/verified_session.py','training/aliyun_report.py']
    git('add','--',*paths)
    write_new(RUN/'adoption-staged-review.json',{'diff':git('diff','--cached').stdout})
    git('commit','-m','Record manually adopted GPU rollouts and Verified credit diagnostics')
    write_new(RUN/'adoption-publication-result.json',{'epoch':time.time(),'commit':git('rev-parse','HEAD').stdout.strip()})


def main():
    from training import aliyun_session as session
    check_admission()
    record=next(x for x in records() if x['UHostId']==TARGET)
    assert record['State']=='Running','Wait for the user-started instance; never issue Start'
    archive_prior_closeout()
    write_new(OUT/'gpu-adoption.json',{'epoch':time.time(),'instance_id':TARGET,
        'source':'user_manual_start_explicitly_authorized','official_start_epoch':record['StartTime'],
        'observed':sanitized(record),'start_api_calls':0,'stop_before_collection':False,
        'automatic_restarts_allowed':False})
    session.status('adopting_user_running_gpu',gpu_started_by_agent=False,completed_rollouts=0)
    deadline=time.monotonic()+900
    while True:
        try:
            probe=json.loads(remote(TARGET,'''import subprocess
code="import torch,json;assert torch.cuda.is_available();p=torch.cuda.get_device_properties(0);assert p.total_memory>=47*1024**3;print(json.dumps({'cuda':torch.version.cuda,'name':p.name,'bytes':p.total_memory,'ssh_ready':True}))"
print(subprocess.check_output(['/workspace/verified-vllm-venv/bin/python','-c',code],text=True))''',timeout=45,read_only=True))
            write_new(OUT/'adoption-gpu-readiness.json',probe);break
        except Exception:
            if time.monotonic()>=deadline:raise
            threading.Event().wait(10)
    session.status('launching_inference_on_adopted_gpu',gpu_start_api_calls=0)
    session.launch_inference_service(time.time())
    payload={'model':'ricdomolm/mini-coder-4b','messages':[{'role':'user','content':'Reply with READY.'}],
             'max_tokens':16,'temperature':.7,'top_p':.8,'top_k':20,'seed':20261029,'logprobs':True}
    request=urllib.request.Request('http://127.0.0.1:18003/v1/chat/completions',
        data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=180) as response:result=json.load(response)
    assert result.get('choices') and result['usage']['completion_tokens']>0
    write_new(OUT/'real-inference-admission.json',{'epoch':time.time(),'request':payload,'response':result,
              'kind':'readiness_not_actor_rollout','gpu_start_api_calls':0})
    session.status('collecting_frozen_rollouts',gpu_adopted=True,agent_workers=4,completed_rollouts=0)
    with (RUN/'rollouts.log').open('x') as log:
        proc=subprocess.Popen([sys.executable,'-u','-B','-m','training.aliyun_rollouts'],cwd=ROOT,
             stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_new(OUT/'actor-workers-launch.json',{'epoch':time.time(),'pid':proc.pid,'workers':4,
            'frozen_rollouts':24,'independent_agent_sandboxes':True})
        assert proc.wait()==0,'Collection process failed; preserve evidence for recovery'
    # All model/tool data are now on the local persistent filesystem. Verify the
    # remote inference evidence before stopping the user-authorized GPU.
    from adaptive_rollout.sandbox_lifecycle import cleanup_alibaba_sandboxes
    from training.aliyun_verified import EXPERIMENT
    cleanup=cleanup_alibaba_sandboxes(EXPERIMENT,dict(os.environ))
    write_new(OUT/'sandbox-cleanup.json',{'epoch':time.time(),**cleanup})
    assert cleanup.get('remaining')==0
    session.status('exporting_gpu_evidence_before_shutdown')
    session.export_and_stop(stop_after_verified_export=True)
    subprocess.run([sys.executable,'-B','-m','training.aliyun_credit_diagnostics','analyze'],check=True,cwd=ROOT)
    write_new(OUT/'session-result.json',{'epoch':time.time(),'error':None,'gpu_start_count':0,
        'gpu_adopted_from_user':True,'training_steps':0,'sandbox_cleanup':cleanup})
    from training.aliyun_report import report
    from training import verified_session as packager
    report()
    packager.ROOT=ROOT;packager.RUN=RUN;packager.OUT=OUT
    packager.package(archive_name='collection-evidence.tar.gz')
    session.status('collection_finished',gpu_adopted=True,training_steps=0)
    publish()


def launch():
    assert not (OUT/'gpu-adoption-launch.json').exists(),'Existing adoption must be inspected, not duplicated'
    with (RUN/'gpu-adoption-controller.log').open('x') as log:
        proc=subprocess.Popen([sys.executable,'-u','-B','-m','training.aliyun_adopt'],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write_new(OUT/'gpu-adoption-launch.json',{'epoch':time.time(),'pid':proc.pid,'start_api_calls':0})
    subprocess.Popen(['caffeinate','-i','-w',str(proc.pid)],stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    print(json.dumps({'adoption_controller_pid':proc.pid,'start_api_calls':0}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true');args=parser.parse_args()
    configure()
    if args.launch:launch()
    else:
        with (RUN/'gpu-adoption.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:main()
            except Exception as exc:
                from training.aliyun_session import status
                write_new(OUT/'gpu-adoption-failure.json',{'epoch':time.time(),'error_type':type(exc).__name__,
                    'error':str(exc)[:2000],'gpu_retained_for_recovery':True,'automatic_restart':False})
                (RUN/'gpu-adoption-exception.txt').write_text(traceback.format_exc())
                status('adoption_exception_gpu_retained',error=type(exc).__name__+': '+str(exc))
                raise
