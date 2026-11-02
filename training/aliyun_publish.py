"""Commit only verified 003 reports after cleanup; user requested final commits."""
import hashlib
import json
from pathlib import Path
import subprocess
import threading
import time

from training.aliyun_verified import ROOT,OUT,RUN


def git(*args,check=True):
    return subprocess.run(['git',*args],cwd=ROOT,capture_output=True,text=True,check=check)


def main():
    from dotenv import dotenv_values
    expected=git('rev-parse','HEAD').stdout.strip()
    deadline=time.monotonic()+12*3600
    try:
        while time.monotonic()<deadline:
            state=json.loads((OUT/'session-status.json').read_text()) if (OUT/'session-status.json').exists() else {}
            if state.get('phase') in ('collection_finished','closed_with_exception') and (OUT/'local-evidence-verification.json').exists():break
            threading.Event().wait(20)
        else:raise TimeoutError('Finite publication deadline; no compute started')
        proof=json.loads((OUT/'local-evidence-verification.json').read_text())
        assert proof['all_sha256_verified'] and proof['gzip_crc_verified'] and not proof['secret_scan_matches']
        with Path(proof['archive_path']).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==proof['sha256']
        shutdown=json.loads((OUT/'shutdown-confirmation.json').read_text())
        assert next(r for r in shutdown['instances'] if r['UHostId']=='gpu-instance-38e4d58d')['State']=='Stopped'
        assert json.loads((OUT/'sandbox-cleanup.json').read_text()).get('remaining')==0
        assert git('rev-parse','HEAD').stdout.strip()==expected,'HEAD changed; preserve report for manual review'
        assert git('diff','--cached','--quiet',check=False).returncode==0,'Other staged work; do not publish automatically'
        sources=json.loads((OUT/'source-manifest.json').read_text())['files']
        for name,digest in sources.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
        paths=[p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.json','.md') and p.stat().st_size<2_000_000]
        env=dotenv_values(Path.home()/'secrets.env',interpolate=False)
        secrets=[v.encode() for k,v in env.items() if v and len(v)>=12 and any(x in k.upper() for x in ('KEY','TOKEN','SECRET','PASSWORD'))]
        for path in paths:assert not any(value in path.read_bytes() for value in secrets),'Secret found; leave outside Git'
        review={name:git(*command).stdout for name,command in {'status':['status','--short'],
            'diff':['diff'],'log':['log','--oneline','-10']}.items()}
        (RUN/'publication-review.json').write_text(json.dumps(review,indent=2))
        git('add','--',*(str(p.relative_to(ROOT)) for p in paths))
        review['staged_diff']=git('diff','--cached').stdout
        (RUN/'publication-review.json').write_text(json.dumps(review,indent=2))
        assert git('diff','--cached','--quiet',check=False).returncode!=0,'No empty commit'
        git('commit','-m','Record Alibaba Verified continuation and multiseed credit diagnostics')
        (RUN/'publication-result.json').write_text(json.dumps({'epoch':time.time(),
            'commit':git('rev-parse','HEAD').stdout.strip(),'phase':state['phase'],'gpu_stopped':True,'training_steps':0},indent=2))
    except Exception as exc:
        (RUN/'publication-failure.json').write_text(json.dumps({'epoch':time.time(),'type':type(exc).__name__,'error':str(exc)}))
        subprocess.run(['osascript','-e','display notification "003 report publication needs review; see publication-failure.json." with title "Trajectory Critic"'],capture_output=True)
        raise


if __name__=='__main__':main()
