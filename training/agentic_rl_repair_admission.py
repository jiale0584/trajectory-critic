"""One finite repair of two proven admission defects, then resume RL004."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import subprocess
import sys
import time

from training.agentic_rl import ROOT, RUN, OUT, CACHE, configure_shared, load, prepare_task
from training.verified_calibration import sha, write_new


def main():
    with (RUN/'admission-repair.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        configure_shared()
        targets=('psf__requests-2317','sphinx-doc__sphinx-9698')
        history=RUN/'preparation-history'/('targeted-'+str(time.time_ns()))
        history.mkdir(parents=True)
        for iid in targets:
            source=CACHE/'admission'/iid
            if (source/'result.json').exists() and load(source/'result.json')['passed']:continue
            if source.exists():
                import os
                import httpx
                for provenance in source.glob('*/sandbox/sandbox-source.json'):
                    with httpx.Client(base_url=os.environ['E2B_API_URL'],headers={'X-API-Key':os.environ['E2B_API_KEY']},timeout=30,trust_env=False) as client:
                        response=client.delete('/sandboxes/'+load(provenance)['sandbox_id'])
                        assert response.status_code in (200,204,404)
                source.rename(history/iid)
        write_new(history/'repair.json',dict(epoch=time.time(),tasks=targets,
            reason='Offline pinned build wheels and exact checkout import for Requests; per-test pytest reporting for official Sphinx parser',
            source_sha256=sha(ROOT/'training/aliyun_verified_backend.py'),
            existing_rollouts_changed=False,frozen_protocol_changed=False))
        with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(prepare_task,targets))
        write_new(history/'result.json',dict(tasks=rows,passed=all(r['passed'] for r in rows)))
        if not all(r['passed'] for r in rows):raise RuntimeError('Targeted admission repair blocked; inspect '+str(history))
        from training.agentic_rl_session import wait_preparation
        wait_preparation()
        subprocess.run([sys.executable,'-B','-m','training.agentic_rl_session','--resume-controller'],cwd=ROOT,check=True)


if __name__=='__main__':main()
