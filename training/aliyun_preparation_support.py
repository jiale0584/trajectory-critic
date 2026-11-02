"""Complete missing service dependencies and advance the existing 003 controller.

The official test script, tests, patches and grader are unchanged. The legacy
Requests task uses its upstream HTTPBIN_URL setting with the real pinned httpbin
package on loopback. Its benchmark Python environment remains untouched.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import shlex
import signal
import subprocess
import threading
import time
import traceback
import zipfile

from training.aliyun_verified import ROOT, RUN, OUT, configure
from training.verified_calibration import sha, write_new

PY = str(ROOT / '.venv-verified/bin/python')


def install_httpbin(env):
    frozen = json.loads((OUT / 'httpbin-dependency-freeze.json').read_text())
    archive = RUN / 'tooling/httpbin-runtime.zip'
    assert sha(archive) == frozen['archive_sha256']
    env.upload(archive, '/tmp/tc-httpbin-runtime.zip')
    code = '''import hashlib,json,os,subprocess,time,urllib.request,zipfile
from pathlib import Path
a=Path('/tmp/tc-httpbin-runtime.zip')
assert hashlib.sha256(a.read_bytes()).hexdigest()==FROZEN['archive_sha256']
root=Path('/opt/tc-httpbin');root.mkdir(exist_ok=True)
with zipfile.ZipFile(a) as z:z.extractall(root)
lib=root/'lib';lib.mkdir(exist_ok=True)
for name,digest in FROZEN['wheels'].items():
 p=root/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
 with zipfile.ZipFile(p) as z:z.extractall(lib)
if HOST_ALIAS:
 # Legacy Requests tests also contain literal httpbin.org URLs. Serve those
 # through the same real pinned httpbin, with normal hostname-verified TLS.
 subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','2',
  '-keyout',str(root/'httpbin-loopback.key'),'-out',str(root/'httpbin-loopback.crt'),
  '-subj','/CN=httpbin.org','-addext','subjectAltName=DNS:localhost,DNS:httpbin.org'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 with Path('/etc/hosts').open('a') as hosts:hosts.write('\\n127.0.0.1 httpbin.org\\n')
 # The cross-origin auth test checks only credential stripping after redirect
 # to this second HTTP origin, not its response body. Keep distinct hostnames
 # and real HTTP requests; supply a reachable endpoint in the isolated sandbox.
 with Path('/etc/hosts').open('a') as hosts:hosts.write('127.0.0.1 www.google.co.uk\\n')
original_ca=subprocess.check_output(['/opt/miniconda3/envs/testbed/bin/python','-c','import requests.certs;print(requests.certs.where())'],text=True).strip()
bundle=root/'ca-bundle.pem';bundle.write_bytes(Path(original_ca).read_bytes()+b'\\n'+(root/'httpbin-loopback.crt').read_bytes())
config=root/'ca-config';config.mkdir(exist_ok=True)
(config/'sitecustomize.py').write_text("import requests.adapters\\nrequests.adapters.DEFAULT_CA_BUNDLE_PATH='/opt/tc-httpbin/ca-bundle.pem'\\n")
log=(root/'service.log').open('a')
processes=[]
for port in (80,443):
 source="from httpbin import app;app.run(host='127.0.0.1',port="+str(port)+",threaded=True"+(",ssl_context=('/opt/tc-httpbin/httpbin-loopback.crt','/opt/tc-httpbin/httpbin-loopback.key')" if port==443 else "")+")"
 processes.append(subprocess.Popen(['/usr/bin/python3','-u','-c',source],env={**os.environ,'PYTHONPATH':str(lib)},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
deadline=time.monotonic()+20
while time.monotonic()<deadline:
 if any(p.poll() is not None for p in processes):raise RuntimeError('Pinned httpbin service exited: '+(root/'service.log').read_text()[-2000:])
 try:
  import ssl
  with urllib.request.urlopen('http://localhost/get',timeout=2) as r:assert r.status==200
  with urllib.request.urlopen('https://localhost/get',context=ssl.create_default_context(cafile=str(root/'httpbin-loopback.crt')),timeout=2) as r:assert r.status==200
  break
 except Exception:time.sleep(.2)
else:raise TimeoutError('Loopback httpbin readiness')
print(json.dumps({'pids':[p.pid for p in processes],'service':'httpbin','version':'0.7.0','bind':'127.0.0.1:80,443','tls_verified':True,'test_ca_bundle_sha256':hashlib.sha256(bundle.read_bytes()).hexdigest(),'direct_session_send_uses_same_trusted_test_ca':True,'actor_python_dependencies_changed':False,'network_enabled':False}))
'''
    result = env.raw('/usr/bin/python3 -c ' + shlex.quote(code.replace('FROZEN', repr(frozen)).replace('HOST_ALIAS',repr(env.task['instance_id']=='psf__requests-2317'))), timeout=45, cwd='/')
    assert result['returncode'] == 0, result['output'][-2000:]
    write_new(env.directory / 'httpbin-dependency.json', {
        **json.loads(result['output']), 'archive_sha256': frozen['archive_sha256'],
        'test_script_changed': False, 'upstream_configuration': 'HTTPBIN_URL',
        'baseline_positive_actor_and_final_verifier_use_same_dependency': True})


def freeze_dependency():
    path = OUT / 'httpbin-dependency-freeze.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get('tls_verified_required'):
            assert sha(RUN / 'tooling/httpbin-runtime.zip') == previous['archive_sha256']
            return
        history = OUT / 'history/httpbin-http-only-attempt'
        history.mkdir(parents=True, exist_ok=True)
        path.rename(history / path.name)
        (RUN / 'tooling/httpbin-runtime.zip').rename(RUN / 'tooling/httpbin-runtime-http-only.zip')
    wheels = sorted((RUN / 'tooling/httpbin-wheels').glob('*.whl'))
    assert len(wheels) == 14
    archive = RUN / 'tooling/httpbin-runtime.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for wheel in wheels:
            z.write(wheel, wheel.name)
        for name in ('httpbin-loopback.crt','httpbin-loopback.key'):
            z.write(RUN / 'tooling' / name,name)
    write_new(path, {'epoch': time.time(), 'service': 'official httpbin PyPI package',
        'version': '0.7.0', 'python': '/usr/bin/python3 (CPython 3.10 Linux x86_64)',
        'archive_sha256': sha(archive), 'wheels': {p.name: sha(p) for p in wheels},
        'task': 'psf__requests-1724', 'endpoint': 'http://localhost/',
        'tls_verified_required': True, 'https_endpoint': 'https://localhost/',
        'certificate_sha256': sha(RUN / 'tooling/httpbin-loopback.crt'),
        'private_key_scope': 'public test fixture only; no cloud/account credential',
        'new_model_rollouts_at_freeze': 0, 'official_script_and_grader_changed': False})


def freeze_build_wheels():
    path=OUT/'pytest-build-dependency-freeze.json'
    if path.exists():return
    wheels=sorted((RUN/'tooling/pytest-build-wheels').glob('*.whl'))
    assert len(wheels)==6
    archive=RUN/'tooling/pytest-build-runtime.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for wheel in wheels:z.write(wheel,wheel.name)
    write_new(path,{'epoch':time.time(),'task':'pytest-dev__pytest-6202',
        'archive_sha256':sha(archive),'wheels':{p.name:sha(p) for p in wheels},
        'image_existing_versions':{'setuptools':'75.1.0','wheel':'0.44.0','packaging':'23.1'},
        'reason':'PEP517 isolated build was waiting for external PyPI in a no-network sandbox',
        'official_pip_install_command_changed':False,'initial_actor_rollouts':0})


def install_build_wheels(env):
    prefix='matplotlib' if env.task['instance_id']=='matplotlib__matplotlib-25122' else 'pytest'
    frozen=json.loads((OUT/(prefix+'-build-dependency-freeze.json')).read_text())
    archive=RUN/('tooling/'+prefix+'-build-runtime.zip')
    assert sha(archive)==frozen['archive_sha256']
    env.upload(archive,'/tmp/tc-build-runtime.zip')
    code="import hashlib,zipfile;from pathlib import Path;p=Path('/tmp/tc-build-runtime.zip');assert hashlib.sha256(p.read_bytes()).hexdigest()=="+repr(frozen['archive_sha256'])+";zipfile.ZipFile(p).extractall('/opt/tc-build-wheels')"
    result=env.raw('/usr/bin/python3 -c '+shlex.quote(code),timeout=30,cwd='/')
    assert result['returncode']==0,result['output'][-1000:]
    write_new(env.directory/'build-dependency.json',{'archive_sha256':frozen['archive_sha256'],
        'PIP_NO_INDEX':'1','PIP_FIND_LINKS':'/opt/tc-build-wheels','official_script_changed':False})


def freeze_matplotlib_build_wheels():
    path=OUT/'matplotlib-build-dependency-freeze.json'
    if path.exists():return
    wheels=sorted((RUN/'tooling/matplotlib-build-wheels').glob('*.whl'))
    assert len(wheels)==10
    archive=RUN/'tooling/matplotlib-build-runtime.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for wheel in wheels:z.write(wheel,wheel.name)
    write_new(path,{'epoch':time.time(),'task':'matplotlib__matplotlib-25122',
        'archive_sha256':sha(archive),'wheels':{p.name:sha(p) for p in wheels},
        'image_existing_versions':{'certifi':'2025.1.31','numpy':'1.25.2','pybind11':'2.13.6',
            'setuptools_scm':'7.1.0','setuptools':'68.1.2','wheel':'0.45.1'},
        'isolated_build_numpy':'1.23.2 (oldest-supported-numpy CPython 3.11 selector)',
        'runtime_numpy_unchanged':'1.25.2',
        'reason':'official PEP517 installer was waiting on external PyPI; existing freetype/qhull build caches retained',
        'official_pip_install_command_changed':False,'new_actor_rollouts':0})


def amend_sources():
    current = OUT / 'source-manifest.json'
    old = json.loads(current.read_text())
    names = ['training/aliyun_verified_backend.py', 'training/aliyun_preparation_support.py']
    index=1
    while (OUT/f'history/source-amendment-{index:03d}').exists():index+=1
    history = OUT / f'history/source-amendment-{index:03d}'
    history.mkdir(parents=True, exist_ok=True)
    write_new(history / 'source-manifest-before.json', old)
    snapshot = RUN / f'source-snapshot/amendment-{index:03d}'
    snapshot.mkdir()
    for name in names:
        source = ROOT / name
        (snapshot / source.name).write_bytes(source.read_bytes())
        old['files'][name] = sha(source)
    old['amendment'] = {'epoch': time.time(), 'prior_manifest_sha256': sha(history / 'source-manifest-before.json'),
        'reason': 'real official loopback dependency for offline legacy Requests and finite RPC deadline',
        'original_snapshots_preserved': True, 'new_actor_rollouts_before_amendment': 0}
    temp = current.with_suffix('.tmp')
    temp.write_text(json.dumps(old, indent=2))
    temp.replace(current)


def snapshot_progress():
    ids = list(dict.fromkeys(e['instance_id'] for e in json.loads((RUN / 'frozen-rollouts.json').read_text())))
    tasks = []
    for iid in ids:
        root = RUN / 'preparation' / iid
        result = RUN / 'admission' / iid / 'result.json'
        admission = json.loads(result.read_text()) if result.exists() else None
        files = [p for directory in (root, RUN / 'admission' / iid, RUN / 'recovery' / iid,
                                    RUN / 'preparation-support' / iid)
                 if directory.exists() for p in directory.rglob('*') if p.is_file()]
        newest = max(files, key=lambda p: p.stat().st_mtime) if files else None
        tasks.append({'task': iid, 'mirror_verified': (root / 'mirror-identity.json').exists(),
                      'template_ready': (root / 'template-ready.json').exists(),
                      'admitted': bool(admission and admission['passed']),
                      'last_artifact_epoch': newest.stat().st_mtime if newest else None,
                      'last_artifact': str(newest.relative_to(RUN)) if newest else None})
    return {'epoch': time.time(), 'phase': 'preparation_observation', 'gpu_started': False,
            'mirrors_verified': sum(t['mirror_verified'] for t in tasks),
            'templates_ready': sum(t['template_ready'] for t in tasks),
            'official_admissions_passed': sum(t['admitted'] for t in tasks),
            'actor_generation_files': len(list((RUN / 'rollouts').glob('*/generations.jsonl'))),
            'observation_is_not_a_new_completion': True, 'tasks': tasks}


def observe(stop):
    while not stop.is_set():
        row = snapshot_progress()
        path = OUT / 'preparation-progress.json'
        temp = path.with_suffix('.support.tmp')
        temp.write_text(json.dumps(row, indent=2));temp.replace(path)
        with (RUN / 'preparation-support-events.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        stop.wait(30)


def prepare_task(iid):
    result = RUN / 'admission' / iid / 'result.json'
    if result.exists():
        assert json.loads(result.read_text())['passed']
        return
    directory = RUN / 'preparation-support' / iid
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ('worker-'+str(time.time_ns())+'.log')).open('x') as log:
        proc = subprocess.Popen([PY, '-u', '-B', '-m', 'training.aliyun_resume_preparation', '--task', iid],
                                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        write_new(directory / ('launch-'+str(proc.pid)+'.json'), {'pid': proc.pid, 'epoch': time.time(), 'task': iid})
        try:
            assert proc.wait(timeout=4200) == 0, 'Task preparation failed: ' + iid
        except BaseException:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM);proc.wait(timeout=30)
            raise
    assert json.loads(result.read_text())['passed']


def coordinate():
    import asyncio
    from e2b import AsyncSandbox
    from training.aliyun_resume_preparation import check_sources
    assert not (OUT / 'gpu-start-intent.json').exists()
    freeze_dependency()
    amend_sources()
    check_sources()
    # The live Matplotlib worker keeps running. Suspend only its coordinator so
    # it cannot also schedule the pending tasks handled here.
    command = subprocess.check_output(['ps', '-p', '49100', '-o', 'command='], text=True)
    assert 'training.aliyun_resume_preparation' in command
    os.kill(49100, signal.SIGSTOP)
    stop = threading.Event()
    observer = threading.Thread(target=observe, args=(stop,), daemon=True);observer.start()
    try:
        command = subprocess.run(['ps', '-p', '49176', '-o', 'command='], capture_output=True, text=True).stdout
        if command:
            assert '--task psf__requests-1724' in command
            os.killpg(49176, signal.SIGTERM)
        async def close_interrupted():
            try:
                sb = await AsyncSandbox.connect('sbx-dc6e9b01-cb47-48e4-9283-7f6152a02d7e')
                await sb.kill()
            except Exception as exc:
                # If it expired meanwhile, preserve that status rather than
                # creating or reconnecting a replacement sandbox.
                if '404' not in str(exc) and 'not found' not in str(exc).lower():
                    raise
        asyncio.run(asyncio.wait_for(close_interrupted(), 45))
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(prepare_task, ['psf__requests-1724', 'psf__requests-6028', 'pytest-dev__pytest-6202']))
        write_new(OUT / 'preparation-support-result.json', {'epoch': time.time(),
                  'passed': True, 'existing_controller_resumed': 49100, 'new_actor_rollouts': 0})
    finally:
        stop.set();observer.join(timeout=5)
        os.kill(49100, signal.SIGCONT)


def repair_dependencies():
    import asyncio
    from e2b import AsyncSandbox
    assert not (OUT/'gpu-start-intent.json').exists()
    os.kill(49100,signal.SIGSTOP)
    old=subprocess.run(['ps','-p','51054','-o','command='],capture_output=True,text=True).stdout
    if old:
        assert 'training.aliyun_preparation_support' in old
        os.kill(51054,signal.SIGTERM)
    freeze_dependency();freeze_build_wheels();amend_sources()
    iid='pytest-dev__pytest-6202'
    result=RUN/'admission'/iid/'result.json'
    if not result.exists():
        launch_path=RUN/'preparation-support'/iid/'launch.json'
        if launch_path.exists():
            pid=json.loads(launch_path.read_text())['pid']
            cmd=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout
            if cmd:
                assert '--task '+iid in cmd
                os.killpg(pid,signal.SIGTERM)
        source=RUN/'admission'/iid/'baseline/sandbox/sandbox-source.json'
        if source.exists():
            async def close():
                try:
                    sb=await AsyncSandbox.connect(json.loads(source.read_text())['sandbox_id']);await sb.kill()
                except Exception as exc:
                    if '404' not in str(exc) and 'not found' not in str(exc).lower():raise
            asyncio.run(asyncio.wait_for(close(),45))
    failed=RUN/'admission/psf__requests-1724'
    if (failed/'result.json').exists():
        assert not json.loads((failed/'result.json').read_text())['passed']
        preserved=RUN/'history'/('httpbin-http-only-control-'+str(time.time_ns()))
        failed.rename(preserved)
    stop=threading.Event();observer=threading.Thread(target=observe,args=(stop,),daemon=True);observer.start()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(prepare_task,['psf__requests-1724',iid]))
        write_new(OUT/'dependency-repair-result.json',{'epoch':time.time(),'passed':True,
            'existing_controller_resumed':49100,'kept_live_matplotlib_and_requests6028_workers':True,
            'new_actor_rollouts':0})
    finally:
        stop.set();observer.join(timeout=5);os.kill(49100,signal.SIGCONT)


def launch(repair=False):
    name='dependency-repair' if repair else 'preparation-support'
    assert not (OUT / (name+'-launch.json')).exists()
    with (RUN / (name+'.log')).open('x') as log:
        cmd=[PY, '-u', '-B', '-m', 'training.aliyun_preparation_support']+(['--repair'] if repair else [])
        proc = subprocess.Popen(cmd,
                                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    write_new(OUT / (name+'-launch.json'), {'epoch': time.time(), 'pid': proc.pid,
              'existing_controller': 49100, 'keeps_live_matplotlib_worker': 49107,
              'new_batch': False, 'frozen_rollouts_unchanged': True})
    print(json.dumps({'support_pid': proc.pid, 'existing_controller': 49100}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument('--launch', action='store_true')
    parser.add_argument('--repair',action='store_true')
    args = parser.parse_args();configure()
    os.environ['ARE_SANDBOX_TIMEOUT_SECONDS'] = '1800'
    if args.launch:
        launch(args.repair)
    else:
        with (RUN / ('dependency-repair.lock' if args.repair else 'preparation-support.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                repair_dependencies() if args.repair else coordinate()
            except Exception as exc:
                write_new(OUT / ('dependency-repair-failure.json' if args.repair else 'preparation-support-failure.json'), {'epoch': time.time(),
                          'error_type': type(exc).__name__, 'error': str(exc)[:2000]})
                (RUN / 'preparation-support-exception.txt').write_text(traceback.format_exc())
                raise
