"""Bounded, single-owner recovery of interrupted 003 preparation and controller.

Never resample a rollout or overwrite a completed admission. Reuse the original
session, recorder, verifier, shutdown, analysis and publication implementations.
"""
import argparse
import asyncio
import fcntl
import json
import os
import signal
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from training.aliyun_verified import ROOT, RUN, OUT, OLD_RUN, configure, prepare_template
from training.verified_calibration import sha, write_new

PY = str(ROOT / '.venv-verified/bin/python')


def load(path):
    return json.loads(path.read_text())


def control(task, label, patch, directory):
    """Reuse durable official reports; archive only an interrupted control."""
    from training.aliyun_verified_backend import independent_verify
    target = directory / label
    receipt = directory / (label + '-receipt.json')
    if receipt.exists():
        return load(receipt)
    report = target / 'report.json'
    if report.exists():
        row = load(report)[task['instance_id']]
        result = {'valid': True, 'reward': int(row['resolved']), 'report': row,
                  'test_script_sha256': sha(target / 'eval.sh')}
    else:
        if target.exists():
            history = RUN / 'history' / 'recovery-interrupted-controls'
            history.mkdir(parents=True, exist_ok=True)
            target.rename(history / (task['instance_id'] + '-' + label + '-' + str(time.time_ns())))
        result = independent_verify(task, patch, target)
    write_new(receipt, result)
    return result


def prepare(iid):
    from training.aliyun_canary import local_mirror
    result_path = RUN / 'admission' / iid / 'result.json'
    if result_path.exists():
        assert load(result_path)['passed'], 'Completed failed admission requires review'
        return
    local_mirror(iid)
    if not (RUN / 'preparation' / iid / 'template-ready.json').exists():
        asyncio.run(prepare_template(iid))
    task = next(t for t in load(OLD_RUN / 'frozen-evaluation-data.json') if t['instance_id'] == iid)
    directory = result_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    baseline = control(task, 'baseline', '', directory)
    positive = control(task, 'positive', task['patch'], directory)
    passed = baseline['valid'] and baseline['reward'] == 0 and positive['valid'] and positive['reward'] == 1
    write_new(result_path, {'epoch': time.time(), 'instance_id': iid, 'base_commit': task['base_commit'],
                           'baseline': baseline, 'positive_control': positive, 'passed': passed,
                           'model_calls': 0, 'gpu_started': False, 'official_test_patch_isolated': True})
    assert passed, 'Official environment equivalence controls failed'


def retry_task(iid):
    result = RUN / 'admission' / iid / 'result.json'
    if result.exists():
        return {'task': iid, 'passed': load(result)['passed'], 'reused': True}
    for attempt in range(1, 3):
        directory = RUN / 'recovery' / iid
        directory.mkdir(parents=True, exist_ok=True)
        log = directory / f'attempt-{attempt}.log'
        # A fixed attempt pathname also prevents an accidental second coordinator
        # from repeating an interrupted attempt without explicit investigation.
        with log.open('x') as stream:
            proc = subprocess.Popen([PY, '-u', '-B', '-m', 'training.aliyun_resume_preparation', '--task', iid],
                                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=4200)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
                return {'task': iid, 'passed': False, 'error': 'finite preparation deadline'}
        if result.exists():
            return {'task': iid, 'passed': load(result)['passed'], 'attempt': attempt}
        if code == 0:
            raise RuntimeError('Preparation exited without a durable result')
        threading.Event().wait(10)
    return {'task': iid, 'passed': False, 'error': 'two finite transport attempts failed'}


def check_sources():
    manifest = load(OUT / 'source-manifest.json')
    for name, digest in manifest['files'].items():
        assert sha(ROOT / name) == digest, name
    assert sha(ROOT / 'training/verified_swebench.py') == manifest['parent_native_model_source_sha256']


def run():
    from training.verified_platform import records, TARGET
    import training.aliyun_session as session
    import training.aliyun_report as report
    check_sources()
    assert not (OUT / 'gpu-start-intent.json').exists(), 'Never automatically restart an attempted GPU session'
    assert not list((RUN / 'rollouts').glob('*/admission.json')), 'Never repeat a started rollout'
    assert next(x for x in records() if x['UHostId'] == TARGET)['State'] == 'Stopped'
    ids = list(dict.fromkeys(e['instance_id'] for e in load(RUN / 'frozen-rollouts.json')))
    assert len(ids) == 10
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(retry_task, ids))
    write_new(OUT / 'recovery-preparation-results.json', {'epoch': time.time(), 'tasks': rows,
              'all_ten_passed': all(r['passed'] for r in rows), 'gpu_started': False})
    assert all(r['passed'] for r in rows), 'Incomplete preparation: GPU remains off'
    assert load(OUT / 'canary-result.json')['passed']
    assert load(OUT / 'checkpoint-restore-admission.json')['passed']
    for iid in ids:
        assert load(RUN / 'preparation' / iid / 'template-ready.json')['status'] == 'ready'
        assert load(RUN / 'admission' / iid / 'result.json')['passed']
    gate = OUT / 'template-admission-results.json'
    if not gate.exists():
        write_new(gate, {'epoch': time.time(), 'tasks': rows, 'gpu_started': False,
                         'all_ten_required': True, 'recovered_without_repeating_successes': True})
    # Reuse the immutable source snapshot, rather than recreating or replacing it.
    report.source_snapshot = check_sources
    # Original wait_preparation now sees ten passed admissions, not a partial set.
    # Original start_service still runs the four-sandbox quota and live price gates.
    session.main()


def launch():
    check_sources()
    assert not (OUT / 'recovery-launch.json').exists(), 'Recovery already launched'
    # Both replaced processes are pre-collection only. The preparation worker's
    # sole remaining sandbox was independently observed as 404 after its TTL.
    for pid, expected in ((40686, 'training.aliyun_canary'), (44313, 'training.aliyun_session')):
        command = subprocess.run(['ps', '-p', str(pid), '-o', 'command='],
                                 capture_output=True, text=True, check=False).stdout
        if command:
            assert expected in command, 'PID identity changed'
            os.kill(pid, signal.SIGTERM)
            if pid == 44313:
                os.kill(pid, signal.SIGCONT)
    for pid in (40686, 44313):
        for _ in range(30):
            result = subprocess.run(['ps', '-p', str(pid), '-o', 'state='], capture_output=True, text=True)
            if not result.stdout.strip() or result.stdout.strip().startswith('Z'):
                break
            threading.Event().wait(1)
        else:
            raise RuntimeError('Previous controller did not exit; recovery not launched')
    source = ROOT / 'training/aliyun_resume_preparation.py'
    (RUN / 'source-snapshot/aliyun_resume_preparation.py').write_bytes(source.read_bytes())
    with (RUN / 'recovery-controller.log').open('x') as log:
        proc = subprocess.Popen([PY, '-u', '-B', '-m', 'training.aliyun_resume_preparation'],
                                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    write_new(OUT / 'recovery-launch.json', {'epoch': time.time(), 'pid': proc.pid,
              'replaced_pids': [40686, 44313], 'publication_pid_retained': 44314,
              'source_sha256': sha(source), 'python': PY, 'ucloud_sdk_version': '0.11.150',
              'gpu_start_requires_all_ten_admitted': True, 'automatic_restart': False})
    subprocess.Popen(['caffeinate', '-i', '-w', str(proc.pid)], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    print(json.dumps({'recovery_pid': proc.pid, 'duplicate_batch_started': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task')
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    configure()
    os.environ['ARE_SANDBOX_TIMEOUT_SECONDS'] = '1800'
    if args.launch:
        launch()
    elif args.task:
        prepare(args.task)
    else:
        lock_path = RUN / 'recovery-controller.lock'
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                run()
            except Exception as exc:
                write_new(OUT / 'recovery-failure.json', {'epoch': time.time(),
                          'error_type': type(exc).__name__, 'error': str(exc)[:1000],
                          'automatic_restart': False})
                (RUN / 'recovery-exception.txt').write_text(traceback.format_exc())
                raise
