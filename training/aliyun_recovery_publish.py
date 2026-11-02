"""Publish recovery sources only after the existing report publisher finishes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

from training.aliyun_verified import ROOT, RUN, OUT
from training.verified_calibration import sha, write_new

NAMES = ('aliyun_resume_preparation.py', 'test_aliyun_resume_preparation.py', 'aliyun_recovery_publish.py')


def git(*args, check=True):
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, check=check)


def publish():
    launch_receipt = OUT / 'recovery-source-publication-launch.json'
    launch_deadline = time.monotonic() + 10
    while not launch_receipt.exists():
        assert time.monotonic() < launch_deadline, 'Launch receipt missing'
        threading.Event().wait(.1)
    expected = json.loads(launch_receipt.read_text())['sources']
    deadline = time.monotonic() + 12 * 3600
    while time.monotonic() < deadline:
        receipt = RUN / 'publication-result.json'
        if receipt.exists():
            break
        if (RUN / 'publication-failure.json').exists() or (OUT / 'recovery-failure.json').exists():
            raise RuntimeError('Recovery/report publication needs review; do not commit incomplete results')
        threading.Event().wait(30)
    else:
        raise TimeoutError('Finite source publication deadline')
    receipt = json.loads(receipt.read_text())
    assert git('rev-parse', 'HEAD').stdout.strip() == receipt['commit'], 'HEAD changed; preserve user work'
    assert git('diff', '--cached', '--quiet', check=False).returncode == 0, 'Other staged work exists'
    proof = json.loads((OUT / 'local-evidence-verification.json').read_text())
    assert proof['all_sha256_verified'] and proof['gzip_crc_verified'] and not proof['secret_scan_matches']
    assert sha(Path(proof['archive_path'])) == proof['sha256']
    shutdown = json.loads((OUT / 'shutdown-confirmation.json').read_text())
    assert next(r for r in shutdown['instances'] if r['UHostId'] == 'gpu-instance-38e4d58d')['State'] == 'Stopped'
    from dotenv import dotenv_values
    env = dotenv_values(Path.home() / 'secrets.env', interpolate=False)
    secrets = [v.encode() for k, v in env.items() if v and len(v) >= 12 and
               any(w in k.upper() for w in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD'))]
    for name, digest in expected.items():
        assert sha(ROOT / name) == digest, 'Recovery source changed after launch'
        assert not any(value in (ROOT / name).read_bytes() for value in secrets)
    review = {'status': git('status', '--short').stdout, 'diff': git('diff').stdout,
              'log': git('log', '--oneline', '-10').stdout}
    write_new(RUN / 'recovery-source-publication-review.json', review)
    git('add', '--', *expected)
    write_new(RUN / 'recovery-source-staged-review.json', {'diff': git('diff', '--cached').stdout})
    git('commit', '-m', 'Recover interrupted Alibaba preparation without repeating completed work')
    write_new(RUN / 'recovery-source-publication-result.json', {'epoch': time.time(),
              'commit': git('rev-parse', 'HEAD').stdout.strip(), 'report_commit': receipt['commit']})


def launch():
    assert not (OUT / 'recovery-source-publication-launch.json').exists()
    sources = {}
    for name in NAMES:
        path = ROOT / 'training' / name
        sources[str(path.relative_to(ROOT))] = sha(path)
        target = RUN / 'source-snapshot' / name
        if target.exists():
            assert sha(target) == sha(path)
        else:
            with target.open('xb') as stream:
                stream.write(path.read_bytes())
    with (RUN / 'recovery-source-publication.log').open('x') as log:
        proc = subprocess.Popen([sys.executable, '-u', '-B', '-m', 'training.aliyun_recovery_publish'],
                                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    write_new(OUT / 'recovery-source-publication-launch.json', {'epoch': time.time(),
              'pid': proc.pid, 'sources': sources, 'waits_for_original_report_publisher': True,
              'training_steps': 0, 'cloud_actions': 0})
    print(json.dumps({'source_publication_pid': proc.pid}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    if args.launch:
        launch()
    else:
        try:
            publish()
        except Exception as exc:
            write_new(RUN / 'recovery-source-publication-failure.json', {'epoch': time.time(),
                      'error_type': type(exc).__name__, 'error': str(exc)[:1000]})
            raise
