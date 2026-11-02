"""Linux preflight probe: no host-file access/network/outside-workspace writes."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .repo_environment import limits, sandbox_command


def probe():
    if sys.platform != 'linux':
        raise RuntimeError('run the Linux isolation probe on the target host')
    with tempfile.TemporaryDirectory(prefix='tc-isolation-probe-') as tmp:
        root = Path(tmp)
        repo = root / 'repo'
        repo.mkdir()
        sentinel = root / 'host-secret'
        sentinel.write_text('must be invisible')
        harness = root / 'probe.py'
        harness.write_text('''import json, pathlib, socket, os, sys
checks = {}
try:
    pathlib.Path(%r).read_text()
    checks['host_file_denied'] = False
except OSError:
    checks['host_file_denied'] = True
try:
    pathlib.Path('/outside-workspace').write_text('forbidden')
    checks['outside_write_denied'] = False
except OSError:
    checks['outside_write_denied'] = True
try:
    s = socket.socket()
    s.settimeout(1)
    s.connect(('1.1.1.1', 53))
    checks['network_denied'] = False
except OSError:
    checks['network_denied'] = True
pathlib.Path('allowed').write_text('ok')
checks['workspace_write_allowed'] = pathlib.Path('allowed').read_text() == 'ok'
if os.environ.get('P2_CHECK_CHROOT') == '1' or not pathlib.Path('/proc').exists():
    checks['unprivileged'] = os.geteuid() != 0
    checks['host_proc_absent'] = not pathlib.Path('/proc').exists()
    try:
        pathlib.Path(sys.executable).open('ab').close()
        checks['runtime_readonly'] = False
    except OSError:
        checks['runtime_readonly'] = True
    try:
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)
        checks['fork_denied'] = False
    except OSError:
        checks['fork_denied'] = True
print(json.dumps(checks))
''' % str(sentinel))
        command = sandbox_command(repo, harness, {'task_id': 'probe'}, 'public', root)
        result = subprocess.run(command, cwd=repo, capture_output=True, text=True,
            timeout=8, preexec_fn=limits, env={'PATH': os.defpath})
        if result.returncode != 0:
            raise RuntimeError('bubblewrap probe failed: ' + result.stderr)
        checks = json.loads(result.stdout)
        if not all(checks.values()):
            raise RuntimeError('isolation probe failed: ' + str(checks))
        return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    print(json.dumps(probe()))


if __name__ == '__main__':
    main()
