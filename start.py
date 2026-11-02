"""Detach collector from the coding-agent session, preserving append-only logs."""
import fcntl
import subprocess
import sys
import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=['acceptance', 'night'])
parser.add_argument('--batch', default='night-001')
args = parser.parse_args()
if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', args.batch):
    parser.error('Invalid batch identifier')
run = ROOT/'runs'/args.batch
if not (run/'ledger.json').exists() or not (run/'queue.json').exists():
    parser.error('Batch must already be prepared')
with (run/'collector.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(lock, fcntl.LOCK_UN)
with (run/'collector.log').open('a') as log:
    child = subprocess.Popen(['/bin/zsh', str(ROOT/'run.sh'), args.mode, '--batch', args.batch],
                             cwd=ROOT, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(run/'launch.pid').write_text(str(child.pid)+'\n')
print(f'Launched {args.batch} {args.mode} PID={child.pid}; log={run / "collector.log"}')
