"""Persist concise Mac-only verification evidence after final source edits."""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

from .ab_prepare import code_hashes
from .repo_environment import ROOT
from .schema import file_sha, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    commands = [[sys.executable, '-m', 'unittest', 'actor.ab_tests', 'actor.preparation_tests',
        'actor.repo_tests', 'actor.gigpo_scope_tests'], ['bash', '-n', 'actor/ab_run.sh']]
    checks = []
    for command in commands:
        r = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        checks.append({'command': command, 'returncode': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr})
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
    freeze = json.loads((args.preflight / 'freeze.json').read_text())
    if freeze['code_sha256'] != code_hashes():
        raise ValueError('rerun local preflight after final edits')
    rows = []
    for task in freeze['tasks']:
        path = args.preflight / (task['task_id'] + '-preflight.json')
        validations = json.loads(path.read_text())
        rows.append({'task_id': task['task_id'], 'split': task['split'],
            'preflight_sha256': file_sha(path),
            'rewards': {k: {v: x[v]['reward'] for v in ('public', 'private')} for k, x in validations.items()}})
    write_new(args.output, {'platform': platform.platform(), 'python': platform.python_version(),
        'gpu_used': False, 'pretrained_model_loaded': False, 'checks': checks,
        'code_sha256': code_hashes(), 'protocol_sha256': freeze['protocol_sha256'],
        'task_manifest_sha256': freeze['task_manifest_sha256'], 'tasks': rows,
        'remaining_gpu_measurements': ['new task reward variance', 'new protocol rollout reliability',
            'multi-round 7B learning curves', 'noninitial local advantage coverage',
            '5120-token total upper-bound memory and timing']})
    print(json.dumps({'status': 'passed', 'checks': len(checks), 'tasks': len(rows), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
