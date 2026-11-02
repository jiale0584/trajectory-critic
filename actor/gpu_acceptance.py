"""Time-bounded orchestration; console shutdown remains a separate billing safeguard."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from .schema import file_sha, write_new


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--instance-id', required=True)
    p.add_argument('--shutdown-at', required=True, help='User-confirmed console deadline, ISO8601 with timezone')
    p.add_argument('--timeout-seconds', type=int, default=3600)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--source-commit', required=True)
    args = p.parse_args()
    if socket.gethostname() != args.instance_id:
        p.error('hostname does not match the single authorized instance')
    deadline = datetime.fromisoformat(args.shutdown_at)
    if deadline.tzinfo is None or args.timeout_seconds <= 0:
        p.error('explicit timezone and positive timeout required')
    if deadline.timestamp() - time.time() < args.timeout_seconds + 900:
        p.error('insufficient time before console shutdown; reserve at least 15 minutes for sync')
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    write_new(args.output / 'session.json', {
        'instance_id': args.instance_id, 'hostname': socket.gethostname(),
        'started_utc': datetime.now(timezone.utc).isoformat(), 'started_epoch': start,
        'source_commit': args.source_commit,
        'console_shutdown_at': args.shutdown_at, 'shutdown_confirmation': 'user attestation; not API verified',
        'process_timeout_seconds': args.timeout_seconds, 'archive_reserve_seconds': 900,
        'billing_rate_cny_per_hour_historical_unconfirmed': 2.15,
        'billing_source': '2026-10-21 archive cloud-metadata.json; not current console or settled bill',
        'gpu': subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                                        '--format=csv'], text=True),
        'source_sha256': {str(f.relative_to(root)): file_sha(f) for f in sorted((root / 'actor').glob('*'))
                          if f.is_file()},
        'official_stop_api_credentials_available': False})
    env = dict(os.environ, PATH=str(Path(os.sys.executable).parent) + ':' + os.environ['PATH'],
               TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1')
    with (args.output / 'pipeline.log').open('x') as log:
        proc = subprocess.Popen(['bash', 'actor/launch.sh', str(args.output), str(args.model_path)],
                                cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = False
        try:
            code = proc.wait(timeout=args.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            code = proc.returncode
    elapsed = time.time() - start
    write_new(args.output / 'session-result.json', {'returncode': code, 'timed_out': timed_out,
        'elapsed_seconds': elapsed, 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'process_cost_estimate_cny_at_historical_rate': elapsed / 3600 * 2.15,
        'instance_stop_confirmed': False, 'billing_stop_confirmed': False,
        'note': 'Process exit is not instance shutdown. Sync results then use official API or console.'})
    raise SystemExit(code if code else 0)


if __name__ == '__main__':
    main()
