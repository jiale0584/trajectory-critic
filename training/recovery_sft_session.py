"""Bounded original-GPU training session; no automatic retries or extra seeds."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from training.recovery_sft import ROOT, OUT, sha, write


def main():
    os.chdir(ROOT)
    env = os.environ.copy()
    env.update(TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    started = time.time()
    try:
        for arm in ('A', 'B'):
            with (OUT / f'train-{arm}.log').open('x') as log:
                subprocess.run([sys.executable, '-u', '-B', '-m', 'training.recovery_sft', 'train',
                    '--model-path', '/workspace/models/Qwen2.5-Coder-7B-Instruct', '--arm', arm,
                    '--hourly-cost', '2.15'], env=env, stdout=log, stderr=subprocess.STDOUT,
                    timeout=3600, check=True)
        write(OUT / 'training-complete.json', {'epoch': time.time(), 'seconds': time.time()-started,
            'results': {arm: json.loads((OUT / arm / 'result.json').read_text()) for arm in ('A', 'B')}})
    except Exception as exc:
        write(OUT / 'session-failure.json', {'type': type(exc).__name__, 'error': str(exc), 'epoch': time.time()})
        raise
    files = {str(p.relative_to(OUT)): {'sha256': sha(p), 'bytes': p.stat().st_size}
             for p in OUT.rglob('*') if p.is_file() and p.name != 'training-manifest.json'}
    write(OUT / 'training-manifest.json', files)


if __name__ == '__main__':
    main()
