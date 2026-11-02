"""Minimal isolated vLLM runtime on an existing 50GB instance; never downloads weights."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def main():
    out = Path('/workspace/mini-coder-verified-002/evidence')
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    env = os.environ.copy()
    env.update(PIP_NO_CACHE_DIR='1', PIP_DISABLE_PIP_VERSION_CHECK='1')
    venv = Path('/workspace/verified-vllm-venv')
    python = str(venv / 'bin/python')
    try:
        free = shutil.disk_usage('/workspace').free
        assert free > 25_000_000_000, 'Insufficient planned setup space; no automatic expansion'
        subprocess.run(['/usr/local/miniconda3/envs/py312/bin/python', '-m', 'venv', str(venv)], check=True)
        subprocess.run([python, '-m', 'pip', 'install', '--no-cache-dir', 'vllm==0.11.0',
            'transformers==4.56.1','tokenizers==0.22.0','huggingface-hub==0.34.4'], env=env, check=True, timeout=1800)
        subprocess.run([python, '-m', 'pip', 'check'], check=True)
        subprocess.run([python, '-m', 'pip', 'freeze'], check=True, stdout=(out / 'pip-freeze.txt').open('w'))
        probe = subprocess.check_output([python, '-c',
            'import torch,vllm,json; x=torch.ones(1,device="cuda",dtype=torch.bfloat16);'
            'print(json.dumps({"torch":torch.__version__,"cuda":torch.version.cuda,"vllm":vllm.__version__,"bf16":torch.cuda.is_bf16_supported(),"allocation":x.item()}))'], text=True)
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], text=True).strip()
        (out / 'setup-complete.json').write_text(json.dumps({'epoch': time.time(), 'seconds': time.time()-started,
            'probe':json.loads(probe), 'gpu':gpu, 'disk_free_bytes':shutil.disk_usage('/workspace').free,
            'weight_downloads':0, 'system_disk_expanded':False},indent=2))
    except Exception as exc:
        (out / 'setup-failure.json').write_text(json.dumps({'epoch':time.time(),'type':type(exc).__name__,'error':str(exc)}))
        raise


if __name__ == '__main__':
    main()
