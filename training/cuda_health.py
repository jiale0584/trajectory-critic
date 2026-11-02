"""Read-only CUDA availability check before model download on a new GPU instance.

NVML device enumeration alone does not establish CUDA usability. No pretrained
model, Actor sampling, optimizer, driver reset or platform mutation is involved.
"""
import argparse
import ctypes
import json
from pathlib import Path
import platform
import socket
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-hostname', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != 'Linux' or socket.gethostname() != args.expected_hostname:
        parser.error('requires the explicitly identified Linux instance')
    if args.output.exists():
        raise FileExistsError(args.output)
    result = {'hostname': socket.gethostname(), 'epoch': time.time(),
              'pretrained_model_loaded': False, 'optimizer_steps': 0}
    smi = subprocess.run(['nvidia-smi', '-q'], capture_output=True, text=True, timeout=20)
    result['nvidia_smi'] = {'returncode': smi.returncode, 'stdout': smi.stdout, 'stderr': smi.stderr}
    result['gpu_requires_reset'] = 'GPU requires reset' in smi.stdout
    try:
        import torch
        driver = ctypes.CDLL('libcuda.so.1')
        result.update(torch=torch.__version__, cuda=torch.version.cuda,
                      torch_cuda_available=torch.cuda.is_available(),
                      reported_device_count=torch.cuda.device_count(), cuInit=int(driver.cuInit(0)))
        # Enumeration can succeed through NVML while actual CUDA allocation fails.
        tensor = torch.zeros(1, device='cuda')
        result['one_element_cuda_allocation'] = tensor.cpu().tolist() == [0.]
    except Exception as exc:
        result.update(one_element_cuda_allocation=False, error=f'{type(exc).__name__}: {exc}')
    result['healthy'] = (smi.returncode == 0 and not result['gpu_requires_reset']
                         and result.get('cuInit') == 0 and result['one_element_cuda_allocation'])
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != 'nvidia_smi'}))
    raise SystemExit(0 if result['healthy'] else 1)


if __name__ == '__main__':
    main()
