"""Package only portable critic dataset files, never secrets or source raw jobs."""
import argparse
import hashlib
import tarfile
from pathlib import Path

from .data import load_json


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    manifest = load_json(a.dataset / 'manifest.json')
    names = list(manifest['files']) + ['manifest.json', 'summary.json', 'config.json']
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(a.output, 'w:gz') as tar:
        for name in names:
            path = a.dataset / name
            if name in manifest['files']:
                assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['files'][name]
            tar.add(path, arcname=f'{a.dataset.name}/{name}')
    print(a.output, hashlib.sha256(a.output.read_bytes()).hexdigest())
