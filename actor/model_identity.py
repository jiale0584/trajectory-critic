"""Verify pinned single-file or sharded bases before loading any model weights."""
import hashlib
import json

from .schema import digest, file_sha


def verify_base(path, config):
    if 'base_files_sha256' not in config:
        actual = file_sha(path / 'model.safetensors')
        if actual != config['base_weight_sha256']:
            raise ValueError('base weights differ from pinned revision')
        return actual
    expected = config['base_files_sha256']
    actual = {name: file_sha(path / name) for name in expected}
    if actual != expected:
        raise ValueError('sharded base weights differ from pinned revision')
    index = json.loads((path / 'model.safetensors.index.json').read_text())
    if set(index['weight_map'].values()) != set(expected):
        raise ValueError('shard index differs from pinned weights')
    for name, expected_blob in config['metadata_git_blobs'].items():
        data = (path / name).read_bytes()
        actual_blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        if actual_blob != expected_blob:
            raise ValueError('pinned model/tokenizer metadata mismatch: ' + name)
    for name, expected_sha in config.get('metadata_sha256', {}).items():
        if file_sha(path / name) != expected_sha:
            raise ValueError('pinned metadata SHA256 mismatch: ' + name)
    return digest(actual)
