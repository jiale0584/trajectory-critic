"""Portable artifact checks; optional GPU/software check without loading weights."""
import argparse
import hashlib
import importlib.metadata
from pathlib import Path

from .data import dump, encode, load_json, load_rows, tokenizer_for


def verify_files(dataset):
    manifest = load_json(dataset / 'manifest.json')
    for name, expected in manifest['files'].items():
        assert hashlib.sha256((dataset / name).read_bytes()).hexdigest() == expected, name
    return manifest


def check(dataset, gpu=False):
    config = load_json(dataset / 'config.json')
    manifest = verify_files(dataset)
    token = tokenizer_for(config)
    seen = {}
    counts = {}
    for split in ('train', 'validation', 'test'):
        rows = load_rows(dataset / f'{split}.{config["view"]}.jsonl')
        counts[split] = len(rows)
        for row in rows:
            assert row['label'] in (0, 1) and row['view'] == config['view']
            assert manifest['split_assignments'][row['sample_id']] == split
            assert set(row['input']) == {'budget_at_checkpoint', 'context', 'observed_continuation', 'prediction_point'}
            assert row['sample_weight'] > 0
            for key in ('task_id', 'repository', 'parent_run_id', 'checkpoint_fingerprint', 'state_id'):
                identity = (key, row[key])
                assert seen.get(identity, split) == split
                seen[identity] = split
            encoded = encode(row['input'], token, config)
            assert encoded['kept_tokens'] == row['tokenization']['kept_tokens']
            assert encoded['original_tokens'] == row['tokenization']['original_tokens']
    result = {'dataset': dataset.name, 'hashes_checked': len(manifest['files']),
              'rows_checked': counts, 'input_tokenization': 'passed', 'gpu_verified': False}
    if gpu:
        import torch
        import bitsandbytes
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        properties = torch.cuda.get_device_properties(0)
        assert properties.total_memory >= 23 * 2**30, 'Recipe requires nominal 24GB or larger'
        result.update({'gpu_verified': True, 'gpu': properties.name, 'vram_gib': properties.total_memory / 2**30,
                       'cuda': torch.version.cuda, 'packages': {p: importlib.metadata.version(p) for p in
                       ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate')}})
        # A real quantized kernel round trip (still no downloaded model weights).
        layer = bitsandbytes.nn.Linear4bit(16, 16, quant_type='nf4', compute_dtype=torch.bfloat16).to('cuda')
        x = torch.randn(2, 16, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        layer(x).float().sum().backward()
        assert torch.isfinite(x.grad).all()
        result['nf4_kernel_backward'] = 'passed'
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--output', default='reports/training-preflight.json')
    a = p.parse_args()
    result = check(a.dataset, a.gpu)
    dump(a.output, result)
    print(result)
