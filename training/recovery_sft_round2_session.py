"""Bounded A/B launch on the existing GPU and unchanged NF4 LoRA trainer."""
import os
from pathlib import Path
import subprocess
import sys
import time

from training.recovery_sft_round2 import OUT, ROOT, TOTAL, exposure, read, sha, write


def main():
    import json
    env = {**os.environ, 'TOKENIZERS_PARALLELISM': 'false',
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    started = time.time()
    frozen = read(OUT / 'freeze.json')
    results = {}
    try:
        for arm in ('A', 'B'):
            dataset = OUT / f'{arm}.tokenized.jsonl'
            assert sha(dataset) == frozen['dataset_sha256'][arm]
            with (OUT / f'train-{arm}.log').open('x') as log:
                subprocess.run([sys.executable, '-u', '-B', '-m', 'training.recovery_sft_round2',
                    '--train', arm, '--tokenizer', '/workspace/models/Qwen2.5-Coder-7B-Instruct'],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=True)
            rows = [json.loads(line) for line in dataset.read_text().splitlines()]
            by_id = {r['id']: r for r in rows}
            logs = read(OUT / arm / 'training-log.json')
            actual = sum(len(by_id[r['example']]['input_ids']) for r in logs)
            assert actual == exposure(rows)
            assert sum(r['tokens'] for r in logs) == TOTAL
            result = read(OUT / arm / 'result.json')
            assert result['optimizer_steps'] == TOTAL // frozen['supervised_tokens_per_step'] and result['supervised_tokens'] == TOTAL
            results[arm] = {**result, 'actual_forward_input_tokens': actual, 'forwards': len(logs),
                            'dataset_sha256': sha(dataset)}
        assert results['A']['actual_forward_input_tokens'] == results['B']['actual_forward_input_tokens']
        assert results['A']['base_identity'] == results['B']['base_identity']
        write(OUT / 'training-complete.json', {'seconds': time.time() - started, 'results': results})
    except Exception as exc:
        write(OUT / 'training-failure.json', {'epoch': time.time(), 'type': type(exc).__name__, 'error': str(exc)})
        raise
    write(OUT / 'training-manifest.json', {
        str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': sha(p)}
        for p in OUT.rglob('*') if p.is_file() and p.name != 'training-manifest.json'})


if __name__ == '__main__':
    main()
