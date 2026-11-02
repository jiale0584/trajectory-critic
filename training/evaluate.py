"""Evaluate a frozen best adapter, with task, pair and calibration statistics."""
import argparse
from pathlib import Path

from .data import Collator, CriticDataset, dump, dump_rows, load_json, load_rows, tokenizer_for
from .metrics import evaluate, probabilities


def main():
    import torch
    from torch.utils.data import DataLoader
    from .model import make_model
    from .preflight import verify_files
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    verify_files(a.dataset)
    exp = load_json(a.run / 'experiment.json')
    assert not exp['smoke'], 'Do not evaluate test using a smoke adapter'
    assert load_json(a.dataset / 'config.json') == exp['dataset_config']
    config = exp['config']
    assert load_json(a.dataset / 'manifest.json') == exp['dataset_manifest']
    token = tokenizer_for(config)
    rows = load_rows(a.dataset / f'{a.split}.{config["view"]}.jsonl')
    pairs = load_rows(a.dataset / f'{a.split}.pairs.jsonl')
    dataset = CriticDataset(rows, token, config)
    model = make_model(config, str(a.run / 'final-adapter'))
    model.eval()
    scores = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for batch in DataLoader(dataset, batch_size=1, collate_fn=Collator(token)):
            batch.pop('labels')
            batch.pop('sample_weight')
            logits = model(**{k: v.to('cuda') for k, v in batch.items()}).logits
            scores.extend(probabilities(logits.float().cpu().numpy()).tolist())
    report = evaluate(rows, scores, pairs)
    report['dataset_version'] = a.dataset.name
    report['view'] = config['view']
    report['split'] = a.split
    dump(a.output, report)
    dump_rows(a.output.with_suffix('.predictions.jsonl'), [
        {'sample_id': r['sample_id'], 'state_id': r['state_id'], 'task_id': r['task_id'],
         'label': r['label'], 'probability': score} for r, score in zip(rows, scores)])
    print(a.output)


if __name__ == '__main__':
    main()
