"""Analytical planning budget. Deliberately not a GPU peak-memory benchmark."""
import math
from pathlib import Path

from .data import ROOT, dump, load_json, load_rows


def main():
    c = load_json(ROOT / 'training/config.json')
    version = load_json(ROOT / c['dataset'] / 'CURRENT.json')['version']
    dataset = ROOT / c['dataset'] / version
    rows = load_rows(dataset / 'train.first_action.jsonl')
    # Pinned upstream config: hidden=1536, intermediate=8960, layers=28, GQA=2/12.
    hidden, intermediate, layers, kv, vocab = 1536, 8960, 28, 256, 151936
    lora = layers * c['lora_r'] * (2 * (hidden + hidden) + 2 * (hidden + kv) + 3 * (hidden + intermediate))
    embedding = vocab * hidden
    total = 1543714304
    quant_params = total - embedding
    gib = 2**30
    tokens = sum(r['tokenization']['kept_tokens'] for r in rows)
    report = {
        'dataset_version': version, 'estimate_not_measurement': True,
        'backbone_parameters': total, 'embedding_parameters': embedding,
        'lora_parameters': lora, 'score_parameters': hidden,
        'nf4_payload_gib': quant_params * 0.5 / gib,
        'double_quant_scale_estimate_gib': quant_params * 0.016 / gib,
        'frozen_fp32_embedding_gib': embedding * 4 / gib,
        'fp32_lora_head_weights_gradients_adam_gib': (lora + hidden) * 16 / gib,
        'checkpoint_boundary_activations_fp32_gib': layers * c['max_length'] * hidden * 4 / gib,
        'activation_workspace_planning_gib': [4, 10],
        'cuda_allocator_fragmentation_reserve_gib': [3, 5],
        'total_stable_planning_gib': [9, 18],
        'rental_minimum_nominal_vram_gb': 24,
        'recommended_gpu': 'RTX 4090 24GB', 'roomy_gpu': 'A100 80GB',
        'micro_batch': c['micro_batch_size'], 'gradient_accumulation': c['gradient_accumulation_steps'],
        'max_length': c['max_length'], 'epochs': c['epochs'],
        'optimizer_steps': math.ceil(len(rows) / (c['micro_batch_size'] * c['gradient_accumulation_steps'])) * c['epochs'],
        'training_tokens_per_epoch': tokens, 'training_tokens_three_epochs': tokens * c['epochs'],
        'zero_loss_padding_tokens_three_epochs': 3,
        'economy_micro_batches_including_zero_loss_padding': 544 * c['epochs'],
        'retained_full_resume_checkpoints': 2,
        'checkpoint_each_mib_estimate': (lora + hidden) * 12 / 2**20 + 15,
        'dataset_mib': sum(p.stat().st_size for p in dataset.iterdir()) / 2**20,
        'cpu_ram_gb_min_recommended': [16, 32], 'disk_gb_min_recommended': [30, 50],
        '4090_assumed_effective_training_tokens_per_second_NOT_MEASURED': [500, 2000],
        '4090_train_hours_from_assumption': [tokens * c['epochs'] / 2000 / 3600, tokens * c['epochs'] / 500 / 3600],
        '4090_end_to_end_hours_budget': [2, 8],
        'A100_80GB_roomy_micro_batch': 2, 'A100_80GB_roomy_accumulation': 8,
        'A100_80GB_end_to_end_hours_budget': [1.5, 6],
        'pricing_source': 'https://www.runpod.io/pricing', 'pricing_checked': '2026-10-21',
        '4090_usd_per_hour_advertised_range': [0.34, 0.89],
        'A100_80GB_usd_per_hour_advertised_range': [1.19, 1.79],
        '4090_end_to_end_gpu_usd_range': [0.68, 7.12],
        'A100_80GB_end_to_end_gpu_usd_range': [1.785, 10.74],
        'note': 'Unverified throughput/memory assumptions. Includes setup/smoke/validation/evaluation time budget, not new rollout costs. Storage/transfer/tax extra.'}
    dump(ROOT / 'reports/training-resource-estimate.json', report)
    print(report)


if __name__ == '__main__':
    main()
