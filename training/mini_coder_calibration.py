"""Frozen mini-coder calibration admission and offline reporting; never trains."""
import argparse
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'ricdomolm/mini-coder-4b'
REVISION = 'c87892d046a62415a349a6b3aa244bb630fb7417'
TASKS = [
    ('lifecycle_metadata', 'instance_future-architect__vuls-cc63a0eccfdd318e67c0a6edeffc7bf09b6025c0', 'fd18df1dd4e4360f8932bc4b894bd8b40d654e7c'),
    ('concurrent_topic_creation', 'instance_NodeBB__NodeBB-1ea9481af6125ffd6da0592ed439aa62af0bca11-vd59a5728dfc977f44533186ace531248c2917516', 'bbaf26cedc3462ef928906dc90db5cb98a3ec22e'),
    ('segment_serialization', 'instance_flipt-io__flipt-524f277313606f8cd29b299617d6565c01642e15', '190b3cdc8e354d1b4d1d2811cb8a29f62cab8488'),
    ('filesystem_completion', 'instance_qutebrowser__qutebrowser-0fc6d1109d041c69a68a896db87cf1b8c194cef7-v2ef375ac784985212b1805e1d0431dc8f1b3c171', '21b20116f5872490bfbba4cf9cbdc8410a8a1d7d'),
]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def freeze(output, protocol, quote):
    if output.exists():
        raise ValueError('Freeze must be new')
    # Admission requires current positive quotes and a conservative whole-run reserve.
    if not (0 < quote['gpu_cny_hour'] <= 4 and 0 < quote['sandbox_cny_hour'] <= 4):
        raise ValueError('Missing/out-of-envelope resource quote')
    reserve = 7 * quote['gpu_cny_hour'] + 12 * quote['sandbox_cny_hour'] + quote['other_reserve_cny']
    if reserve > 150:
        raise ValueError('Reserve exceeds admission ceiling')
    benchmark = ROOT.parent / 'SWE-bench_Pro-os/v2'
    tasks = []
    for family, task_id, base in TASKS:
        task_root = benchmark / 'tasks' / task_id
        tasks.append({'task_id': task_id, 'family': family, 'base_commit': base,
            'contamination': 'unknown', 'files_sha256': {
                str(p.relative_to(task_root)): sha(p) for p in sorted(task_root.rglob('*')) if p.is_file()}})
    definition = {'model_id': MODEL, 'revision': REVISION, 'created_epoch': time.time(),
        'protocol': protocol, 'tasks': tasks, 'seeds': [2026102801, 2026102802, 2026102803, 2026102804],
        'seed_derivation': 'sha256(root_seed:assistant_message_count)[:8] modulo 2**63; independent per-turn stream, restored turn count retained',
        'max_length': 16384, 'evaluation_max_new_tokens': 2048, 'max_calls': 24,
        'actor_wall_seconds': 600, 'total_wall_seconds': 1200,
        'temperature': .7, 'top_p': .8, 'top_k': 20,
        'budget': {'hard_cny': 200, 'admission_ceiling_cny': 150, 'gpu_hours_max': 7,
                   'sandbox_hours_reserved': 12, 'reserved_cny': reserve, 'quote': quote},
        'training': False, 'outcome_dependent_resampling': False,
        'success_gate': {'valid_scored_roots': 16, 'minimum_successful_families': 2,
                         'minimum_mixed_reward_tasks': 1,
                         'training_ready': False,
                         'meaning': 'research signal only; subsequent numerical/training compatibility acceptance required'},
        'restore_diagnostic': {'source': 'first nonterminal nonempty T1/s1 checkpoint at step<=8; else earliest nonterminal step>=3; else skip',
                               'seeds': [2026102891, 2026102892], 'max_calls': 4,
                               'actor_wall_seconds': 180, 'total_wall_seconds': 600}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump(definition, f, indent=2)
    return definition


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze', type=Path, required=True)
    p.add_argument('--protocol', choices=['toolcall', 'text'], required=True)
    p.add_argument('--quote', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(freeze(a.freeze, a.protocol, json.loads(a.quote.read_text())), indent=2))


if __name__ == '__main__':
    main()
