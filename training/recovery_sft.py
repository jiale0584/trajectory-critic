"""Minimal action-only SFT corpus and matched-budget NF4 LoRA experiment.

Historical metadata never enters chat messages. Each example supervises only one
legal Actor response; all preceding actions and tool observations are masked.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/failure-aware-sft-v2-001'
DATA = ROOT / 'data/0b543e15ef46e1a5/continuations.jsonl'
RECOVERY = ROOT / 'runs/failure-recovery-v2-001/successful-recoveries.json'
REVISION = 'c03e6d358207e414f1eca0bb1891e29f1db0e242'
TOOLS = [{'type': 'function', 'function': {'name': 'bash',
    'description': 'Execute a bash command in the task environment.',
    'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}},
                   'required': ['command']}}}]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def rows():
    return [json.loads(line) for line in DATA.open()]


def freeze():
    """Read only task identities before any training-example selection."""
    target = OUT / 'freeze.json'
    if target.exists():
        raise SystemExit('Freeze already exists')
    held = ['NodeBB__NodeBB', 'flipt-io__flipt',
            'internetarchive__openlibrary', 'qutebrowser__qutebrowser']
    identities = sorted({(r['repository'], r['task_id']) for r in rows()})
    tasks = [{'repository': repo, 'task_id': next(t for r, t in identities if r == repo)} for repo in held]
    for task in tasks:
        assert (ROOT.parent / 'SWE-bench_Pro-os/v2/tasks' / task['task_id']).is_dir()
    write(target, {'schema': 'failure-aware-sft-v2-001', 'created_epoch': time.time(),
        'source_commit': 'ff9570b', 'canonical_sha256': sha(DATA), 'recovery_sha256': sha(RECOVERY),
        'evaluation_repositories': held, 'evaluation_tasks': tasks,
        'selection': 'lexicographically first task per prespecified held-out repository; no outcome selection',
        'scope': 'exploratory repository-held-out comparison; not statistically powered',
        'model_id': 'Qwen/Qwen2.5-Coder-7B-Instruct', 'revision': REVISION,
        'seed': 20261028, 'max_length': 8192, 'target_budget_per_arm': 16384,
        'supervised_tokens_per_step': 2048, 'learning_rate': 1e-4,
        'lora_r': 16, 'lora_alpha': 32, 'lora_dropout': 0.,
        'recovery_fraction_B': .5, 'evaluation_max_calls': 20,
        'evaluation_max_new_tokens': 2048, 'evaluation_temperature': 0.,
        'baseline': 'unmodified pinned base in same NF4 precision as trained arms',
        'context_policy': 'reject overlength examples; do not truncate task/history/target',
        'loss_policy': 'current legal assistant action only; no historical or tool labels',
        'source_policy': 'natural Submitted only for ordinary success; budget-success excluded from A/B'})
    print(json.dumps(read(target), indent=2))


def clean(message):
    role = message['role']
    assert role in ('system', 'user', 'assistant', 'tool')
    result = {'role': role, 'content': message.get('content') or ''}
    if role == 'assistant':
        calls = []
        for call in message.get('tool_calls') or []:
            func = call['function']
            args = func['arguments']
            if isinstance(args, str):
                args = json.loads(args)
            assert func['name'] == 'bash' and isinstance(args.get('command'), str) and args['command'].strip()
            assert set(args) == {'command'}
            calls.append({'type': 'function', 'id': call['id'],
                          'function': {'name': 'bash', 'arguments': args}})
        if calls:
            result['tool_calls'] = calls
    if role == 'tool':
        result['tool_call_id'] = message['tool_call_id']
    return result


def validate_messages(messages):
    pending = set()
    for m in messages:
        if m['role'] == 'assistant':
            assert not pending, 'assistant before all tool responses'
            calls = m.get('tool_calls', [])
            assert calls, 'Actor response has no legal tool action'
            pending = {c['id'] for c in calls}
            assert len(pending) == len(calls)
        elif m['role'] == 'tool':
            assert m['tool_call_id'] in pending, 'unmatched tool response'
            pending.remove(m['tool_call_id'])
    # Submitted terminal command can terminate before a tool response is appended.
    if pending:
        last = next(m for m in reversed(messages) if m['role'] == 'assistant')
        assert all(c['function']['arguments']['command'].strip() ==
                   'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' for c in last['tool_calls'])


def corpus():
    frozen = read(OUT / 'freeze.json')
    assert sha(DATA) == frozen['canonical_sha256'] and sha(RECOVERY) == frozen['recovery_sha256']
    held = set(frozen['evaluation_repositories'])
    successes = [r for r in rows() if r['terminal_reward'] == 1]
    recoveries = read(RECOVERY)
    candidates, checks, budgets = [], [], []
    for r in successes:
        source = 'natural_submitted' if r['termination'] == 'Submitted' else 'budget_terminated_patch_success'
        if source != 'natural_submitted':
            budgets.append({'sample_id': r['sample_id'], 'task_id': r['task_id'],
                            'repository': r['repository'], 'source': source,
                            'excluded_by_repository': r['repository'] in held})
            continue
        if r['repository'] in held:
            continue
        suffix = r['suffix_messages']
        first = next(i for i, m in enumerate(suffix) if m['role'] == 'assistant')
        candidates.append((r['sample_id'], r['task_id'], r['repository'], source,
                           r['model']['model_name'], r['decision_context'], suffix[first:]))
    for r in recoveries:
        try:
            context = [clean(m) for m in r['context'] if m['role'] != 'exit']
            suffix = [clean(m) for m in r['suffix'] if m['role'] != 'exit']
            validate_messages(context + suffix)
            assert r['reward'] == 1
            # Existing independent pristine grading is required, not terminal text.
            from adaptive_rollout.runner import _validate_regrade_replay
            assert _validate_regrade_replay(Path(r['regrade_job'])) == 1
            checks.append({'id': r['id'], 'task_id': r['task_id'], 'repository': r['repository'],
                           'complete': True, 'actor_actions': sum(m['role'] == 'assistant' for m in suffix),
                           'tool_responses': sum(m['role'] == 'tool' for m in suffix),
                           'excluded_by_repository': r['repository'] in held})
            if r['repository'] not in held:
                candidates.append((r['id'], r['task_id'], r['repository'], 'verified_recovery_' + r['arm'],
                                   'deepseek/deepseek-flash', r['context'], r['suffix']))
        except (AssertionError, KeyError, ValueError) as exc:
            checks.append({'id': r['id'], 'task_id': r['task_id'], 'repository': r['repository'],
                           'complete': False, 'error': str(exc)})
    examples, rejected, seen = [], [], set()
    for ident, task, repo, source, model, prefix, suffix in candidates:
        try:
            prefix = [clean(m) for m in prefix if m['role'] != 'exit']
            suffix = [clean(m) for m in suffix if m['role'] != 'exit']
            validate_messages(prefix + suffix)
        except (AssertionError, KeyError, ValueError) as exc:
            rejected.append({'id': ident, 'reason': str(exc)})
            continue
        for i, m in enumerate(suffix):
            if m['role'] != 'assistant':
                continue
            # A successful terminal patch does not make failed tool calls correct
            # imitation targets. Keep them only in subsequent input history.
            responses = suffix[i+1:next((j for j in range(i+1, len(suffix))
                                        if suffix[j]['role'] == 'assistant'), len(suffix))]
            if any(json.loads(t['content']).get('returncode', 0) != 0
                   for t in responses if t['role'] == 'tool'):
                continue
            messages = prefix + suffix[:i]
            key = hashlib.sha256(json.dumps([messages, m], sort_keys=True).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            examples.append({'id': key, 'trajectory_id': ident, 'task_id': task,
                'repository': repo, 'source': source, 'generation_model': model,
                'messages': messages, 'target': m,
                'label_scope': 'target only; terminal success validates trajectory, not causal correctness of every action'})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'candidates.jsonl').open('w') as stream:
        for e in examples:
            stream.write(json.dumps(e, ensure_ascii=False) + '\n')
    write(OUT / 'budget-success-excluded.json', budgets)
    write(OUT / 'cpu-data-checks.json', {'recovery_checks': checks,
        'complete_recovery_trajectories': sum(c['complete'] for c in checks),
        'complete_recovery_tasks': len({c['task_id'] for c in checks if c['complete']}),
        'complete_recovery_repositories': len({c['repository'] for c in checks if c['complete']}),
        'historical_success_counts': dict(Counter(r['termination'] for r in successes)),
        'candidate_examples': len(examples), 'source_counts': dict(Counter(e['source'] for e in examples)),
        'rejected_trajectories': rejected, 'candidates_sha256': sha(OUT / 'candidates.jsonl')})
    print(json.dumps(read(OUT / 'cpu-data-checks.json'), indent=2))


def tokenize(model_path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    frozen = read(OUT / 'freeze.json')
    amendment = OUT / 'context-amendment-v2.json'
    if not amendment.exists():
        write(amendment, {'created_epoch': time.time(), 'freeze_sha256': sha(OUT / 'freeze.json'),
            'reason': 'Full-history 8K admission left zero repair actions (17 recovery actions/1538 tokens).',
            'rule': 'Keep all task text and assistant actions; cap each tool content at 128 tokenizer tokens using first 48/last 80; preserve returncode separately; reject still-overlength examples. CPU-only 512-token cap kept too little repair supervision.',
            'sampling': 'seeded shuffle within task, then task round-robin before budget selection; identical ordinary-success pool/order for A and B',
            'evaluation_uses_same_transform': True, 'no_models_trained_or_evaluated_before_amendment': True})
    pools = {'success': [], 'recovery': []}
    rejected = Counter()
    for line in (OUT / 'candidates.jsonl').open():
        row = json.loads(line)
        messages = compact_history(row['messages'], tokenizer)
        prompt = tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages + [row['target']], tools=TOOLS, tokenize=False)
        assert full.startswith(prompt)
        pids, ids = tokenizer.encode(prompt, add_special_tokens=False), tokenizer.encode(full, add_special_tokens=False)
        assert ids[:len(pids)] == pids, 'template token boundary mismatch'
        if len(ids) > frozen['max_length']:
            rejected[row['source']] += 1
            continue
        target = ids[len(pids):]
        assert target
        pools['success' if row['source'] == 'natural_submitted' else 'recovery'].append({
            **{k: v for k, v in row.items() if k not in ('messages', 'target')},
            'input_ids': ids, 'prompt_length': len(pids), 'supervised_tokens': len(target)})
    write(OUT / 'tokenization-checks.json', {'overlength_rejected': dict(rejected),
        'eligible': {k: {'examples': len(v), 'supervised_tokens': sum(e['supervised_tokens'] for e in v),
            'trajectories': len({e['trajectory_id'] for e in v}),
            'tasks': len({e['task_id'] for e in v}), 'repositories': len({e['repository'] for e in v}),
            'source_counts': dict(Counter(e['source'] for e in v))} for k, v in pools.items()}})
    assert pools['success'] and pools['recovery'], 'Insufficient eligible examples for A/B'
    rng = random.Random(frozen['seed'])
    for kind, pool in pools.items():
        rng.shuffle(pool)
        grouped = {}
        for e in pool:
            grouped.setdefault(e['task_id'], []).append(e)
        order = sorted(grouped)
        balanced = []
        while any(grouped.values()):
            for task in order:
                if grouped[task]:
                    balanced.append(grouped[task].pop())
        pools[kind] = balanced
    # Same tokens and optimizer steps, recovery replaces half of ordinary success
    # exposure. Complete action text is retained; only the final budget boundary
    # may mask some target tokens. No unbounded repeat of tiny recovery samples.
    total = min(frozen['target_budget_per_arm'],
                sum(e['supervised_tokens'] for e in pools['success']),
                2 * sum(e['supervised_tokens'] for e in pools['recovery']))
    block = frozen['supervised_tokens_per_step']
    total = total // (2 * block) * (2 * block)
    assert total >= 2 * block, 'Fewer than two matched optimizer steps available'
    def take(pool, budget):
        selected = []
        for e in pool:
            n = min(e['supervised_tokens'], budget)
            selected.append({**e, 'loss_tokens': n})
            budget -= n
            if budget == 0:
                return selected
        raise ValueError('pool exhausted')
    arms = {'A': take(pools['success'], total),
            'B': take(pools['success'], total // 2) + take(pools['recovery'], total // 2)}
    stats = {}
    for arm, samples in arms.items():
        rng = random.Random(frozen['seed'])
        rng.shuffle(samples)
        assert not (OUT / arm).exists(), 'Do not replace data after training admission'
        with (OUT / f'{arm}.tokenized.jsonl').open('w') as stream:
            for row in samples:
                assert row['repository'] not in frozen['evaluation_repositories']
                stream.write(json.dumps(row) + '\n')
        stats[arm] = {'examples': len(samples), 'trajectories': len({e['trajectory_id'] for e in samples}),
            'tasks': len({e['task_id'] for e in samples}), 'repositories': len({e['repository'] for e in samples}),
            'supervised_tokens': sum(e['loss_tokens'] for e in samples),
            'optimizer_steps_planned': total // block,
            'source_examples': dict(Counter(e['source'] for e in samples)),
            'sha256': sha(OUT / f'{arm}.tokenized.jsonl')}
    write(OUT / 'dataset-summary.json', {'arms': stats, 'overlength_rejected': dict(rejected),
        'eligible_examples': {k: len(v) for k, v in pools.items()}, 'tokenizer_revision': REVISION})
    print(json.dumps(read(OUT / 'dataset-summary.json'), indent=2))


def compact_history(messages, tokenizer):
    result = []
    for original in messages:
        m = dict(original)
        if m['role'] == 'tool':
            ids = tokenizer.encode(m['content'], add_special_tokens=False)
            if len(ids) > 128:
                try:
                    code = json.loads(m['content']).get('returncode')
                except (ValueError, AttributeError):
                    code = None
                m['content'] = json.dumps({'returncode': code,
                    'observation_head': tokenizer.decode(ids[:48]),
                    'observation_tail': tokenizer.decode(ids[-80:]),
                    'elided_tokens': len(ids) - 128}, ensure_ascii=False)
        result.append(m)
    return result


def train(model_path, arm, hourly_cost):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from actor.model_identity import verify_base
    frozen = read(OUT / 'freeze.json')
    config = read(ROOT / 'actor/config-7b.json')
    destination = OUT / arm
    destination.mkdir(exist_ok=False)
    started = time.time()
    set_seed(frozen['seed'])
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    identity = verify_base(Path(model_path), config)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=frozen['lora_r'],
        lora_alpha=frozen['lora_alpha'], lora_dropout=0., bias='none', target_modules=config['target_modules']))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
        lr=frozen['learning_rate'], betas=(.9, .95), weight_decay=0.)
    samples = [json.loads(l) for l in (OUT / f'{arm}.tokenized.jsonl').open()]
    block = frozen['supervised_tokens_per_step']
    optimizer.zero_grad()
    steps, tokens, pending = 0, 0, 0
    logs = []
    model.train()
    for row in samples:
        offset, left = row['prompt_length'], row['loss_tokens']
        while left:
            n = min(left, block - pending)
            ids = torch.tensor([row['input_ids']], device='cuda')
            # Project only supervised hidden states, avoiding [8K,vocab] logits.
            hidden = model.base_model.model.model(input_ids=ids, use_cache=False).last_hidden_state
            logits = model.base_model.model.lm_head(hidden[:, offset-1:offset+n-1])
            labels = ids[:, offset:offset+n]
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                                     labels.reshape(-1), reduction='sum') / block
            assert torch.isfinite(loss)
            loss.backward()
            logs.append({'step': steps, 'example': row['id'], 'loss_sum': loss.item() * block, 'tokens': n})
            pending += n
            tokens += n
            left -= n
            offset += n
            del hidden, logits, labels, loss, ids
            if pending == block:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                assert torch.isfinite(norm)
                optimizer.step()
                optimizer.zero_grad()
                steps += 1
                pending = 0
                print(json.dumps({'arm': arm, 'optimizer_step': steps, 'supervised_tokens': tokens}), flush=True)
    assert pending == 0 and steps > 0
    model.save_pretrained(destination / 'checkpoint', safe_serialization=True)
    AutoTokenizer.from_pretrained(model_path, local_files_only=True).save_pretrained(destination / 'checkpoint')
    torch.save({'optimizer': optimizer.state_dict(), 'steps': steps, 'tokens': tokens,
                'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}, destination / 'training.pt')
    write(destination / 'training-log.json', logs)
    elapsed = time.time() - started
    write(destination / 'result.json', {'arm': arm, 'base_identity': identity,
        'optimizer_steps': steps, 'supervised_tokens': tokens, 'elapsed_seconds': elapsed,
        'estimated_cost_cny': elapsed / 3600 * hourly_cost,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'checkpoint_files': {p.name: sha(p) for p in (destination / 'checkpoint').iterdir() if p.is_file()}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['freeze', 'corpus', 'tokenize', 'train'])
    p.add_argument('--model-path')
    p.add_argument('--arm', choices=['A', 'B'])
    p.add_argument('--hourly-cost', type=float, default=2.15)
    a = p.parse_args()
    if a.command == 'freeze':
        freeze()
    elif a.command == 'corpus':
        corpus()
    elif a.command == 'tokenize':
        tokenize(a.model_path)
    else:
        train(a.model_path, a.arm, a.hourly_cost)


if __name__ == '__main__':
    main()
