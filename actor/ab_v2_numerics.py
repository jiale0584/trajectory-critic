"""Minimal AB002 fixed-token GPU diagnosis. No generation, optimizer or regrading."""
import argparse
import json
import math
from pathlib import Path
import tarfile
import time

from .schema import file_sha, validate, write_new

ARCHIVE_SHA = 'dcb443784646d8dcb4b145573e399a9490109f90c1307419120398c4b29e27c1'
PREFIX = 'trajectory-critic/training/artifacts/'
TARGETS = {('e021', 3): 187, ('e008', 1): 753}


def prepare(archive, output):
    if file_sha(archive) != ARCHIVE_SHA:
        raise ValueError('unexpected AB002 archive')
    output.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, 'r:gz') as tar:
        source = tar.extractfile(PREFIX + 'ab-v1/20261026-A-first/round-000/steps.jsonl').read()
        steps = [json.loads(line) for line in source.splitlines()]
        chosen = [s for s in steps if (s['episode_id'], s['step_id']) in TARGETS]
        assert len(chosen) == 2
        for s in chosen:
            validate(s)
        (output / 'steps.jsonl').write_text(''.join(json.dumps(s, ensure_ascii=False) + '\n' for s in chosen))
        prefix = PREFIX + 'ab-v1/20261026-common/checkpoint/'
        for member in tar:
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            relative = Path(member.name[len(prefix):])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('unsafe archive member')
            target = output / 'checkpoint' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(member).read())
    from .checkpoint import verify
    checkpoint = verify(output / 'checkpoint')
    assert checkpoint['update_index'] == 0
    write_new(output / 'inputs.json', {'archive_sha256': ARCHIVE_SHA,
        'steps_sha256': file_sha(output / 'steps.jsonl'),
        'checkpoint_manifest_sha256': file_sha(output / 'checkpoint/manifest.json'),
        'targets': [{'episode_id': e, 'step_id': s, 'generated_token_index': i} for (e, s), i in TARGETS.items()],
        'scope': 'two original decisions and true common checkpoint; historical batch remains rejected'})


def forced_cached(actor, step):
    import torch
    old = []
    with actor.policy('behavior'), torch.no_grad(), actor.autocast():
        ids = torch.tensor([step['prompt_token_ids']], device=actor.device)
        past = None
        for token in step['generated_token_ids']:
            out = actor.model(input_ids=ids, past_key_values=past, use_cache=True, num_logits_to_keep=1)
            logp = torch.log_softmax(out.logits[0, -1].float() / step['sampling']['temperature'], -1)
            old.append(logp[token].item())
            past = out.past_key_values
            ids = torch.tensor([[token]], device=actor.device)
    return torch.tensor(old)


def diagnose(inputs, model_path, output, *, filter_v21=False):
    import torch
    from .checkpoint import restore, rng_state, state_sha
    from .cispo import cispo_loss
    from .multistep import audit_context
    identity = json.loads((inputs / 'inputs.json').read_text())
    if (identity['archive_sha256'] != ARCHIVE_SHA or
        identity['steps_sha256'] != file_sha(inputs / 'steps.jsonl') or
        identity['checkpoint_manifest_sha256'] != file_sha(inputs / 'checkpoint/manifest.json')):
        raise ValueError('fixed inputs changed')
    started = time.monotonic()
    actor, optimizer, cursor = restore(inputs / 'checkpoint', model_path=model_path, device='cuda', dtype='bfloat16')
    steps = [json.loads(line) for line in (inputs / 'steps.jsonl').read_text().splitlines()]
    if len(steps) != 2 or any(s['behavior_version'] != actor.behavior_version for s in steps):
        raise ValueError('not original behavior')
    before = (actor.version(), actor.version('behavior'), state_sha(optimizer.state_dict()), state_sha(rng_state()))
    context = audit_context(actor, steps)
    if filter_v21:
        from .numeric_filter import probability_audit, RULE
        filtering = probability_audit(actor, steps, output.with_name('filter-audit.json'), RULE)
        after = (actor.version(), actor.version('behavior'), state_sha(optimizer.state_dict()), state_sha(rng_state()))
        unchanged = before == after and file_sha(inputs / 'steps.jsonl') == identity['steps_sha256']
        write_new(output, {'schema': 'tc-ab-v2.1-fixed-numeric-check-v1', 'inputs': identity,
            'ready_for_fresh_calibration': unchanged and filtering['passed'], 'filtering': filtering,
            'actor_behavior_optimizer_rng_unchanged': unchanged, 'optimizer_steps': 0,
            'new_samples': 0, 'historical_batch_still_rejected': True})
        if not unchanged:
            raise RuntimeError('diagnostic changed policy/optimizer/RNG/evidence')
        return
    rows = []
    finite = True
    tolerance = actor.config['bf16_logprob_parity_atol']
    for step in steps:
        old = torch.tensor(step['behavior_token_logprobs'])
        cached = forced_cached(actor, step)
        evaluation = actor.score_step(step, policy='behavior').detach().cpu()
        chunk_size = actor.config['logit_chunk_tokens']
        actor.config['logit_chunk_tokens'] = 1
        try:
            head_one = actor.score_step(step, policy='behavior').detach().cpu()
        finally:
            actor.config['logit_chunk_tokens'] = chunk_size
        grads = {}
        for mode in ('actual_recorded_weight', 'ratio_one_coefficient'):
            actor.model.zero_grad(set_to_none=True)
            current = actor.score_step(step, differentiable=True)
            detached = current.detach().cpu()
            old_for_loss = old.to(actor.device) if mode == 'actual_recorded_weight' else current.detach()
            loss, _ = cispo_loss(current, old_for_loss, torch.ones_like(current), torch.ones_like(current), denominator=20868)
            loss.backward()
            params = [p for n, p in actor.model.named_parameters() if p.requires_grad]
            vector = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().cpu().flatten() for p in params])
            finite &= bool(torch.isfinite(vector).all()) and vector.norm().item() > 0
            grads[mode] = vector
            del current, loss
        g, ideal = grads['actual_recorded_weight'], grads['ratio_one_coefficient']
        i = TARGETS[(step['episode_id'], step['step_id'])]
        finite &= all(bool(torch.isfinite(v).all()) for v in (old, cached, evaluation, head_one, detached))
        delta = detached - old
        rows.append({'episode_id': step['episode_id'], 'step_id': step['step_id'], 'target_index': i,
            'cached_replay_vs_recorded_max': (cached-old).abs().max().item(),
            'teacher_vs_recorded_max_diagnostic_only': (evaluation-old).abs().max().item(),
            'train_vs_eval_max': (detached-evaluation).abs().max().item(),
            'head_chunk_1_vs_16_max': (head_one-evaluation).abs().max().item(),
            'target_signed_log_ratio': delta[i].item(), 'target_ratio': delta[i].double().exp().item(),
            'gradient_actual_l2': g.norm().item(), 'gradient_ratio_one_l2': ideal.norm().item(),
            'gradient_difference_l2': (g-ideal).norm().item(),
            'gradient_relative_difference': (g-ideal).norm().item()/ideal.norm().item() if ideal.norm() > 0 else None,
            'gradient_cosine': torch.nn.functional.cosine_similarity(g, ideal, dim=0).item(),
            'behavior_teacher_logprobs': evaluation.tolist(), 'forced_cached_logprobs': cached.tolist(),
            'train_logprobs': detached.tolist()})
    actor.model.zero_grad(set_to_none=True)
    after = (actor.version(), actor.version('behavior'), state_sha(optimizer.state_dict()), state_sha(rng_state()))
    unchanged = before == after and file_sha(inputs / 'steps.jsonl') == identity['steps_sha256']
    ready = (finite and unchanged and all(r['cached_replay_vs_recorded_max'] <= tolerance and
              r['train_vs_eval_max'] <= tolerance for r in rows))
    result = {'schema': 'tc-ab-v2-fixed-numeric-check-v1', 'inputs': identity, 'checkpoint_cursor': cursor,
        'ready_for_fresh_calibration': ready, 'finite_nonzero_diagnostic_gradients': finite,
        'actor_behavior_optimizer_rng_unchanged': unchanged, 'context': context, 'rows': rows,
        'unit_advantage_is_diagnostic_not_reward': True, 'historical_batch_still_rejected': True,
        'historical_teacher_vs_cached_not_retroactive_admission_gate': True,
        'new_sample_fresh_parity_limit': tolerance, 'optimizer_steps': 0, 'new_samples': 0,
        'elapsed_seconds': time.monotonic()-started}
    def finite_json(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: finite_json(v) for k, v in value.items()}
        if isinstance(value, list):
            return [finite_json(v) for v in value]
        return value
    write_new(output, finite_json(result))
    if not ready:
        raise RuntimeError('fixed-token reproduction/train-path check failed; evidence saved')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'check'])
    p.add_argument('--archive', type=Path)
    p.add_argument('--inputs', type=Path)
    p.add_argument('--model-path', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--filter-v21', action='store_true')
    args = p.parse_args()
    if args.command == 'prepare':
        if not args.archive:
            p.error('prepare requires --archive')
        prepare(args.archive, args.output)
    else:
        if not args.inputs or not args.model_path:
            p.error('check requires --inputs and --model-path')
        diagnose(args.inputs, args.model_path, args.output, filter_v21=args.filter_v21)


if __name__ == '__main__':
    main()
