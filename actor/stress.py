"""One bounded 8192-token real-model update; altered-context stress, NOT RL evidence."""
import argparse
import json
import time
from pathlib import Path

import torch

from .cispo import cispo_loss
from .schema import digest, write_new
from .train_step import make_optimizer
from .transport import Actor, adapter_sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--reward-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((Path(__file__).parent / 'config.json').read_text())
    reward_result = json.loads((args.reward_run / 'result.json').read_text())
    if not reward_result['environment_reward_rl_update']:
        raise RuntimeError('real reward short-sequence update must pass first')
    steps = [json.loads(s) for s in (args.reward_run / 'steps.jsonl').read_text().splitlines()]
    advantages = json.loads((args.reward_run / 'advantages.json').read_text())['values']
    step, advantage = next((s, a) for s, a in zip(steps, advantages) if a != 0)
    result = {'scope': 'altered-context memory/compute stress only; not on-policy reward RL',
              'requested_sequence_length': 8192, 'microbatch': 1,
              'forward_completed': False, 'backward_completed': False,
              'optimizer_step': False, 'oom': False, 'nonfinite': False,
              'source_episode': step['episode_id'], 'config': config}
    started = time.monotonic()
    try:
        torch.manual_seed(config['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        actor = Actor.load(config, model_path=args.model_path)
        optimizer = make_optimizer(actor)
        generated = step['generated_token_ids']
        prompt_length = 8192 - len(generated)
        original = step['prompt_token_ids']
        # Ordinary Python text tokens, not padding; all attention positions active.
        filler = actor.tokenizer.encode('def identity(x):\n    return x\n\n', add_special_tokens=False)
        padding_length = prompt_length - len(original)
        prompt = (filler * (padding_length // len(filler) + 1))[:padding_length] + original
        ids = [prompt + generated]
        mask = [[0] * len(prompt) + [1] * len(generated)]
        attention = [[1] * 8192]
        assert len(ids[0]) == 8192 and sum(attention[0]) == 8192
        write_new(args.output / 'input.json', {'input_ids': ids, 'attention_mask': attention,
            'generated_token_mask': mask, 'sha256': digest(ids),
            'construction': 'Python-text prefix + original prompt + original generated tokens; NOT resampled'})
        old_sha = adapter_sha(actor.model, 'behavior')
        current_sha = adapter_sha(actor.model)
        result.update(gpu=torch.cuda.get_device_name(),
            total_vram_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
            actual_sequence_length=len(ids[0]), prompt_tokens=len(prompt), action_tokens=len(generated),
            decoder_gradient_checkpointing=actor.model.is_gradient_checkpointing,
            logit_chunk_tokens=config['logit_chunk_tokens'], attention_implementation='sdpa',
            trainable_parameters=sum(p.numel() for p in actor.model.parameters() if p.requires_grad),
            parameter_dtypes=sorted({str(p.dtype) for p in actor.model.parameters()}))
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        update_started = time.monotonic()
        old = actor.log_probs(ids, attention, mask, policy='behavior')[0, len(prompt):].detach()
        decoder_calls = []
        hook = actor.model.get_base_model().model.layers[0].register_forward_pre_hook(
            lambda module, inputs: decoder_calls.append('decoder_call'))
        current = actor.log_probs(ids, attention, mask, differentiable=True)[0, len(prompt):]
        loss, diagnostics = cispo_loss(current, old, torch.full_like(current, advantage),
                                      torch.ones_like(current, dtype=torch.bool),
                                      epsilon_low=config['epsilon_low'], epsilon_high=config['epsilon_high'])
        result['forward_completed'] = True
        result['first_decoder_calls_after_forward'] = len(decoder_calls)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite stress loss')
        loss.backward()
        result['backward_completed'] = True
        result['first_decoder_calls_after_backward'] = len(decoder_calls)
        result['decoder_recomputation_observed'] = len(decoder_calls) > result['first_decoder_calls_after_forward']
        hook.remove()
        params = [p for p in actor.model.parameters() if p.requires_grad]
        norm = torch.nn.utils.clip_grad_norm_(params, config['max_grad_norm'], error_if_nonfinite=True)
        if norm.item() == 0:
            raise ValueError('zero stress gradient')
        optimizer.step()
        torch.cuda.synchronize()
        result.update(optimizer_step=True, update_seconds=time.monotonic() - update_started,
                      loss=loss.item(), gradient_l2_before_clip=norm.item(), diagnostics=diagnostics)
        result['adapter_changed'] = current_sha != adapter_sha(actor.model)
        result['frozen_old_unchanged'] = old_sha == adapter_sha(actor.model, 'behavior')
        if not all(torch.isfinite(p).all() for p in params):
            raise ValueError('nonfinite stress parameters')
        result['passed'] = (result['adapter_changed'] and result['frozen_old_unchanged']
                            and result['decoder_recomputation_observed'])
    except Exception as exc:
        result.update(passed=False, error_type=type(exc).__name__, error=str(exc),
                      oom=isinstance(exc, torch.cuda.OutOfMemoryError),
                      nonfinite='nonfinite' in str(exc).lower())
        raise
    finally:
        result.update(elapsed_seconds=time.monotonic() - started,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
        write_new(args.output / 'result.json', result)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
