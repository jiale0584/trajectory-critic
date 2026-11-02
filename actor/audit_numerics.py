"""No sampling/update: inspect cached-vs-teacher-force floating-point differences."""
import argparse
import json
from pathlib import Path

import torch

from .schema import file_sha, write_new
from .transport import Actor


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compare-fp32-head', action='store_true',
                   help='Diagnostic only: forced cached replay vs full scoring with FP32 head; no sampling')
    args = p.parse_args()
    experiment = json.loads((args.run / 'experiment.json').read_text())
    device, dtype = experiment['device'], experiment['dtype']
    if device == 'cpu':
        torch.set_num_threads(4)
    torch.manual_seed(experiment['config']['seed'])
    actor = Actor.load(experiment['config'], model_path=args.model_path, device=device, dtype=dtype)
    steps = [json.loads(line) for line in (args.run / 'steps.jsonl').read_text().splitlines()]
    results = {}
    for chunk in (16, 1):
        actor.config['logit_chunk_tokens'] = chunk
        errors = []
        for step in steps:
            if actor.behavior_version != step['behavior_version']:
                raise ValueError('not the original behavior snapshot')
            actual = actor.score_step(step, policy='behavior')
            old = torch.tensor(step['behavior_token_logprobs'], device=actor.device)
            difference = actual - old
            errors.extend(difference.tolist())
        results[str(chunk)] = {'max_abs_logprob_error': max(map(abs, errors)),
            'mean_abs_logprob_error': sum(map(abs, errors)) / len(errors),
            'max_absolute_ratio_deviation_from_one': (torch.tensor(errors).exp() - 1).abs().max().item()}
    if args.compare_fp32_head:
        base = actor.model.get_base_model()
        weight = base.lm_head.weight.detach().float()
        def fp32_head(h):
            with torch.autocast('cuda', enabled=False):
                return torch.nn.functional.linear(h.float(), weight)
        base.lm_head.forward = fp32_head
        actor.config['logit_chunk_tokens'] = 16
        differences = []
        with actor.policy('behavior'), torch.no_grad():
            for step in steps:
                cached, past = [], None
                ids = torch.tensor([step['prompt_token_ids']], device=actor.device)
                for token in step['generated_token_ids']:
                    out = actor.model(input_ids=ids, past_key_values=past, use_cache=True,
                                      num_logits_to_keep=1)
                    logp = torch.log_softmax(out.logits[0, -1].float() / step['sampling']['temperature'], -1)
                    cached.append(logp[token].item())
                    past = out.past_key_values
                    ids = torch.tensor([[token]], device=actor.device)
                full = actor.score_step(step, policy='behavior')
                differences.extend((full - torch.tensor(cached, device=actor.device)).tolist())
        results['fp32_head_forced_replay'] = {'max_abs_logprob_error': max(map(abs, differences)),
            'mean_abs_logprob_error': sum(map(abs, differences)) / len(differences),
            'max_absolute_ratio_deviation_from_one': (torch.tensor(differences).exp() - 1).abs().max().item(),
            'note': 'Different reference computation; diagnostic only, NOT replacement behavior logprobs'}
        hook = base.model.embed_tokens.register_forward_hook(lambda module, inputs, output: output.float())
        differences = []
        with actor.policy('behavior'), torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for step in steps:
                cached, past = [], None
                ids = torch.tensor([step['prompt_token_ids']], device=actor.device)
                for token in step['generated_token_ids']:
                    out = actor.model(input_ids=ids, past_key_values=past, use_cache=True,
                                      num_logits_to_keep=1)
                    logp = torch.log_softmax(out.logits[0, -1].float() / step['sampling']['temperature'], -1)
                    cached.append(logp[token].item())
                    past = out.past_key_values
                    ids = torch.tensor([[token]], device=actor.device)
                full = actor.score_step(step, policy='behavior')
                differences.extend((full - torch.tensor(cached, device=actor.device)).tolist())
        hook.remove()
        results['fp32_residual_and_head_forced_replay'] = {
            'max_abs_logprob_error': max(map(abs, differences)),
            'mean_abs_logprob_error': sum(map(abs, differences)) / len(differences),
            'max_absolute_ratio_deviation_from_one': (torch.tensor(differences).exp() - 1).abs().max().item(),
            'note': 'BF16 matmul, FP32 residual/head; different reference computation, no sampling/update'}
    result = {'scope': f'pretrained 1.5B {device}/{dtype} cache vs full-prefix numerical calibration; no sampling/update',
        'source_run': str(args.run), 'source_steps_sha256': file_sha(args.run / 'steps.jsonl'),
        'behavior_version': actor.behavior_version, 'token_count': len(errors),
        'chunk_results': results, 'original_atol': experiment['config'][
            'bf16_logprob_parity_atol' if dtype == 'bfloat16' else 'fp32_logprob_parity_atol']}
    write_new(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
