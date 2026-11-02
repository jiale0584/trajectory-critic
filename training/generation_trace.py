"""Token metadata from the *actual* HF decoding scores, never a second forward."""
import math


def validate_trace(trace, response_id, tool_call_ids):
    if trace.get('schema') != 'tc-native-bash-generation-v1' or trace.get('response_id') != response_id:
        raise ValueError('generation/response identity mismatch')
    prompt, generated = trace['prompt_token_ids'], trace['generated_token_ids']
    if not generated or any(type(x) is not int or x < 0 for x in prompt + generated):
        raise ValueError('invalid native token IDs')
    if trace['input_ids'] != prompt + generated or trace['generated_token_mask'] != [0] * len(prompt) + [1] * len(generated):
        raise ValueError('invalid action token boundary')
    lp = trace['behavior_logprobs']
    if len(lp) != len(generated) or not all(math.isfinite(x) and x <= 1e-5 for x in lp):
        raise ValueError('invalid generation-time behavior logprobs')
    if trace.get('tool_call_ids') != tool_call_ids or not trace.get('policy_identity'):
        raise ValueError('missing policy/tool mapping')
    if trace.get('full_support_sampling'):
        sampling = trace['sampling']
        if sampling['temperature'] <= 0 or sampling['top_p'] != 1 or sampling['top_k'] != 0:
            raise ValueError('inconsistent full-support policy')
    elif trace.get('sampling', {}).get('temperature', 0) == 0 and any(x != 0 for x in lp):
        raise ValueError('greedy behavior must be identified as a delta policy')
    if trace.get('protocol_constraints') and trace.get('full_support_sampling'):
        raise ValueError('constrained decoding cannot claim full-support sampling')
    for key in ('decoding_model_logprobs', 'raw_model_logprobs'):
        if key in trace and (len(trace[key]) != len(generated) or
                not all(math.isfinite(x) and x <= 1e-5 for x in trace[key])):
            raise ValueError('invalid ' + key)


def decoding_trace(result, prompt_ids, *, tokenizer, temperature, identity, seed=None,
                   full_support_sampling=None, top_p=1., top_k=0):
    import torch
    generated = result.sequences[0, len(prompt_ids):].detach().cpu().tolist()
    if len(result.scores) != len(generated):
        raise ValueError('decoding score/token alignment mismatch')
    model_lp = [torch.log_softmax(scores[0].float(), dim=-1)[token].item()
                for scores, token in zip(result.scores, generated)]
    if not all(math.isfinite(x) for x in model_lp):
        raise ValueError('nonfinite selected decoding logprob')
    trace = {
        'schema': 'tc-native-bash-generation-v1',
        'prompt_token_ids': list(prompt_ids),
        'generated_token_ids': generated,
        'input_ids': list(prompt_ids) + generated,
        'generated_token_mask': [0] * len(prompt_ids) + [1] * len(generated),
        'behavior_logprobs': model_lp if temperature > 0 else [0.] * len(generated),
        'decoding_model_logprobs': model_lp,
        'logprob_source': 'actual_generate_output_scores; no teacher-forced recomputation',
        'full_support_sampling': (temperature > 0 and top_p == 1. and top_k == 0) if full_support_sampling is None else full_support_sampling,
        'sampling': {'temperature': temperature, 'top_p': top_p, 'top_k': top_k,
                     'do_sample': temperature > 0, 'seed': seed},
        'greedy_logprob_semantics': 'delta behavior policy: chosen token probability=1' if temperature == 0 else None,
        'policy_identity': identity,
        'raw_generated_text': tokenizer.decode(generated, skip_special_tokens=False),
        'forced_prefix_is_prompt_not_action': True,
    }
    raw_logits = getattr(result, 'logits', None)
    if raw_logits is not None:
        if len(raw_logits) != len(generated):
            raise ValueError('raw logits/token alignment mismatch')
        trace['raw_model_logprobs'] = [
            torch.log_softmax(logits[0].float(), dim=-1)[token].item()
            for logits, token in zip(raw_logits, generated)]
        trace['raw_model_logprob_source'] = 'same_generate_output_logits_before_logits_processors'
        if not all(math.isfinite(x) for x in trace['raw_model_logprobs']):
            raise ValueError('nonfinite raw model logprob')
    return trace
