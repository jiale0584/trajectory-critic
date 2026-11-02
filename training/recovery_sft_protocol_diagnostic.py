"""Offline comparison of saved Base/A/B failures against the actual Qwen bridge."""
import argparse
import json
from pathlib import Path

from training.recovery_sft import ROOT, TOOLS, clean, compact_history, read, sha, write

PSEUDO_CALL = '[Makes bash tool call with {"command": "ls -la"} as arguments]'
NATIVE_CALL = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls -la"}}\n</tool_call>'


def parse_required_call(text):
    """Map one complete native JSON object after the mandatory server prefix.

    A closing Markdown fence is presentation residue observed in all three real
    probes. Never extract commands from Markdown/tutorials or incomplete JSON.
    """
    if not text.startswith('<tool_call>\n'):
        raise ValueError('Missing mandatory native prefix')
    body=text[len('<tool_call>\n'):].lstrip()
    value,end=json.JSONDecoder().raw_decode(body)
    tail=body[end:].strip()
    if tail not in ('','```') and not __import__('re').fullmatch(r'</[A-Za-z_][A-Za-z0-9_:-]*>',tail):
        raise ValueError('Extra prose or multiple objects after required call')
    if not isinstance(value,dict) or set(value)!={'name','arguments'} or value['name']!='bash':
        raise ValueError('Expected the sole bash function')
    args=value['arguments']
    if not isinstance(args,dict) or set(args)!={'command'} or not isinstance(args['command'],str) or not args['command'].strip():
        raise ValueError('Invalid bash arguments')
    return value


def suppress_eos_until_native_call(scores, eos_token_ids, *, call_complete):
    """Keep termination inside the existing Bash JSON contract, without editing tokens."""
    if not call_complete and eos_token_ids:
        scores[:, list(eos_token_ids)] = -float('inf')
    return scores


def align_prompt(messages):
    """Replace only the explanatory pseudo-action with the existing native wire format."""
    result = []
    for m in messages:
        m = dict(m)
        if m['role'] == 'user' and '<example_response>' in m['content']:
            m['content'] = m['content'].replace(PSEUDO_CALL, NATIVE_CALL)
        result.append(m)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer', required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    output = ROOT/'reports/failure-aware-sft-v2-002'
    examples = []
    for arm in ('base', 'a', 'b'):
        source = ROOT/f'reports/failure-aware-sft-v2-001/evidence/t01-{arm}/mini-swe-agent.trajectory.json'
        raw = read(source)
        messages = [clean(m) for m in raw['messages'][:2]]
        response = raw['messages'][2]['extra']['response']
        content = response['choices'][0]['message']['content']
        prompt = t.apply_chat_template(compact_history(messages, t), tools=TOOLS,
                                       tokenize=False, add_generation_prompt=True)
        ids = t.encode(prompt, add_special_tokens=False)
        fixed = t.apply_chat_template(align_prompt(messages), tools=TOOLS,
                                      tokenize=False, add_generation_prompt=True)
        assert len(ids) == response['usage']['prompt_tokens']
        examples.append({'arm': arm, 'source': str(source.relative_to(ROOT)), 'source_sha256': sha(source),
            'actual_output': content, 'api_tool_calls': response['choices'][0]['message'].get('tool_calls'),
            'native_tag_present_in_output': '<tool_call>' in content,
            'pseudo_example_in_input': PSEUDO_CALL in prompt,
            'native_schema_in_system_template': '<tools>' in prompt and '<tool_call>' in prompt,
            'reconstructed_prompt_tokens': len(ids), 'recorded_prompt_tokens': response['usage']['prompt_tokens'],
            'original_prompt_sha256': __import__('hashlib').sha256(prompt.encode()).hexdigest(),
            'fixed_prompt_sha256': __import__('hashlib').sha256(fixed.encode()).hexdigest(),
            'saved_model_kwargs': raw['info']['config']['model']['model_kwargs']})
        write(output/f'failure-example-{arm}.json', examples[-1])
        (output/f'prompt-{arm}-before.txt').write_text(prompt)
        (output/f'prompt-{arm}-after.txt').write_text(fixed)
    tags = '<tool_call></tool_call>'
    ids = t.encode(tags, add_special_tokens=False)
    assert t.decode(ids, skip_special_tokens=True) == tags
    write(output/'diagnostic.json', {'examples': examples,
        'tool_tags_ids': ids, 'tool_tags_survive_skip_special_tokens': True,
        'generation_prompt_suffix': '<|im_start|>assistant\n',
        'deterministic_mismatch': 'User correct-response example is literal pseudo-action; bridge accepts native tool_call JSON only.',
        'not_demonstrated_offline': 'Whether correcting that example is sufficient for natural native calls requires a real model call.',
        'repair': 'exact pseudo-example substitution shared across Base/A/B; no Markdown extraction or relaxed parser',
        'inference_config': 'greedy all arms; provider reasoning_effort ignored by local bridge, top_p/temperature defaults inactive under do_sample=False'})
    print(json.dumps({'prompt_token_counts_match': True, 'tags_preserved': True,
                      'outputs_have_native_calls': [e['native_tag_present_in_output'] for e in examples]}, indent=2))


if __name__ == '__main__':
    main()
