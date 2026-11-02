"""Small authenticated OpenAI-compatible bridge for the existing mini-SWE agent.

Qwen's native tool-call JSON is mapped to the existing bash protocol. No tools
execute in this process. All weights stay on the original GPU.
"""
import argparse
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import time
import traceback
import threading

from training.recovery_sft import OUT, TOOLS, clean, compact_history, read
from training.recovery_sft_protocol_diagnostic import parse_required_call, suppress_eos_until_native_call


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-path', required=True)
    p.add_argument('--model-manifest', type=Path, help='Pinned BF16 base identity; legacy NF4 remains the default')
    p.add_argument('--interaction-protocol', choices=['toolcall', 'text'], default='toolcall')
    p.add_argument('--memory-preflight', action='store_true', help='Synthetic full-budget inference only; no task, tools or training')
    p.add_argument('--idempotent-requests', action='store_true', help='Return the original response for an exact transport retry, including recorded traces')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--output-dir', type=Path, default=OUT)
    p.add_argument('--checkpoint-root', type=Path, default=OUT)
    p.add_argument('--base-only', action='store_true', help='Serve the pinned base without loading SFT adapters')
    p.add_argument('--record-generation', action='store_true', help='Save original token IDs and actual decoding scores for RL export')
    p.add_argument('--history-policy', choices=['legacy-128', 'full'], default='legacy-128',
                   help='Frozen SFT evaluations keep legacy-128; unified execution uses full original Actor-visible feedback')
    p.add_argument('--align-tool-example', action='store_true')
    p.add_argument('--preserve-prompt-examples', action='store_true',
                   help='Do not rewrite instructional examples in the original task history')
    p.add_argument('--require-native-bash', action='store_true',
                   help='Honor mandatory sole-tool execution with native schema prefill; never prefill a command')
    a = p.parse_args()
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              LogitsProcessor, LogitsProcessorList, StoppingCriteria,
                              StoppingCriteriaList)
    token = os.environ['SFT_BRIDGE_TOKEN']
    manifest = read(a.model_manifest) if a.model_manifest else None
    if manifest and not a.base_only:
        raise ValueError('Pinned BF16 calibration supports base-only inference')
    if a.interaction_protocol == 'text' and a.require_native_bash:
        raise ValueError('Text protocol cannot use native JSON constraints')
    tokenizer = AutoTokenizer.from_pretrained(a.model_path, local_files_only=True)
    if manifest:
        from actor.model_identity import verify_base
        verified_weights = verify_base(Path(a.model_path), manifest)
        base = AutoModelForCausalLM.from_pretrained(a.model_path, local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 0})
    else:
        from peft import PeftModel, prepare_model_for_kbit_training
        base = AutoModelForCausalLM.from_pretrained(a.model_path, local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 0},
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    if a.base_only:
        model = base
    else:
        model = PeftModel.from_pretrained(base, a.checkpoint_root / 'A/checkpoint', adapter_name='A')
        model.load_adapter(a.checkpoint_root / 'B/checkpoint', adapter_name='B')
    model.eval()
    load_memory = {'allocated_bytes': torch.cuda.memory_allocated(),
                   'reserved_bytes': torch.cuda.memory_reserved(),
                   'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                   'parameter_dtypes': sorted({str(p.dtype) for p in model.parameters()})}
    frozen = read(a.checkpoint_root / 'freeze.json')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    model_lock = threading.Lock()
    response_cache = {}
    identity = None
    if a.record_generation:
        from actor.model_identity import verify_base
        from training.recovery_sft import ROOT, sha
        config = manifest or read(ROOT / 'actor/config-7b.json')
        identity = {'model_id': config['model_id'], 'revision': config['revision'],
                    'base_weights': verified_weights if manifest else verify_base(Path(a.model_path), config),
                    'quantization': 'none / bfloat16' if manifest else 'NF4 double quantization / bfloat16 compute / prepare_model_for_kbit_training',
                    'tokenizer_config_sha256': sha(Path(a.model_path) / 'tokenizer_config.json'),
                    'tokenizer_json_sha256': sha(Path(a.model_path) / 'tokenizer.json'),
                    'adapter_sha256': {} if a.base_only else {arm: sha(a.checkpoint_root / arm / 'checkpoint/adapter_model.safetensors') for arm in ('A', 'B')}}
        identity.update(generation_config=model.generation_config.to_dict(),
                        chat_template_sha256=sha(Path(a.model_path) / 'chat_template.jinja') if (Path(a.model_path) / 'chat_template.jinja').exists() else None,
                        interaction_protocol=a.interaction_protocol,
                        torch_version=torch.__version__, transformers_version=__import__('transformers').__version__)

    if a.memory_preflight:
        if not (manifest and a.record_generation):
            raise ValueError('Memory preflight requires pinned recorded BF16 base')
        def memory_preflight():
            from training.generation_trace import decoding_trace
            length = frozen['evaluation_max_new_tokens']
            n = frozen['max_length'] - length
            ids = torch.full((1, n), tokenizer.encode('hello', add_special_tokens=False)[0],
                             dtype=torch.long, device='cuda')
            torch.manual_seed(2026102799)
            torch.cuda.reset_peak_memory_stats()
            started = time.time()
            with torch.inference_mode():
                result = model.generate(ids, attention_mask=torch.ones_like(ids),
                    max_new_tokens=length, min_new_tokens=length, max_length=n+length,
                    do_sample=True, temperature=.7, top_p=.8, top_k=20,
                    return_dict_in_generate=True, output_scores=True, output_logits=True,
                    pad_token_id=tokenizer.pad_token_id, use_cache=True)
            trace = decoding_trace(result, ids[0].tolist(), tokenizer=tokenizer,
                temperature=.7, top_p=.8, top_k=20, identity=identity, seed=2026102799,
                full_support_sampling=False)
            trace.update(synthetic_memory_only=True, training=False,
                         min_new_tokens=length, elapsed_seconds=time.time()-started,
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved())
            (a.output_dir / 'memory-preflight.json').write_text(json.dumps(trace))
        memory_preflight()
        torch.cuda.empty_cache()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self, *_):
            pass

        def answer(self, code, obj):
            payload = json.dumps(obj).encode()
            if getattr(self, 'streaming', False):
                self.heartbeat_stop.set()
                with self.write_lock:
                    self.wfile.write(f'{len(payload):x}\r\n'.encode()+payload+b'\r\n0\r\n\r\n')
                    self.wfile.flush()
                return
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self.answer(200, {'ready': True})

        def do_POST(self):
            if self.headers.get('Authorization') != 'Bearer ' + token:
                return self.answer(401, {'error': {'message': 'Unauthorized'}})
            # Leading JSON whitespace keeps a queued non-streaming OpenAI request
            # alive through the proxy. Only one thread may use GPU/adapters.
            self.streaming = True
            self.write_lock = threading.Lock()
            self.heartbeat_stop = threading.Event()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Transfer-Encoding', 'chunked')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            self.peer_closed = False
            def heartbeat():
                while not self.heartbeat_stop.is_set():
                    try:
                        with self.write_lock:
                            self.wfile.write(b'1\r\n\n\r\n')
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        self.peer_closed = True
                        return
                    self.heartbeat_stop.wait(15)
            beat = threading.Thread(target=heartbeat, daemon=True)
            beat.start()
            queued = time.time()
            try:
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                with model_lock:
                    self.queue_seconds = time.time()-queued
                    if not self.peer_closed:
                        self.infer(request)
            finally:
                self.heartbeat_stop.set()
                beat.join(timeout=1)

        def infer(self, request):
            started = time.time()
            try:
                import hashlib
                request_sha = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
                if request_sha in response_cache and (not a.record_generation or a.idempotent_requests):
                    with (a.output_dir / 'transport-cache-hits.jsonl').open('a') as f:
                        f.write(json.dumps({'epoch': time.time(), 'request_sha256': request_sha,
                                            'response_id': response_cache[request_sha]['id'],
                                            'new_generation': False})+'\n')
                    return self.answer(200, response_cache[request_sha])
                arm = request['model'].split('/')[-1]
                assert arm in ('base', 'A', 'B')
                if a.base_only and arm != 'base':
                    raise ValueError('base-only service cannot silently serve an adapter arm')
                messages = [clean(m) for m in request['messages']]
                if a.align_tool_example and not a.preserve_prompt_examples:
                    messages = align_prompt(messages)
                if a.history_policy == 'legacy-128':
                    messages = compact_history(messages, tokenizer)
                prefix = '<tool_call>\n{"name": "bash", "arguments": ' if a.require_native_bash else ''
                prompt = tokenizer.apply_chat_template(messages, tools=TOOLS if a.interaction_protocol == 'toolcall' else None, add_generation_prompt=True,
                                                       tokenize=False)+prefix
                ids = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').input_ids.to('cuda')
                n = ids.shape[1]
                generation = None
                temperature = float(request.get('temperature', 0.)) if a.record_generation else 0.
                top_p = float(request.get('top_p', 1.))
                top_k = int(request.get('top_k', (request.get('extra_body') or {}).get('top_k', 0)))
                import math
                if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1 or top_k < 0:
                    raise ValueError('invalid sampling parameters')
                max_new_tokens = frozen['evaluation_max_new_tokens']
                if a.record_generation:
                    max_new_tokens = min(int(request.get('max_tokens', max_new_tokens)), max_new_tokens)
                    if max_new_tokens <= 0:
                        raise ValueError('positive max_tokens required')
                # Treat an exhausted context budget as a recorded policy-budget
                # failure, not a service error or truncated/rewritten history.
                if n + max_new_tokens > frozen['max_length']:
                    text = 'Context budget exhausted.'
                    completion = 0
                else:
                    if arm != 'base' and not a.base_only:
                        model.set_adapter(arm)
                    class CompleteNativeCall(StoppingCriteria):
                        def __call__(self, input_ids, scores, **kwargs):
                            value=prefix+tokenizer.decode(input_ids[0,n:],skip_special_tokens=True)
                            try:
                                parse_required_call(value)
                                return True
                            except (ValueError,TypeError):
                                return False
                    class SuppressPrematureEos(LogitsProcessor):
                        def __init__(self):
                            eos = model.generation_config.eos_token_id
                            self.eos_ids = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))

                        def __call__(self, input_ids, scores):
                            value=prefix+tokenizer.decode(input_ids[0,n:],skip_special_tokens=True)
                            try:
                                parse_required_call(value)
                            except (ValueError,TypeError):
                                complete=False
                            else:
                                complete=True
                            return suppress_eos_until_native_call(scores, self.eos_ids,
                                                                  call_complete=complete)
                    root_seed = request.get('seed')
                    seed = root_seed
                    if manifest and root_seed is not None:
                        turn = sum(m['role'] == 'assistant' for m in messages)
                        seed = int.from_bytes(hashlib.sha256(f'{root_seed}:{turn}'.encode()).digest()[:8], 'big') % (2**63)
                    if seed is not None:
                        torch.manual_seed(int(seed))
                    generation_args = ({'return_dict_in_generate': True, 'output_scores': True, 'output_logits': True}
                                       if a.record_generation else {})
                    if temperature > 0:
                        generation_args.update(temperature=temperature, top_p=top_p, top_k=top_k)
                    generation_args['max_length'] = n + max_new_tokens
                    torch.cuda.reset_peak_memory_stats()
                    with (model.disable_adapter() if arm == 'base' and not a.base_only else nullcontext()), torch.inference_mode():
                        result = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=temperature > 0,
                            max_new_tokens=max_new_tokens, use_cache=True,
                            logits_processor=LogitsProcessorList([SuppressPrematureEos()]) if a.require_native_bash else None,
                            stopping_criteria=StoppingCriteriaList([CompleteNativeCall()]) if a.require_native_bash else None,
                            pad_token_id=tokenizer.pad_token_id if manifest else tokenizer.eos_token_id, **generation_args)
                    if a.record_generation:
                        from training.generation_trace import decoding_trace
                        generation = decoding_trace(result, ids[0].tolist(), tokenizer=tokenizer,
                            temperature=temperature, identity={**identity, 'active_arm': arm,
                                'effective_generation': {
                                    'max_new_tokens': max_new_tokens, 'max_length': n + max_new_tokens,
                                    'do_sample': temperature > 0, 'temperature': temperature,
                                     'top_p': top_p if temperature > 0 else None,
                                     'top_k': top_k if temperature > 0 else None, 'seed': seed,
                                    'eos_token_ids': model.generation_config.eos_token_id,
                                    'suppress_eos_until_complete_native_bash_json': a.require_native_bash,
                                    'prompt_example_rewritten': a.align_tool_example and not a.preserve_prompt_examples,
                                }}, seed=seed,
                             top_p=top_p, top_k=top_k,
                             full_support_sampling=temperature > 0 and top_p == 1. and top_k == 0 and not a.require_native_bash)
                        generation.update(history_policy=a.history_policy, forced_prefix=prefix,
                                          tools=TOOLS if a.interaction_protocol == 'toolcall' else None,
                                          root_seed=root_seed,
                                          seed_derivation='sha256(root_seed:assistant_message_count)[:8] modulo 2**63' if manifest else 'request_seed',
                                          visible_messages=messages, request_sha256=request_sha,
                                          protocol_constraints=(['suppress_eos_until_complete_native_bash_json']
                                                                 if a.require_native_bash else []))
                        generation['cuda_memory'] = {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                                                     'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
                        generation['behavior_distribution'] = 'temperature_then_top_k_then_top_p_renormalized' if temperature > 0 else 'greedy_delta'
                        eos_ids = model.generation_config.eos_token_id
                        eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
                        generation['eos_masked_at_decoding_steps'] = [
                            all(torch.isneginf(score[0, token]).item() for token in eos_ids)
                            for score in result.scores]
                        generation['raw_model_argmax_token_ids'] = [int(logits[0].argmax()) for logits in result.logits]
                        if a.require_native_bash:
                            generation['logprob_distribution'] = 'post-logits-processor conditional action distribution'
                        if a.require_native_bash and temperature > 0:
                            generation['full_support_sampling'] = False
                            generation['greedy_logprob_semantics'] = None
                    generated = (result.sequences if a.record_generation else result)[0, n:]
                    completion = len(generated)
                    text = prefix+tokenizer.decode(generated, skip_special_tokens=True)
                calls = []
                wrapper_repair = False
                for i, value in enumerate(re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', text, re.S)):
                    try:
                        value = json.loads(value)
                        assert value['name'] == 'bash' and isinstance(value['arguments']['command'], str)
                        calls.append({'id': f'call_{time.time_ns()}_{i}', 'type': 'function',
                            'function': {'name': 'bash', 'arguments': json.dumps(value['arguments'])}})
                    except (AssertionError, KeyError, ValueError, TypeError):
                        pass  # Return raw malformed text to the original agent.
                if a.require_native_bash and not calls:
                    try:
                        value=parse_required_call(text)
                        calls=[{'id':f'call_{time.time_ns()}_0','type':'function',
                            'function':{'name':'bash','arguments':json.dumps(value['arguments'])}}]
                        wrapper_repair=True
                    except (ValueError,TypeError):
                        pass
                if a.interaction_protocol == 'text':
                    calls = []
                message = {'role': 'assistant', 'content': text if a.interaction_protocol == 'text' else ('' if wrapper_repair else re.sub(r'<tool_call>.*?</tool_call>', '', text, flags=re.S).strip())}
                if calls:
                    message['tool_calls'] = calls
                usage = {'prompt_tokens': n, 'completion_tokens': completion, 'total_tokens': n + completion}
                eos = model.generation_config.eos_token_id
                eos = [eos] if isinstance(eos, int) else (eos or [])
                ended_on_eos = bool(completion and int(generated[-1]) in eos)
                finish_reason = 'length' if completion == max_new_tokens and not ended_on_eos else ('tool_calls' if calls else 'stop')
                ledger = {'arm': arm, 'started_epoch': started, 'seconds': time.time()-started,
                          'request': request,
                          'request_sha256': request_sha,
                          'alignment_requested': a.align_tool_example,
                          'aligned_tool_example': a.align_tool_example and not a.preserve_prompt_examples,
                          'mandatory_bash_schema_prefill': prefix,
                          'stop_on_complete_function_json':a.require_native_bash,
                          'suppress_eos_until_complete_function_json':a.require_native_bash,
                          'max_new_tokens': max_new_tokens, 'effective_max_length': n + max_new_tokens,
                          'eos_token_ids': model.generation_config.eos_token_id,
                          'required_json_wrapper_mapped': wrapper_repair,
                          'queue_seconds': self.queue_seconds, 'transport_revision': 'chunked-json-whitespace-v1',
                          'prompt_example_rewritten': a.align_tool_example and not a.preserve_prompt_examples,
                          'original_prompt_examples_preserved': a.preserve_prompt_examples,
                          'usage': usage, 'tool_calls': len(calls),
                           'finish_reason': finish_reason, 'raw_response': text,
                           'context_budget_exhausted': n + max_new_tokens > frozen['max_length'],
                           'temperature': temperature, 'top_p': top_p, 'top_k': top_k}
                with (a.output_dir / 'inference-ledger.jsonl').open('a') as f:
                    f.write(json.dumps(ledger) + '\n')
                payload = {'id': f'chatcmpl-{time.time_ns()}', 'object': 'chat.completion',
                    'created': int(time.time()), 'model': arm, 'usage': usage,
                    'choices': [{'index': 0, 'message': message,
                                   'finish_reason': finish_reason}]}
                if generation is not None:
                    generation['response_id'] = payload['id']
                    generation['tool_call_ids'] = [c['id'] for c in calls]
                    payload['tc_generation'] = generation
                    with (a.output_dir / 'generation-ledger.jsonl').open('a') as f:
                        f.write(json.dumps(generation) + '\n')
                if not a.record_generation or a.idempotent_requests:
                    response_cache[request_sha] = payload
                self.answer(200, payload)
            except Exception:
                traceback.print_exc()
                self.answer(500, {'error': {'message': 'Inference failed; inspect GPU log'}})

    write_ready = a.output_dir / 'server-ready.json'
    write_ready.write_text(json.dumps({'epoch': time.time(), 'port': a.port,
        'arms': ['base'] if a.base_only else ['base', 'A', 'B'],
        'record_generation': a.record_generation, 'history_policy': a.history_policy,
        'load_memory': load_memory, 'identity': identity}))
    ThreadingHTTPServer(('127.0.0.1', a.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
