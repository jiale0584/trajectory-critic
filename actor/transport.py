"""In-process Actor transport, independent per-step prompts and immutable old LoRA.

No HTTP server, API histories, scalar head, vocabulary-sized episode logits, or
distributed stack. Tool execution remains the caller's responsibility.
"""
from __future__ import annotations

import copy
import hashlib
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

import torch
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from .schema import SCHEMA, behavior_hash, digest, file_sha, validate
from .model_identity import verify_base


def adapter_sha(model, name='default'):
    h = hashlib.sha256()
    for key, tensor in sorted(get_peft_model_state_dict(model, adapter_name=name).items()):
        value = tensor.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str((value.dtype, tuple(value.shape))).encode())
        h.update(value.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def reload_adapter_exact(model, path, name='default'):
    """Restore stored adapter dtype BEFORE copying its checkpoint tensors.

    PEFT can allocate from the BF16 backbone, round FP32 checkpoint values into
    BF16, and promote them only afterwards. That is not an exact RL resume.
    """
    from peft.utils.save_and_load import load_peft_weights
    state=load_peft_weights(str(path),device='cpu',local_files_only=True)
    for key,parameter in model.named_parameters():
        if 'lora_' in key and '.'+name+'.' in key:
            saved=state.get(key.replace('.'+name+'.','.'))
            if saved is not None and parameter.dtype!=saved.dtype:
                parameter.data=parameter.data.to(dtype=saved.dtype)
    set_peft_model_state_dict(model,state,adapter_name=name)


def tokenizer_sha(tokenizer):
    return digest({'backend': tokenizer.backend_tokenizer.to_str(),
                   'chat_template': tokenizer.chat_template,
                   'special_tokens': tokenizer.special_tokens_map})


def fp32_head_forward(module, hidden):
    # Frozen derived buffer; one copy shared by current and behavior adapters.
    with torch.autocast('cuda', enabled=False):
        return torch.nn.functional.linear(hidden.float(), module.tc_fp32_weight)


class Actor:
    def __init__(self, model, tokenizer, config, *, base_identity, initialize_old=True):
        self.model, self.tokenizer = model, tokenizer
        self.config, self.base_identity = copy.deepcopy(config), copy.deepcopy(base_identity)
        self.tokenizer_sha = tokenizer_sha(tokenizer)
        self.update_index = 0
        if initialize_old:
            model.add_adapter('behavior', copy.deepcopy(model.peft_config['default']))
        self._activate('default', training=False)
        if initialize_old:
            self.snapshot_behavior()

    @classmethod
    def load(cls, config, *, model_path=None, device='cuda', dtype='bfloat16', adapter_path=None):
        if device == 'cuda':
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError('CUDA BF16 unavailable; no GPU acceptance performed')
            if dtype != 'bfloat16':
                raise ValueError('GPU reference recipe requires BF16')
        elif device != 'cpu' or dtype != 'float32':
            raise ValueError('Only CUDA/BF16 or explicitly labeled CPU/FP32 verification is supported')
        controls = config.get('cuda_numerical_controls') if device == 'cuda' else None
        if controls is not None:
            if (controls['torch_version'] != torch.__version__ or controls['cuda_version'] != torch.version.cuda
                or not isinstance(controls['allow_tf32'], bool)
                or not isinstance(controls['allow_bf16_reduced_precision_reduction'], bool)):
                raise ValueError('CUDA stack differs from pinned numerical controls')
            torch.backends.cuda.matmul.allow_tf32 = controls['allow_tf32']
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = controls['allow_bf16_reduced_precision_reduction']
        if model_path is None:
            from huggingface_hub import snapshot_download
            model_path = snapshot_download(config['model_id'], revision=config['revision'],
                allow_patterns=['*.json', '*.txt', '*.safetensors'])
        path = Path(model_path)
        weight_sha = verify_base(path, config)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
            torch_dtype=getattr(torch, dtype), attn_implementation='sdpa', low_cpu_mem_usage=True).to(device)
        recipe = config.get('cuda_numerical_recipe') if device == 'cuda' else None
        if recipe is not None:
            if recipe != 'bf16_matmul_fp32_residual_head':
                raise ValueError('unsupported CUDA numerical recipe')
            # Keep residual additions/norm inputs FP32 under BF16 autocast.
            # BF16 head output rounding amplified cached/full-prefix mismatch.
            base.model.embed_tokens.register_forward_hook(lambda module, inputs, output: output.float())
            base.lm_head.register_buffer('tc_fp32_weight', base.lm_head.weight.detach().float(), persistent=False)
            base.lm_head.forward = MethodType(fp32_head_forward, base.lm_head)
        if adapter_path is None:
            model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=config['lora_r'],
                lora_alpha=config['lora_alpha'], lora_dropout=config['lora_dropout'],
                target_modules=config['target_modules'], bias='none'))
        else:
            model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
            reload_adapter_exact(model,adapter_path,'default')
        adapter_config = model.peft_config['default']
        if (adapter_config.r != config['lora_r'] or adapter_config.lora_alpha != config['lora_alpha']
            or adapter_config.lora_dropout != config['lora_dropout']
            or set(adapter_config.target_modules) != set(config['target_modules'])):
            raise ValueError('LoRA architecture differs from declared training config')
        base.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
        identity = {'model_id': config['model_id'],
            'revision': config['revision'], 'weight_sha256': weight_sha,
            'config_sha256': file_sha(path / 'config.json'), 'dtype': dtype}
        if recipe is not None:
            identity['cuda_numerical_recipe'] = recipe
        if controls is not None:
            identity['cuda_numerical_controls'] = copy.deepcopy(controls)
        return cls(model, tokenizer, config, base_identity=identity)

    def assert_numerical_controls(self):
        controls = self.base_identity.get('cuda_numerical_controls')
        if controls is not None and (
            torch.backends.cuda.matmul.allow_tf32 != controls['allow_tf32'] or
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction != controls['allow_bf16_reduced_precision_reduction']):
            raise RuntimeError('CUDA arithmetic controls changed after policy initialization')

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16,
            enabled=self.device.type == 'cuda' and self.config.get('cuda_numerical_recipe') is not None)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _activate(self, name, *, training):
        self.model.set_adapter(name)
        # PEFT.set_adapter toggles requires_grad: never allow old/base updates.
        for key, param in self.model.named_parameters():
            param.requires_grad_('lora_' in key and '.default.' in key and name == 'default')
        self.model.train(training)

    @contextmanager
    def policy(self, name, *, training=False):
        previous, was_training = self.model.active_adapter, self.model.training
        self._activate(name, training=training)
        try:
            yield
        finally:
            self._activate(previous, training=was_training)

    def version(self, name='default'):
        return digest({'base': self.base_identity, 'tokenizer_sha': self.tokenizer_sha,
            'adapter_sha': adapter_sha(self.model, name),
            'update_index': self.update_index if name == 'default' else self.behavior_update_index})

    def snapshot_behavior(self):
        # PEFT promotes the initial trainable adapter to FP32, but add_adapter
        # can inherit BF16 from the backbone. Copying into that dtype silently
        # rounds later snapshots and changes policy identity even at update 0.
        params = dict(self.model.named_parameters())
        for name, param in params.items():
            if 'lora_' in name and '.behavior.' in name:
                current = params[name.replace('.behavior.', '.default.')]
                if param.dtype != current.dtype:
                    param.data = param.data.to(dtype=current.dtype)
        state = {k: v.detach().clone() for k, v in get_peft_model_state_dict(self.model).items()}
        set_peft_model_state_dict(self.model, state, adapter_name='behavior')
        self.behavior_update_index = self.update_index
        self._activate('default', training=False)
        self.behavior_version = self.version('behavior')
        if adapter_sha(self.model) != adapter_sha(self.model, 'behavior'):
            raise RuntimeError('old snapshot copy failed')

    def log_probs(self, input_ids, attention_mask, generated_mask, *, temperature=1., top_k=0, top_p=1.,
                  policy='default', differentiable=False):
        """Return [B,L] target-aligned logprobs; all non-action positions are zero.

        Forward the Qwen decoder with active LoRA, then checkpoint chunked LM
        projections. No full [prompt+response,vocabulary] tensor is retained.
        """
        if temperature <= 0:
            raise ValueError('invalid temperature')
        self.assert_numerical_controls()
        ids = torch.as_tensor(input_ids, device=self.device, dtype=torch.long)
        attn = torch.as_tensor(attention_mask, device=self.device, dtype=torch.long)
        mask = torch.as_tensor(generated_mask, device=self.device, dtype=torch.bool)
        if ids.ndim != 2 or ids.shape != attn.shape or ids.shape != mask.shape:
            raise ValueError('logprob tensor shape mismatch')
        if mask[:, 0].any() or (mask & ~attn.bool()).any():
            raise ValueError('cannot score first token or padding as generated')
        with self.policy(policy, training=differentiable), torch.set_grad_enabled(differentiable), self.autocast():
            base = self.model.get_base_model()
            hidden = base.model(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
            positions = mask.nonzero(as_tuple=False)
            if not len(positions):
                return torch.zeros_like(ids, dtype=torch.float32)
            selected = hidden[positions[:, 0], positions[:, 1] - 1]
            targets = ids[mask]

            def project(h, y):
                logits = base.lm_head(h).float()
                if top_k or top_p < 1:
                    from .sampling_policy import selected_logprobs
                    return selected_logprobs(logits, y, temperature=temperature, top_k=top_k, top_p=top_p)
                logits = logits / temperature
                return logits.gather(-1, y[:, None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)

            outputs = []
            size = self.config['logit_chunk_tokens']
            for start in range(0, len(targets), size):
                h, y = selected[start:start + size], targets[start:start + size]
                if differentiable:
                    from torch.utils.checkpoint import checkpoint
                    outputs.append(checkpoint(project, h, y, use_reentrant=False))
                else:
                    outputs.append(project(h, y))
            # index_put preserves autograd from action logprobs only.
            return torch.zeros_like(ids, dtype=torch.float32).index_put(
                (positions[:, 0], positions[:, 1]), torch.cat(outputs))

    def score_step(self, step, *, policy='default', differentiable=False):
        validate(step)
        if step['tokenizer_sha'] != self.tokenizer_sha or step['model_revision'] != self.config['revision']:
            raise ValueError('tokenizer/base version mismatch')
        return self.log_probs([step['input_ids']], [step['attention_mask']],
            [step['generated_token_mask']], temperature=step['sampling']['temperature'],
            top_k=step['sampling']['top_k'], top_p=step['sampling']['top_p'],
            policy=policy, differentiable=differentiable)[0, len(step['prompt_token_ids']):]

    def generate(self, messages, *, batch_id, episode_id, task_id, step_id,
                 environment_state_id, seed, task_group_id=None, tools=None,
                 sampling=None, budget_before=None):
        sampling = copy.deepcopy(sampling or self.config['sampling'])
        self.assert_numerical_controls()
        if sampling['temperature'] <= 0 or sampling['top_p'] != 1 or sampling['top_k'] != 0:
            raise ValueError('v1 supports full-support categorical sampling only')
        if sampling['max_new_tokens'] < 1:
            raise ValueError('positive generation budget required')
        if self.version('behavior') != self.behavior_version:
            raise ValueError('frozen behavior weights unexpectedly changed')
        if self.version() != self.behavior_version:
            raise ValueError('Actor was updated; snapshot_behavior() before starting the next on-policy batch')
        template_args = {'tools': tools} if tools is not None else {}
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True, **template_args)
        if not prompt or len(prompt) + sampling['max_new_tokens'] > self.config['max_context_tokens']:
            raise ValueError('prompt+response budget overflow; no action-dependent truncation')
        generated, old = [], []
        generator = torch.Generator(device=self.device).manual_seed(seed)
        with self.policy('behavior'), torch.no_grad(), self.autocast():
            ids = torch.tensor([prompt], device=self.device)
            past = None
            for _ in range(sampling['max_new_tokens']):
                out = self.model(input_ids=ids, past_key_values=past, use_cache=True,
                                 num_logits_to_keep=1)
                logits = out.logits[0, -1].float() / sampling['temperature']
                logp = torch.log_softmax(logits, -1)
                token = torch.multinomial(logp.exp(), 1, generator=generator).item()
                generated.append(token)
                old.append(logp[token].item())
                past = out.past_key_values
                ids = torch.tensor([[token]], device=self.device)
                if token == self.tokenizer.eos_token_id:
                    break
        p, n = len(prompt), len(prompt) + len(generated)
        step = {'schema': SCHEMA, 'origin': 'actor_sampled', 'batch_id': batch_id,
            'episode_id': episode_id, 'task_id': task_id, 'step_id': step_id,
            'task_group_id': task_group_id or task_id, 'actor_version': self.behavior_version,
            'behavior_version': self.behavior_version, 'model_id': self.config['model_id'],
            'model_revision': self.config['revision'], 'base_weight_sha256': self.base_identity['weight_sha256'],
            'lora_sha256': adapter_sha(self.model, 'behavior'), 'tokenizer_sha': self.tokenizer_sha,
            'context_messages': copy.deepcopy(messages), 'tools': copy.deepcopy(tools),
            'context_hash': digest({'messages': messages, 'tools': tools, 'prompt_token_ids': prompt}),
            'environment_state_id': environment_state_id,
            'strict_state_anchor': digest({'environment': environment_state_id, 'prompt_ids': prompt,
                                           'policy': self.behavior_version, 'budget': budget_before}),
            'prompt_token_ids': prompt, 'generated_token_ids': generated, 'input_ids': prompt + generated,
            'attention_mask': [1] * n, 'generated_token_mask': [0] * p + [1] * len(generated),
            'action_token_span': [p, n], 'behavior_token_logprobs': old,
            'raw_assistant_text': self.tokenizer.decode(generated, skip_special_tokens=False),
            'sampling': sampling, 'seed': seed, 'budget_before': copy.deepcopy(budget_before),
            'budget_after': None, 'actual_tool_arguments': None, 'tool_output_evidence': [],
            'terminal_reward': None, 'reward_source': None, 'execution_cost': None,
            'termination_kind': 'eos' if generated[-1] == self.tokenizer.eos_token_id else 'max_new_tokens'}
        step['behavior_record_hash'] = behavior_hash(step)
        validate(step)
        return step
