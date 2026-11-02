"""CPU-only numerical acceptance: random tiny Qwen + real PEFT/optimizer, not 1.5B GPU RL."""
import copy
import json
import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from .cispo import cispo_loss
from .schema import behavior_hash, collate, digest, validate
from .transport import Actor, adapter_sha
from .train_step import episode_advantages, make_optimizer, update

ROOT = Path(__file__).resolve().parents[1]
NUMERICAL_EVIDENCE = {}


def tiny_components():
    torch.manual_seed(41)
    cfg = Qwen2Config(vocab_size=64, hidden_size=24, intermediate_size=48,
        num_hidden_layers=1, num_attention_heads=3, num_key_value_heads=1,
        pad_token_id=0, eos_token_id=2, bos_token_id=1, use_cache=False,
        attention_dropout=0., attn_implementation='sdpa')
    base = Qwen2ForCausalLM(cfg)
    backend = Tokenizer(WordLevel({'[PAD]': 0, '[UNK]': 1, '[EOS]': 2,
        **{f't{i}': i for i in range(3, 64)}}, unk_token='[UNK]'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='[PAD]',
        unk_token='[UNK]', eos_token='[EOS]')
    tokenizer.chat_template = "{% for m in messages %}{{m['role']}} {{m['content']}} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    return base, tokenizer


def tiny_actor():
    config = json.loads((ROOT / 'actor/config.json').read_text())
    config.update(model_id='random-qwen2-cpu-fixture', revision='fixture-v1',
        base_weight_sha256='fixture', learning_rate=.01, lora_r=2, lora_alpha=4,
        target_modules=['q_proj', 'v_proj'], logit_chunk_tokens=2)
    base, tokenizer = tiny_components()
    model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=2, lora_alpha=4,
                                           target_modules=['q_proj', 'v_proj'], lora_dropout=0))
    return Actor(model, tokenizer, config, base_identity={'weight_sha256': 'fixture',
        'model_id': config['model_id'], 'revision': config['revision'], 'dtype': 'float32'})


def sample(actor, episode='e1', step=0, seed=7, context=None):
    return actor.generate(context or [{'role': 'user', 'content': 't3 t4'}],
        batch_id='batch-1', episode_id=episode, task_id='task-1', step_id=step,
        environment_state_id=digest({'worktree': 'fixture', 'step': step}), seed=seed,
        sampling={'temperature': .7, 'top_p': 1., 'top_k': 0, 'max_new_tokens': 4})


class LossTests(unittest.TestCase):
    def test_ratio_one_gradient_and_detachment(self):
        x = torch.tensor([-2., -3., -9.], requires_grad=True)
        old = x.detach().clone().requires_grad_()
        a = torch.tensor([2., -1., 100.], requires_grad=True)
        loss, _ = cispo_loss(x, old, a, torch.tensor([1, 1, 0]))
        loss.backward()
        self.assertAlmostEqual(loss.item(), .5)
        torch.testing.assert_close(x.grad, torch.tensor([-1., .5, 0.]))
        self.assertIsNone(old.grad)
        self.assertIsNone(a.grad)

    def test_both_clip_bounds_keep_nonzero_gradients(self):
        x = torch.tensor([-1., -4.], requires_grad=True)
        old = torch.tensor([-4., -1.])
        a = torch.tensor([1., -1.])
        loss, info = cispo_loss(x, old, a, torch.ones(2), epsilon_low=.2, epsilon_high=.3)
        loss.backward()
        torch.testing.assert_close(x.grad, torch.tensor([-.65, .4]))
        self.assertEqual(info['clip_fraction'], 1.)

    def test_extreme_ratio_does_not_overflow_clipped_loss(self):
        x = torch.tensor([-1.], requires_grad=True)
        loss, info = cispo_loss(x, torch.tensor([-1001.]), torch.ones(1), torch.ones(1))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        torch.testing.assert_close(x.grad, torch.tensor([-1.2]))
        self.assertIsNone(info['ratio_mean'])

    def test_zero_mask_zero_advantage_and_masked_nonfinite(self):
        for mask, a in [(torch.zeros(2), torch.ones(2)), (torch.ones(2), torch.zeros(2))]:
            x = torch.tensor([-1., -2.], requires_grad=True)
            loss, _ = cispo_loss(x, x.detach(), a, mask)
            loss.backward()
            self.assertEqual(loss.item(), 0.)
            self.assertEqual(x.grad.abs().sum().item(), 0.)
        x = torch.tensor([-2., float('nan')], requires_grad=True)
        loss, _ = cispo_loss(x, x.detach(), torch.ones(2), torch.tensor([1, 0]))
        self.assertTrue(torch.isfinite(loss))

    def test_variable_length_accumulation_equals_global_token_mean(self):
        x = torch.tensor([-1., -2., -3.], requires_grad=True)
        old, a = x.detach().clone(), torch.tensor([1., -1., 2.])
        full, _ = cispo_loss(x, old, a, torch.ones(3))
        expected = torch.autograd.grad(full, x)[0]
        parts = [cispo_loss(x[:1], old[:1], a[:1], torch.ones(1), denominator=3)[0],
                 cispo_loss(x[1:], old[1:], a[1:], torch.ones(2), denominator=3)[0]]
        torch.testing.assert_close(torch.autograd.grad(sum(parts), x)[0], expected)
        torch.testing.assert_close(sum(parts), full, atol=1e-6, rtol=0)

    def test_invalid_alignment_or_active_nan_rejected(self):
        with self.assertRaises(ValueError):
            cispo_loss(torch.zeros(2), torch.zeros(1), torch.ones(2), torch.ones(2))
        with self.assertRaises(ValueError):
            cispo_loss(torch.tensor([float('nan')]), torch.zeros(1), torch.ones(1), torch.ones(1))


class RewardTests(unittest.TestCase):
    def test_actual_interpreter_rewards_and_missing_environment_are_distinct(self):
        from unittest.mock import patch
        from .rewards import grade
        task = json.loads((ROOT / 'actor/tasks.json').read_text())['tasks'][0]
        correct = 'def first_index(xs, target):\n    return xs.index(target) if target in xs else -1\n'
        wrong = 'def first_index(xs, target):\n    return -1\n'
        self.assertEqual(grade(correct, task)['reward'], 1.)
        failed = grade(wrong, task)
        self.assertEqual(failed['reward'], 0.)
        self.assertIn(False, failed['evidence']['test_results']['passed'])
        self.assertEqual(grade('not python', task)['reward'], 0.)
        limited = grade('def first_index(xs, target):\n    while True:\n        pass\n', task)
        self.assertEqual(limited['status'], 'graded')
        self.assertEqual(limited['reward'], 0.)
        self.assertEqual(limited['evidence']['candidate_error'], 'cpu_time_limit')
        with patch('actor.rewards.subprocess.run', side_effect=OSError('fixture environment unavailable')):
            invalid = grade(correct, task)
        self.assertIsNone(invalid['reward'])
        self.assertEqual(invalid['status'], 'invalid_environment')


class ActorTests(unittest.TestCase):
    def test_snapshot_repairs_bf16_old_adapter_without_rounding_current(self):
        actor = tiny_actor()
        with torch.no_grad():
            for name, param in actor.model.named_parameters():
                if 'lora_' in name and '.default.' in name:
                    param.add_(0.00012345)
                elif 'lora_' in name and '.behavior.' in name:
                    param.data = param.data.bfloat16()
        current_sha = adapter_sha(actor.model)
        actor.snapshot_behavior()
        self.assertEqual(adapter_sha(actor.model), current_sha)
        self.assertEqual(adapter_sha(actor.model, 'behavior'), current_sha)
        for name, param in actor.model.named_parameters():
            if '.behavior.' in name:
                self.assertEqual(param.dtype, torch.float32)
                self.assertFalse(param.requires_grad)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_causal_shift_padding_and_generated_probability_parity(self):
        actor = tiny_actor()
        a = sample(actor)
        b = sample(actor, 'e2', context=[{'role': 'system', 'content': 't5'},
            {'role': 'user', 'content': 't3 t4 t6 t7'}])
        batch = collate([a, b], 0)
        actual = actor.log_probs(batch['input_ids'], batch['attention_mask'],
            batch['generated_token_mask'], temperature=.7, policy='behavior')
        with actor.policy('behavior'), torch.no_grad():
            logits = actor.model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                                 use_cache=False).logits.float() / .7
            dense = torch.log_softmax(logits[:, :-1], -1).gather(
                -1, batch['input_ids'][:, 1:, None]).squeeze(-1)
        torch.testing.assert_close(actual[:, 1:][batch['generated_token_mask'][:, 1:]],
            dense[batch['generated_token_mask'][:, 1:]], atol=1e-5, rtol=0)
        self.assertTrue(torch.all(actual[~batch['generated_token_mask']] == 0))
        for s in (a, b):
            torch.testing.assert_close(actor.score_step(s, policy='behavior'),
                torch.tensor(s['behavior_token_logprobs']), atol=1e-5, rtol=0)
        self.assertEqual(sample(actor)['generated_token_ids'], a['generated_token_ids'])

    def test_two_round_history_tool_output_is_prompt_not_action(self):
        actor = tiny_actor()
        first = sample(actor)
        context = first['context_messages'] + [{'role': 'assistant', 'content': first['raw_assistant_text']},
            {'role': 'tool', 'content': 't40 t41 t42 tool output only'}]
        second = sample(actor, step=1, context=context)
        self.assertEqual(second['step_id'], 1)
        self.assertEqual(second['episode_id'], first['episode_id'])
        self.assertEqual(sum(second['generated_token_mask']), len(second['generated_token_ids']))
        self.assertEqual(second['generated_token_mask'][:len(second['prompt_token_ids'])],
                         [0] * len(second['prompt_token_ids']))
        tampered = copy.deepcopy(second)
        tampered['generated_token_mask'][0] = 1
        with self.assertRaises(ValueError):
            validate(tampered)
        tampered = copy.deepcopy(second)
        tampered['behavior_token_logprobs'][0] -= 1
        with self.assertRaises(ValueError):
            update(actor, make_optimizer(actor), [tampered], [1])

    def test_positive_and_negative_real_lora_updates_old_snapshot_fixed(self):
        results = []
        for sign in (1., -1.):
            actor = tiny_actor()
            s = sample(actor)
            optimizer = make_optimizer(actor)
            old_sha = adapter_sha(actor.model, 'behavior')
            before = actor.score_step(s).mean().item()
            evidence = update(actor, optimizer, [s], [sign])
            after = actor.score_step(s).mean().item()
            self.assertGreater(sign * (after - before), 0)
            self.assertGreater(evidence['parameter_delta_l2'], 0)
            self.assertNotEqual(evidence['actor_version_before'], evidence['actor_version_after'])
            self.assertEqual(adapter_sha(actor.model, 'behavior'), old_sha)
            torch.testing.assert_close(actor.score_step(s, policy='behavior'),
                torch.tensor(s['behavior_token_logprobs']), atol=1e-5, rtol=0)
            with self.assertRaisesRegex(ValueError, 'snapshot_behavior'):
                sample(actor)
            results.append({'advantage': sign, 'logprob_mean_before': before,
                            'logprob_mean_after': after, **evidence})
        NUMERICAL_EVIDENCE['tiny_cpu_updates'] = results

    def test_snapshot_new_batch_and_stale_samples_rejected(self):
        actor = tiny_actor()
        s = sample(actor)
        opt = make_optimizer(actor)
        update(actor, opt, [s], [1.])
        actor.snapshot_behavior()
        fresh = sample(actor, 'fresh')
        self.assertNotEqual(s['behavior_version'], fresh['behavior_version'])
        with self.assertRaisesRegex(ValueError, 'stale'):
            update(actor, opt, [s], [1.])

    def test_tied_rewards_no_tokens_and_episode_weighting_skip_optimizer(self):
        actor = tiny_actor()
        a, b = sample(actor), sample(actor, 'e2')
        for s in (a, b):
            s.update(terminal_reward=1., reward_source={'kind': 'unit-test-only'})
        duplicate_step = copy.deepcopy(a)
        duplicate_step['step_id'] = 1
        duplicate_step['behavior_record_hash'] = behavior_hash(duplicate_step)
        self.assertEqual(episode_advantages([a, duplicate_step, b]), [0, 0, 0])
        optimizer = make_optimizer(actor)
        update(actor, optimizer, [a], [1.])  # momentum is deliberately nonzero
        sha = adapter_sha(actor.model)
        version = actor.version()
        self.assertFalse(update(actor, optimizer, [a, b], [0., 0.])['optimizer_step'])
        self.assertEqual(adapter_sha(actor.model), sha)
        self.assertEqual(actor.version(), version)
        empty = copy.deepcopy(a)
        empty.update(generated_token_ids=[], behavior_token_logprobs=[],
            input_ids=a['prompt_token_ids'], attention_mask=[1] * len(a['prompt_token_ids']),
            generated_token_mask=[0] * len(a['prompt_token_ids']),
            action_token_span=[len(a['prompt_token_ids'])] * 2)
        empty['behavior_record_hash'] = behavior_hash(empty)
        self.assertEqual(update(actor, optimizer, [empty], [1.])['status'], 'skipped_no_generated_tokens')
        a['terminal_reward'], b['terminal_reward'] = 1., 0.
        duplicate_step['terminal_reward'] = 1.
        self.assertEqual(episode_advantages([a, duplicate_step, b]), [.5, .5, -.5])

    def test_save_reload_rng_optimizer_and_next_update_match(self):
        from .checkpoint import restore, save
        actor = tiny_actor()
        s = sample(actor)
        optimizer = make_optimizer(actor)
        update(actor, optimizer, [s], [1.])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint'
            manifest = save(actor, optimizer, path, cursor={'next_round': 1, 'batch_hash': digest([s])})
            expected_rng = (torch.rand(3), np.random.rand(3), random.random())
            expected_lp = actor.score_step(s)
            expected = update(actor, optimizer, [s], [-1.])
            resumed, opt, cursor = restore(path, base_factory=tiny_components)
            torch.testing.assert_close(torch.rand(3), expected_rng[0])
            np.testing.assert_array_equal(np.random.rand(3), expected_rng[1])
            self.assertEqual(random.random(), expected_rng[2])
            torch.testing.assert_close(resumed.score_step(s), expected_lp, atol=1e-6, rtol=0)
            self.assertEqual(cursor['next_round'], 1)
            actual = update(resumed, opt, [s], [-1.])
            self.assertEqual(actual['actor_version_after'], expected['actor_version_after'])
            self.assertEqual(actual['parameter_delta_l2'], expected['parameter_delta_l2'])
            with self.assertRaises(FileExistsError):
                save(resumed, opt, path, cursor={})
            (path / 'adapters/adapter_model.safetensors').write_bytes(b'corruption')
            with self.assertRaises(ValueError):
                restore(path, base_factory=tiny_components)
            NUMERICAL_EVIDENCE['tiny_cpu_checkpoint'] = {'resume_next_update_bitwise_equal': True,
                'actor_version': manifest['actor_version'], 'behavior_version': manifest['behavior_version']}


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__, fromlist=['*'])))
    evidence = {'scope': 'CPU random tiny Qwen + actual PEFT backward/optimizer; not pretrained 1.5B/GPU/environment RL',
        'tests_run': result.testsRun, 'passed': result.wasSuccessful(),
        'failures': len(result.failures), 'errors': len(result.errors),
        'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(), **NUMERICAL_EVIDENCE}
    report_path = Path(os.environ.get('ACTOR_TEST_REPORT', ROOT / 'reports/actor-cispo-cpu.json'))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(evidence, indent=2) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
