"""Lightweight regression acceptance. No pretrained model weights or CUDA required."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .data import Collator, CriticDataset, ROOT, encode, load_json, load_rows, tokenizer_for, visible
from .metrics import binary_metrics, evaluate


class InputBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_json(ROOT / 'training/config.json')
        cls.raw = load_rows(ROOT / cls.config['source_snapshot'] / 'continuations.jsonl')
        cls.token = tokenizer_for(cls.config)

    def test_future_outcome_mutation_cannot_change_primary_input(self):
        for r in self.raw:
            changed = copy.deepcopy(r)
            changed['terminal_reward'] = 1 - r['terminal_reward']
            changed['verification'] = {'forbidden': 'PRISTINE_REWARD_SENTINEL'}
            changed['termination'] = 'FUTURE_EXIT_SENTINEL'
            changed['usage'] = {'forbidden': 'FUTURE_COST_SENTINEL'}
            changed['suffix_messages'] = [r['action'], {'role': 'tool', 'content': 'FUTURE_TOOL_SENTINEL'}]
            for view in ('state', 'first_action'):
                self.assertEqual(visible(r, view), visible(changed, view))

    def test_prefix3_stops_before_third_feedback(self):
        row = copy.deepcopy(self.raw[0])
        row['suffix_messages'] = sum(([{'role': 'assistant', 'content': f'action{i}'},
                                       {'role': 'tool', 'content': f'feedback{i}'}] for i in range(4)), [])
        observed = visible(row, 'prefix3')['observed_continuation']
        self.assertEqual(observed[-1]['content'], 'action2')
        self.assertNotIn('feedback2', str(observed))
        row['suffix_messages'] = row['suffix_messages'][:4]
        self.assertIsNone(visible(row, 'prefix3'))

    def test_export_collation_and_token_budget(self):
        pointer = load_json(ROOT / self.config['dataset'] / 'CURRENT.json')
        directory = ROOT / self.config['dataset'] / pointer['version']
        rows = load_rows(directory / 'train.first_action.jsonl')
        dataset = CriticDataset(rows[:2], self.token, self.config)
        batch = Collator(self.token)([dataset[0], dataset[1]])
        self.assertEqual(batch['labels'].tolist(), [float(r['label']) for r in rows[:2]])
        self.assertEqual(batch['input_ids'].shape[0], 2)
        self.assertLessEqual(batch['input_ids'].shape[1], self.config['max_length'])
        inp = visible(self.raw[0], 'first_action')
        inp['context'].append({'role': 'tool', 'content': 'long history ' * 10000})
        inp['observed_continuation'] = [{'role': 'assistant', 'content': 'ACTION_TAIL_SENTINEL'}]
        enc = encode(inp, self.token, self.config)
        self.assertEqual(len(enc['input_ids']), self.config['max_length'])
        self.assertIn('ACTION_TAIL_SENTINEL', self.token.decode(enc['input_ids']))
        self.assertIn('omitted by token budget', self.token.decode(enc['input_ids']))


class MetricTests(unittest.TestCase):
    def test_ties_single_class_and_task_macro(self):
        m = binary_metrics([0, 1], [0.5, 0.5])
        self.assertEqual(m['auroc'], 0.5)
        self.assertEqual(m['average_precision'], 0.5)
        self.assertIsNone(binary_metrics([0], [0.1])['auroc'])
        rows = [{'sample_id': 'a', 'task_id': 't1', 'label': 1},
                {'sample_id': 'b', 'task_id': 't1', 'label': 0},
                {'sample_id': 'c', 'task_id': 't2', 'label': 0}]
        result = evaluate(rows, [0.8, 0.2, 0.9], [{'chosen': 'a', 'rejected': 'b', 'state_id': 's', 'task_id': 't1'}])
        self.assertAlmostEqual(result['macro_task_brier'], (0.04 + 0.81) / 2)
        self.assertEqual(result['pairs']['accuracy_ties_half'], 1)


class TinyModelContractTests(unittest.TestCase):
    def test_lora_score_gradient_checkpoint_save_resume_and_reload(self):
        # Random ~4K-parameter Qwen, 16-token inputs: tests actual Trainer/PEFT
        # contracts, not language-model fitting or production GPU memory.
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import Qwen2Config, Qwen2ForSequenceClassification, TrainingArguments, set_seed
        from .train import critic_trainer_class, pad_accumulation_window, weighted_bce
        torch.set_num_threads(1)
        set_seed(42)
        cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                          pad_token_id=0, num_labels=1, use_cache=False, attn_implementation='sdpa')
        base = Qwen2ForSequenceClassification(cfg)
        initial_state = copy.deepcopy(base.state_dict())
        model = get_peft_model(base, LoraConfig(task_type='SEQ_CLS', r=2, lora_alpha=4,
                                              target_modules=['q_proj', 'v_proj'], modules_to_save=['score'], lora_dropout=0))
        examples = [{'input_ids': torch.arange(1, 17), 'attention_mask': torch.ones(16, dtype=torch.long),
                     'labels': torch.tensor(float(i % 2)), 'sample_weight': torch.tensor(1.0)} for i in range(4)]
        holder = type('Items', (), {'items': [{'sample_weight': 1.0}] * 3, '__len__': lambda s: len(s.items)})()
        # Use independent dicts, as in CriticDataset, and verify a non-divisible tail.
        holder.items = [{'sample_weight': 1.0} for _ in range(3)]
        self.assertEqual(pad_accumulation_window(holder, 2, 4), 1)
        self.assertEqual(holder.items[-1]['sample_weight'], 0)
        self.assertAlmostEqual(sum(x['sample_weight'] for x in holder.items), 4)
        # Weight must scale loss even for microbatch=1.
        logits = torch.tensor([0.0])
        self.assertAlmostEqual(weighted_bce(logits, torch.tensor([1.0]), torch.tensor([2.0])).item(), 2 * np.log(2), places=6)
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            def args(steps):
                return TrainingArguments(output_dir=tmp, use_cpu=True, max_steps=steps,
                                         per_device_train_batch_size=1, per_device_eval_batch_size=1,
                                         gradient_accumulation_steps=2, save_steps=1, logging_steps=1,
                                         gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
                                         label_names=['labels'], remove_unused_columns=False, report_to='none',
                                         lr_scheduler_type='constant', learning_rate=0.001, seed=42, disable_tqdm=True)
            trainer_cls = critic_trainer_class()
            trainer = trainer_cls(model=model, args=args(1), train_dataset=examples, eval_dataset=examples)
            self.assertFalse(trainer.model_accepts_loss_kwargs)
            trainer.train()
            checkpoint = Path(tmp) / 'checkpoint-1'
            self.assertTrue((checkpoint / 'optimizer.pt').exists())
            self.assertTrue((checkpoint / 'rng_state.pth').exists())
            self.assertTrue((checkpoint / 'scheduler.pt').exists())
            trainer2 = trainer_cls(model=model, args=args(2), train_dataset=examples, eval_dataset=examples)
            trainer2.train(resume_from_checkpoint=str(checkpoint))
            self.assertEqual(trainer2.state.global_step, 2)
            trained_head = next(p for n, p in model.named_parameters() if n.endswith('score.modules_to_save.default.weight'))
            self.assertFalse(torch.equal(trained_head.detach(), initial_state['score.weight']))
            prediction = trainer2.predict(examples)
            self.assertEqual(prediction.predictions.shape, (4, 1))
            self.assertEqual(prediction.label_ids.tolist(), [0, 1, 0, 1])
            adapter = Path(tmp) / 'adapter'
            model.save_pretrained(adapter)
            fresh = Qwen2ForSequenceClassification(cfg)
            fresh.load_state_dict(initial_state)
            restored = PeftModel.from_pretrained(fresh, adapter)
            model.eval()
            restored.eval()
            x = {'input_ids': torch.arange(1, 17)[None, :], 'attention_mask': torch.ones(1, 16, dtype=torch.long)}
            self.assertTrue(torch.allclose(model(**x).logits, restored(**x).logits, atol=1e-6))
            self.assertTrue(any(name.endswith('score.modules_to_save.default.weight') and p.requires_grad
                                for name, p in model.named_parameters()))


if __name__ == '__main__':
    from .data import dump
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__, fromlist=['*'])))
    dump(ROOT / 'reports/training-local-acceptance.json', {
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'passed': result.wasSuccessful(),
        'coverage': ['future-label/feedback mutation isolation on all 855 rows', 'prefix3 temporal boundary',
                     'actual tokenizer/collator label alignment and truncation', 'metric ties/task macro',
                     'tiny random Qwen LoRA score head, accumulation loss, Trainer checkpoint/resume and reload'],
        'real_pretrained_model_weights_downloaded': False, 'real_1_5b_gpu_backward_verified': False,
        'gpu_memory_peak_measured': False, 'gpu_acceptance_required': 'training/README.md sections 3 and 5'})
    raise SystemExit(0 if result.wasSuccessful() else 1)
