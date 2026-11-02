"""Single NVIDIA GPU training. Resume restores Trainer optimizer/scheduler/RNG state."""
import argparse
import math
import platform
import subprocess
import time
from pathlib import Path

from .data import Collator, CriticDataset, dump, load_json, load_rows, tokenizer_for
from .metrics import evaluate, probabilities


def weighted_bce(logits, labels, weights):
    import torch.nn.functional as F
    # Mean over samples, not sum(weights) within a microbatch of size 1.
    return (F.binary_cross_entropy_with_logits(logits.float().reshape(-1), labels.float().reshape(-1), reduction='none') * weights).mean()


def critic_trainer_class():
    from transformers import Trainer

    class CriticTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # We return a per-microbatch mean. Trainer must divide by accumulation
            # steps even though PEFT.forward accepts **kwargs.
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop('labels')
            weights = inputs.pop('sample_weight')
            outputs = model(**inputs)
            loss = weighted_bce(outputs.logits, labels, weights)
            return (loss, outputs) if return_outputs else loss

    return CriticTrainer


def pad_accumulation_window(dataset, token_id, multiple):
    """Zero-loss sentinels make epoch/accumulation arithmetic exact on HF 4.48.

    Not oversampling: no continuation is copied and these rows carry no supervision.
    In particular, Trainer's floor-based resume offset must match actual updates.
    """
    n = len(dataset)
    padding = (-n) % multiple
    for item in dataset.items:
        item['sample_weight'] *= (n + padding) / n
    for _ in range(padding):
        dataset.items.append({'input_ids': [token_id], 'attention_mask': [1],
                              'labels': 0.0, 'sample_weight': 0.0})
    return padding


def main():
    import torch
    import transformers
    from transformers import TrainingArguments, set_seed
    from .model import make_model
    from .preflight import verify_files

    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--resume', help='Full checkpoint directory, not final adapter-only export')
    p.add_argument('--profile', choices=['economy', 'roomy'], default='economy')
    p.add_argument('--smoke', action='store_true', help='Two full-length train steps with GPU backward; no test access')
    a = p.parse_args()
    verify_files(a.dataset)
    dataset_config = load_json(a.dataset / 'config.json')
    config = dict(dataset_config)
    config.update(load_json(Path(__file__).with_name('profiles.json'))[a.profile])
    code_hashes = {name: __import__('hashlib').sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ('train.py', 'model.py', 'data.py', 'metrics.py', 'requirements-gpu.txt', 'profiles.json')}
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError('Use a new output directory, or --resume for an existing run')
    if a.resume:
        previous = load_json(a.output / 'experiment.json')
        assert previous['config'] == config
        assert previous['dataset_manifest'] == load_json(a.dataset / 'manifest.json')
        assert previous['smoke'] == a.smoke, 'smoke and formal runs must be separate'
        assert previous['code_sha256'] == code_hashes, 'resume requires the same training code'
    set_seed(config['seed'])
    token = tokenizer_for(config)
    train_rows = load_rows(a.dataset / f'train.{config["view"]}.jsonl')
    val_rows = load_rows(a.dataset / f'validation.{config["view"]}.jsonl')
    if a.smoke:
        # Stress the configured maximum length, not a misleading short toy input.
        train_rows = sorted(train_rows, key=lambda r: r['tokenization']['kept_tokens'], reverse=True)[:2]
        val_rows = val_rows[:2]
    train_data = CriticDataset(train_rows, token, config)
    padding = pad_accumulation_window(train_data, token.eos_token_id,
                                     config['micro_batch_size'] * (1 if a.smoke else config['gradient_accumulation_steps']))
    val_data = CriticDataset(val_rows, token, config)
    pairs = load_rows(a.dataset / 'validation.pairs.jsonl')
    model = make_model(config)
    a.output.mkdir(parents=True, exist_ok=True)
    if not a.resume:
        dump(a.output / 'experiment.json', {'config': config, 'dataset_config': dataset_config, 'profile': a.profile,
                                           'dataset_manifest': load_json(a.dataset / 'manifest.json'),
                                           'zero_loss_padding_rows_per_epoch': padding,
                                           'smoke': a.smoke, 'code_sha256': code_hashes, 'python': platform.python_version(),
                                           'torch': torch.__version__, 'transformers': transformers.__version__,
                                           'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
                                           'started_epoch': time.time(),
                                           'pip_freeze': subprocess.check_output([__import__('sys').executable, '-m', 'pip', 'freeze'], text=True)})
    model.print_trainable_parameters()

    def metrics(pred):
        prob = probabilities(pred.predictions)
        result = evaluate(val_rows, prob, pairs)
        return {'macro_task_brier': result['macro_task_brier'],
                'brier': result['pooled']['brier'], 'log_loss': result['pooled']['log_loss']}

    args = TrainingArguments(
        output_dir=str(a.output), seed=config['seed'], data_seed=config['seed'],
        num_train_epochs=config['epochs'], max_steps=2 if a.smoke else math.ceil(
            len(train_rows) / (config['micro_batch_size'] * config['gradient_accumulation_steps'])) * config['epochs'],
        per_device_train_batch_size=config['micro_batch_size'], per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if a.smoke else config['gradient_accumulation_steps'],
        learning_rate=config['learning_rate'], weight_decay=config['weight_decay'],
        warmup_ratio=config['warmup_ratio'], lr_scheduler_type='cosine', max_grad_norm=1.0,
        bf16=True, tf32=True, optim='adamw_torch',
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        eval_strategy='steps' if a.smoke else 'epoch', eval_steps=1 if a.smoke else None,
        save_strategy='steps' if a.smoke else 'epoch', save_steps=1 if a.smoke else 500,
        save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model='macro_task_brier', greater_is_better=False,
        logging_steps=1, report_to='none', remove_unused_columns=False,
        label_names=['labels'], dataloader_num_workers=0,
        save_safetensors=True, full_determinism=True)
    trainer = critic_trainer_class()(model=model, args=args, train_dataset=train_data, eval_dataset=val_data,
                            data_collator=Collator(token), compute_metrics=metrics)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    result = trainer.train(resume_from_checkpoint=a.resume)
    trainer.save_model(str(a.output / 'final-adapter'))
    token.save_pretrained(a.output / 'final-adapter')
    trainer.save_state()
    validation_metrics = trainer.evaluate()
    if not math.isfinite(validation_metrics['eval_macro_task_brier']):
        raise RuntimeError('Nonfinite validation prediction: GPU acceptance failed')
    if not all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad):
        raise RuntimeError('Nonfinite trainable parameter: GPU acceptance failed')
    dump(a.output / 'run-summary.json', {'training_metrics': result.metrics,
                                        'validation_metrics': validation_metrics,
                                        'best_checkpoint': trainer.state.best_model_checkpoint,
                                        'global_step': trainer.state.global_step,
                                        'elapsed_seconds': time.monotonic() - start,
                                        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                                        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
                                        'gpu_acceptance': 'smoke_passed' if a.smoke else 'formal_training_completed'})


if __name__ == '__main__':
    main()
