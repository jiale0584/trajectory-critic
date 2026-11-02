"""Single-GPU RL004 trainer, reusing Actor/CISPO/optimizer/checkpoint code.

Only public token trajectories and numeric rewards reach this process. No
reference patch, private test script, Docker image, or verifier input is loaded.
"""
import argparse
import gc
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import threading
import time

import numpy as np
import torch

from actor import checkpoint
from actor.schema import digest, write_new
from actor.transport import Actor, adapter_sha
from actor.train_step import make_optimizer, update
from actor.numeric_filter import RULE

BASE = Path('/workspace/models/mini-coder-4b-c87892d')
ROOT = Path('/workspace/mini-coder-agentic-rl-004')


def identity(actor, name):
    return dict(actor_version=actor.version(), adapter_sha256=adapter_sha(actor.model),
        tokenizer_sha=actor.tokenizer_sha, model_id=actor.config['model_id'], revision=actor.config['revision'],
        base_weight_sha256=actor.base_identity['weight_sha256'], served_name=name,
        update_index=actor.update_index, logprobs_mode='processed_logprobs')


def ensure_inference_released():
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                                         '--format=csv,noheader,nounits'], text=True)
    if any('vllm' in line.lower() for line in processes.splitlines()):
        raise RuntimeError('Inference still owns GPU; refuse concurrent training')
    for line in processes.splitlines():
        fields = [x.strip() for x in line.split(',')]
        if fields and fields[0].isdigit() and int(fields[0]) != os.getpid():
            raise RuntimeError('Another CUDA process remains; inference must be fully released')


def main(args):
    ROOT.mkdir(exist_ok=True)
    ensure_inference_released()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if args.command == 'init':
        config = json.loads((ROOT / 'actor-config.json').read_text())
        random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
        actor = Actor.load(config, model_path=BASE)
        optimizer = make_optimizer(actor)
        checkpoint.save(actor, optimizer, ROOT / 'common', cursor=dict(stage=0, arm='common'))
        write_new(ROOT / 'common-identity.json', identity(actor, 'tc-common'))
        write_new(ROOT / 'runtime.json',dict(torch_version=torch.__version__,cuda_version=torch.version.cuda,
            packages={name:importlib.metadata.version(name) for name in ('transformers','peft','vllm','accelerate')},
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version',
                '--format=csv,noheader,nounits'],text=True)))
        return
    job = json.loads(Path(args.job).read_text())
    destination = ROOT / job['output']
    computed=ROOT/(job['output']+'.computed.json')
    if (destination/'manifest.json').exists() and computed.exists():
        saved=json.loads(computed.read_text());result=saved['result']
        actor,optimizer,cursor=checkpoint.restore(destination,model_path=BASE)
        assert cursor==job['cursor'] and actor.version()==saved['identity']['actor_version']
        assert checkpoint.state_sha(optimizer.state_dict())==result['optimizer_state_sha256']
        probe=job['steps'][0];expected=torch.load(ROOT/(job['output']+'.probe.pt'),map_location='cpu',weights_only=True)
        actual=actor.score_step(probe).detach().cpu();finite=torch.isfinite(expected)
        assert torch.equal(finite,torch.isfinite(actual))
        error=(expected[finite]-actual[finite]).abs().max().item() if finite.any() else 0.
        assert error<=1e-5
        result.update(checkpoint_restored=True,reload_logprob_max_error=error,restored_optimizer_sha_equal=True,
            checkpoint_manifest_sha256=digest(checkpoint.verify(destination)),recovered_committed_step_without_repeating_optimizer=True)
        if not (destination/'identity.json').exists():write_new(destination/'identity.json',saved['identity'])
        if not (destination/'update-result.json').exists():write_new(destination/'update-result.json',result)
        print(json.dumps(dict(status='recovered_committed_checkpoint',optimizer_repeated=False)),flush=True)
        return
    if destination.exists() or computed.exists():
        history=ROOT/'interrupted'/str(time.time_ns());history.mkdir(parents=True)
        for p in (destination,computed,ROOT/(job['output']+'.probe.pt')):
            if p.exists():p.rename(history/p.name)
    started = time.time()
    samples = []
    stop = threading.Event()
    def sample():
        while not stop.is_set():
            value = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu,power.draw',
                '--format=csv,noheader,nounits'], capture_output=True, text=True)
            samples.append(dict(epoch=time.time(), values=value.stdout.strip()))
            stop.wait(3)
    thread = threading.Thread(target=sample, daemon=True); thread.start()
    try:
        actor, optimizer, cursor = checkpoint.restore(ROOT / job['input'], model_path=BASE)
        assert actor.version() == job['identity']['actor_version']
        actor.snapshot_behavior()
        steps, advantages = job['steps'], job['advantages']
        assert all(s['behavior_version'] == actor.behavior_version for s in steps)
        # No length fallback: every scored action retains its exact full prefix.
        assert all(len(s['input_ids']) <= 65536 for s in steps)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        gpu_start = time.monotonic()
        rule = dict(RULE, max_absolute_logprob_error=.1, pause_fraction=.20)
        backward_count = 0
        def observe(phase, index, current_actor):
            nonlocal backward_count
            if phase == 'step':
                backward_count += 1
            row = dict(epoch=time.time(), phase=phase, decision_index=index,
                decisions_with_backward=backward_count, optimizer_step_executed=False,
                full_prefix_tokens=len(steps[index]['prompt_token_ids']) if index is not None else None,
                action_tokens=len(steps[index]['generated_token_ids']) if index is not None else None,
                gpu_allocated_bytes=torch.cuda.memory_allocated(), gpu_reserved_bytes=torch.cuda.memory_reserved(),
                gpu_seconds_elapsed=time.monotonic()-gpu_start, behavior_version=current_actor.behavior_version)
            print(json.dumps(row), flush=True)
        observe.capture_decisions = True
        result = update(actor, optimizer, steps, advantages, numeric_rule=rule, gradient_observer=observe)
        torch.cuda.synchronize()
        gpu_seconds = time.monotonic()-gpu_start
        if result['optimizer_step'] and not result.get('parameter_delta_l2', 0) > 0:
            raise RuntimeError('Optimizer step without a measurable parameter update')
        result.update(gpu_seconds=gpu_seconds, elapsed_seconds=time.time()-started,
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            generated_tokens=sum(len(s['generated_token_ids']) for s in steps),
            maximum_full_prefix_tokens=max((len(s['prompt_token_ids']) for s in steps), default=0),
            maximum_full_sequence_tokens=max((len(s['input_ids']) for s in steps), default=0),
            history_truncated=False, training_sequence_limit=65536,
            train_token_coverage=result.get('valid_tokens', 0)/max(1, sum(len(s['generated_token_ids']) for s in steps)),
            cuda_runtime=torch.version.cuda, torch_version=torch.__version__,
            optimizer_state_sha256=checkpoint.state_sha(optimizer.state_dict()))
        probe = next((s for s in steps if s['generated_token_ids']), None)
        before = actor.score_step(probe).detach().cpu() if probe else None
        actor.snapshot_behavior()
        current_identity = identity(actor, job['served_name'])
        version = actor.version()
        write_new(computed,dict(result=result,identity=current_identity))
        torch.save(before,ROOT/(job['output']+'.probe.pt'))
        checkpoint.save(actor, optimizer, destination, cursor=job['cursor'])
        del optimizer, actor
        gc.collect(); torch.cuda.empty_cache()
        restored, restored_optimizer, restored_cursor = checkpoint.restore(destination, model_path=BASE)
        assert restored.version() == version and restored_cursor == job['cursor']
        assert checkpoint.state_sha(restored_optimizer.state_dict()) == result['optimizer_state_sha256']
        if probe:
            after = restored.score_step(probe).detach().cpu()
            assert torch.equal(torch.isfinite(before), torch.isfinite(after))
            finite = torch.isfinite(before)
            error = (before[finite]-after[finite]).abs().max().item() if finite.any() else 0.
            assert error <= 1e-5
        else:
            error = None
        result.update(checkpoint_restored=True, reload_logprob_max_error=error,
            restored_optimizer_sha_equal=True, checkpoint_manifest_sha256=digest(checkpoint.verify(destination)))
        write_new(destination / 'identity.json', current_identity)
        write_new(destination / 'update-result.json', result)
        print(json.dumps(dict(status=result['status'], optimizer_step=result['optimizer_step'],
            parameter_delta_l2=result.get('parameter_delta_l2'), valid_tokens=result.get('valid_tokens'),
            output=job['output'])), flush=True)
    finally:
        stop.set(); thread.join(timeout=10)
        telemetry = ROOT / ('telemetry-' + Path(args.job).stem + '.json')
        write_new(telemetry, dict(samples=samples, ended_epoch=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['init', 'train'])
    parser.add_argument('--job')
    args=parser.parse_args()
    # All phase labels for a batch share a lock, including exact-restore phases.
    # A reconnect can observe a checkpoint while its original writer verifies it.
    key=Path(args.job).stem if args.job else 'common-init'
    with (ROOT/(key+'.trainer.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(args)
