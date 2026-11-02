"""Authorized exploratory two-round A/B; no new task calibration or quality gate."""
import argparse
import copy
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

from .ab_prepare import code_hashes
from .local_v3 import manifest, paired_commands, signal_metrics
from .repo_environment import ROOT
from .schema import file_sha, write_new

PROTOCOL = ROOT/'actor/local_v31_protocol.json'
DEFINITION = ROOT/'reports/local-v3.1-001/definition.json'
PRIOR = ROOT/'reports/local-v3.1-001/prior-linux-freeze.json'
RAW = ROOT/'reports/local-v3-gpu-001/calibration-raw-actor.json'
CPU = ROOT/'reports/local-v31-cpu-tests.json'
PROTECTED = ['cispo.py', 'gigpo.py', 'gigpo_scopes.py', 'numeric_filter.py',
             'transport.py', 'multistep.py', 'repo_environment.py',
             'local_v3_tasks.py', 'local_v3_public_harness.py', 'local_v3_private_harness.py',
             'ab_public_harness.py', 'ab_private_harness.py', 'chroot_seccomp.py']


def read(path):
    return json.loads(path.read_text())


def diagnostics(steps, episodes):
    # Reuse ONLY the old diagnostic calculations. Discard all admission decisions.
    p = read(ROOT/'actor/local_v3_protocol.json')
    result = signal_metrics(steps, episodes, p)
    for key in ('signal_checks', 'task_signal_observed'):
        result.pop(key)
    result['quality_metrics_are_diagnostics_only'] = True
    return result


def prepare(prior, output):
    previous, protocol = read(prior), read(PROTOCOL)
    checks = read(CPU)
    if not checks['passed'] or checks['code_sha256'] != code_hashes():
        raise ValueError('requires passing current minimal CPU evidence')
    if file_sha(prior) != '9e04e876553549d2b6bcc5855219bc7c9f427fe77b656bb776fdb4522d586806':
        raise ValueError('requires archived local-v3 GPU Linux freeze, not a new preflight')
    if previous['tasks'] != read(ROOT/protocol['task_manifest'])['tasks']:
        raise ValueError('task contracts changed')
    if any(previous['code_sha256'][name] != code_hashes()[name] for name in PROTECTED):
        raise ValueError('protected algorithm/agent/reward/isolation changed')
    if protocol['numeric_admission'] != previous['protocol']['numeric_admission']:
        raise ValueError('v2.1 numeric rule changed')
    base = read(ROOT/protocol['base_config'])
    base['max_context_tokens'] = previous['config']['max_context_tokens']
    if base != previous['config'] or read(ROOT/protocol['gigpo']) != previous['gigpo']:
        raise ValueError('base Actor/optimizer/sampling or GiGPO config changed')
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('definition output must be empty; never overwrite a freeze')
    write_new(output/'prior-linux-freeze.json', previous)
    write_new(output/'definition.json', {
        'schema': 'tc-local-v3.1-reviewed-definition-v1', 'protocol': protocol,
        'protocol_sha256': file_sha(PROTOCOL), 'code_sha256': code_hashes(),
        'prior_linux_freeze_sha256': file_sha(prior),
        'task_manifest_sha256': file_sha(ROOT/protocol['task_manifest']),
        'gpu_requirements_sha256': file_sha(ROOT/'actor/requirements-gpu.txt'),
        'base_config_sha256': file_sha(ROOT/protocol['base_config']),
        'gigpo_config_sha256': file_sha(ROOT/protocol['gigpo']),
        'raw_actor_evidence_sha256': file_sha(RAW),
        'cpu_tests_sha256': file_sha(CPU),
        'protected_implementations_unchanged': PROTECTED,
        'gpu_executed': False, 'historical_results_modified': False,
        'budget_status': 'descending candidates frozen; effective context selected once by GPU backward before common',
        'training_episodes': 96, 'dev_episodes': 48, 'new_calibration_episodes': 0})


def verify_definition():
    d, protocol = read(DEFINITION), read(PROTOCOL)
    if (d['protocol'] != protocol or d['protocol_sha256'] != file_sha(PROTOCOL)
            or d['code_sha256'] != code_hashes()
            or d['prior_linux_freeze_sha256'] != file_sha(PRIOR)
            or d['task_manifest_sha256'] != file_sha(ROOT/protocol['task_manifest'])
            or d['raw_actor_evidence_sha256'] != file_sha(RAW)
            or d['cpu_tests_sha256'] != file_sha(CPU)
            or d['base_config_sha256'] != file_sha(ROOT/protocol['base_config'])
            or d['gigpo_config_sha256'] != file_sha(ROOT/protocol['gigpo'])
            or d['gpu_requirements_sha256'] != file_sha(ROOT/'actor/requirements-gpu.txt')):
        raise ValueError('exploratory definition changed after review')
    return d


def memory_probe(model, context, output):
    """No environment, rewards or training data; disposable LoRA is never saved."""
    import torch
    from .transport import Actor
    from .train_step import make_optimizer
    protocol = read(PROTOCOL)
    config = read(ROOT/protocol['base_config'])
    config.update(max_context_tokens=context)
    try:
        torch.manual_seed(protocol['seeds'][0])
        actor = Actor.load(config, model_path=model, device='cuda', dtype='bfloat16')
        optimizer = make_optimizer(actor)
        params = [p for p in actor.model.parameters() if p.requires_grad]
        # Include the real updater's pre-update clone, retained gradient buffers,
        # autograd.grad temporaries and resident Adam state on the second pass.
        before = [p.detach().clone() for p in params]
        ids = torch.full((1, context), 100, device='cuda', dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[:, -protocol['budget']['max_new_tokens']:] = True
        torch.cuda.reset_peak_memory_stats()
        norms = []
        for _ in range(2):
            value = actor.log_probs(ids, torch.ones_like(ids), mask, differentiable=True)
            loss = -value[mask].mean()
            grads = torch.autograd.grad(loss, params, allow_unused=True)
            if not torch.isfinite(loss) or any(g is not None and not torch.isfinite(g).all() for g in grads):
                raise RuntimeError('invalid gradient in feasibility probe')
            for p, g in zip(params, grads):
                if g is not None:
                    if p.grad is None:
                        p.grad = g.detach()
                    else:
                        p.grad.add_(g.detach())
            norm = torch.nn.utils.clip_grad_norm_(params, config['max_grad_norm'], error_if_nonfinite=True).item()
            if not norm > 0:
                raise RuntimeError('zero gradient in feasibility probe')
            norms.append(norm)
            optimizer.step()
            del value, loss, grads
        torch.cuda.synchronize()
        if any(not torch.isfinite(p).all() for p in params):
            raise RuntimeError('nonfinite disposable parameters')
        delta = sum((p.detach()-b).double().square().sum().item() for p, b in zip(params, before))**.5
        if not delta > 0:
            raise RuntimeError('no disposable LoRA change')
        result = {'passed': True, 'context': context, 'action_tokens': int(mask.sum()),
            'gradient_norms': norms, 'disposable_parameter_delta_l2': delta,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'gpu': torch.cuda.get_device_name(), 'synthetic_optimizer_steps': 2,
            'research_optimizer_steps': 0, 'task_episodes': 0, 'actor_discarded': True}
    except torch.cuda.OutOfMemoryError as exc:
        result = {'passed': False, 'oom': True, 'context': context, 'error': str(exc)}
    write_new(output, result)


def select_context(protocol, probe):
    for context in protocol['memory_check']['context_candidates_descending']:
        result = probe(context)
        if result['passed']:
            return context
        if not result.get('oom'):
            raise RuntimeError('non-OOM feasibility failure; no budget tuning')
    raise RuntimeError('no feasible declared context; preserve evidence')


def bind(output, context, probe_path):
    """Rebind unchanged v3 contracts/runtime; do not rerun infrastructure acceptance."""
    previous = read(PRIOR)
    if (platform.system() != 'Linux' or not previous['gpu_ready']
            or not all(previous['linux_isolation_probe'].values())
            or os.environ.get('TC_REPO_SANDBOX', 'bubblewrap') != previous['sandbox_backend']
            or file_sha(Path(os.environ['TC_JAIL_RUNTIME'])/'runtime.json') != previous['sandbox_runtime_sha256']):
        raise ValueError('prior verified Linux runtime identity mismatch')
    protocol = copy.deepcopy(read(PROTOCOL))
    protocol['config_overrides']['max_context_tokens'] = context
    protocol['effective_memory_probe_sha256'] = file_sha(probe_path)
    protocol['exploratory_definition_sha256'] = file_sha(DEFINITION)
    path = output/'effective-protocol.json'
    write_new(path, protocol)
    frozen = copy.deepcopy(previous)
    frozen.update(protocol=protocol, protocol_path=str(path.relative_to(ROOT)),
        protocol_sha256=file_sha(path), code_sha256=code_hashes(),
        reused_local_v3_linux_freeze_sha256=file_sha(PRIOR),
        exploratory_definition_sha256=file_sha(DEFINITION))
    frozen.pop('definition_sha256', None)
    frozen['config'].update(protocol['config_overrides'])
    write_new(output/'freeze.json', frozen)
    return output/'freeze.json'


def summarize(output):
    rounds, dev = {}, {}
    for arm in ('A', 'B'):
        rounds[arm] = [read(p) for p in sorted((output/arm).glob('round-*/result.json'))]
        dev[arm] = [read(p) for p in sorted((output/arm).glob('dev-*/metrics.json'))]
        if ([r['round'] for r in rounds[arm]] != [0, 1]
                or [r['round'] for r in dev[arm]] != [0, 2]
                or sum(r['episodes'] for r in rounds[arm]) != 48
                or sum(r['episodes'] for r in dev[arm]) != 24):
            raise ValueError('incomplete paired counts; no completion claim')
    origins = {arm: read(output/arm/'initial-state.json') for arm in ('A', 'B')}
    if origins['A'] != origins['B']:
        raise ValueError('paired initial Actor/optimizer/RNG/common differ')
    return {'status': 'completed_exploratory_two_rounds_per_arm',
        'training_episodes': 96, 'dev_episodes': 48, 'independent_test_episodes': 0,
        'optimizer_steps_per_arm': {a: sum(r['optimizer_step'] for r in rows) for a, rows in rounds.items()},
        'rounds': rounds, 'dev': dev, 'same_raw_common_independent_restores': True,
        'B_gradient_comparisons': [read(p) for p in sorted((output/'B').glob('round-*/gradient-comparison.json'))],
        'quality_gates_applied': False, 'automatic_expansion': False}


def verify_archive_payload(folder, receipt):
    files = read(folder/'artifact-manifest.json')['files']
    for name, sha in files.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or file_sha(folder/name) != sha:
            raise ValueError('archived payload hash mismatch: '+name)
    result = read(folder/'results.json')
    checked = summarize(folder)
    if any(result[k] != v for k, v in checked.items()):
        raise ValueError('saved paired results differ from raw per-round summaries')
    write_new(receipt, {'passed': True, 'payload_files_verified': len(files),
        'manifest_sha256': file_sha(folder/'artifact-manifest.json'),
        'training_episodes': 96, 'dev_episodes': 48, 'independent_test_episodes': 0,
        'optimizer_steps_per_arm': result['optimizer_steps_per_arm']})


def run(model, output, cost):
    verify_definition()
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    write_new(output/'session.json', {'definition_sha256': file_sha(DEFINITION),
        'started_epoch': started, 'new_calibration_episodes': 0,
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()})
    def stage(name, command):
        with (output/(name+'.log')).open('x') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, check=True)
    try:
        def probe(context):
            path = output/f'memory-{context}.json'
            stage(f'memory-{context}', [sys.executable, '-u', '-B', '-m', 'actor.local_v31', 'probe',
                '--model-path', str(model), '--context', str(context), '--output', str(path)])
            return read(path)
        context = select_context(read(PROTOCOL), probe)
        freeze = bind(output, context, output/f'memory-{context}.json')
        write_new(output/'budget-freeze.json', {'context': context, 'budget': read(PROTOCOL)['budget'],
            'freeze_sha256': file_sha(freeze), 'applies_to_both_arms': True, 'frozen_epoch': time.time()})
        for name, command in paired_commands(freeze, model, output, cost, read(PROTOCOL)):
            stage(name, command)
            if name == 'common' and read(output/'common/checkpoint/manifest.json')['actor_version'] != read(RAW)['actor_version']:
                raise ValueError('common differs from original raw 7B Actor')
        result = summarize(output)
        result['elapsed_seconds'] = time.time()-started
        write_new(output/'results.json', result)
    except Exception as exc:
        write_new(output/'failure.json', {'error': str(exc), 'traceback': traceback.format_exc(),
            'no_automatic_replay': True, 'recovery': 'explicit verified consumed checkpoint only; preserve unconsumed samples'})
        raise
    finally:
        write_new(output/'session-exit.json', {'completed': (output/'results.json').exists(),
            'finished_epoch': time.time(), 'elapsed_seconds': time.time()-started})
        manifest(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'plan', 'probe', 'run', 'launch', 'verify'])
    p.add_argument('--prior', type=Path)
    p.add_argument('--model-path', type=Path)
    p.add_argument('--context', type=int)
    p.add_argument('--output', type=Path)
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--hourly-cost', type=float, default=2.15)
    args = p.parse_args()
    if args.command == 'prepare':
        if not args.prior or not args.output:
            p.error('prepare requires --prior and --output')
        prepare(args.prior, args.output)
    elif args.command == 'verify':
        if not args.run_dir or not args.output:
            p.error('verify requires --run-dir and a new --output receipt')
        verify_archive_payload(args.run_dir.resolve(), args.output.resolve())
    elif args.command == 'probe':
        if not args.model_path or not args.output or args.context not in read(PROTOCOL)['memory_check']['context_candidates_descending']:
            p.error('probe requires model/output and a declared context')
        memory_probe(args.model_path, args.context, args.output)
    elif args.command == 'plan':
        verify_definition()
        print(json.dumps({'protocol': read(PROTOCOL), 'stages': ['memory feasibility -> freeze once', 'common', 'A two rounds', 'B two rounds'],
            'new_calibration_episodes': 0, 'training_episodes': 96, 'dev_episodes': 48}, indent=2))
    else:
        if not args.model_path or not args.output or not 0 <= args.hourly_cost < float('inf'):
            p.error('run requires model/output and finite nonnegative cost')
        if args.command == 'launch':
            verify_definition()
            output = args.output.resolve()
            if output.exists():
                raise ValueError('new run directory required; no replay')
            command = [sys.executable, '-u', '-B', '-m', 'actor.local_v31', 'run',
                '--model-path', str(args.model_path.resolve()), '--output', str(output),
                '--hourly-cost', str(args.hourly_cost)]
            log_path = output.with_name(output.name+'.driver.log')
            with log_path.open('x') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, start_new_session=True)
            receipt = {'pid': process.pid, 'command': command, 'log': str(log_path),
                'detached_session': True, 'definition_sha256': file_sha(DEFINITION)}
            write_new(output.with_name(output.name+'.launch.json'), receipt)
            print(json.dumps(receipt, indent=2))
        else:
            run(args.model_path.resolve(), args.output.resolve(), args.hourly_cost)


if __name__ == '__main__':
    main()
