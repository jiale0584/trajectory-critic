"""One rental: fixed numerics -> 32 calibration -> paired two rounds -> full A/B.

Only the deployment owner provisions hardware. This entry never rents or restarts it.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from .repo_environment import ROOT
from .schema import file_sha, write_new


def plan(protocol, runs, freeze, model, inputs, cost, python):
    common_args = ['--freeze', str(freeze), '--model-path', str(model), '--hourly-cost', str(cost)]
    commands = [('numerics', [python, '-B', '-m', 'actor.ab_v2_numerics', 'check', '--inputs', str(inputs),
        '--model-path', str(model)] + (['--filter-v21'] if protocol['schema'] == 'tc-cispo-gigpo-ab-v2.1' else []))]
    first = protocol['seeds'][0]
    def init(seed):
        return [python, '-B', '-m', 'actor.ab_train', 'init', *common_args, '--seed', str(seed)]
    commands += [(f'{first}-common', init(first)), ('calibration', [python, '-B', '-m', 'actor.ab_train',
        'calibrate', *common_args, '--seed', str(protocol['calibration']['seed']), '--common', f'@{first}-common'])]
    for seed in protocol['seeds']:
        if seed != first:
            commands.append((f'{seed}-common', init(seed)))
        order = ('B', 'A') if seed == protocol['seeds'][1] else ('A', 'B')
        for arm in order:
            commands.append((f'{seed}-{arm}-first', [python, '-B', '-m', 'actor.ab_train', 'train',
                *common_args, '--seed', str(seed), '--arm', arm, '--common', f'@{seed}-common',
                '--until-round', str(protocol['continuation']['initial_rounds_per_arm'])]))
        if seed == first:
            commands.append(('continuation-gate', []))
        for arm in order:
            commands.append((f'{seed}-{arm}-final', [python, '-B', '-m', 'actor.ab_train', 'train',
                *common_args, '--seed', str(seed), '--arm', arm, '--common', f'@{seed}-common',
                '--resume-from', f'@{seed}-{arm}-first', '--until-round', str(protocol['rounds'])]))
    for seed in protocol['seeds']:
        for arm in ('A', 'B'):
            commands.append((f'{seed}-{arm}-test', [python, '-B', '-m', 'actor.ab_train', 'test',
                *common_args, '--seed', str(seed), '--arm', arm, '--common', f'@{seed}-common',
                '--resume-from', f'@{seed}-{arm}-final']))
    return commands


def continuation_gate(protocol, results, hourly_cost, elapsed_seconds):
    rule = protocol['continuation']
    per_arm = {arm: sum(r['result']['optimizer_step'] for r in results if r['result']['arm'] == arm) for arm in ('A', 'B')}
    mean_round = sum(r['resources']['elapsed_seconds'] for r in results)/len(results)
    remaining = len(protocol['seeds'])*2*protocol['rounds']-len(results)
    counts = protocol['split_task_counts']
    train_per_round = counts['train']*protocol['budget']['samples_per_task']
    all_eval = len(protocol['seeds'])*2*(len(protocol['dev_evaluation_rounds'])*counts['dev']*protocol['dev_samples_per_task']
        + counts['test']*protocol['test_samples_per_task'])
    observed_eval = 2*sum(r <= rule['initial_rounds_per_arm'] for r in protocol['dev_evaluation_rounds'])*counts['dev']*protocol['dev_samples_per_task']
    remaining_eval = all_eval-observed_eval
    projected_hours = (elapsed_seconds + mean_round*(remaining+remaining_eval/train_per_round)*rule['forecast_multiplier'])/3600
    projected_cost = projected_hours*hourly_cost
    passed = (len(results) == 2*rule['initial_rounds_per_arm'] and
        all(n >= rule['min_optimizer_steps_per_arm'] for n in per_arm.values()) and
        projected_hours <= rule['max_projected_compute_hours'] and projected_cost <= rule['max_projected_compute_cost_cny'])
    return {'passed': passed, 'optimizer_steps_per_arm': per_arm, 'projected_compute_hours': projected_hours,
        'projected_compute_cost_cny': projected_cost, 'forecast_is_not_billing_or_upper_bound': True,
        'remaining_evaluation_episodes': remaining_eval,
        'noninitial_fork_is_gate': False, 'requires_B_to_win': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze', type=Path, required=True)
    p.add_argument('--protocol', type=Path, default=ROOT / 'actor/ab_v2_protocol.json')
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--numeric-inputs', type=Path, required=True)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--hourly-cost', type=float, required=True, help='Actual CNY/hour compute quote')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--resume', action='store_true', help='Skip verified completed stages; no automatic failed-batch replay')
    p.add_argument('--resume-boundary', action='append', default=[], metavar='STAGE=CHECKPOINT',
                   help='Explicit recovery of an interrupted train stage at a consumed boundary')
    args = p.parse_args()
    protocol_path = args.protocol
    protocol = json.loads(protocol_path.read_text())
    if not 0 <= args.hourly_cost < float('inf'):
        p.error('finite nonnegative CNY/hour required')
    commands = plan(protocol, args.runs, args.freeze, args.model_path, args.numeric_inputs, args.hourly_cost, sys.executable)
    if args.dry_run:
        print(json.dumps({'protocol_sha256': file_sha(protocol_path), 'stages': commands}, indent=2))
        return
    from .ab_train import verify_freeze, check_cursor
    from .checkpoint import verify
    frozen = verify_freeze(args.freeze)
    if frozen['protocol'] != protocol:
        raise ValueError('not v2 freeze')
    args.runs = args.runs.resolve()
    identity = {'freeze_sha256': file_sha(args.freeze), 'numeric_inputs_sha256': file_sha(args.numeric_inputs / 'inputs.json'),
                'hourly_cost_cny': args.hourly_cost, 'model_path': str(args.model_path.resolve())}
    if args.runs.exists():
        if not args.resume or json.loads((args.runs / 'session.json').read_text())['identity'] != identity:
            raise ValueError('existing run requires --resume with identical experiment identity')
    else:
        args.runs.mkdir(parents=True)
        write_new(args.runs / 'session.json', {'identity': identity})
    started = time.monotonic()
    overrides = dict(item.split('=', 1) for item in args.resume_boundary)
    known = {name for name, _ in commands if name.endswith(('-first', '-final'))}
    if not set(overrides) <= known:
        raise ValueError('recovery override must name a training stage')
    receipts = {}
    for name, template in commands:
        folder = args.runs / name
        receipt_path = folder / 'completed.json'
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt['identity'] != identity or any(file_sha(Path(path)) != sha for path, sha in receipt['evidence'].items()):
                raise ValueError('completed stage identity/evidence changed')
            receipts[name] = receipt
            continue
        used_hours = sum(r.get('elapsed_seconds', 0) for r in receipts.values())/3600
        if (used_hours > protocol['continuation']['max_projected_compute_hours'] or
            used_hours*args.hourly_cost > protocol['continuation']['max_projected_compute_cost_cny']):
            raise RuntimeError('recorded stage compute budget exhausted at boundary')
        folder.mkdir(exist_ok=True)
        if name == 'continuation-gate':
            first = protocol['seeds'][0]
            results = []
            for arm in ('A', 'B'):
                for path in sorted((args.runs / f'{first}-{arm}-first').glob('attempt-*/round-*/result.json')):
                    results.append({'result': json.loads(path.read_text()),
                                    'resources': json.loads(path.with_name('resources.json').read_text())})
            prior_seconds = sum(r.get('elapsed_seconds', 0) for r in receipts.values())
            result = continuation_gate(protocol, results, args.hourly_cost, prior_seconds)
            write_new(folder / 'decision.json', result)
            if not result['passed']:
                raise RuntimeError('paired two-round update/cost gate failed; no automatic expansion')
            output, evidence = folder, [folder / 'decision.json']
            duration = 0
        else:
            previous = sorted(folder.glob('attempt-*'))
            if previous and name not in overrides:
                raise RuntimeError(f'{name} incomplete; preserve evidence; resume only at explicit consumed boundary, never retry a rejected batch')
            output = folder / f'attempt-{len(previous):03d}'
            command = []
            for item in template:
                if not item.startswith('@'):
                    command.append(item)
                    continue
                stage = receipts[item[1:]]
                command.append(stage['checkpoint'])
            if name in overrides:
                boundary = Path(overrides[name]).resolve()
                if not boundary.is_relative_to(folder):
                    raise ValueError('boundary must belong to the same stage')
                manifest = verify(boundary)
                seed, arm = int(name.split('-')[0]), name.split('-')[1]
                check_cursor(manifest['cursor'], arm=arm, seed=seed, freeze_sha=identity['freeze_sha256'],
                    common_sha=file_sha(Path(receipts[f'{seed}-common']['checkpoint']) / 'manifest.json'))
                # Refuse replay if a later unconsumed batch already has samples.
                next_round = manifest['cursor']['next_round']
                if any(int(path.parent.name.split('-')[1]) >= next_round for path in folder.glob('attempt-*/round-*/steps.jsonl')):
                    raise ValueError('unconsumed sampled batch exists; do not replay it')
                if '--resume-from' in command:
                    command[command.index('--resume-from')+1] = str(boundary)
                else:
                    command += ['--resume-from', str(boundary)]
            command += ['--output', str(output / 'result.json' if name == 'numerics' else output)]
            if name == 'numerics':
                output.mkdir()
            begin = time.monotonic()
            subprocess.run(command, check=True, cwd=ROOT,
                timeout=1800 if name == 'numerics' else None)
            duration = time.monotonic()-begin
            evidence = [output / 'result.json']
            if name == 'numerics':
                if not json.loads(evidence[0].read_text())['ready_for_fresh_calibration']:
                    raise RuntimeError('numeric diagnostic not ready')
            else:
                evidence.append(output / 'experiment.json')
            if name == 'calibration':
                evidence += [output / 'calibration/metrics.json']
        receipt = {'identity': identity, 'output': str(output), 'elapsed_seconds': duration,
                   'evidence': {str(path): file_sha(path) for path in evidence}}
        if name.endswith('-common'):
            receipt['checkpoint'] = str(output / 'checkpoint')
        elif name.endswith(('-first', '-final')):
            end = protocol['continuation']['initial_rounds_per_arm'] if name.endswith('-first') else protocol['rounds']
            receipt['checkpoint'] = str(output / f'round-{end-1:03d}/checkpoint')
        if 'checkpoint' in receipt:
            cp = Path(receipt['checkpoint']) / 'manifest.json'
            receipt['evidence'][str(cp)] = file_sha(cp)
        write_new(receipt_path, receipt)
        receipts[name] = receipt
    final = args.runs / 'final-paired-report.json'
    if not final.exists():
        subprocess.run([sys.executable, '-B', '-m', 'actor.ab_report', '--protocol', str(protocol_path),
            '--runs', str(args.runs), '--output', str(final)], cwd=ROOT, check=True)
    print(json.dumps({'status': 'complete', 'report': str(final), 'this_invocation_seconds': time.monotonic()-started}))


if __name__ == '__main__':
    main()
