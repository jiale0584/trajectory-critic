"""Frozen local-repair experiment: zero-update fresh calibration, opt-in paired short stage."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

from .ab_prepare import code_hashes
from .local_v3_tasks import tasks
from .repo_environment import ROOT
from .schema import digest, file_sha, write_new

PROTOCOL = ROOT/'actor/local_v3_protocol.json'
DEFINITION = ROOT/'reports/local-v3-001/definition-freeze.json'
PRIOR = ROOT/'reports/7b-ab-v2/prior-linux-freeze.json'


def roster(protocol, items):
    rows = []
    for task in (t for t in items if t['split'] == 'train'):
        for _ in range(protocol['calibration']['samples_per_task']):
            i = len(rows)
            rows.append({'episode_id': f'e{i:03d}', 'task_id': task['task_id'],
                'seed': protocol['calibration']['seed']+20000000+i*100})
    if len(rows) != protocol['calibration']['episodes'] or len(rows) != 16:
        raise ValueError('requires the frozen four-by-four calibration')
    return rows


def signal_metrics(steps, episodes, protocol):
    """Research signal criteria; parse/budget/loop rates remain diagnostics only."""
    per_task, semantic, successful_chains = {}, [], []
    tool_counts, repeated, loops, transitions = Counter(), 0, 0, 0
    error = lambda s: s['tool_output_evidence'][0]['status'] in ('invalid_action', 'tool_error')
    for e in episodes:
        records = [s for s in steps if s['episode_id'] == e['episode_id']]
        read = changed = tested = finished = False
        seen = set()
        for i, s in enumerate(records):
            a, ev = s['actual_tool_arguments'], s['tool_output_evidence'][0]
            tool_counts[(a['name'] if a else 'parse_failure', ev['status'])] += 1
            if a and ev['status'] == 'ok':
                read |= a['name'] in ('read_file', 'read_files')
                changed |= read and a['name'] == 'edit_function' and bool(ev['changed_files'])
                tested |= changed and a['name'] == 'run_tests'
                finished |= tested and a['name'] == 'finish'
            if error(s):
                identity = digest([s['environment_state_id'], a or s['raw_assistant_text'], ev['stderr']])
                repeated += identity in seen
                seen.add(identity)
                if i+1 < len(records):
                    transitions += 1
                    loops += error(records[i+1]) and records[i+1]['environment_state_id'] == s['environment_state_id']
        if finished and e['reward'] == 1:
            successful_chains.append(e['episode_id'])
        # A private assertion/error result is required, not an unclassified killed process.
        if (tested and e['reward'] == 0 and e['evidence'].get('test_results') is not None
                and records and all(not error(s) for s in records)):
            semantic.append(e['episode_id'])
        entry = per_task.setdefault(e['task_id'], {'rewards': [], 'read_change_test_episodes': [],
            'finish_episodes': [], 'semantic_failure_episodes': []})
        entry['rewards'].append(e['reward'])
        if tested:
            entry['read_change_test_episodes'].append(e['episode_id'])
        if finished:
            entry['finish_episodes'].append(e['episode_id'])
        if e['episode_id'] in semantic:
            entry['semantic_failure_episodes'].append(e['episode_id'])
    for entry in per_task.values():
        entry['mixed'] = 0 < sum(entry['rewards']) < len(entry['rewards'])
        entry['mixed_with_proven_semantic_failure'] = any(entry['rewards']) and bool(entry['semantic_failure_episodes'])
    rule = protocol['calibration']
    checks = {'complete_roster': len(episodes) == rule['episodes'],
        'mixed_independent_families': sum(t['mixed'] for t in per_task.values()) >= rule['min_mixed_reward_tasks'],
        'semantic_failure_observed': len(semantic) >= rule['min_semantic_failure_episodes'],
        'natural_successful_read_edit_test_finish': bool(successful_chains)}
    return {'signal_checks': checks, 'task_signal_observed': all(checks.values()),
        'tasks': per_task, 'semantic_failure_episodes': semantic,
        'natural_successful_chains': successful_chains,
        'parse_failure_fraction': sum(s['actual_tool_arguments'] is None for s in steps)/len(steps) if steps else 0.,
        'budget_exhaustion_fraction': sum(e['termination'] != 'actor_finish' for e in episodes)/len(episodes) if episodes else 0.,
        'terminations': dict(Counter(e['termination'] for e in episodes)),
        'tool_status_counts': [{'tool': k[0], 'status': k[1], 'count': v} for k, v in sorted(tool_counts.items())],
        'exact_repeated_failed_actions': repeated, 'failure_loops': loops, 'error_transitions': transitions,
        'failure_loop_rate': loops/transitions if transitions else 0.,
        'parse_budget_loop_are_diagnostics_not_global_gates': True,
        'generated_tokens': sum(len(s['generated_token_ids']) for s in steps)}


def verify_definition():
    frozen = json.loads(DEFINITION.read_text())
    protocol = json.loads(PROTOCOL.read_text())
    expected = json.loads((ROOT/protocol['base_config']).read_text())
    expected.update(protocol['config_overrides'])
    if (frozen['code_sha256'] != code_hashes() or frozen['protocol'] != protocol
            or frozen['protocol_sha256'] != file_sha(PROTOCOL)
            or frozen['task_manifest_sha256'] != file_sha(ROOT/protocol['task_manifest'])
            or frozen['tasks'] != tasks() or frozen['config'] != expected
            or frozen['schedule'] != roster(protocol, tasks())
            or frozen['local_contract_evidence_sha256'] != file_sha(ROOT/'reports/local-v3-001/local-contracts.json')
            or frozen['test_evidence_sha256'] != file_sha(ROOT/'reports/local-v3-001/runner-tests.json')
            or frozen['prior_linux_freeze_sha256'] != file_sha(PRIOR)):
        raise ValueError('new experiment definitions/code/evidence changed after freeze')
    return frozen


def freeze(preflight, output):
    protocol = json.loads(PROTOCOL.read_text())
    evidence_path = ROOT/'reports/local-v3-001/local-contracts.json'
    checks_path = ROOT/'reports/local-v3-001/runner-tests.json'
    evidence, checks = json.loads(evidence_path.read_text()), json.loads(checks_path.read_text())
    local = json.loads((preflight/'freeze.json').read_text())
    if (not evidence['passed'] or not checks['passed'] or checks['code_sha256'] != code_hashes()
            or evidence['code_sha256'] != code_hashes()
            or local['code_sha256'] != code_hashes() or local['protocol'] != protocol
            or tasks() != json.loads((ROOT/protocol['task_manifest']).read_text())['tasks']):
        raise ValueError('requires current passing minimal CPU evidence')
    historical = json.loads((ROOT/'reports/local-edit-v1/definition-freeze.json').read_text())
    protected = ['cispo.py', 'gigpo.py', 'gigpo_scopes.py', 'numeric_filter.py',
                 'train_step.py', 'transport.py', 'multistep.py', 'ab_train.py']
    if any(file_sha(ROOT/'actor'/name) != historical['code_sha256'][name] for name in protected):
        raise ValueError('algorithm, numeric filter or existing rollout/training implementation changed')
    if protocol['numeric_admission'] != json.loads((ROOT/'actor/ab_v21_protocol.json').read_text())['numeric_admission']:
        raise ValueError('v2.1 numeric rule changed')
    write_new(output, {'schema': 'tc-local-v3-reviewed-definition-v1',
        'status': 'CPU contracts frozen; no GPU capability, signal or learning claim',
        'protocol': protocol, 'protocol_sha256': file_sha(PROTOCOL),
        'task_manifest_sha256': file_sha(ROOT/protocol['task_manifest']), 'tasks': tasks(),
        'config': local['config'], 'gigpo': local['gigpo'], 'code_sha256': code_hashes(),
        'gpu_requirements_sha256': file_sha(ROOT/'actor/requirements-gpu.txt'),
        'local_contract_evidence_sha256': file_sha(evidence_path),
        'test_evidence_sha256': file_sha(checks_path), 'prior_linux_freeze_sha256': file_sha(PRIOR),
        'schedule': roster(protocol, tasks()), 'protected_implementations_unchanged': protected,
        'gpu_executed': False, 'historical_results_modified': False,
        'optimizer_steps': 0, 'new_actor_samples': 0})


def manifest(output):
    write_new(output/'artifact-manifest.json', {'files': {
        str(p.relative_to(output)): file_sha(p) for p in sorted(output.rglob('*')) if p.is_file()}})


def gradient_probe(actor, steps, probability):
    """Fresh fixed-token differentiable path, unit diagnostic advantage, no optimizer."""
    import torch
    from .cispo import cispo_loss
    for step, mask in zip(steps, probability['training_masks']):
        if any(mask):
            break
    else:
        return {'passed': False, 'reason': 'no retained token for backward', 'optimizer_steps': 0}
    actor.model.zero_grad(set_to_none=True)
    value = actor.score_step(step, differentiable=True)
    old = torch.tensor(step['behavior_token_logprobs'], device=value.device)
    loss, _ = cispo_loss(value, old, torch.ones_like(value), torch.tensor(mask, device=value.device))
    loss.backward()
    grads = [p.grad.detach() for p in actor.model.parameters() if p.grad is not None]
    finite = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
    norm = sum(g.double().square().sum().item() for g in grads)**.5 if finite else None
    actor.model.zero_grad(set_to_none=True)
    return {'passed': finite and norm > 0, 'episode_id': step['episode_id'], 'step_id': step['step_id'],
        'finite': finite, 'gradient_l2_fp64_reduction': norm,
        'unit_advantage_is_diagnostic_not_reward': True, 'optimizer_created': False, 'optimizer_steps': 0}


def calibrate(freeze_path, model, output):
    import random
    import signal
    import numpy as np
    import torch
    from .ab_train import verify_freeze, collect
    from .gigpo import estimate
    from .multistep import audit_context
    from .numeric_filter import probability_audit, structurally_valid_indices, NumericPause
    from .transport import Actor
    frozen = verify_freeze(freeze_path)
    if frozen['protocol'] != json.loads(PROTOCOL.read_text()):
        raise ValueError('not the local-v3 experiment')
    output.mkdir(parents=True, exist_ok=False)
    begin = time.monotonic()
    def expired(signum, frame):
        raise RuntimeError('frozen calibration session deadline exhausted; no replay')
    handler = signal.signal(signal.SIGALRM, expired)
    signal.alarm(frozen['protocol']['calibration']['timeout_seconds'])
    write_new(output/'experiment.json', {'freeze_sha256': file_sha(freeze_path),
        'definition_sha256': file_sha(DEFINITION), 'protocol': frozen['protocol'],
        'schedule': roster(frozen['protocol'], frozen['tasks']),
        'optimizer_created': False, 'optimizer_steps': 0, 'no_automatic_replay': True,
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()})
    try:
        seed = frozen['protocol']['seeds'][0]
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        actor = Actor.load(frozen['config'], model_path=model, device='cuda', dtype='bfloat16')
        before = (actor.version(), actor.version('behavior'), actor.update_index)
        assert before[2] == 0
        write_new(output/'raw-actor.json', {'actor_version': before[0], 'behavior_version': before[1],
            'base_identity': actor.base_identity, 'tokenizer_sha256': actor.tokenizer_sha,
            'initialization_seed': seed, 'optimizer_created': False, 'optimizer_steps': 0})
        steps, episodes = collect(actor, frozen, 'calibration', output/'calibration',
            frozen['protocol']['calibration']['seed'], 0, frozen['protocol']['calibration']['samples_per_task'])
        assert len(episodes) == 16
        for row, episode in zip(roster(frozen['protocol'], frozen['tasks']), episodes):
            assert all(episode[k] == row[k] for k in ('episode_id', 'task_id'))
            assert all(s['seed'] == row['seed']+s['step_id'] for s in steps if s['episode_id'] == row['episode_id'])
        numeric_pause = None
        try:
            probability = probability_audit(actor, steps, output/'probability-audit.json', frozen['protocol']['numeric_admission'])
        except NumericPause as exc:
            probability, numeric_pause = exc.report, str(exc)
        retained = structurally_valid_indices(steps)
        audit_steps = [steps[i] for i in retained]
        write_new(output/'context-audit.json', audit_context(actor, audit_steps))
        audit = estimate(audit_steps, frozen['gigpo'])
        write_new(output/'gigpo-audit.json', audit)
        probe = gradient_probe(actor, steps, probability) if not numeric_pause else {'passed': False, 'reason': numeric_pause}
        write_new(output/'fresh-numeric-path.json', probe)
        metrics = signal_metrics(steps, episodes, frozen['protocol'])
        ae = dict(zip(retained, audit['A_E']))
        valid_advantage_tokens = sum(sum(probability['training_masks'][i]) for i in retained if ae[i] != 0)
        assert (actor.version(), actor.version('behavior'), actor.update_index) == before
        metrics.update(raw_actor_unchanged=True, optimizer_created=False, optimizer_steps=0,
            valid_nonzero_episode_advantage_tokens=valid_advantage_tokens,
            gigpo_statistics=audit['statistics'], noninitial_diagnostics=audit['scopes']['noninitial_environment']['statistics'],
            numeric_passed=probability['passed'] and probe['passed'], numeric_pause=numeric_pause,
            elapsed_seconds=time.monotonic()-begin, freeze_sha256=file_sha(freeze_path))
        metrics['ready_for_paired_short'] = metrics['task_signal_observed'] and metrics['numeric_passed'] and valid_advantage_tokens > 0
        metrics['automatic_training_started'] = False
        write_new(output/'results.json', metrics)
        manifest(output)
        print(json.dumps({'status': 'all_sixteen_completed', 'ready_for_paired_short': metrics['ready_for_paired_short'],
            'signal_checks': metrics['signal_checks'], 'automatic_training_started': False}))
    except Exception as exc:
        write_new(output/'failure.json', {'error': str(exc), 'traceback': traceback.format_exc(), 'no_automatic_replay': True})
        raise
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, handler)


def paired_commands(freeze_path, model, output, hourly_cost, protocol):
    common = output/'common'
    base = [sys.executable, '-u', '-B', '-m', 'actor.ab_train']
    options = ['--freeze', str(freeze_path), '--model-path', str(model), '--seed', str(protocol['seeds'][0]),
               '--hourly-cost', str(hourly_cost)]
    return [('common', [*base, 'init', *options, '--output', str(common)])]+[
        (arm, [*base, 'train', *options, '--arm', arm, '--common', str(common/'checkpoint'),
            '--until-round', '2', '--output', str(output/arm)]) for arm in ('A', 'B')]


def paired(freeze_path, model, calibration, output, cost):
    from .ab_train import verify_freeze
    frozen = verify_freeze(freeze_path)
    if frozen['protocol'] != json.loads(PROTOCOL.read_text()):
        raise ValueError('not the local-v3 paired short experiment')
    proof = json.loads((calibration/'results.json').read_text())
    expected = file_sha(freeze_path)
    if not proof['ready_for_paired_short'] or proof['freeze_sha256'] != expected:
        raise ValueError('requires successful matching frozen calibration; no override or top-up')
    for name, sha in json.loads((calibration/'artifact-manifest.json').read_text())['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or file_sha(calibration/name) != sha:
            raise ValueError('calibration evidence changed')
    output.mkdir(parents=True, exist_ok=False)
    write_new(output/'session.json', {'freeze_sha256': expected, 'calibration_results_sha256': file_sha(calibration/'results.json'),
        'training_episodes': 96, 'dev_episodes': 48, 'independent_test_episodes': 0, 'automatic_expansion': False})
    try:
        for name, command in paired_commands(freeze_path, model, output, cost, frozen['protocol']):
            subprocess.run(command, cwd=ROOT, check=True)
            if name == 'common':
                common = json.loads((output/'common/checkpoint/manifest.json').read_text())
                raw = json.loads((calibration/'raw-actor.json').read_text())
                if common['actor_version'] != raw['actor_version']:
                    raise ValueError('paired common differs from calibrated raw Actor')
        updates = {arm: sum(json.loads(p.read_text())['optimizer_step'] for p in (output/arm).glob('round-*/result.json')) for arm in ('A', 'B')}
        write_new(output/'results.json', {'completed_rounds_per_arm': 2, 'optimizer_steps_per_arm': updates,
            'effective_updates_both_arms': all(n >= 1 for n in updates.values()), 'automatic_expansion': False,
            'independent_test_episodes': 0, 'B_outperformance_required': False})
        manifest(output)
    except Exception as exc:
        write_new(output/'failure.json', {'error': str(exc), 'traceback': traceback.format_exc(),
            'no_automatic_replay': True, 'consumed_checkpoint_recovery': 'actor.ab_train train --resume-from explicit verified consumed boundary; preserve unconsumed evidence'})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['freeze', 'plan', 'calibrate', 'paired'])
    p.add_argument('--preflight', type=Path)
    p.add_argument('--freeze', type=Path)
    p.add_argument('--model-path', type=Path)
    p.add_argument('--calibration', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--hourly-cost', type=float, default=2.15)
    args = p.parse_args()
    if args.command == 'freeze':
        if not args.preflight:
            p.error('freeze requires --preflight')
        freeze(args.preflight, args.output or DEFINITION)
        return
    definition = verify_definition()
    if args.command == 'plan':
        print(json.dumps({'protocol': definition['protocol']['schema'], 'schedule': definition['schedule'],
            'optimizer_steps': 0, 'automatic_training': False,
            'paired_commands_after_authorization': paired_commands(args.freeze or Path('LINUX_FREEZE'), args.model_path or Path('MODEL'),
                args.output or Path('training/artifacts/local-v3-001-paired'), args.hourly_cost, definition['protocol'])}, indent=2))
        return
    if not args.freeze or not args.model_path or not args.output:
        p.error('GPU execution requires --freeze, --model-path and a new --output')
    if args.command == 'calibrate':
        calibrate(args.freeze.resolve(), args.model_path.resolve(), args.output.resolve())
    else:
        if not args.calibration or not 0 <= args.hourly_cost < float('inf'):
            p.error('paired requires --calibration and finite nonnegative --hourly-cost')
        paired(args.freeze.resolve(), args.model_path.resolve(), args.calibration.resolve(), args.output.resolve(), args.hourly_cost)


if __name__ == '__main__':
    main()
