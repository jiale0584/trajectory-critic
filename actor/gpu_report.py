"""Offline acceptance/export from locally synchronized GPU artifacts; no model calls."""
import argparse
import json
from pathlib import Path
import shutil

from .schema import file_sha, write_new, validate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--session', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    run = args.archive / args.session
    load = lambda path: json.loads(path.read_text())
    session_result = load(run / 'session-result.json')
    numerical = load(run / 'numerical/result.json')
    reward = load(run / 'reward/result.json')
    stress = load(run / 'stress-8k/result.json')
    session = load(run / 'session.json')
    reward_steps = [json.loads(line) for line in (run / 'reward/steps.jsonl').read_text().splitlines()]
    for step in reward_steps:
        validate(step)
    checks = {
        'pipeline_success': session_result['returncode'] == 0 and not session_result['timed_out'],
        'actual_reward_rl': reward['environment_reward_rl_update'] and reward['nonzero_advantage_steps'] > 0,
        'single_behavior_batch': len({s['behavior_version'] for s in reward_steps}) == 1
                                and reward['actor_version_before'] == reward['behavior_version'],
        'nonzero_parameter_and_probability_change': reward['parameter_delta_l2'] > 0 and reward['policy_logprob_max_change'] > 0,
        'exact_reload_probability': reward['reload_logprob_max_absolute_error'] == 0,
        'training_state_recovery': all(v for k, v in reward['recovery_checks'].items() if not k.endswith('sha256')),
        'full_8k_stress': stress['passed'] and stress['actual_sequence_length'] == 8192
                          and stress['forward_completed'] and stress['backward_completed'] and stress['optimizer_step']
                          and not stress['oom'] and not stress['nonfinite']}
    checks['runtime_source_verified'] = all(file_sha(args.archive / name) == sha
                                           for name, sha in session['source_sha256'].items())
    checkpoints = {}
    for stage in ('numerical', 'reward'):
        path = run / stage / 'checkpoint'
        manifest = load(path / 'manifest.json')
        failures = [name for name, sha in manifest['files'].items() if file_sha(path / name) != sha]
        if failures:
            raise RuntimeError(f'local checkpoint corruption: {stage}: {failures}')
        checkpoints[stage] = {'manifest_sha256': file_sha(path / 'manifest.json'),
                              'verified_payload_files': len(manifest['files']),
                              'bytes': sum((path / name).stat().st_size for name in manifest['files'])}
    checks['local_checkpoint_payloads_verified'] = True
    args.output.mkdir(parents=True, exist_ok=False)
    for f in list(args.archive.glob('bf16-*.json')) + list(args.archive.glob('runner*.log')):
        shutil.copyfile(f, args.output / f.name)
    for source in sorted(args.archive.glob('output-*/*')):
        # Copy small evidence, never adapter/optimizer tensors to Git.
        candidates = [source] if source.is_file() else list(source.glob('*.json')) + list(source.glob('*.jsonl'))
        if source.is_dir() and (source / 'checkpoint/manifest.json').exists():
            candidates.append(source / 'checkpoint/manifest.json')
        for f in candidates:
            target = args.output / f.relative_to(args.archive)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target)
    exported = {str(f.relative_to(args.output)): file_sha(f) for f in args.output.rglob('*') if f.is_file()}
    write_new(args.output / 'summary.json', {'checks': checks, 'passed': all(checks.values()),
        'session': session, 'session_result': session_result,
        'numerical': numerical, 'reward': reward, 'stress_8k': stress,
        'local_checkpoints': checkpoints, 'exported_sha256': exported,
        'scope': '1.5B shared Actor infrastructure; no GiGPO/Critic efficacy claim',
        'billing_stop_confirmed': False})
    print(json.dumps({'checks': checks, 'passed': all(checks.values()), 'checkpoints': checkpoints}, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
