"""Offline evidence recheck/export. No model loading, scoring or new sampling."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from .checkpoint import verify
from .schema import digest, file_sha, validate, write_new
from .train_step import episode_advantages

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prefix', type=Path, default=ROOT / 'training/artifacts/actor-cispo-001-cpu')
    p.add_argument('--output', type=Path, default=ROOT / 'reports/actor-cispo-001.json')
    p.add_argument('--steps-output', type=Path, default=ROOT / 'reports/actor-cispo-001-steps.jsonl')
    args = p.parse_args()
    directories = {key: Path(str(args.prefix) + suffix) for key, suffix in
        [('numerical', '-numerical'), ('initial_failure', '-reward'),
         ('parity_failure', '-reward-recovery'), ('reward', '-reward-update')]}
    runs, files, records, unique, group_rewards = {}, {}, [], {}, defaultdict(list)
    for key, directory in directories.items():
        experiment = json.loads((directory / 'experiment.json').read_text())
        result_name = 'result.json' if (directory / 'result.json').exists() else 'failure.json'
        result = json.loads((directory / result_name).read_text())
        steps = [json.loads(line) for line in (directory / 'steps.jsonl').read_text().splitlines()]
        for s in steps:
            validate(s)
            identity = s['behavior_record_hash']
            # Every regrade/recovery must preserve exact sampled tokens/logprobs.
            if identity in unique:
                assert unique[identity]['generated_token_ids'] == s['generated_token_ids']
                assert unique[identity]['behavior_token_logprobs'] == s['behavior_token_logprobs']
            unique[identity] = s
        if result_name == 'result.json':
            checkpoint = verify(directory / 'checkpoint')
            assert result['actor_version_after'] == checkpoint['actor_version']
            assert result['behavior_version'] == checkpoint['behavior_version']
            assert result['first_action_logprobs_after'] == result['first_action_logprobs_reloaded']
            assert result['parameter_delta_l2'] > 0 and result['optimizer_step']
            if key == 'reward':
                expected = json.loads((directory / 'advantages.json').read_text())
                assert episode_advantages(steps) == expected['values']
                assert expected['batch_hash'] == digest(steps)
                assert any(x != 0 for x in expected['values'])
                for s in steps:
                    group_rewards[s['task_id']].append(s['terminal_reward'])
            records.extend(steps)
        else:
            assert not (directory / 'checkpoint').exists(), 'Failed pre-update run unexpectedly produced a checkpoint'
        for path in directory.rglob('*'):
            if path.is_file():
                files[str(path.relative_to(ROOT))] = file_sha(path)
        runs[key] = {'directory': str(directory.relative_to(ROOT)), 'experiment': experiment, 'result': result}
    actual_reward = runs['reward']['result']
    assert actual_reward['actual_sample_count'] == 8
    assert len({s['behavior_record_hash'] for s in records}) == 9
    result = {'schema': 'tc-actor-cispo-acceptance-v1', 'scope': 'pretrained 1.5B CPU/FP32; CUDA BF16 pending',
        'numerical_parameter_update': True, 'single_turn_real_reward_update': True,
        'multi_step_agent_rl': False, 'gpu_acceptance': False, 'gpu_memory_measured': False,
        'unique_actual_generations': len(unique), 'unique_reward_generations': actual_reward['actual_sample_count'],
        'unique_generated_tokens': sum(len(s['generated_token_ids']) for s in unique.values()),
        'reward_groups': dict(group_rewards), 'runs': runs,
        'cpu_algorithm_tests': json.loads((ROOT / 'reports/actor-cispo-cpu.json').read_text()),
        'fp32_calibration': json.loads((ROOT / 'reports/actor-cispo-fp32-calibration.json').read_text()),
        'extra_api_or_rented_gpu_usd': 0,
        'recorded_run_wall_seconds_excluding_tests_and_numerical_audit':
            sum(r['result']['elapsed_seconds'] for r in runs.values()),
        'files': files}
    with args.steps_output.open('x') as stream:
        for s in records:
            stream.write(json.dumps(s, ensure_ascii=False, allow_nan=False) + '\n')
    result['exported_steps_sha256'] = file_sha(args.steps_output)
    write_new(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('runs', 'files', 'cpu_algorithm_tests', 'fp32_calibration')}, indent=2))


if __name__ == '__main__':
    main()
