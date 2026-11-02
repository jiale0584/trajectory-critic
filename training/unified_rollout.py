"""Project-two adapter for project-one's verified mini-SWE/Harbor execution.

This module deliberately contains no tool parser or sandbox implementation.
Execution delegates to the existing root rollout or checkpoint continuation. It
converts the saved project-one artifacts into a stable project-two record while
preserving the original trajectory and provider response metadata.

Raw generation traces come from the existing Qwen bridge's opt-in token ledger,
joined by response ID. They are never reconstructed from rendered tool calls or
teacher-forced logprobs. Missing traces remain explicit and block RL export.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import re
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROJECT1 = Path(os.environ.get(
    'ADAPTIVE_ROLLOUT_ROOT', ROOT.parent / 'adaptive-rollout-engine')).resolve()
SWE_ROOT = Path(os.environ.get(
    'SWE_BENCH_PRO_ROOT', ROOT.parent / 'SWE-bench_Pro-os' / 'v2')).resolve()


def execution_environment(environment, task: dict[str, Any], directory: Path):
    """Native execution hook; default is object-identical, no probes or tests.

    Test commands come only from explicit public task execution configuration,
    never from verifier-only patches or hidden expected results.
    """
    from training.test_in_loop import wrap_environment
    config = task.get('test_in_loop')
    source = None
    path = os.environ.get('TC_TEST_IN_LOOP_CONFIG')
    if config is None and path:
        raw = Path(path).read_bytes()
        configured = json.loads(raw)
        task_id = task.get('instance_id', task.get('task_id'))
        config = configured.get('by_task', {}).get(task_id, configured.get('default', {})) if 'by_task' in configured else configured
        source = {'path': str(Path(path).resolve()), 'sha256': hashlib.sha256(raw).hexdigest()}
    wrapped = wrap_environment(environment, config, directory / 'test-in-loop.jsonl')
    if wrapped is not environment:
        wrapped.config_source = source
    return wrapped


def check_execution_budget(environment):
    """Enabled native agents stop normally before querying beyond a shared tool cap."""
    from training.test_in_loop import TestInLoopEnvironment
    if isinstance(environment, TestInLoopEnvironment) and environment._remaining()['tool_calls'] <= 0:
        from minisweagent.exceptions import LimitsExceeded
        raise LimitsExceeded({'role': 'exit', 'content': 'ToolCallLimit',
                              'extra': {'exit_status': 'LimitsExceeded', 'submission': '',
                                        'reason': 'shared_actor_and_test_tool_budget_exhausted'}})


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def configure(endpoint: str, output: Path, experiment: str):
    """Configure the verified project-one runner without changing its code."""
    if not PROJECT1.is_dir():
        raise FileNotFoundError(f'project-one root not found: {PROJECT1}')
    sys.path.insert(0, str(PROJECT1 / 'src'))
    from training.recovery_sft_eval_v2 import configure as shared_configure
    return shared_configure(endpoint, output_dir=output, experiment=experiment)


def _usage(messages: list[dict[str, Any]]) -> dict[str, int]:
    totals = Counter()
    for message in messages:
        response = (message.get('extra') or {}).get('response') or {}
        usage = response.get('usage') or {}
        totals['input_tokens'] += int(usage.get('prompt_tokens') or 0)
        totals['output_tokens'] += int(usage.get('completion_tokens') or 0)
        totals['model_calls'] += int(bool(usage))
    return dict(totals)


def trajectory_record(summary: dict[str, Any], raw_path: Path, regrade_job: Path | None,
                      *, task: dict[str, Any], arm: str, run_id: str,
                      generation_records: dict[str, Any] | None = None,
                      restore_source: dict[str, Any] | None = None,
                      source_rollout: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build an RL-compatible envelope around the unmodified project-one trace."""
    raw = _read(raw_path)
    messages = raw.get('messages', [])
    calls = []
    for index, message in enumerate(messages):
        for call in message.get('tool_calls') or []:
            function = call.get('function') or {}
            arguments = function.get('arguments')
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    pass
            calls.append({'message_index': index, 'id': call.get('id'),
                          'name': function.get('name'), 'arguments': arguments})
        if not message.get('tool_calls'):
            for action_index, action in enumerate((message.get('extra') or {}).get('actions', [])):
                calls.append({'message_index': index, 'id': None, 'name': 'bash',
                              'action_identity': f'message:{index}:action:{action_index}',
                              'arguments': {'command': action['command']}, 'source': 'native_text_actions'})
    generations = []
    seen = set()
    for index, message in enumerate(messages):
        response = (message.get('extra') or {}).get('response') or {}
        response_id = response.get('id')
        if not response_id:
            continue
        if response_id in seen:
            raise ValueError('duplicate response ID in original trajectory')
        seen.add(response_id)
        generation = (generation_records or {}).get(response_id) or response.get('tc_generation')
        tool_ids = [c.get('id') for choice in response.get('choices', [])
                    for c in (choice.get('message', {}).get('tool_calls') or [])]
        message_tool_ids = [c.get('id') for c in (message.get('tool_calls') or [])]
        if message_tool_ids and message_tool_ids != tool_ids:
            raise ValueError('provider response and trajectory tool-call IDs disagree')
        if generation is not None:
            from training.generation_trace import validate_trace
            validate_trace(generation, response_id, tool_ids)
        generations.append({'message_index': index, 'response_id': response_id,
                            'trace': generation,
                            'tool_call_ids': tool_ids})
    available = bool(generations) and all(g['trace'] is not None for g in generations)
    checkpoints = []
    for path in sorted((raw_path.parent / 'checkpoints').glob('*/manifest.json')):
        manifest = _read(path)
        checkpoints.append({'path': str(path.parent),
            'manifest_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'api_calls': manifest['agent']['api_calls'],
            'message_count': manifest['agent']['message_count'], 'repository': manifest['repo']})
    checkpoints.sort(key=lambda checkpoint: checkpoint['message_count'])
    source_generations = {g['response_id']: g for g in (source_rollout or {}).get('generations', [])}
    source_message_count = (restore_source or {}).get('agent', {}).get('message_count', 0)
    if restore_source:
        if restore_source['task_id'] != task['task_id']:
            raise ValueError('restore checkpoint task identity mismatch')
        source_messages = restore_source.pop('_messages')
        if messages[:source_message_count] != source_messages:
            raise ValueError('continuation trajectory does not preserve the checkpoint message prefix')
        if source_rollout is None:
            raise ValueError('restore source rollout is missing; continuation is not RL-admissible')
        source_raw = _read(Path(source_rollout['raw_trajectory']))
        source_inline = {}
        for message in source_raw.get('messages', []):
            response = (message.get('extra') or {}).get('response') or {}
            if response.get('id') and response.get('tc_generation') is not None:
                source_inline[response['id']] = response['tc_generation']
    for generation in generations:
        response_id = generation['response_id']
        if restore_source and generation['message_index'] >= source_message_count:
            if response_id in source_generations:
                raise ValueError('continuation response ID collides with restored source rollout')
            generation['generation_origin'] = 'continuation'
            prior = [c for c in checkpoints if c['message_count'] <= generation['message_index']]
            generation['environment_checkpoint_before'] = prior[-1] if prior else restore_source['checkpoint']
            generation['root_state_identity'] = None
        elif restore_source and response_id in source_generations:
            original = source_generations[response_id]
            if source_inline.get(response_id) != generation.get('trace'):
                raise ValueError('restored context trace is not present in its source trajectory')
            if original.get('trace') != generation.get('trace') or original.get('tool_call_ids') != generation.get('tool_call_ids'):
                raise ValueError('restored context generation differs from source rollout')
            generation['generation_origin'] = 'restored_context'
            generation['environment_checkpoint_before'] = original.get('environment_checkpoint_before')
            generation['root_state_identity'] = original.get('root_state_identity')
            generation['source_generation_response_id'] = response_id
        else:
            prior = [c for c in checkpoints if c['message_count'] <= generation['message_index']]
            generation['generation_origin'] = 'root'
            generation['environment_checkpoint_before'] = prior[-1] if prior else None
            generation['root_state_identity'] = 'root:' + task['task_id'] if not prior else None
    record = {
        'schema': 'tc-unified-mini-swe-rollout-v1',
        'execution_backend': 'adaptive_rollout.runner -> Harbor -> CheckpointHarborAgent -> mini-SWE-agent',
        'run_id': run_id, 'arm': arm, 'task_id': task['task_id'],
        'repository': task.get('repository'), 'raw_trajectory': str(raw_path),
        'raw_trajectory_sha256': hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        'regrade_job': str(regrade_job) if regrade_job else None,
        'messages': messages,
        'tool_calls': calls,
        'checkpoints': checkpoints,
        'restored_from_checkpoint': restore_source['checkpoint'] if restore_source else None,
        'restore_source_rollout': restore_source.get('source_rollout') if restore_source else None,
        'restore_source_rollout_sha256': restore_source.get('source_rollout_sha256') if restore_source else None,
        'tool_call_count': len(calls),
        'automatic_tests': [dict(test, message_index=i) for i, message in enumerate(messages)
                            for test in ((message.get('extra') or {}).get('test_in_loop') or {}).get('tests', [])],
        'usage': _usage(messages),
        'reward': summary.get('regrade_reward'),
        'rollout_reward': summary.get('rollout_reward'),
        'termination': summary.get('termination_reason'),
        'patch_sha256': summary.get('patch_sha256'),
        'patch_provenance': summary.get('artifact_provenance'),
        'summary': summary,
        # Legacy bridge responses can lack native sampled token metadata.
        'generations': generations,
        'generated_token_ids': [g['trace']['generated_token_ids'] for g in generations] if available else None,
        'behavior_logprobs': [g['trace']['behavior_logprobs'] for g in generations] if available else None,
        'rl_metadata': {
            'training_eligible': False,
            'requires_training_compatibility_acceptance': True,
            'raw_generation_tokens_available': available,
            'generation_logprobs_available': available,
            'posthoc_logprob_recompute_allowed': False,
            'reason': 'response-ID-linked original bridge decoding scores' if available else 'generation trace unavailable; RL use must fail closed',
            'cispo_sampling_eligible': available and all(g['trace'].get('full_support_sampling') for g in generations),
            'direct_legacy_trainer_compatible': False,
            'training_gate': 'load exactly the recorded quantization/base/adapter/prefix policy and verify token alignment before any update; legacy BF16 Actor is not silently substituted',
            'environment_state_source': 'project-one CheckpointHarborAgent checkpoints and trajectory messages',
            'terminal_reward_source': 'project-one pristine PatchReplay/Regrade',
        },
    }
    return record


def export_with_ledger(record_path: Path, ledger: Path) -> Path:
    records = {}
    for line in ledger.read_text().splitlines():
        generation = json.loads(line)
        key = generation['response_id']
        if key in records and records[key] != generation:
            raise ValueError('conflicting generation identity')
        records[key] = generation
    previous = _read(record_path)
    if hashlib.sha256(Path(previous['raw_trajectory']).read_bytes()).hexdigest() != previous['raw_trajectory_sha256']:
        raise ValueError('original trajectory changed since record creation')
    restore_source = None
    source_rollout = None
    source = previous.get('restored_from_checkpoint')
    if source:
        from adaptive_rollout.checkpoint import load_checkpoint
        source_path = Path(source['path'] if isinstance(source, dict) else source).resolve()
        manifest, state = load_checkpoint(source_path)
        manifest_sha = hashlib.sha256((source_path / 'manifest.json').read_bytes()).hexdigest()
        if isinstance(source, dict) and source.get('manifest_sha256') != manifest_sha:
            raise ValueError('restore source checkpoint manifest changed')
        source_record_value = previous.get('restore_source_rollout')
        if source_record_value:
            source_record_path = Path(source_record_value).resolve()
        else:
            source_record_path = None
            for candidate in record_path.parent.glob('*.json'):
                if candidate.resolve() == record_path.resolve():
                    continue
                try:
                    candidate_record = _read(candidate)
                except (OSError, json.JSONDecodeError):
                    continue
                if any(Path(cp['path']).resolve() == source_path and cp['manifest_sha256'] == manifest_sha
                       for cp in candidate_record.get('checkpoints', [])):
                    if source_record_path is not None:
                        raise ValueError('restore source checkpoint matches multiple source rollouts')
                    source_record_path = candidate.resolve()
        if source_record_path is None or not source_record_path.is_file():
            raise ValueError('restore source rollout is missing; refusing continuation RL export')
        expected_source_sha = previous.get('restore_source_rollout_sha256')
        if expected_source_sha and hashlib.sha256(source_record_path.read_bytes()).hexdigest() != expected_source_sha:
            raise ValueError('restore source rollout record changed')
        source_rollout = _read(source_record_path)
        if hashlib.sha256(Path(source_rollout['raw_trajectory']).read_bytes()).hexdigest() != source_rollout['raw_trajectory_sha256']:
            raise ValueError('restore source trajectory changed')
        matching = [cp for cp in source_rollout.get('checkpoints', [])
                    if Path(cp['path']).resolve() == source_path and cp['manifest_sha256'] == manifest_sha]
        if len(matching) != 1:
            raise ValueError('restore checkpoint does not match exactly one source-rollout checkpoint')
        checkpoint = matching[0]
        restore_source = {'path': str(source_path), 'manifest_sha256': manifest_sha,
            'task_id': manifest['task_id'], 'run_id': manifest['run_id'], 'step': manifest['step'],
            'api_calls': manifest['agent']['api_calls'], 'agent': manifest['agent'],
            'repo': manifest['repo'], 'files': manifest['files'], '_messages': state['messages'],
            'checkpoint': {'path': str(source_path), 'manifest_sha256': manifest_sha,
                           'step': manifest['step'], 'api_calls': manifest['agent']['api_calls'],
                           'task_id': manifest['task_id'], 'base_commit': manifest['repo']['base_commit']},
            'source_rollout': str(source_record_path)}
        restore_source['source_rollout_sha256'] = hashlib.sha256(source_record_path.read_bytes()).hexdigest()
    result = trajectory_record(previous['summary'], Path(previous['raw_trajectory']),
        Path(previous['regrade_job']) if previous['regrade_job'] else None,
        task=previous, arm=previous['arm'], run_id=previous['run_id'], generation_records=records,
        restore_source=restore_source, source_rollout=source_rollout)
    result['generation_ledger_sha256'] = hashlib.sha256(ledger.read_bytes()).hexdigest()
    if not result['rl_metadata']['raw_generation_tokens_available']:
        raise ValueError('generation ledger is incomplete; refusing an RL-admissible export')
    destination = record_path.with_suffix('.rl.json')
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    return destination


def run_one(*, endpoint: str, task: dict[str, Any], output: Path, model: str,
            arm: str, run_id: str, max_calls: int = 20,
            max_new_tokens: int = 2048, actor_wall_seconds: int = 1500,
            total_wall_seconds: int = 1800, checkpoint_every: int = 1,
            temperature: float = 0., seed: int = 20261028, top_p: float = 1., top_k: int = 0,
            checkpoint_path: Path | None = None) -> dict[str, Any]:
    """Run exactly one project-one root rollout and persist a unified record."""
    output = output.resolve()
    checkpoint_path = checkpoint_path.resolve() if checkpoint_path else None
    output.mkdir(parents=True, exist_ok=True)
    if max_calls < 1 or max_new_tokens < 1 or actor_wall_seconds <= 0 or total_wall_seconds <= 0:
        raise ValueError('positive execution budgets required')
    admission = {'task': task, 'model': model, 'endpoint': endpoint, 'arm': arm,
        'max_calls': max_calls, 'max_new_tokens': max_new_tokens,
        'actor_wall_seconds': actor_wall_seconds, 'total_wall_seconds': total_wall_seconds,
        'checkpoint_every': checkpoint_every, 'temperature': temperature, 'seed': seed,
        'top_p': top_p, 'top_k': top_k,
        'restore': str(checkpoint_path) if checkpoint_path else None}
    agent_config = os.environ.get('TC_MINI_SWE_CONFIG')
    if agent_config:
        admission['agent_config'] = {'path': agent_config,
            'sha256': hashlib.sha256(Path(agent_config).read_bytes()).hexdigest()}
    admission_path = output / 'admissions' / f'{run_id}.json'
    admission_path.parent.mkdir(parents=True, exist_ok=True)
    if admission_path.exists():
        if _read(admission_path) != admission:
            raise ValueError('cannot replace an admitted rollout configuration')
    else:
        with admission_path.open('x') as stream:
            json.dump(admission, stream, indent=2)
    experiment = output.name
    runner, env, harbor = configure(endpoint, output, experiment)
    from adaptive_rollout.ingest import find_trial
    started = time.time()
    task_dir = harbor / 'v2' / 'tasks' / task['task_id']
    if not task_dir.is_dir():
        raise FileNotFoundError(f'frozen task not found in project-one task root: {task_dir}')
    result_path = output / 'records' / f'{run_id}.json'
    result_path.parent.mkdir(parents=True, exist_ok=True)
    arguments = dict(
        task_id=task['task_id'], model=model, run_id=run_id,
        job_name=experiment, swebench_root=harbor, out_root=output / 'records',
        run_root=output / 'records', env=env,
        agent_env=['OPENAI_API_KEY=${OPENAI_API_KEY}'],
        sampling_config={'temperature': temperature, 'max_tokens': max_new_tokens, 'seed': seed,
                         'top_p': top_p, 'extra_body': {'top_k': top_k},
                         'api_base': endpoint.rstrip('/') + '/v1',
                         'user': experiment + ':' + run_id},
        budget_config={'remaining_api_calls': max_calls,
                       'remaining_wall_seconds': actor_wall_seconds,
                       'total_wall_seconds': total_wall_seconds},
        rollout_state_path=output / 'states' / f'{run_id}.json',
        experiment_identity=experiment, sandbox_provider='alibaba-e2b',
        regrade_nonempty_patch_only=False,
    )
    if checkpoint_path is None:
        summary, job, regrade = runner.run_root_rollout(**arguments, checkpoint_every=checkpoint_every)
    else:
        from adaptive_rollout.checkpoint import load_checkpoint
        from adaptive_rollout.dataset import checkpoint_fingerprint
        manifest, _ = load_checkpoint(checkpoint_path)
        if manifest['task_id'] != task['task_id']:
            raise ValueError('restored checkpoint belongs to a different task')
        arguments['branch_id'] = arguments.pop('run_id')
        arguments['continuation_state_path'] = arguments.pop('rollout_state_path')
        summary, job, regrade = runner.run_checkpoint_continuation(**arguments,
            checkpoint_path=checkpoint_path, checkpoint_step=manifest['step'],
            checkpoint_manifest=manifest, checkpoint_fingerprint=checkpoint_fingerprint(manifest))
    raw_path = find_trial(job) / 'agent' / 'mini-swe-agent.trajectory.json'
    restore_source = None
    source_rollout = None
    if checkpoint_path is not None:
        source_path = checkpoint_path.resolve()
        manifest_path = source_path / 'manifest.json'
        manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        candidates = []
        for candidate in (output / 'records').glob('*.json'):
            if candidate == result_path:
                continue
            try:
                row = _read(candidate)
            except (OSError, json.JSONDecodeError):
                continue
            if any(Path(cp['path']).resolve() == source_path and cp['manifest_sha256'] == manifest_sha
                   for cp in row.get('checkpoints', [])):
                candidates.append((candidate, row))
        if len(candidates) != 1:
            raise ValueError('restore checkpoint must resolve to exactly one verified source rollout')
        source_record_path, source_rollout = candidates[0]
        source_manifest, source_state = load_checkpoint(source_path)
        restore_source = {'path': str(source_path), 'manifest_sha256': manifest_sha,
            'task_id': source_manifest['task_id'], 'run_id': source_manifest['run_id'],
            'step': source_manifest['step'], 'api_calls': source_manifest['agent']['api_calls'],
            'agent': source_manifest['agent'], 'repo': source_manifest['repo'],
            'files': source_manifest['files'], '_messages': source_state['messages'],
            'checkpoint': {'path': str(source_path), 'manifest_sha256': manifest_sha,
                           'step': source_manifest['step'], 'api_calls': source_manifest['agent']['api_calls'],
                           'task_id': source_manifest['task_id'], 'base_commit': source_manifest['repo']['base_commit']},
            'source_rollout': str(source_record_path)}
        restore_source['source_rollout_sha256'] = hashlib.sha256(source_record_path.read_bytes()).hexdigest()
    record = trajectory_record(summary, raw_path, regrade,
                               task=task, arm=arm, run_id=run_id,
                               restore_source=restore_source, source_rollout=source_rollout)
    record['elapsed_seconds'] = time.time() - started
    record['restored_from_checkpoint'] = restore_source['checkpoint'] if restore_source else None
    record['restore_source_rollout'] = restore_source['source_rollout'] if restore_source else None
    record['restore_source_rollout_sha256'] = restore_source['source_rollout_sha256'] if restore_source else None
    result_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint')
    parser.add_argument('--agent-config', type=Path)
    parser.add_argument('--task-id')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--export-record', type=Path)
    parser.add_argument('--generation-ledger', type=Path)
    parser.add_argument('--model', default='openai/base')
    parser.add_argument('--arm', default='base')
    parser.add_argument('--run-id', default='unified-000')
    parser.add_argument('--max-calls', type=int, default=20)
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--temperature', type=float, default=0.)
    parser.add_argument('--seed', type=int, default=20261028)
    parser.add_argument('--top-p', type=float, default=1.)
    parser.add_argument('--top-k', type=int, default=0)
    parser.add_argument('--checkpoint', type=Path, help='Use project-one Checkpoint Restore continuation instead of pristine root')
    parser.add_argument('--actor-wall-seconds', type=int, default=1500)
    parser.add_argument('--total-wall-seconds', type=int, default=1800)
    args = parser.parse_args()
    if args.agent_config:
        os.environ['TC_MINI_SWE_CONFIG'] = str(args.agent_config.resolve(strict=True))
    if args.export_record:
        if not args.generation_ledger:
            parser.error('--export-record requires --generation-ledger')
        print(export_with_ledger(args.export_record, args.generation_ledger))
        return
    if not all((args.endpoint, args.task_id, args.output)):
        parser.error('execution requires --endpoint, --task-id, --output')
    match = re.match(r'^instance_(.+?)-[0-9a-f]{40}(?:-|$)', args.task_id)
    task = {'task_id': args.task_id, 'repository': match[1] if match else None}
    result = run_one(endpoint=args.endpoint, task=task, output=args.output,
                     model=args.model, arm=args.arm, run_id=args.run_id,
                     max_calls=args.max_calls, max_new_tokens=args.max_new_tokens,
                     temperature=args.temperature, seed=args.seed, top_p=args.top_p, top_k=args.top_k, checkpoint_path=args.checkpoint,
                     actor_wall_seconds=args.actor_wall_seconds, total_wall_seconds=args.total_wall_seconds)
    print(json.dumps({k: result[k] for k in ('run_id', 'raw_trajectory', 'reward', 'patch_sha256', 'usage', 'rl_metadata')}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
