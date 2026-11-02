"""Native Alibaba rollouts and exact-token export for RL004 (no new agent)."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tarfile
import time
import traceback

from actor.schema import SCHEMA, behavior_hash, digest, validate
from actor.sampling_policy import SEMANTICS, token_id
from training.agentic_rl import RUN, OUT, CACHE, load, configure_shared, event
from training.verified_calibration import sha, write_new


def repository_projection(checkpoint):
    manifest = load(checkpoint / 'manifest.json')
    # Verify payloads before projecting. Tar headers/mtime are not file content.
    for name, expected in manifest['files'].items():
        assert sha(checkpoint / name) == expected
    untracked = []
    with tarfile.open(checkpoint / 'untracked.tar.gz') as archive:
        for member in archive:
            if member.isfile():
                untracked.append((member.name, member.mode,
                    hashlib.sha256(archive.extractfile(member).read()).hexdigest()))
            elif member.issym():
                untracked.append((member.name, member.mode, 'symlink:' + member.linkname))
            elif not member.isdir():
                raise ValueError('Unsupported untracked checkpoint member type')
    payload = dict(task_id=manifest['task_id'], base=manifest['repo']['base_commit'],
                   staged=manifest['files']['staged.patch'], unstaged=manifest['files']['unstaged.patch'],
                   status=manifest['files']['git_status.txt'], untracked=sorted(untracked))
    return digest(payload), payload


def worker(entry, endpoint, identity):
    configure_shared()
    from minisweagent.agents.default import DefaultAgent
    from training import verified_swebench as native
    from training.aliyun_verified_backend import AliyunBash, independent_verify
    directory = RUN / 'rollouts' / entry['run_id']
    if (directory / 'result.json').exists():
        return load(directory / 'result.json')
    if directory.exists():
        # An admitted generation is never silently repeated after interruption.
        result = dict(entry=entry, policy=identity, reward=None, status='interrupted_unscored_not_repeated')
        source = directory/'sandbox/sandbox-source.json'
        if source.exists():
            import os
            import httpx
            provenance = load(source)
            assert provenance['run_id'] == entry['run_id']
            with httpx.Client(base_url=os.environ['E2B_API_URL'], headers={'X-API-Key':os.environ['E2B_API_KEY']},
                              timeout=60, trust_env=False) as client:
                response = client.delete('/sandboxes/'+provenance['sandbox_id'])
                assert response.status_code in (200, 204, 404)
                write_new(directory/'interrupted-sandbox-cleanup.json', dict(epoch=time.time(),status=response.status_code))
        write_new(directory/'result.json',result)
        return result
    directory.mkdir(parents=True)
    write_new(directory / 'admission.json', dict(entry=entry, policy=identity,
        protocol_sha256=sha(OUT / 'protocol.json'), epoch=time.time()))
    env = None
    began = time.time()
    try:
        task = next(t for t in load(RUN / 'frozen-agent-data.json') if t['instance_id'] == entry['instance_id'])
        admission = CACHE / 'admission' / task['instance_id'] / 'result.json'
        assert load(admission)['passed']
        config, _ = native.native_config()
        env = AliyunBash(task, entry['run_id'], directory / 'sandbox')
        from training.unified_rollout import execution_environment, check_execution_budget
        env = execution_environment(env, task, directory)
        model = native.make_model(config['model'], directory, endpoint, entry['root_seed'],
                                  policy_model=identity['served_name'], top_logprobs=0)

        class CheckpointAgent(DefaultAgent):
            def query(self):
                check_execution_budget(env)
                state = self.serialize()
                state['info']['tc_budget'] = dict(model_calls_used=self.n_calls, tool_calls_used=env.calls,
                    model_calls_max=60, tool_calls_max=60, context_tokens_max=65536,
                    generation_tokens_max=4096, wall_seconds_limit=3600,
                    elapsed_wall_seconds=int(time.time()-self._start_time))
                state['info']['tc_sampling'] = dict(root_seed=entry['root_seed'], next_turn=model.turn,
                                                   policy_identity=identity)
                checkpoint = env.snapshot(state, self.n_calls, f'query-{model.turn:03d}')
                with (directory / 'decision-checkpoints.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(turn=model.turn, path=str(checkpoint), budget=state['info']['tc_budget']))+'\n')
                return super().query()

        agent = CheckpointAgent(model, env, output_path=directory / 'trajectory.json', **config['agent'])
        error = None
        try:
            info = agent.run(task['problem_statement'])
        except Exception as exc:
            info = dict(exit_status=type(exc).__name__, error=str(exc))
            error = exc
            (directory / 'actor-exception.txt').write_text(traceback.format_exc())
        agent.save(directory / 'trajectory.json')
        env.snapshot(agent.serialize(), agent.n_calls, 'terminal')
        patch = env.export_patch()
        (directory / 'terminal.patch').write_text(patch)
        env.cleanup()
        if error is not None and not str(error).startswith('ContextExhausted:'):
            raise RuntimeError('Actor infrastructure error: ' + type(error).__name__)
        full = next(t for t in load(RUN / 'frozen-evaluation-data.json') if t['instance_id'] == task['instance_id'])
        evaluation = independent_verify(full, patch, directory / 'verifier')
        result = dict(entry=entry, policy=identity, reward=evaluation['reward'], evaluation=evaluation,
            status='scored' if evaluation['valid'] else 'verifier_infrastructure_failure',
            model_calls=agent.n_calls, tool_calls=env.calls, seconds=time.time()-began,
            terminal_patch_sha256=sha(directory / 'terminal.patch'), exit=info)
    except Exception as exc:
        (directory / 'infrastructure-exception.txt').write_text(traceback.format_exc())
        result = dict(entry=entry, policy=identity, reward=None, status='infrastructure_failure',
                      error_type=type(exc).__name__, seconds=time.time()-began)
    finally:
        if env is not None and env.env is not None:
            env.cleanup()
    write_new(directory / 'result.json', result)
    event('rollout_finished', run_id=entry['run_id'], policy=identity['actor_version'],
          reward=result['reward'], status=result['status'])
    return result


def collect(entries, endpoint, identity):
    from training import verified_swebench as native
    native.RUN, native.OUT = RUN, OUT
    native.event = event
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(lambda entry: worker(entry, endpoint, identity), entries))


def export_steps(entries, identity):
    steps, excluded = [], []
    for entry in entries:
        directory = RUN / 'rollouts' / entry['run_id']
        result = load(directory / 'result.json')
        if result['reward'] is None:
            excluded.append(dict(run_id=entry['run_id'], reason=result['status']))
            continue
        generations = [json.loads(line) for line in (directory / 'generations.jsonl').read_text().splitlines()]
        checkpoints = [json.loads(line) for line in (directory / 'decision-checkpoints.jsonl').read_text().splitlines()]
        episode = []
        try:
            for index, generation in enumerate(generations):
                assert generation['http_status'] == 200
                assert generation['request']['model'] == identity['served_name']
                content = generation['response']['choices'][0]['logprobs']['content']
                assert identity['logprobs_mode'] == 'processed_logprobs'
                tokens = [token_id(item['token']) for item in content]
                old = [item['logprob'] for item in content]
                prompt = generation['prompt_token_ids']
                assert prompt and len(prompt) == generation['prompt_tokens_preflight']
                assert len(tokens) == generation['response']['usage']['completion_tokens']
                boundary = checkpoints[index]
                assert boundary['turn'] == index
                cp = Path(boundary['path'])
                environment_id, projection = repository_projection(cp)
                messages = generation['request']['messages']
                visible = dict(environment=environment_id, messages=messages, prompt=prompt,
                    policy=identity['actor_version'], budget=boundary['budget'])
                sampling = dict(temperature=.7, top_p=.8, top_k=20, max_new_tokens=4096)
                s = dict(schema=SCHEMA, origin='actor_sampled', batch_id=entry['batch_id'],
                    episode_id=entry['run_id'], task_id=entry['instance_id'], task_group_id=entry['instance_id'],
                    step_id=index, actor_version=identity['actor_version'], behavior_version=identity['actor_version'],
                    model_id=identity['model_id'], model_revision=identity['revision'],
                    base_weight_sha256=identity['base_weight_sha256'], lora_sha256=identity['adapter_sha256'],
                    tokenizer_sha=identity['tokenizer_sha'], context_messages=messages, tools=None,
                    context_hash=digest(dict(messages=messages, tools=None, prompt_token_ids=prompt)),
                    environment_state_id=environment_id, budget_before=boundary['budget'],
                    strict_state_anchor=digest(dict(environment=environment_id, prompt_ids=prompt,
                        policy=identity['actor_version'], budget=boundary['budget'])),
                    prompt_token_ids=prompt, generated_token_ids=tokens, input_ids=prompt+tokens,
                    attention_mask=[1]*(len(prompt)+len(tokens)), generated_token_mask=[0]*len(prompt)+[1]*len(tokens),
                    action_token_span=[len(prompt), len(prompt)+len(tokens)], behavior_token_logprobs=old,
                    behavior_logprob_source='actual_vllm_processed_logprobs_after_temperature_top_k_top_p',
                    logprob_semantics=SEMANTICS, sampling=sampling,
                    seed=generation['request']['seed'], terminal_reward=result['reward'],
                    reward_source=dict(path=str(directory / 'result.json'), sha256=sha(directory / 'result.json')),
                    environment_only_sha256=environment_id, repository_projection=projection,
                    visible_state_sha256=digest(visible), certified_full_state_equivalence=False,
                    checkpoint=str(cp), generation_response_id=generation['response']['id'])
                s['behavior_record_hash'] = behavior_hash(s)
                validate(s)
                episode.append(s)
            steps.extend(episode)
        except (ValueError, KeyError, AssertionError, IndexError) as exc:
            # Reward remains valid; incomplete token evidence excludes the WHOLE
            # episode from gradients rather than changing its reward or history.
            excluded.append(dict(run_id=entry['run_id'], reason=str(exc), valid_reward_preserved=True))
    return steps, excluded


def advantages(steps, arm):
    from actor.train_step import episode_advantages
    from actor.gigpo_scopes import group_scope, statistics
    ae = episode_advantages(steps)
    initial = {s['episode_id']: s['environment_only_sha256'] for s in steps if s['step_id'] == 0}
    flags = [s['environment_only_sha256'] == initial[s['episode_id']] for s in steps]
    indices = list(range(len(steps)))
    environment = group_scope(steps, indices, 'environment_only_sha256', flags)
    visible = group_scope(steps, indices, 'visible_state_sha256', flags)
    local = environment['A_S']
    combined = [a+b for a, b in zip(ae, local)] if arm == 'B' else ae
    return combined, dict(A_E=ae, A_S=local, combined=combined,
        repository_projection=environment, visible_context_and_budget_equivalent=visible,
        certified_full_state=dict(groups=0, reason='Repository checkpoint does not certify OS/process/external state'),
        statistics=dict(A_E=statistics(steps, ae), A_S=statistics(steps, local), combined=statistics(steps, combined)))
