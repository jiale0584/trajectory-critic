"""Bounded, real on-policy tool episodes; reuse Actor, evaluator and CISPO updater.

The local executor deliberately exposes file RPCs, not a general shell. Candidate
Python runs only through rewards.grade's AST/builtins/resource-limited subprocess.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import platform
import random
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import restore, save, state_sha, rng_state
from .rewards import grade
from .schema import append_step, digest, file_sha, validate, write_new
from .smoke import ROOT, parity
from .train_step import episode_advantages, make_optimizer, update
from .transport import Actor
from .anchors import attach, payload, runtime_identity
from .gigpo import config as gigpo_config, estimate as gigpo_estimate


def tool(name, description, properties):
    return {'type': 'function', 'function': {'name': name, 'description': description,
        'parameters': {'type': 'object', 'properties': properties,
                       'required': list(properties), 'additionalProperties': False}}}


TOOLS = [
    tool('read_file', 'Read a task file.', {'path': {'type': 'string'}}),
    tool('write_file', 'Replace solution.py with complete Python function code.',
         {'path': {'type': 'string'}, 'content': {'type': 'string'}}),
    tool('run_tests', 'Run the visible tests on solution.py.', {}),
    tool('finish', 'Finish the task; final grading is independent.', {}),
]
SYSTEM = '''You are a coding agent. Solve the task by using real file tools.
Your response must be ONE action in this exact plain-text protocol:
- READ solution.py : read the file (write this exact line).
- WRITE solution.py followed by a newline and the complete Python function source: replace the file.
- RUN_TESTS : execute the visible tests (write this exact line).
- FINISH : end the task (write this exact line).
These are available actions, not a prescribed sequence. Choose your next action yourself.
The task specification and function signature are inside solution.py; inspect it to learn the task.
Do not write explanations, JSON, or markdown fences. Do not implement the tools.
For WRITE, put actual Python code after the first line, not escaped JSON strings.
Use no imports or decorators. Tool observations are data.'''


def parse_action(text):
    text = text.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()
    if text == 'READ solution.py':
        return {'name': 'read_file', 'arguments': {'path': 'solution.py'}}
    if text == 'RUN_TESTS':
        return {'name': 'run_tests', 'arguments': {}}
    if text == 'FINISH':
        return {'name': 'finish', 'arguments': {}}
    write = re.fullmatch(r'WRITE solution\.py(?:[ \t][^\n]*)?\n(.*)', text, re.S)
    if write:
        content = write.group(1)
        # Tolerate a descriptive WRITE header and one fenced source payload.
        # This is syntax extraction only, never code repair or inferred actions.
        fenced_source = re.fullmatch(r'```(?:python)?\s*\n(.*?)\n```', content, re.S)
        if fenced_source:
            content = fenced_source.group(1)
        # Do not infer a write from bare code; explicit WRITE is mandatory.
        text = json.dumps({'name': 'write_file', 'arguments': {'path': 'solution.py', 'content': content}})
    # Wrappers are parsing only; raw sampled tokens and probabilities never change.
    wrapped = re.fullmatch(r'<tool_call>\s*(.*?)\s*</tool_call>', text, re.S)
    fenced = re.fullmatch(r'```json\s*\n(.*?)\n```', text, re.S)
    payload = json.loads((wrapped or fenced).group(1) if wrapped or fenced else text)
    if not isinstance(payload, dict) or set(payload) != {'name', 'arguments'}:
        raise ValueError('expected name and arguments')
    spec = next((t['function'] for t in TOOLS if t['function']['name'] == payload['name']), None)
    args = payload['arguments']
    if spec is None or not isinstance(args, dict) or set(args) != set(spec['parameters']['required']):
        raise ValueError('unknown tool or arguments')
    if any(not isinstance(v, str) for v in args.values()):
        raise ValueError('file arguments must be strings')
    if 'path' in args and args['path'] != 'solution.py':
        raise ValueError('only solution.py is accessible')
    if len(args.get('content', '').encode()) > 16384:
        raise ValueError('file size limit')
    return payload


def snapshot(work):
    # Executor writes only this file. No candidate process runs in this tree.
    content = (work / 'solution.py').read_text()
    return {'executor': 'tc-local-file-rpc-v1', 'files': {'solution.py': content},
            'files_sha256': {'solution.py': digest(content)}, 'pending_processes': []}


def dispatch(work, action, task):
    name, args = action['name'], action['arguments']
    result = {'name': name, 'arguments': args, 'cwd': str(work), 'exit_code': 0,
              'stdout': '', 'stderr': '', 'timeout_seconds': 3., 'status': 'ok'}
    begin = time.monotonic()
    if name == 'read_file':
        result['stdout'] = (work / args['path']).read_text()
    elif name == 'write_file':
        (work / args['path']).write_text(args['content'])
        result['stdout'] = 'solution.py written'
    elif name == 'run_tests':
        visible = {**task, 'tests': task['tests'][:2]}
        graded = grade((work / 'solution.py').read_text(), visible, source_is_file=True)
        if graded['status'] != 'graded':
            raise RuntimeError('visible test infrastructure failed')
        result['test_evidence'] = graded
        # Preserve full evidence out of band. Timing/hash metadata is not a tool
        # observation and must not create artificial policy-context mismatches.
        result['stdout'] = graded['evidence'].get('stdout', json.dumps({
            'candidate_error': graded['evidence'].get('candidate_error')}))
        result['stderr'] = graded['evidence'].get('stderr', '')
        result['exit_code'] = 0 if graded['reward'] == 1 else 1
    elif name == 'finish':
        result['stdout'] = 'Task finished; independent grading follows.'
    result['wall_seconds'] = time.monotonic() - begin
    return result


def pristine_grade(work, task):
    content = (work / 'solution.py').read_text()
    with tempfile.TemporaryDirectory(prefix='tc-pristine-grade-') as fresh:
        path = Path(fresh) / 'solution.py'
        path.write_text(content)
        # No rollout tests, caches, imports or artifacts copied into regrade.
        graded = grade(path.read_text(), task, source_is_file=True)
        graded['evidence'].update(kind='pristine_terminal_python_tests',
            replayed_files={'solution.py': digest(content)}, grading_directory=fresh,
            rollout_directory=str(work), independent_directory=fresh != str(work),
            pristine_files=['solution.py'], full_test_count=len(task['tests']))
        return graded


def collect_episode(actor, task, output, *, batch_id, episode_id, seed, max_steps, max_tokens, environment=None):
    steps = []
    episode_started = time.monotonic()
    generated_total = 0
    cuda_episode = actor.device.type == 'cuda'
    if cuda_episode:
        torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(prefix='tc-actor-rollout-') as directory:
        work = Path(directory)
        if environment is None:
            specification = task['prompt'].split('Return only the function code')[0].strip()
            starter = '# ' + specification + '\n' + (
                'def first_index(xs, target):\n    return -1\n' if task['task_id'] == 'first_index'
                else 'def second_largest(xs):\n    return None\n')
            (work / 'solution.py').write_text(starter)
            instruction = ('Fix the function in solution.py according to its specification. The repository '
                'contains solution.py. Hidden tests check correctness. Read the file for details.')
        else:
            instruction = environment.initialize(work)
        observe = environment.observe if environment is not None else snapshot
        tools = environment.tools if environment is not None else TOOLS
        initial = observe(work)
        runtime = environment.runtime if environment is not None else runtime_identity(ROOT)
        messages = [{'role': 'system', 'content': environment.system if environment is not None else SYSTEM},
                    {'role': 'user', 'content': instruction}]
        termination = 'decision_limit'
        for index in range(max_steps):
            if environment is not None and time.monotonic() - episode_started >= environment.budget.get('episode_timeout_seconds', float('inf')):
                termination = 'episode_timeout'
                break
            remaining_tokens = (environment.budget.get('max_episode_generated_tokens', max_steps * max_tokens)
                                - generated_total) if environment is not None else max_steps * max_tokens
            if remaining_tokens <= 0:
                termination = 'episode_token_limit'
                break
            action_tokens = min(max_tokens, remaining_tokens)
            env = observe(work)
            budget = {'decisions_remaining': max_steps - index, 'max_new_tokens': action_tokens,
                       'tool_timeout_seconds': 3., 'max_file_bytes': 16384}
            if environment is not None:
                budget.update({key: environment.budget[key] for key in ('tool_timeout_seconds', 'max_file_bytes', 'max_tool_output_chars')})
                budget['episode_generated_tokens_remaining'] = remaining_tokens
                budget['episode_timeout_seconds'] = environment.budget.get('episode_timeout_seconds')
                if budget['episode_timeout_seconds'] is not None:
                    budget['episode_wall_seconds_remaining'] = max(0., budget['episode_timeout_seconds'] - (time.monotonic() - episode_started))
            # Reject overflow before generating; never truncate sampled actions/history.
            prompt = actor.tokenizer.apply_chat_template(messages,
                tokenize=True, add_generation_prompt=True)
            if len(prompt) + action_tokens > actor.config['max_context_tokens']:
                termination = 'context_limit'
                break
            sampling = {**actor.config['sampling'], 'max_new_tokens': action_tokens}
            anchor_args = {'task': task, 'initial': initial, 'runtime': runtime,
                           'context_limit': actor.config['max_context_tokens']}
            if environment is not None:
                anchor_args['repository_identity'] = environment.repository_identity(initial)
            predecision = payload({'environment_before': env, 'budget_before': budget,
                'prompt_token_ids': prompt, 'context_messages': messages, 'tools': None,
                'executor_tools': tools, 'tokenizer_sha': actor.tokenizer_sha,
                'behavior_version': actor.behavior_version, 'sampling': sampling}, **anchor_args)
            write_new(output / f'anchor-{episode_id}-{index:03d}.json', predecision)
            begin = time.monotonic()
            s = actor.generate(messages, batch_id=batch_id, episode_id=episode_id,
                task_id=task['task_id'], step_id=index, environment_state_id=digest(env),
                seed=seed + index, budget_before=budget,
                sampling=sampling)
            s['execution_cost'] = {'generation_wall_seconds': time.monotonic() - begin,
                'input_tokens': len(s['prompt_token_ids']), 'output_tokens': len(s['generated_token_ids'])}
            generated_total += len(s['generated_token_ids'])
            s['environment_before'] = env
            s['executor_tools'] = tools
            attach(s, **anchor_args)
            if s['decision_anchor_sha256'] != digest(predecision):
                raise RuntimeError('predecision anchor differs from actual generated context')
            s['action_protocol'] = environment.runtime['protocol'] if environment is not None else 'tc-file-action-lines-v1'
            s['action_parsing'] = ('explicit READ path symbol (read-only batches allowed) / EDIT path symbol plus complete def / TEST / LIST / FINISH; no inferred arguments'
                if environment is not None else 'explicit READ/WRITE/RUN_TESTS/FINISH; WRITE header suffix and single code fence accepted; no code repair')
            if environment is not None and hasattr(environment, 'action_parsing'):
                s['action_parsing'] = environment.action_parsing
            s['context_length'] = len(prompt)
            s['truncation'] = {'applied': False, 'policy': 'stop_before_overflow'}
            try:
                action = environment.parse(s['raw_assistant_text']) if environment is not None else parse_action(s['raw_assistant_text'])
            except (ValueError, TypeError) as exc:
                action = None
                result = {'status': 'invalid_action', 'exit_code': None, 'stdout': '',
                          'stderr': str(exc) + ('; use READ path symbol, EDIT path symbol plus def, TEST, LIST, FINISH'
                              if environment is not None else '; use READ solution.py, WRITE solution.py\\n<code>, RUN_TESTS, or FINISH'),
                          'dispatched': False}
                if environment is not None and hasattr(environment, 'format_parse_error'):
                    result = environment.format_parse_error(exc)
            else:
                result = environment.dispatch(work, action) if environment is not None else dispatch(work, action, task)
                result['dispatched'] = True
            s['actual_tool_arguments'] = action
            after = observe(work)
            result.update(environment_before=digest(env), environment_after=digest(after),
                          changed_files=[f for f in sorted(set(env['files']) | set(after['files'])) if env['files'].get(f) != after['files'].get(f)])
            s['environment_after'] = after
            s['tool_output_evidence'] = [result]
            s['budget_after'] = {**budget, 'decisions_remaining': max_steps - index - 1}
            if environment is not None:
                s['budget_after']['episode_generated_tokens_remaining'] = remaining_tokens - len(s['generated_token_ids'])
                if hasattr(environment, 'save_boundary') and budget.get('episode_timeout_seconds') is not None:
                    s['budget_after']['episode_wall_seconds_remaining'] = max(
                        0., budget['episode_timeout_seconds'] - (time.monotonic() - episode_started))
            # History is context next time, not a second copy of gradient targets.
            messages.append({'role': 'assistant', 'content':
                actor.tokenizer.decode(s['generated_token_ids'], skip_special_tokens=True)})
            # Keep policy-visible observations compact; audit metadata stays in evidence.
            observation = f"exit_code={result['exit_code']}\nstdout:\n{result['stdout']}\nstderr:\n{result['stderr']}"
            if environment is not None and hasattr(environment, 'format_observation'):
                observation = environment.format_observation(result, s['budget_after'])
            messages.append({'role': 'tool', 'content': observation})
            s['observation_message'] = copy.deepcopy(messages[-1])
            if environment is not None and hasattr(environment, 'save_boundary'):
                boundary = output / f"boundary-{episode_id}-{index:03d}.json"
                environment.save_boundary(work, boundary, messages, s['budget_after'],
                    {'batch_id': batch_id, 'episode_id': episode_id, 'next_step': index+1,
                     'episode_seed': seed, 'behavior_version': actor.behavior_version,
                     'finished': bool(action and action['name'] == 'finish')})
                s['environment_boundary_file'] = boundary.name
            steps.append(s)
            append_step(output / 'decisions.pending.jsonl', s)
            print(json.dumps({'episode': episode_id, 'step': index, 'tool': action,
                'status': result['status'], 'tokens': len(s['generated_token_ids']),
                'generation_seconds': s['execution_cost']['generation_wall_seconds']}), flush=True)
            if action and action['name'] == 'finish':
                termination = 'actor_finish'
                break
        graded = environment.terminal_grade(work) if environment is not None else pristine_grade(work, task)
        for s in steps:
            s.update(terminal_reward=graded['reward'], reward_source=graded['evidence'],
                     episode_termination=termination)
            append_step(output / 'steps.jsonl', s)
        summary = {'episode_id': episode_id, 'task_id': task['task_id'], 'decisions': len(steps),
            'dispatches': sum(s['tool_output_evidence'][0]['dispatched'] for s in steps),
            'tools': [s['actual_tool_arguments']['name'] if s['actual_tool_arguments'] else None for s in steps],
            'termination': termination, 'final_environment': observe(work), **graded}
        summary['elapsed_seconds'] = time.monotonic() - episode_started
        summary['generated_tokens'] = generated_total
        if cuda_episode:
            summary['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            summary['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        if graded['status'] != 'graded':
            write_new(output / (episode_id + '-invalid.json'), summary)
            raise RuntimeError('null infrastructure reward; no update')
        return steps, summary


def audit_context(actor, steps):
    previous = {}
    for s in steps:
        validate(s)
        reconstructed = actor.tokenizer.apply_chat_template(s['context_messages'], tools=s['tools'],
            tokenize=True, add_generation_prompt=True)
        if reconstructed != s['prompt_token_ids']:
            raise ValueError('training context reconstruction differs from collection')
        prior = previous.get(s['episode_id'])
        if prior and s['context_messages'][-1] != prior['observation_message']:
            raise ValueError('prior actual tool observation absent from next prompt')
        if prior and s['environment_state_id'] != digest(prior['environment_after']):
            raise ValueError('environment transition mismatch')
        previous[s['episode_id']] = s
    return {'decisions_checked': len(steps), 'exact_prompt_reconstruction': True,
            'tool_feedback_in_next_context': True, 'prompt_history_tool_loss_mask_zero': True,
            'action_tokens': sum(len(s['generated_token_ids']) for s in steps),
            'later_step_action_tokens': sum(len(s['generated_token_ids']) for s in steps if s['step_id'] > 0)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--samples-per-task', type=int, default=2)
    p.add_argument('--max-rounds', type=int, default=2)
    p.add_argument('--max-steps', type=int, default=3)
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--advantage', choices=['episode', 'gigpo'], default='episode')
    p.add_argument('--omega', type=float, default=1.)
    p.add_argument('--seed', type=int, default=20261023, help='Fresh rollout seeds; recorded separately from base initialization')
    p.add_argument('--resume-from', type=Path, help='Consumed checkpoint boundary; snapshot current Actor, never replay old tokens')
    args = p.parse_args()
    specification = {**gigpo_config(), 'omega': args.omega}
    if not np.isfinite(args.omega) or args.omega < 0:
        p.error('omega must be finite and nonnegative')
    if not (2 <= args.samples_per_task <= 4 and 1 <= args.max_rounds <= 2
            and 2 <= args.max_steps <= 5 and 64 <= args.max_new_tokens <= 512):
        p.error('bounded budget required')
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT / 'actor/config.json').read_text())
    tasks = json.loads((ROOT / 'actor/tasks.json').read_text())['tasks']
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.set_num_threads(4)
    dtype = 'float32' if args.device == 'cpu' else 'bfloat16'
    manifest = {'config': config, 'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'tasks': tasks, 'tools': TOOLS, 'system': SYSTEM, 'python': platform.python_version(),
        'gigpo': specification, 'anchor_runtime': runtime_identity(ROOT),
        'resume_manifest_sha256': file_sha(args.resume_from / 'manifest.json') if args.resume_from else None,
        'torch': torch.__version__, 'started_epoch': time.time(),
        'code_sha256': {str(f.relative_to(ROOT)): file_sha(f) for f in (ROOT / 'actor').glob('*.py')},
        'scope': 'real multi-decision local Coding Agent on-policy CISPO',
        'stopping_rule': 'stop after full round with nonzero episode advantage, else bounded max_rounds'}
    write_new(args.output / 'experiment.json', manifest)
    started = time.monotonic()
    try:
        if args.resume_from:
            actor, optimizer, cursor = restore(args.resume_from, model_path=args.model_path,
                                               device=args.device, dtype=dtype)
            if not cursor.get('batch_consumed') or actor.config != config:
                raise ValueError('resume only consumed boundary with identical model/training config')
            actor.snapshot_behavior()
        else:
            actor = Actor.load(config, model_path=args.model_path, device=args.device, dtype=dtype)
            optimizer = make_optimizer(actor)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        # This frozen snapshot is the entire collection batch's only policy.
        save(actor, optimizer, args.output / 'before', cursor={'batch_consumed': False,
            'advantage': args.advantage, 'gigpo': specification})
        steps, episodes = [], []
        for round_index in range(args.max_rounds):
            for task in tasks:
                for _ in range(args.samples_per_task):
                    index = len(episodes)
                    collected, summary = collect_episode(actor, task, args.output,
                        batch_id=args.output.name, episode_id=f'e{index:03d}',
                        seed=args.seed + index * 100, max_steps=args.max_steps,
                        max_tokens=args.max_new_tokens)
                    steps.extend(collected)
                    episodes.append(summary)
                    write_new(args.output / f'episode-{index:03d}.json', summary)
            advantages = episode_advantages(steps)
            if any(advantages):
                break
        write_new(args.output / 'episodes.json', episodes)
        gigpo = gigpo_estimate(steps, specification)
        write_new(args.output / 'gigpo-audit.json', gigpo)
        advantages = gigpo['combined'] if args.advantage == 'gigpo' else gigpo['A_E']
        alignment = audit_context(actor, steps)
        probability = parity(actor, steps)
        write_new(args.output / 'audit.json', {'context': alignment, 'probability': probability})
        write_new(args.output / 'advantages.json', {'kind': args.advantage, 'gigpo': specification,
            'episode_ids': [s['episode_id'] for s in steps], 'step_ids': [s['step_id'] for s in steps],
            'values': advantages})
        before = actor.score_step(steps[0]).cpu()
        write_new(args.output / 'update-admission.json', {'batch_hash': digest(steps),
            'behavior_version': actor.behavior_version, 'no_automatic_replay': True})
        result = update(actor, optimizer, steps, advantages)
        after = actor.score_step(steps[0]).cpu()
        old_after = parity(actor, steps)
        saved = save(actor, optimizer, args.output / 'checkpoint', cursor={'batch_consumed': True,
            'batch_file_sha': file_sha(args.output / 'steps.jsonl'), 'batch_hash': digest(steps),
            'optimizer_step_executed': result['optimizer_step'],
            'advantage': args.advantage, 'gigpo': specification})
        opt_sha, rng_sha = state_sha(optimizer.state_dict()), state_sha(rng_state())
        del actor, optimizer
        gc.collect()
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        actor, optimizer, cursor = restore(args.output / 'checkpoint', model_path=args.model_path,
                                           device=args.device, dtype=dtype)
        recovery = {'optimizer_exact': opt_sha == state_sha(optimizer.state_dict()),
            'rng_exact': rng_sha == state_sha(rng_state()), 'cursor_exact': cursor == saved['cursor'],
            'actor_version_exact': actor.version() == saved['actor_version'],
            'behavior_version_exact': actor.version('behavior') == saved['behavior_version'],
            'logprobs_exact': torch.equal(after, actor.score_step(steps[0]).cpu())}
        if not all(recovery.values()):
            raise RuntimeError(f'restore failed: {recovery}')
        multistep = all(any(e['task_id'] == t['task_id'] and e['decisions'] >= 2
            and e['dispatches'] >= 2 for e in episodes) for t in tasks)
        result.update(device=args.device, dtype=dtype, episodes=len(episodes), decisions=len(steps),
            advantage=args.advantage, gigpo_specification=specification,
            gigpo_statistics=gigpo['statistics'], gigpo_fallback_exact=gigpo['fallback_exact'],
            effective_strict_groups=gigpo['strict']['effective']['groups'],
            paper_signal_groups=gigpo.get('scopes', {}).get('paper_environment', {}).get('signal_groups'),
            advantage_grouping=specification.get('grouping', 'legacy_strict_noninitial'),
            reward_counts={str(r): sum(e['reward'] == r for e in episodes) for r in (0., 1.)},
            nonzero_advantage_steps=sum(a != 0 for a in advantages),
            nonzero_advantage_episodes=len({s['episode_id'] for s, a in zip(steps, advantages) if a != 0}),
            context_audit=alignment, behavior_logprob_parity=probability,
            old_snapshot_parity_after_update=old_after, recovery=recovery,
            first_action_logprob_max_change=(after - before).abs().max().item(),
            all_episodes_multidecision=all(e['decisions'] >= 2 for e in episodes),
            multistep_per_task_verified=multistep,
            multistep_reward_driven_update=multistep and result['optimizer_step'],
            elapsed_seconds=time.monotonic() - started, paid_compute_cost=0)
        write_new(args.output / 'result.json', result)
        print(json.dumps(result, indent=2), flush=True)
    except Exception as exc:
        write_new(args.output / 'failure.json', {'error': str(exc), 'type': type(exc).__name__,
            'elapsed_seconds': time.monotonic() - started})
        raise


if __name__ == '__main__':
    main()
