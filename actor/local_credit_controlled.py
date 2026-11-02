"""Actual 7B continuation of frozen same-state historical-action interventions.

Keeps the existing repository tool protocol and grading. Never optimizes Actor or
admits injected historical actions to on-policy training.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import tempfile
import time
import traceback

from .anchors import payload
from .checkpoint import restore, state_sha
from .repo_environment import RepositoryEnvironment, safe_path, snapshot
from .schema import digest, file_sha, write_new


def restore_tree(work, state, blobs):
    for relative, entry in state['files'].items():
        target = safe_path(work, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if entry['type'] == 'file':
            raw = (blobs / entry['sha256']).read_bytes()
            import hashlib
            assert hashlib.sha256(raw).hexdigest() == entry['sha256']
            target.write_bytes(raw)
            target.chmod(entry['mode'])
        else:
            raise ValueError('controlled v1 requires regular-file snapshot, no implicit symlink restoration')
    assert snapshot(work) == state, 'restored repository differs'


def execute(env, work, text):
    try:
        action = env.parse(text)
    except (ValueError, TypeError) as exc:
        return None, {'status': 'invalid_action', 'exit_code': None, 'stdout': '',
                      'stderr': str(exc) + '; use READ path symbol, EDIT path symbol plus def, TEST, LIST, FINISH',
                      'dispatched': False}
    result = env.dispatch(work, action)
    result['dispatched'] = True
    return action, result


def branch(actor, frozen, state, candidate, seed, inputs, out):
    out.mkdir(exist_ok=False)
    task = next(t for t in frozen['tasks'] if t['task_id'] == state['task_id'])
    env = RepositoryEnvironment(task, out, frozen['frozen_tasks'][task['task_id']])
    anchor = state['anchor']
    assert digest(env.runtime) == digest(anchor['environment']['runtime']), 'runtime differs from source state'
    messages = copy.deepcopy(anchor['visible']['messages'])
    original_budget = copy.deepcopy(anchor['budget'])
    remaining_decisions = original_budget['decisions_remaining']
    remaining_tokens = original_budget['episode_generated_tokens_remaining']
    wall = original_budget['episode_wall_seconds_remaining']
    steps, finished = [], False
    with tempfile.TemporaryDirectory(prefix='tc-controlled-') as directory:
        work = Path(directory)
        restore_tree(work, anchor['environment']['worktree'], inputs / 'blobs')
        check = payload({'environment_before': env.observe(work), 'budget_before': original_budget,
            'prompt_token_ids': anchor['visible']['prompt_token_ids'], 'context_messages': messages,
            'tools': anchor['visible']['tools'], 'executor_tools': env.tools,
            'tokenizer_sha': actor.tokenizer_sha, 'behavior_version': actor.behavior_version,
            'sampling': anchor['sampling']}, task=task, initial=anchor['environment']['worktree'],
            runtime=env.runtime, context_limit=actor.config['max_context_tokens'],
            repository_identity=anchor['environment']['repository'])
        assert check == anchor and digest(check) == state['anchor_sha256'], 'branch initial state differs'
        # payload.visible.messages shares the caller list. Freeze identity BEFORE
        # appending suffix messages; never recompute an "initial" hash afterward.
        initial_anchor_sha256 = digest(check)
        assert actor.behavior_version == anchor['behavior_version']
        assert actor.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True) == anchor['visible']['prompt_token_ids']
        write_new(out / 'initial-anchor.json', check)
        start = time.monotonic()
        termination = 'decision_limit'
        for index in range(remaining_decisions):
            left_wall = wall - (time.monotonic() - start)
            if left_wall <= 0:
                termination = 'episode_timeout'
                break
            max_tokens = min(original_budget['max_new_tokens'], remaining_tokens)
            if max_tokens <= 0:
                termination = 'generated_token_limit'
                break
            prompt = actor.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            if len(prompt) + max_tokens > actor.config['max_context_tokens']:
                termination = 'context_limit'
                break
            budget = {k: original_budget[k] for k in ('max_new_tokens', 'tool_timeout_seconds',
                'max_file_bytes', 'max_tool_output_chars', 'episode_timeout_seconds')}
            budget.update(decisions_remaining=remaining_decisions-index,
                episode_generated_tokens_remaining=remaining_tokens,
                episode_wall_seconds_remaining=wall if index == 0 else left_wall)
            before = env.observe(work)
            if index == 0:
                ids = candidate['token_ids']
                assert len(ids) <= max_tokens
                text = candidate['raw_text']
                record = {'origin': ('source_declared_action_intervention_not_on_policy' if state.get('research_split')
                                     else 'historical_action_intervention_not_on_policy'), 'raw_assistant_text': text,
                    'generated_token_ids': ids, 'budget_before': budget,
                    'source_locator': candidate['source_locator'], 'task_id': task['task_id']}
            else:
                record = actor.generate(messages, batch_id=out.parent.name, episode_id=out.name,
                    task_id=task['task_id'], step_id=index, environment_state_id=digest(before),
                    seed=seed + index, budget_before=budget,
                    sampling={**actor.config['sampling'], 'max_new_tokens': max_tokens})
                ids, text = record['generated_token_ids'], record['raw_assistant_text']
            action, result = execute(env, work, text)
            if index == 0:
                assert action == candidate['action'], 'historical action dispatch differs'
            remaining_tokens -= len(ids)
            after = env.observe(work)
            record.update(actual_tool_arguments=action, environment_before=before, environment_after=after,
                tool_output_evidence=[result], context_messages=copy.deepcopy(messages),
                state_id=state['id'], repeat_seed=seed, intervention_index=index == 0)
            messages.append({'role': 'assistant', 'content': actor.tokenizer.decode(ids, skip_special_tokens=True)})
            messages.append({'role': 'tool', 'content': f"exit_code={result['exit_code']}\nstdout:\n{result['stdout']}\nstderr:\n{result['stderr']}"})
            with (out / 'continuation.jsonl').open('a') as f:
                f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                f.flush()
                os.fsync(f.fileno())
            steps.append(record)
            if action and action['name'] == 'finish':
                termination, finished = 'actor_finish', True
                break
        graded = env.terminal_grade(work)
        repair_validation = None
        if state.get('research_split'):
            # Regrade saved trees AFTER the suffix. Private validation is never
            # shown to Actor and cannot consume/alter its continuation budget.
            repair_validation = {}
            for label, tree in [('pre', anchor['environment']['worktree']),
                                ('injected', steps[0]['environment_after'])]:
                with tempfile.TemporaryDirectory(prefix='tc-control-repair-check-') as d:
                    target = Path(d)
                    restore_tree(target, tree, env.blobs)
                    repair_validation[label] = env.terminal_grade(target)
            assert repair_validation['pre']['reward'] == 0., 'required unrepaired source state is not unrepaired'
        summary = {'state_id': state['id'], 'task_id': task['task_id'], 'seed': seed,
            'action_sha256': candidate['action_sha256'], 'initial_anchor_sha256': initial_anchor_sha256,
            'actor_version': actor.version(), 'decisions': len(steps), 'termination': termination,
            'generated_tokens_including_intervention': sum(len(s['generated_token_ids']) for s in steps),
            'elapsed_seconds': time.monotonic()-start, 'actor_finished': finished, **graded}
        if repair_validation is not None:
            summary.update(research_split=state['research_split'], repair_validation=repair_validation,
                candidate_source=candidate['source_locator'],
                intervention_status=steps[0]['tool_output_evidence'][0]['status'],
                intervention_changed_files=steps[0]['environment_before'] != steps[0]['environment_after'])
        write_new(out / 'result.json', summary)
        assert graded['reward'] is not None, 'null reward; retain failed branch, do not replace'
        return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--freeze', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    controls = json.loads((args.inputs / 'controls.json').read_text())
    frozen = json.loads(args.freeze.read_text())
    actor, optimizer, _ = restore(args.checkpoint, model_path=args.model_path)
    actor.snapshot_behavior()
    assert actor.version() == controls['actor_version']
    tokenized = copy.deepcopy(controls)
    for state in tokenized['states']:
        for candidate in state['candidates']:
            if candidate['token_ids'] is None:
                candidate['token_ids'] = actor.tokenizer.encode(candidate['raw_text'], add_special_tokens=False) + [actor.tokenizer.eos_token_id]
            assert len(candidate['token_ids']) <= state['anchor']['budget']['max_new_tokens']
    controls = tokenized
    write_new(args.output / 'runtime-controls.json', controls)
    before = (actor.version(), state_sha(optimizer.state_dict()))
    write_new(args.output / 'experiment.json', {'controls_sha256': file_sha(args.inputs / 'controls.json'),
        'freeze_sha256': file_sha(args.freeze), 'checkpoint_manifest_sha256': file_sha(args.checkpoint / 'manifest.json'),
        'actor_version': before[0], 'code_sha256': file_sha(Path(__file__)), 'optimizer_steps': 0,
        'budget_rule': controls['budget_rule'], 'started_epoch': time.time()})
    results = []
    try:
        for state in controls['states']:
            for seed in controls['continuation_seeds']:
                for a, candidate in enumerate(state['candidates']):
                    name = f"{state['id']}-r{seed}-a{a}"
                    result = branch(actor, frozen, state, candidate, seed, args.inputs, args.output / name)
                    results.append(result)
                    print(json.dumps({k: result[k] for k in ('state_id', 'seed', 'action_sha256', 'reward', 'decisions')}), flush=True)
        assert (actor.version(), state_sha(optimizer.state_dict())) == before
        write_new(args.output / 'results.json', {'completed': True, 'continuations': len(results),
            'optimizer_steps': 0, 'actor_optimizer_unchanged': True, 'results': results})
    except BaseException:
        write_new(args.output / 'failure.json', {'completed': False, 'finished_continuations': len(results),
            'traceback': traceback.format_exc(), 'results': results})
        raise


if __name__ == '__main__':
    main()
