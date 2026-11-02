"""Causal repair-centred corpus for round two; never modifies the frozen runs.

Only saved Actor messages enter prompts. Checkpoint/grade evidence is used for
selection and annotation, never serialized into the model input.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import re
import shlex

from training.recovery_sft import ROOT, OUT as OLD, RECOVERY, REVISION, TOOLS, clean, read, sha, write
from training.recovery_sft_recipe import tracked_state
from training.recovery_sft_protocol_diagnostic import align_prompt, parse_required_call

RUN_ID = '005'
TOTAL = 4096
OUT = ROOT / f'runs/failure-aware-sft-v2-{RUN_ID}'
REPORT = ROOT / f'reports/failure-aware-sft-v2-{RUN_ID}'
PREFILL = '<tool_call>\n{"name": "bash", "arguments": '
SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
CORE = {'repo_edit', 'post_edit_validation', 'submit', 'repo_test_edit', 'verification_script'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def groups(messages):
    """Keep assistant actions and their observations atomic when dropping history."""
    fixed, turns = [], []
    for i, m in enumerate(messages):
        if m['role'] == 'assistant':
            turns.append([])
        if not turns:
            fixed.append((i, m))
        else:
            turns[-1].append((i, m))
    return fixed, turns


def clip_observation(message, tokenizer, limit):
    m = copy.deepcopy(message)
    if m['role'] != 'tool':
        return m
    ids = tokenizer.encode(m['content'], add_special_tokens=False)
    if len(ids) <= limit:
        return m
    # Preserve diagnostics, not just a return code plus a blind 48/80 split.
    lines = m['content'].splitlines(keepends=True)
    diagnostic = ''.join(line for line in lines if re.search(
        r'Traceback|Error|error|FAILED|Assertion|Syntax|target.*not found|exit|returncode', line))
    middle = tokenizer.encode(diagnostic, add_special_tokens=False)[:limit // 3]
    head = limit // 3
    tail = limit - head - len(middle)
    m['content'] = (tokenizer.decode(ids[:head]) + '\n[observation excerpt; middle omitted]\n'
                    + tokenizer.decode(middle) + '\n' + tokenizer.decode(ids[-tail:]))
    return m


def encode_action(messages, call, tokenizer, max_length=8192):
    """No target truncation; task plus the most recent causally available turns.

    The target is exactly the remainder after the deployed mandatory prefix.
    Assistant prose, forced prefix, EOS and presentation tags have no loss.
    """
    args = call['function']['arguments']
    target = json.dumps(args, ensure_ascii=False) + '}'
    assert parse_required_call(PREFILL + target)['arguments'] == args
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    fixed, turns = groups(messages)
    for cap in (2048, 1024, 512, 256):
        chosen = list(fixed)
        # Keep newest complete turns, dropping older investigation/action groups.
        for turn in reversed(turns):
            proposed = fixed + turn + chosen[len(fixed):]
            view = align_prompt([clip_observation(m, tokenizer, cap) for _, m in proposed])
            text = tokenizer.apply_chat_template(view, tools=TOOLS, tokenize=False,
                                                  add_generation_prompt=True) + PREFILL
            if len(tokenizer.encode(text, add_special_tokens=False)) + len(target_ids) > max_length:
                break
            chosen = proposed
        view = align_prompt([clip_observation(m, tokenizer, cap) for _, m in chosen])
        text = tokenizer.apply_chat_template(view, tools=TOOLS, tokenize=False,
                                              add_generation_prompt=True) + PREFILL
        prompt_ids = tokenizer.encode(text, add_special_tokens=False)
        # At least the last action and feedback must fit, not just the task.
        if len(prompt_ids) + len(target_ids) <= max_length and (not turns or len(chosen) > len(fixed)):
            # Inference has already tokenized the forced trailing space. Never
            # re-tokenize across that boundary and accidentally label the prefix.
            ids = prompt_ids + target_ids
            boundary = len(prompt_ids)
            assert tokenizer.decode(ids) == text + target
            return {'input_ids': ids, 'prompt_length': boundary,
                    'supervised_tokens': len(ids) - boundary, 'loss_tokens': len(ids) - boundary,
                    'window_message_indices': [i for i, _ in chosen], 'observation_cap': cap,
                    'retained_recent_turns': sum(m['role'] == 'assistant' for _, m in chosen),
                    'prompt_sha256': digest(text), 'target_text': target,
                    'rendered_prompt': text}
    return None


def write_paths(command):
    """Resolve literal Python Path write destinations, not read/diff mentions."""
    paths = []
    for script in re.findall(r"<<'?(\w+)'?\n(.*?)\n\1(?:\n|$)", command, re.S):
        try:
            tree = ast.parse(script[1])
        except SyntaxError:
            continue
        variables = {}
        def resolve(node):
            if isinstance(node, ast.Name):
                return variables.get(node.id)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'Path' and node.args and isinstance(node.args[0], ast.Constant):
                return node.args[0].value
            return None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for name in node.targets:
                    if isinstance(name, ast.Name):
                        variables[name.id] = resolve(node.value)
            for child in ast.walk(node):
                if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr in ('write_text', 'write_bytes'):
                    path = resolve(child.func.value)
                    if isinstance(path, str):
                        paths.append(path)
    paths += re.findall(r'cat\s*>\s*([^\s]+)', command)
    if 'sed -i' in command:
        for segment in re.findall(r'sed -i .*?(?=&&|\n|$)', command):
            try:
                paths.append(shlex.split(segment)[-1])
            except ValueError:
                pass
    return sorted(set(paths))


def normal_category(command, outputs, patch_files, repaired):
    """Restart runs have no per-action snapshots: label evidence honestly."""
    if command.strip() == SUBMIT:
        return 'submit', [], 'Submitted control command'
    paths = write_paths(command)
    writes = bool(paths) or bool(re.search(r'write_text|sed -i|cat\s*>', command))
    production = [p for p in patch_files if not re.search(r'test|repro|verify|debug', p, re.I)]
    touched = [p for p in production if p in paths]
    # All four source trajectories were manually checked against the printed
    # command/output ledger. A failed replacement is never an actual edit.
    failed_replace = bool(re.search(r'target (?:block )?not found', outputs))
    if writes and failed_replace:
        return 'no_op_edit_attempt', [], 'replacement miss in observed output; not an actual modification'
    if writes and touched and not failed_replace:
        return 'repo_edit', touched, 'write to final-patch production path; successful tool response (no per-action checkpoint)'
    if writes and any(p in patch_files and re.search(r'test', p, re.I) and not re.search(r'temp|regression|debug', p) for p in paths) and not failed_replace:
        return 'repo_test_edit', [], 'write to existing repository test in final patch; successful response'
    if writes and any(re.search(r'(?:/tmp/|test|repro|verify|debug)', p) for p in paths):
        return 'verification_script', [], 'validation code write; not a production edit'
    if writes:
        return 'no_op_edit_attempt', [], 'unconfirmed or failed write; not production supervision'
    test = bool(re.search(r'pytest|go test|go run|go build|yarn jest|py_compile|assert |git diff|git status|/tmp/.*(?:log|exit)', command))
    if test:
        return ('post_edit_validation' if repaired else 'pre_edit_validation'), [], 'saved test/diff command and tool feedback'
    return 'investigation', [], 'read-only investigation'


def sources():
    old_actions = {(a['recovery_id'], a['suffix_message']): a for a in read(ROOT / 'reports/failure-aware-sft-v2-002/recipe-actions.json')}
    for r in read(RECOVERY):
        yield {**r, 'source': 'recovery_' + r['arm'], 'termination': read(r['raw_trajectory'])['info']['exit_status'],
               'annotations': old_actions, 'prefix': r['context'], 'body': r['suffix']}
    records = read(ROOT / 'reports/failure-recovery-v2-001/summary.json')['records']
    for r in records:
        if r['arm'] != 'A' or r.get('reward') != 1:
            continue
        p = next((ROOT / 'runs/failure-recovery-v2-001/harbor/jobs' /
                  ('tc-failure-recovery-v2-001-' + r['id'])).glob('*/agent/mini-swe-agent.trajectory.json'))
        raw = read(p)
        root_record = ROOT / 'runs/failure-recovery-v2-001/records/roots' / r['id'] / 'root.json'
        assert read(root_record)['result']['regrade_reward'] == 1
        messages = raw['messages']
        first = next(i for i, m in enumerate(messages) if m['role'] == 'assistant')
        yield {**r, 'source': 'natural_submitted' if r['termination'] == 'Submitted' else 'budget_success_restart',
               'prefix': messages[:first], 'body': messages[first:], 'raw_trajectory': str(p),
               'grade_evidence': str(root_record), 'patch': str(p.parent / 'model.patch')}


def build(tokenizer):
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    frozen = read(OLD / 'freeze.json')
    all_rows, evidence, rejected = [], [], []
    for s in sources():
        assert s['repository'] not in frozen['evaluation_repositories']
        assert s['task_id'] not in {r['task_id'] for r in frozen['evaluation_tasks']}
        prefix = [clean(m) for m in s['prefix'] if m['role'] != 'exit']
        body = [clean(m) for m in s['body'] if m['role'] != 'exit']
        patch_files = re.findall(r'^diff --git a/.*? b/(.*)$', Path(s.get('patch', '/dev/null')).read_text(), re.M)
        repaired = False
        failed_script_paths = set()
        ordinal = 0
        if s['source'].startswith('recovery_'):
            directory = Path(s['raw_trajectory']).parent / 'checkpoints'
            checkpoints = {read(p)['agent']['api_calls']: p.parent for p in directory.glob('*/manifest.json')}
            initial = Path(s['checkpoint']['path'])
            before = tracked_state(initial)
            start = read(initial / 'manifest.json')['agent']['api_calls']
        for i, m in enumerate(body):
            if m['role'] != 'assistant':
                continue
            ordinal += 1
            end = next((j for j in range(i + 1, len(body)) if body[j]['role'] == 'assistant'), len(body))
            feedback = [x for x in body[i + 1:end] if x['role'] == 'tool']
            commands = [c['function']['arguments']['command'] for c in m.get('tool_calls', [])]
            command = '\n'.join(commands)
            outputs = '\n'.join(x['content'] for x in feedback)
            if s['source'].startswith('recovery_'):
                a = s['annotations'][(s['id'], i)]
                after = tracked_state(checkpoints[start + ordinal])
                changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
                assert changed == a['changed_repository_files'], 'Saved checkpoint evidence changed'
                category, files, proof = a['category'], a['production_files'], 'before/after checkpoint state'
                before = after
            else:
                a = {}
                category, files, proof = normal_category(command, outputs, patch_files, repaired)
                changed = files
            repaired |= category == 'repo_edit'
            codes = [json.loads(x['content']).get('returncode') for x in feedback]
            observations = {x['tool_call_id']: json.loads(x['content']) for x in feedback}
            submit = command.strip() == SUBMIT and s['termination'] == 'Submitted'
            # TEST failures remain useful observed validation attempts. EDIT needs
            # state evidence, and invalid/no-op attempts stay only in history.
            eligible = category not in {'no_op_edit_attempt', 'failed_edit_attempt'}
            if category == 'submit':
                eligible = submit
            script_paths = write_paths(command) if category == 'verification_script' else []
            observed_stdout = '\n'.join(str(observation.get(k, '')) for observation in observations.values()
                                        for k in ('output', 'output_head', 'output_tail'))
            failed_script_run = category == 'verification_script' and bool(re.search(
                r'(?m)^Traceback|^AssertionError\b|^SyntaxError\b|^FAILED\b|^target (?:block )?not found', observed_stdout))
            corrects_script = bool(set(script_paths) & failed_script_paths) and not failed_script_run
            if failed_script_run:
                failed_script_paths.update(script_paths)
                eligible = False
            for call_index, call in enumerate(m.get('tool_calls', [])):
                observation = observations.get(call['id'])
                executed = observation is not None and observation.get('exception_info') != 'action was not executed'
                admitted = eligible and (executed or submit)
                metadata = {'id': digest([s['id'], i, call_index]), 'trajectory_id': s['id'],
                    'task_id': s['task_id'], 'repository': s['repository'], 'source': s['source'],
                    'termination': s['termination'], 'suffix_message': i, 'ordinal': ordinal,
                    'success_origin': ('natural_submitted' if s['termination'] == 'Submitted' else 'budget_terminated_patch_success'),
                    'call_index': call_index, 'category': category, 'commands': commands,
                    'production_files': files, 'changed_repository_files': changed,
                    'action_evidence': proof, 'tool_returncodes': codes,
                    'raw_trajectory': s['raw_trajectory'], 'raw_sha256': sha(s['raw_trajectory']),
                    'recovery_checkpoint': s.get('checkpoint'), 'grade_evidence': s.get('regrade_job', s.get('grade_evidence')),
                    'old_exposure': a.get('old_exposure'), 'old_loss_tokens': a.get('old_loss_tokens', 0),
                    'validation_kind': a.get('validation_kind'),
                    'validation_in_same_turn': a.get('validation_in_same_turn', False),
                    'actually_executed': executed, 'corrects_prior_script_failure': corrects_script,
                    'failed_verification_script_run': failed_script_run,
                    'eligible': admitted,
                    'exclusion_reason': (None if admitted else 'unexecuted_noncontrol_action' if not executed and not submit else
                                         'verification_write_with_observed_failed_run' if failed_script_run else 'no_op_or_failed_edit'),
                    'command_sha256': digest(call['function']['arguments']['command'])}
                encoded = encode_action(prefix + body[:i], call, tokenizer)
                metadata['fits_window'] = encoded is not None
                evidence.append(metadata)
                if encoded and admitted:
                    # These are the only serialized model fields. Evidence and
                    # future feedback never get passed through the chat template.
                    all_rows.append({**metadata, **encoded,
                                     'causal_messages': prefix + body[:i]})
                elif not encoded:
                    rejected.append({'id': metadata['id'], 'reason': 'target/task/latest-turn does not fit'})
    write(OUT / 'candidates.json', all_rows)
    write(REPORT / 'actions.json', evidence)
    write(REPORT / 'window-rejections.json', rejected)
    recovered = [r for r in all_rows if r['source'].startswith('recovery_')]
    summary = {'frozen_evaluation_sha256': sha(OLD / 'freeze.json'), 'revision': REVISION,
        'protocol': 'mandatory native sole-bash prefix; command unchanged; complete JSON remainder labels only',
        'window_policy': 'all fixed task messages, most recent complete Actor/tool groups; observation diagnostic excerpts; no target truncation',
        'recovery': statistics(recovered),
        'restored_production_turns': len({(r['trajectory_id'], r['suffix_message']) for r in recovered if r['category'] == 'repo_edit' and r['old_exposure'] != 'selected'}),
        'old_selected_production_turns': 2,
        'draft_004_rejection': 'A selected an assertion-bug validation script but omitted its correction; also selected a failed repository-test replacement. Draft weights, data and partial evaluation retained separately. Vuls timeout -1 was actually executed and remains eligible, not blanket-filtered.',
        'all_production_turns': len({(r['trajectory_id'], r['suffix_message']) for r in recovered if r['category'] == 'repo_edit'}),
        'sources': {s: statistics([r for r in all_rows if r['source'] == s]) for s in sorted({r['source'] for r in all_rows})},
        'unique_command_counts_by_source': {s: len({r['command_sha256'] for r in all_rows if r['source'] == s}) for s in sorted({r['source'] for r in all_rows})},
        'candidate_sha256': sha(OUT / 'candidates.json')}
    write(REPORT / 'recipe-summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return all_rows


def subset(pool, mandatory, budget):
    """Whole-action knapsack, no duplicated actions or partial core targets."""
    used = sum(r['loss_tokens'] for r in mandatory)
    if used > budget:
        raise ValueError(f'Complete mandatory repair chain needs {used}, budget is {budget}')
    remaining = budget - used
    required = {r['id'] for r in mandatory}
    # For B, prefer ordinary-success tokens for the balance after recovery chains.
    options = sorted([r for r in pool if r['id'] not in required],
                     key=lambda r: (r['source'] != 'natural_submitted', r['ordinal'], r['call_index']))
    dp = {0: []}
    for r in options:
        n = r['loss_tokens']
        for value, selected in list(dp.items()):
            if value + n <= remaining and value + n not in dp:
                dp[value + n] = selected + [r]
        if remaining in dp:
            return mandatory + dp[remaining]
    raise ValueError(f'No complete-action subset at {budget}; nearest {used + max(dp)}')


def reachable(pool, mandatory, cap=TOTAL):
    used = sum(r['loss_tokens'] for r in mandatory)
    values = {used}
    required = {r['id'] for r in mandatory}
    for r in pool:
        if r['id'] not in required:
            values |= {v + r['loss_tokens'] for v in values if v + r['loss_tokens'] <= cap}
    return values


def forwards(rows, block=2048):
    pending = 0
    counts = {}
    for r in rows:
        left, count = r['loss_tokens'], 0
        while left:
            n = min(left, block - pending)
            count += 1
            pending = (pending + n) % block
            left -= n
        counts[r['id']] = count
    assert pending == 0
    return counts


def exposure(rows):
    counts = forwards(rows)
    return sum(len(r['input_ids']) * counts[r['id']] for r in rows)


def removable_spans(row, tokenizer):
    """Older tool-body tokens only; retain the last two full causal turns.

    This is an input-exposure adjustment, never padding or repeating examples.
    The task, schema, all retained actions and two latest tool-feedback groups
    cannot be shortened here. Removed spans remain attributable to source text.
    """
    chosen = [(i, row['causal_messages'][i]) for i in row['window_message_indices']]
    assistants = [i for i, m in chosen if m['role'] == 'assistant']
    cutoff = assistants[-2] if len(assistants) >= 2 else -1
    text = row['rendered_prompt']
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
    position = 0
    spans = []
    for i, message in chosen:
        if message['role'] != 'tool':
            continue
        body = clip_observation(message, tokenizer, row['observation_cap'])['content']
        start = text.find(body, position)
        if start < 0:
            continue
        end = start + len(body)
        position = end
        if i >= cutoff:
            continue
        indices = [j for j, (a, b) in enumerate(offsets) if a >= start and b <= end and b > a]
        if len(indices) > 160:
            spans.append((indices[64], indices[-65] + 1, i))
    return sorted(spans, reverse=True)


def match_exposure(arms, tokenizer):
    totals = {a: exposure(rs) for a, rs in arms.items()}
    common = min(totals.values())
    edits = []
    marker = tokenizer.encode('\n[older observation excerpt omitted]\n', add_special_tokens=False)
    for arm, samples in arms.items():
        deficit = totals[arm] - common
        counts = forwards(samples)
        for r in samples:
            multiple = counts[r['id']]
            for start, end, message_index in removable_spans(r, tokenizer):
                n = min(deficit // multiple, end - start - len(marker))
                if n <= 0:
                    continue
                r['input_ids'][start:start + n + len(marker)] = marker
                r['prompt_length'] -= n
                deficit -= n * multiple
                edits.append({'arm': arm, 'id': r['id'], 'source_message_index': message_index,
                              'removed_input_tokens_per_forward': n, 'forward_multiplicity': multiple})
                if not deficit:
                    break
            if not deficit:
                break
        if deficit:
            raise ValueError(f'Cannot match real input exposure without losing protected context: {arm}, {deficit}')
        for r in samples:
            r['rendered_prompt'] = tokenizer.decode(r['input_ids'][:r['prompt_length']])
            r['prompt_sha256'] = digest(r['rendered_prompt'])
            assert tokenizer.decode(r['input_ids'][r['prompt_length']:]) == r['target_text']
    assert exposure(arms['A']) == exposure(arms['B']) == common
    return {'before': totals, 'matched_real_input_tokens': common, 'padding_tokens': 0,
            'repetition_to_fill_budget': False, 'older_observation_adjustments': edits}


def pair(all_rows, tokenizer):
    # Two natural Submitted controls first; budget-success restart arms are
    # measured separately, not silently promoted to natural controls.
    tasks = sorted({r['task_id'] for r in all_rows if r['source'] == 'natural_submitted'})
    arms = {'A': [], 'B': []}
    pools = {}
    chain_ids = {'ansible__ansible': 't01-b', 'future-architect__vuls': 't04-b'}
    for task in tasks:
        ordinary = [r for r in all_rows if r['task_id'] == task and r['source'] == 'natural_submitted']
        recovery = [r for r in all_rows if r['task_id'] == task and r['trajectory_id'] == chain_ids[r['repository']]]
        essential = {'repo_edit', 'repo_test_edit', 'post_edit_validation', 'submit'}
        # Replace normal EDITs by recovery EDITs rather than doubling the same
        # task repair merely to inflate the number of production actions.
        mixed = recovery + [r for r in ordinary if r['category'] not in {'repo_edit', 'repo_test_edit'}]
        unique = {}
        for r in mixed:
            unique.setdefault(r['command_sha256'], r)
        mixed = list(unique.values())
        am = [r for r in ordinary if r['category'] in essential or r['corrects_prior_script_failure']]
        bm = [r for r in recovery if r['category'] in essential or r['corrects_prior_script_failure']]
        pools[task] = (ordinary, am, mixed, bm)
    assert len(tasks) == 2
    common = {t: reachable(pools[t][0], pools[t][1]) & reachable(pools[t][2], pools[t][3]) for t in tasks}
    options = [n for n in common[tasks[0]] if TOTAL - n in common[tasks[1]]]
    assert options, 'No complete-action matched two-step budget'
    first = min(options, key=lambda n: (abs(n - TOTAL // 2), n))
    quotas = dict(zip(tasks, (first, TOTAL - first)))
    for task in tasks:
        ordinary, am, mixed, bm = pools[task]
        a = subset(ordinary, am, quotas[task])
        b = subset(mixed, bm, quotas[task])
        assert any(r['source'] == 'natural_submitted' for r in b)
        arms['A'] += a
        arms['B'] += b
    for arm in arms:
        arms[arm] = sorted(copy.deepcopy(arms[arm]), key=lambda r: (r['task_id'], r['trajectory_id'], r['ordinal'], r['call_index']))
        assert len({(r['task_id'], r['command_sha256']) for r in arms[arm]}) == len(arms[arm]), 'Repeated command within task'
    budget_proof = match_exposure(arms, tokenizer)
    for arm, samples in arms.items():
        with (OUT / f'{arm}.tokenized.jsonl').open('w') as stream:
            for r in samples:
                stream.write(json.dumps({k: v for k, v in r.items() if k not in {'causal_messages', 'rendered_prompt'}}, ensure_ascii=False) + '\n')
    frozen = {**read(OLD / 'freeze.json'), 'schema': f'failure-aware-sft-v2-{RUN_ID}', 'source_commit': 'e7fab65',
              'target_budget_per_arm': TOTAL, 'training_tasks': tasks, 'recovery_fraction_B': None,
              'context_policy': 'causal repair-centred windows, protected two recent turns, exact matched real input exposure',
              'source_policy': 'matched natural Submitted restart tasks; recovery termination retained separately',
              'loss_policy': 'complete JSON argument continuation after mandatory prefill, no EOS/prose/prefix labels',
              'dataset_sha256': {a: sha(OUT / f'{a}.tokenized.jsonl') for a in arms}}
    write(OUT / 'freeze.json', frozen)
    write(REPORT / 'freeze.json', frozen)
    summary = {'arms': {a: {**statistics(rs), 'optimizer_steps': TOTAL // 2048,
                           'forwards': sum(forwards(rs).values()), 'actual_forward_input_tokens': exposure(rs),
                           'task_loss_tokens': dict(Counter({t: sum(r['loss_tokens'] for r in rs if r['task_id'] == t) for t in tasks})),
                           'source_loss_tokens': {s: sum(r['loss_tokens'] for r in rs if r['source'] == s) for s in sorted({r['source'] for r in rs})},
                           'trajectory_ids': sorted({r['trajectory_id'] for r in rs}),
                           'partial_targets': 0, 'sha256': sha(OUT / f'{a}.tokenized.jsonl')}
                        for a, rs in arms.items()}, 'exposure_control': budget_proof,
               'selected_actions': {a: [{k: r[k] for k in ('id', 'trajectory_id', 'ordinal', 'category', 'loss_tokens', 'tool_returncodes')} for r in rs] for a, rs in arms.items()},
               'scope': 'two-task matched exploratory contrast; not a powered estimate of population recovery benefit',
               'budget_success_control_tasks_not_admitted': sorted({r['task_id'] for r in all_rows if r['source'] == 'budget_success_restart'})}
    write(REPORT / 'dataset-summary.json', summary)
    print(json.dumps({a: summary['arms'][a] for a in arms}, ensure_ascii=False, indent=2))
    return arms


def statistics(rows):
    total = sum(r['loss_tokens'] for r in rows)
    return {'examples': len(rows), 'tasks': len({r['task_id'] for r in rows}), 'loss_tokens': total,
        'input_tokens': sum(len(r['input_ids']) for r in rows),
        'categories': {c: {'actions': len(rs), 'actor_turns': len({(r['trajectory_id'], r['suffix_message']) for r in rs}),
                          'loss_tokens': sum(r['loss_tokens'] for r in rs),
                          'loss_share': sum(r['loss_tokens'] for r in rs) / total if total else 0}
                       for c in sorted({r['category'] for r in rows})
                       for rs in [[r for r in rows if r['category'] == c]]}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer', default='Qwen/Qwen2.5-Coder-7B-Instruct')
    p.add_argument('--train', choices=['A', 'B'])
    args = p.parse_args()
    if args.train:
        from training import recovery_sft
        recovery_sft.OUT = OUT
        recovery_sft.train(args.tokenizer, args.train, 2.15)
        return
    assert not (OUT / 'A').exists() and not (OUT / 'B').exists(), 'Do not rebuild admitted training data'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=REVISION, local_files_only=True)
    pair(build(tokenizer), tokenizer)


if __name__ == '__main__':
    main()
