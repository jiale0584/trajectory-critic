"""Read archive members without extraction, execution, regrading or model loading."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import tarfile

from actor.schema import file_sha, validate, write_new
from actor.repo_environment import RepositoryEnvironment

ARCHIVE_SHA = 'dcb443784646d8dcb4b145573e399a9490109f90c1307419120398c4b29e27c1'
PREFIX = 'trajectory-critic/training/artifacts/ab-v1/20261026-A-first/round-000/'


def probability_metrics(old, current, denominator):
    gap = current - old
    ratio = math.exp(gap)
    return dict(cached_probability=math.exp(old), teacher_force_probability=math.exp(current),
        logprob_difference=gap, teacher_force_over_cached_ratio=ratio,
        cached_over_teacher_force_ratio=1 / ratio,
        probability_absolute_difference=abs(math.exp(current) - math.exp(old)),
        cispo_detached_weight=min(ratio, 1.2), cispo_clipped=ratio > 1.2,
        unit_advantage_coefficient_error=abs(min(ratio, 1.2) - 1) / denominator)


def analyze(archive, diagnostic):
    archive_sha = file_sha(archive)
    if archive_sha != ARCHIVE_SHA:
        raise ValueError('unexpected archive bytes')
    diagnostic_sha = file_sha(diagnostic)
    diag = json.loads(diagnostic.read_text())
    with tarfile.open(archive, 'r:gz') as tar:
        raw = tar.extractfile(PREFIX + 'steps.jsonl').read()
        steps = [json.loads(line) for line in raw.splitlines()]
        episodes = json.load(tar.extractfile(PREFIX + 'episodes.json'))
        gigpo = json.load(tar.extractfile(PREFIX + 'gigpo-audit.json'))
        dev = [json.loads(line) for line in tar.extractfile(PREFIX.replace('round-000/', 'dev-000/') + 'steps.jsonl')]
    source_sha = hashlib.sha256(raw).hexdigest()
    if source_sha != diag['source_steps_sha256']:
        raise ValueError('diagnostic is not bound to archived steps')
    for step in steps:
        validate(step)
    tokens = sum(len(s['generated_token_ids']) for s in steps)
    assert (len(steps), tokens, len(episodes)) == (208, 20868, 24)
    assert all(e['reward'] == 0 for e in episodes)
    assert all(v == 0 for key in ('A_E', 'A_S', 'combined') for v in gigpo[key])
    index = {(s['episode_id'], s['step_id']): s for s in steps}
    outliers = []
    for row in diag['largest_errors']:
        if abs(row['difference']) <= diag['frozen_tolerance']:
            continue
        s = index[row['episode_id'], row['step_id']]
        i = row['generated_token_index']
        old = s['behavior_token_logprobs'][i]
        assert old == row['actual_sampled_cached_logprob']
        assert s['generated_token_ids'][i] == row['token_id']
        p = len(s['prompt_token_ids'])
        action = s['actual_tool_arguments']
        outliers.append(dict(row, **probability_metrics(old, row['diagnostic_teacher_force_logprob'], tokens),
            absolute_input_target_index=p+i, predicting_hidden_index=p+i-1,
            lm_head_chunk_index=i//16, position_in_chunk=i%16,
            active_mask=s['generated_token_mask'][p+i],
            action=action, tool_status=s['tool_output_evidence'][0]['status'],
            raw_assistant_text=s['raw_assistant_text'],
            actual_A_E=0, actual_A_S=0, actual_loss_coefficient=0))
    assert len(outliers) == diag['tokens_over_tolerance'] == 2
    rows = []
    for e in episodes:
        decisions = []
        for s in steps:
            if s['episode_id'] != e['episode_id']:
                continue
            output = s['tool_output_evidence'][0]
            decisions.append(dict(step_id=s['step_id'], action=s['actual_tool_arguments'],
                raw=s['raw_assistant_text'], status=output['status'],
                stderr=output['stderr'], stdout=output.get('stdout'),
                changed_files=output['changed_files'], generation_termination=s['termination_kind']))
        rows.append(dict(episode_id=e['episode_id'], task_id=e['task_id'],
            termination=e['termination'], reward=e['reward'],
            terminal_evidence={k: e['evidence'].get(k) for k in ('returncode', 'test_results', 'stderr', 'stdout')},
            tools=dict(Counter(d['action']['name'] if d['action'] else 'parse_failure' for d in decisions)),
            decisions=decisions))
    groups = []
    for g in gigpo['scopes']['noninitial_environment']['groups']:
        if not g['cross_episode']:
            continue
        members = [steps[i] for i in g['members']]
        groups.append({**{k: g[k] for k in ('anchor', 'task_group_id', 'size', 'episode_occurrences',
            'decisions', 'distinct_actions', 'return_variance', 'returns')},
            'distinct_prompts': len({tuple(s['prompt_token_ids']) for s in members}),
            'budget_before_values': [s['budget_before'] for s in members],
            'actions': [s['actual_tool_arguments'] for s in members]})
    fence_checks = {}
    env = object.__new__(RepositoryEnvironment)
    for split, records in (('train', steps), ('dev', dev)):
        fixed = []
        for s in records:
            action = s['actual_tool_arguments']
            if not action or action['name'] != 'edit_function' or s['tool_output_evidence'][0]['status'] != 'tool_error':
                continue
            content = action['arguments']['content']
            if not content.startswith(('\n', '\r')) or not re.fullmatch(r'```(?:python)?\s*\n(.*?)\n```', content.strip(), re.S):
                continue
            try:
                parsed_action = env.parse(s['raw_assistant_text'])
                parsed = ast.parse(parsed_action['arguments']['content'])
            except (ValueError, SyntaxError):
                continue
            if (len(parsed.body) == 1 and isinstance(parsed.body[0], (ast.FunctionDef, ast.AsyncFunctionDef))
                and not parsed.body[0].decorator_list
                and parsed.body[0].name == action['arguments']['symbol'].split('.')[-1]):
                fixed.append(dict(episode_id=s['episode_id'], step_id=s['step_id']))
        fence_checks[split] = dict(complete_single_function_payloads_now_parse=len(fixed), positions=fixed,
            diagnostic_only_no_tool_execution=True)
    assert fence_checks['train']['complete_single_function_payloads_now_parse'] == 0
    assert fence_checks['dev']['complete_single_function_payloads_now_parse'] == 21
    assert file_sha(archive) == archive_sha and file_sha(diagnostic) == diagnostic_sha
    return dict(schema='tc-ab002-offline-v1', scope='CPU archive analysis only; historical batch remains rejected',
        archive_sha256=archive_sha, source_steps_sha256=source_sha, diagnostic_sha256=diagnostic_sha,
        episodes=len(episodes), decisions=len(steps), tokens=tokens, outliers=outliers,
        full_token_teacher_force_values_available=False,
        limitation='GPU diagnostic stores aggregate statistics and top errors, not all 20868 rescored logprobs; no full ratio histogram/Jacobian claim',
        cross_episode_noninitial_groups=groups, episode_evidence=rows,
        fence_compatibility_syntax_only=fence_checks,
        historical_inputs_unchanged=True, model_loads=0, optimizer_steps=0, regrades=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('training/artifacts/project2-7b-ab-002.tar.gz'))
    parser.add_argument('--diagnostic', type=Path, default=Path('reports/7b-ab-002/readonly-parity-diagnostic.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.archive, args.diagnostic)
    write_new(args.output, result)
    print(json.dumps({k: result[k] for k in ('episodes', 'decisions', 'tokens', 'historical_inputs_unchanged')}, indent=2))


if __name__ == '__main__':
    main()
