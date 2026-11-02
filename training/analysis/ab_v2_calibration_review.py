"""Read-only review of the archived v2 calibration; never admits or trains it."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile


def review(archive_path):
    prefix = 'trajectory-critic/training/artifacts/ab-v2/'
    calibration = prefix + 'calibration/attempt-000/calibration/'
    with tarfile.open(archive_path, 'r:gz') as archive:
        def load(name):
            return json.load(archive.extractfile(name))

        episodes = load(calibration + 'episodes.json')
        steps = [json.loads(line) for line in archive.extractfile(calibration + 'steps.jsonl')]
        probability = load(calibration + 'probability-audit.json')
        gigpo = load(calibration + 'gigpo-audit.json')
        numeric = load(prefix + 'numerics/attempt-000/result.json')
        summary = load('p2-v2-ops/final-evidence-summary.json')
        if summary['completed_training_rounds'] or summary['optimizer_steps']:
            raise ValueError('this review requires the pre-training hard-stop archive')
        lookup = {(s['episode_id'], s['step_id']): s for s in steps}
        outliers = []
        for row in probability['rows']:
            if row['max_absolute_error'] <= probability['rule']['max_absolute_logprob_error']:
                continue
            step = lookup[row['episode_id'], row['step_id']]
            index = row['worst_generated_token_index']
            outliers.append({**row, 'task_id': step['task_id'],
                'sampled_token_id': step['generated_token_ids'][index],
                'sampled_logprob': step['behavior_token_logprobs'][index]})
        scopes = {}
        for name, scope in gigpo['scopes'].items():
            scopes[name] = {k: scope[k] for k in ('matched_groups', 'cross_episode_groups',
                'same_episode_only_matched_groups', 'signal_groups', 'statistics') if k in scope}
            groups = scope.get('groups', [])
            if isinstance(groups, dict):
                groups = list(groups.values())
            if groups:
                matched = [g for g in groups if g['size'] >= 2]
                count = sum(g['size'] for g in matched)
                scopes[name]['matched_decisions'] = count
                scopes[name]['matched_decision_fraction'] = count / len(scope['eligible_indices'])
                scopes[name]['cross_episode_matched_decisions'] = sum(g['size'] for g in groups if g['cross_episode'])
                scopes[name]['contributions'] = scope['contributions']
        errors = Counter()
        tools = Counter()
        for step in steps:
            action = step['actual_tool_arguments']
            evidence = step['tool_output_evidence'][0]
            tools[(action['name'] if action else 'parse_failure', evidence['status'])] += 1
            if evidence['status'] != 'ok':
                errors[evidence['stderr'][:250]] += 1
        numeric_notes = []
        for row in numeric['rows']:
            a, b, d = row['gradient_actual_l2'], row['gradient_ratio_one_l2'], row['gradient_difference_l2']
            numeric_notes.append({'episode_id': row['episode_id'], 'step_id': row['step_id'],
                'raw_reported_cosine': row['gradient_cosine'],
                'raw_cosine_out_of_mathematical_range': not -1 <= row['gradient_cosine'] <= 1,
                'cosine_from_reported_norm_identity_approximation': (a*a+b*b-d*d)/(2*a*b),
                'note': 'Derived from rounded FP32 norm scalars, not an FP64 vector recomputation; raw evidence unchanged.'})
        with Path(archive_path).open('rb') as stream:
            archive_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        return {'schema': 'tc-ab-v2-calibration-readonly-review-v1',
            'archive_sha256': archive_sha,
            'formal_training_rounds': summary['completed_training_rounds'],
            'formal_optimizer_steps': summary['optimizer_steps'],
            'calibration_episodes': len(episodes), 'calibration_successes': sum(e['reward'] for e in episodes),
            'calibration_decisions': len(steps), 'generated_tokens': sum(len(s['generated_token_ids']) for s in steps),
            'termination_counts': dict(Counter(e['termination'] for e in episodes)),
            'tool_status_counts': [{'tool': k[0], 'status': k[1], 'count': v} for k, v in sorted(tools.items())],
            'common_tool_errors': errors.most_common(12),
            'probability_all_finite': all(r['finite'] for r in probability['rows']),
            'over_limit_decision_path_rows': len(outliers),
            'over_limit_distinct_decisions': len({(r['episode_id'], r['step_id']) for r in outliers}),
            'outlier_rows': outliers,
            'scope_diagnostics': scopes,
            'numeric_cosine_reporting_notes': numeric_notes,
            'B_minus_A_gradients_measured_on_calibration': False,
            'policy_learning_effect_measured': False,
            'historical_and_fresh_rejected_probabilities_unchanged': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.archive)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k not in (
        'scope_diagnostics', 'outlier_rows', 'common_tool_errors')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
