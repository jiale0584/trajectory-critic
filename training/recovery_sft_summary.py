"""Read actual receipts; preserve frozen denominators and unknown outcomes."""
from collections import Counter
from pathlib import Path

from training.recovery_sft import OUT, read, write


def main():
    frozen = read(OUT/'freeze.json')
    records = []
    arms = {}
    for arm in ('base', 'A', 'B'):
        observed = []
        for i, task in enumerate(frozen['evaluation_tasks']):
            path = OUT/'evaluation/results'/f't{i:02d}-{arm.lower()}.json'
            row = read(path) if path.exists() else {'status': 'not_executed', 'reward': None}
            observed.append(row)
            records.append({'arm': arm, **task, **row})
        valid = [r for r in observed if r.get('status') == 'completed' and r.get('reward') in (0, 1)]
        success = sum(r['reward'] == 1 for r in valid)
        arms[arm] = {'planned_tasks': len(observed), 'valid_pristine_regrades': len(valid),
            'confirmed_successes': success, 'unknown_or_unexecuted': len(observed)-len(valid),
            'success_rate_valid': success/len(valid) if valid else None,
            'confirmed_successes_over_frozen_denominator': f'{success}/{len(observed)}',
            'tool_calls': sum(r.get('tool_calls', 0) for r in observed),
            'model_calls': sum(r.get('summary', {}).get('incremental_calls', 0) for r in observed),
            'model_calls_kind': 'completed Actor responses preserved in transcripts; excludes unreceived transport retries',
            'infrastructure_interrupted_tasks': sum(bool(r.get('infrastructure_interrupted')) for r in observed),
            'termination_counts': dict(Counter(r.get('summary', {}).get('termination_reason', r['status']) for r in observed)),
            'sandbox_reference_cny': sum(.234/3600*(r.get('summary', {}).get('timing', {}).get('rollout_wall_seconds', 0)
                + r.get('summary', {}).get('timing', {}).get('regrade_wall_seconds', 0)) for r in observed)}
    ledger = OUT/'inference-ledger.jsonl'
    if ledger.exists():
        import json
        calls = [json.loads(l) for l in ledger.open()]
        for arm, aggregate in arms.items():
            rs = [r for r in calls if r['arm'] == arm]
            aggregate.update(inference_seconds=sum(r['seconds'] for r in rs),
                inference_input_tokens=sum(r['usage']['prompt_tokens'] for r in rs),
                inference_output_tokens=sum(r['usage']['completion_tokens'] for r in rs),
                bridge_calls=len(rs), bridge_no_tool_calls=sum(r['tool_calls'] == 0 for r in rs))
    training = {arm: read(OUT/arm/'result.json') if (OUT/arm/'result.json').exists() else None for arm in ('A', 'B')}
    comparable = all(r['valid_pristine_regrades'] == r['planned_tasks'] for r in arms.values())
    clean_tasks = [t['task_id'] for t in frozen['evaluation_tasks']
        if all(r['status'] == 'completed' and not r.get('infrastructure_interrupted')
               for r in records if r['task_id'] == t['task_id'])]
    clean = {arm: {'successes': sum(r['reward'] == 1 for r in records
                                  if r['arm'] == arm and r['task_id'] in clean_tasks),
                   'tasks': len(clean_tasks)} for arm in arms}
    shutdown = read(OUT/'shutdown-confirmation.json') if (OUT/'shutdown-confirmation.json').exists() else None
    cost = None
    if shutdown:
        seconds = shutdown['stop_epoch']-shutdown['before']['StartTime']
        cost = {'running_window_seconds': seconds, 'hourly_quote_cny': 2.15,
            'instance_estimated_cny': seconds/3600*2.15,
            'training_estimated_cny': sum(t['estimated_cost_cny'] for t in training.values() if t),
            'source': 'official start/stop timestamps times displayed quote; not invoice',
            'platform_usage_seconds_is_cumulative_not_current_run': True}
    write(OUT/'summary.json', {'scope': frozen['scope'], 'dataset': read(OUT/'dataset-summary.json'),
        'training': training, 'evaluation': arms, 'per_task': records,
        'complete_three_arm_comparison': comparable,
        'observed_B_minus_A_successes': arms['B']['confirmed_successes']-arms['A']['confirmed_successes'] if comparable else None,
        'interpretation': 'terminal-patch operational result includes three infrastructure timeouts; not an unconfounded model-effect estimate',
        'clean_paired_task_ids': clean_tasks, 'clean_paired_results': clean,
        'cost': cost, 'inference_token_accounting_complete': False,
        'inference_accounting_caveat': 'GPU ledger includes completed retries and responses; interrupted in-flight generation at transport restart has unknown token count. Entire instance running window is included in cost.',
        'loss_is_diagnostic_only': True})
    import json
    print(json.dumps({'training': training, 'evaluation': arms,
                      'complete_three_arm_comparison': comparable}, indent=2))


if __name__ == '__main__':
    main()
