"""Read-only research summaries from v3.1 measured artifacts; no rollout/reward calls."""
import argparse
from collections import Counter
import datetime
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def analyze(run):
    results = read(run/'results.json')
    out = {'status':results['status'], 'training_episodes':results['training_episodes'],
        'dev_episodes':results['dev_episodes'], 'optimizer_steps_per_arm':results['optimizer_steps_per_arm'],
        'origins_equal':read(run/'A/initial-state.json') == read(run/'B/initial-state.json'),
        'rounds':[], 'dev':{}, 'resources':{}, 'gradient_comparisons':[]}
    for arm in ('A','B'):
        out['dev'][arm] = [read(p) for p in sorted((run/arm).glob('dev-*/metrics.json'))]
        out['resources'][arm] = read(run/arm/'result.json')
        for folder in sorted((run/arm).glob('round-*')):
            r, audit, es = (read(folder/name) for name in ('result.json','gigpo-audit.json','episodes.json'))
            tasks = {}
            for task in sorted({e['task_id'] for e in es}):
                members = [e for e in es if e['task_id'] == task]
                tasks[task] = {'episodes':len(members),'successes':sum(e['reward'] for e in members)}
            row = {k:r[k] for k in ('status','arm','round','episodes','optimizer_step','loss',
                'gradient_l2_before_clip','parameter_delta_l2','reward_counts','generated_tokens',
                'valid_tokens_after','anomalous_tokens','actor_version_before','actor_version_after')}
            row.update(task_results=tasks, successes=sum(e['reward'] for e in es),
                terminations=dict(Counter(e['termination'] for e in es)),
                advantages=audit['statistics'],
                local_advantage_sources=audit['scopes']['paper_environment']['contributions'],
                resources=read(folder/'resources.json'))
            # Code calls autograd.grad exactly for nonzero, retained decisions.
            # These counts are reconstructed, not a timing profiler or extra update.
            adv = audit['A_E'] if arm == 'A' else audit['combined']
            row['accepted_backward_decisions_reconstructed'] = sum(
                a != 0 and p['total_tokens'] > p['excluded_tokens'] for a,p in zip(adv,r['per_decision']))
            row['diagnostics'] = read(folder/'rollout-diagnostics.json')
            if arm == 'B':
                comparison = read(folder/'gradient-comparison.json')
                comparison.pop('per_step',None)
                comparison['round'] = r['round']
                # Already measured category vectors/norms are in the capture JSON.
                # Projected contributions add linearly; category norms do not.
                a = read(folder/'gradient-A-counterfactual.json')
                b = read(folder/'gradient-B-actual.json')
                sources = {}
                for state in ('first_action','initial_environment_revisit','noninitial_environment'):
                    categories = {k:v for k,v in comparison['category_differences'].items() if k.endswith(':'+state)}
                    dot = sum(v['difference_dot_total_difference'] for v in categories.values())
                    sources[state] = {'task_category_difference_l2':{k:v['difference_l2'] for k,v in categories.items()},
                        'dot_total_difference':dot,
                        'projected_fraction_of_squared_total_difference':dot/comparison['gradient_difference_l2']**2 if comparison['gradient_difference_l2'] else None}
                comparison['aggregated_state_sources'] = sources
                comparison['actual_backward_observer_decisions'] = len(b['per_step'])
                comparison['counterfactual_backward_observer_decisions'] = len(a['per_step'])
                out['gradient_comparisons'].append(comparison)
            out['rounds'].append(row)
    out['peak_allocated_bytes'] = max(r['resources']['peak_allocated_bytes'] for r in out['rounds'])
    out['peak_reserved_bytes'] = max(r['resources']['peak_reserved_bytes'] for r in out['rounds'])
    out['recovery_elapsed_seconds'] = read(run/'session-exit.json')['elapsed_seconds']
    return out


def resources(run, closeout):
    original = run.parent/'local-v3.1-001-paired'
    session = read(original/'session.json')
    end = read(run/'session-exit.json')
    recovery = read(run/'recovery.json')
    cloud = read(run.parent/'local-v3.1-001-ops/cloud-start.json')
    stop = read(closeout/'shutdown-confirmation.json')
    bill = read(closeout/'billing-confirmation.json')
    stopped = datetime.datetime.fromisoformat(stop['stop_requested_utc'].replace('Z','+00:00')).timestamp()
    elapsed = end['finished_epoch']-session['started_epoch']
    analysis = read(closeout/'learning-analysis.json')
    probe = read(original/'memory-7168.json')
    return {
        'timezone':'UTC',
        'startup_utc':datetime.datetime.fromtimestamp(cloud['start_epoch'],datetime.timezone.utc).isoformat(),
        'training_session_start_utc':datetime.datetime.fromtimestamp(session['started_epoch'],datetime.timezone.utc).isoformat(),
        'training_completed_utc':datetime.datetime.fromtimestamp(end['finished_epoch'],datetime.timezone.utc).isoformat(),
        'shutdown_requested_utc':stop['stop_requested_utc'],
        'first_launch_to_final_completion_seconds':elapsed,
        'recovery_session_seconds':end['elapsed_seconds'],
        'original_failed_attempt_seconds':read(original/'session-exit.json')['elapsed_seconds'],
        'original_exit_to_recovery_start_seconds':recovery['started_epoch']-read(original/'session-exit.json')['finished_epoch'],
        'training_window_cost_at_quote_cny':elapsed/3600*2.15,
        'startup_to_stop_request_seconds':stopped-cloud['start_epoch'],
        'post_training_to_stop_request_seconds':stopped-end['finished_epoch'],
        'post_training_to_stop_request_estimated_cny':(stopped-end['finished_epoch'])/3600*2.15,
        'settled_current_startup_compute_cny':bill['settled_compute_cny_observed'],
        'official_billing_covers_final_partial_order':bill['final_partial_order_included'],
        'training_peak_allocated_gib':analysis['peak_allocated_bytes']/2**30,
        'training_peak_reserved_gib':analysis['peak_reserved_bytes']/2**30,
        'passed_memory_probe_peak_allocated_gib':probe['peak_allocated_bytes']/2**30,
        'passed_memory_probe_peak_reserved_gib':probe['peak_reserved_bytes']/2**30,
        'rejected_8192_probe_peak':'OOM; no complete peak statistic saved',
        'state':stop['state'],'displayed_compute_cny_hour':0,
        'note':'A recovery round-000 timing excludes original sampling; recovered timing alone is not full experiment duration. Full bill includes archive/transfer/interrupted closeout idle time.'}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--closeout-dir',type=Path,help='Produce resource/billing summary instead of learning analysis')
    args=parser.parse_args()
    report=resources(args.run_dir,args.closeout_dir) if args.closeout_dir else analyze(args.run_dir)
    with args.output.open('x') as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ('rounds','dev','gradient_comparisons')},ensure_ascii=False))
