"""Small stdlib-only portfolio audit. No execution of recorded commands or scoring.

Run: python3 -B analysis/portfolio_offline.py --output reports/portfolio-offline-20261031
Existing output files are never overwritten. Paths in CSV resolve from project root.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
ARE = ROOT.parent / 'adaptive-rollout-engine'
EMPTY = hashlib.sha256(b'').hexdigest()
SOURCES = {}
ISSUES = []


def content(path):
    path = Path(path)
    raw = path.read_bytes()
    SOURCES[str(path)] = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
    return raw.decode()


def load(path):
    return json.loads(content(path))


def jsonl(path):
    return [json.loads(line) for line in content(path).splitlines() if line.strip()]


def csvrows(path):
    return list(csv.DictReader(content(path).splitlines(keepends=True)))


def events_feature(outputs):
    """Nonzero command return is an observation, never an inferred root cause."""
    bad = [i for i, o in enumerate(outputs, 1)
           if type(o.get('returncode')) is int and o['returncode'] != 0]
    known = sum(type(o.get('returncode')) is int for o in outputs)
    return dict(tool_records=len(outputs), known_returncodes=known,
                nonzero_events=len(bad), exception_events=sum(bool(o.get('exception_info')) for o in outputs),
                first_nonzero_tool=bad[0] if bad else None,
                first_nonzero_fraction=bad[0] / len(outputs) if bad else None,
                later_zero_after_nonzero=bool(bad and any(
                    o.get('returncode') == 0 for o in outputs[bad[0]:])))


def historical(row):
    outputs, formats = [], []
    for i, m in enumerate(row['suffix_messages']):
        if m.get('role') == 'tool':
            try:
                o = json.loads(m.get('content', ''))
            except (ValueError, TypeError):
                o = {}
            outputs.append(o if isinstance(o, dict) else {})
        elif m.get('role') == 'user' and str(m.get('content', '')).startswith('Tool call error:'):
            formats.append(i)
    v = row['verification']
    reliable = (row['terminal_reward'] in (0, 1)
                and v.get('pristine_regrade_reward') == row['terminal_reward']
                and v.get('checkpoint_payload_hashes_valid') is True
                and v.get('restored_prefix_matches') is True)
    return dict(id=row['sample_id'], cohort='history', group=row['repository'], task=row['task_id'],
                source=row['source'], reward=row['terminal_reward'], reliable_label=reliable,
                nonempty_patch=bool(v.get('patch_sha256') and v['patch_sha256'] != EMPTY),
                calls=row['usage']['calls'], model_usd=row['usage'].get('model_usd'),
                termination=row['termination'], format_errors=len(formats),
                **events_feature(outputs))


def formal(row):
    path = ROOT / row['source']
    result = load(path)
    toolpath = path.parent / 'sandbox/tools.jsonl'
    tools = jsonl(toolpath) if toolpath.exists() else []
    reliable = (row['status'] == 'scored' and result.get('evaluation', {}).get('valid') is True
                and result.get('reward') in (0, 1)
                and str(result['reward']) == row['reward'])
    # Missing tools are not proof of zero errors. Mark incomplete feedback explicitly.
    feature = events_feature([t.get('result', {}) for t in tools])
    return dict(id=row['run_id'], cohort='formal_ab', group=row['batch'][0], task=row['task'],
                source=row['source'], reward=result.get('reward'), reliable_label=reliable,
                nonempty_patch=bool(row['patch_sha256'] and row['patch_sha256'] != EMPTY),
                calls=result.get('model_calls'), model_usd=None,
                termination=result.get('exit', {}).get('exit_status'), format_errors=None, **feature)


def metrics(rows, total, labels):
    labeled = [r for r in rows if r['reliable_label']]
    def avg(key):
        values = [r[key] for r in labeled if r[key] is not None]
        return mean(values) if values else None
    return dict(n=len(rows), retention=len(rows)/total, reliable_labels=len(labeled),
                label_coverage=len(labeled)/len(rows) if rows else None,
                reliable_label_retention=len(labeled)/labels if labels else None,
                success=sum(r['reward'] == 1 for r in labeled),
                failure=sum(r['reward'] == 0 for r in labeled),
                success_rate=sum(r['reward'] == 1 for r in labeled)/len(labeled) if labeled else None,
                nonempty_patch=sum(r['nonempty_patch'] for r in labeled),
                trajectories_with_nonzero=sum(r['nonzero_events'] > 0 for r in labeled),
                known_returncodes=sum(r['known_returncodes'] for r in labeled),
                tool_records=sum(r['tool_records'] for r in labeled),
                nonzero_events=sum(r['nonzero_events'] for r in labeled),
                format_error_observed_trajectories=sum(bool(r['format_errors']) for r in labeled),
                format_error_observation_coverage=sum(r['format_errors'] is not None for r in labeled),
                format_error_events=sum(r['format_errors'] or 0 for r in labeled),
                avg_first_nonzero_fraction=avg('first_nonzero_fraction'),
                avg_calls=avg('calls'), avg_model_usd=avg('model_usd'),
                later_zero_after_nonzero=sum(r['later_zero_after_nonzero'] for r in labeled),
                termination=dict(Counter(r['termination'] for r in labeled)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.parent != (ROOT / 'reports').resolve():
        raise SystemExit('Output must be a direct child of this project reports/')
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Refusing to overwrite an existing nonempty output directory')
    content(Path(__file__))
    public = load(ARE / 'evidence/agentic-rl-three-strategy-v1/summary.json')
    suite = load(ARE / 'runs/agentic-rl-three-strategy-v1/suite/summary.json')
    tokens = defaultdict(Counter)
    for unit in suite['results']:
        for k in ('input_tokens', 'output_tokens'):
            tokens[unit['strategy_name']][k] += int(unit['usage'][k])
    for k in ('input_tokens', 'output_tokens'):
        assert sum(t[k] for t in tokens.values()) == public['resource_accounting']['protocol'][k]
    comparisons = {}
    adaptive = public['strategies']['success_oriented_adaptive']
    for name in ('fixed_branching', 'root_uniform'):
        baseline = public['strategies'][name]
        comparisons[name] = dict(success_difference=adaptive['success']-baseline['success'],
            success_rate_pp=100*(adaptive['success_rate']-baseline['success_rate']),
            calls_difference=adaptive['protocol_calls']-baseline['protocol_calls'],
            usd_difference=adaptive['protocol_model_cost_usd']-baseline['protocol_model_cost_usd'],
            calls_per_success_reduction=1-adaptive['calls_per_success']/baseline['calls_per_success'],
            usd_per_success_change=adaptive['model_cost_usd_per_success']/baseline['model_cost_usd_per_success']-1)
    current = load(ROOT / 'data/CURRENT.json')
    snapshot = Path(current['directory'])
    pairs = jsonl(snapshot / 'preferences.jsonl')
    assert len(pairs) == current['same_state_distinct_action_outcome_pairs'] == 82
    rows = [historical(r) for r in jsonl(snapshot / 'continuations.jsonl')]
    assert len(rows) == current['validated_continuations'] == 855
    assert Counter(r['reward'] for r in rows) == Counter({0: 547, 1: 308})
    abdir = ROOT / 'reports/mini-coder-agentic-rl-004'
    # Reuse completed analysis, instead of rerunning archive/model/advantage audits.
    for filename in ('OFFLINE_ANALYSIS.zh-CN.md', 'offline-training-curves.csv',
                     'offline-paired-evaluation.json', 'offline-unscored-summary.json'):
        content(abdir / filename)
    ab = [r for r in csvrows(abdir / 'offline-rollout-ledger.csv')
          if r['batch'] in {f'{a}-{i}' for a in 'AB' for i in range(1, 5)}]
    assert len(ab) == 256
    for row in ab:
        try:
            rows.append(formal(row))
        except (OSError, ValueError, KeyError) as exc:
            ISSUES.append({'id': row['run_id'], 'error': str(exc)})
    unscored = csvrows(abdir / 'offline-training-unscored-ledger.csv')
    assert len(unscored) == 115
    result = {'project1': {'strategies': public['strategies'], 'protocol_tokens': dict(tokens),
                          'resource_accounting': public['resource_accounting'], 'adaptive_vs': comparisons},
              'project2': {}, 'issues': ISSUES}
    for cohort in ('history', 'formal_ab'):
        rs = [r for r in rows if r['cohort'] == cohort]
        labels = sum(r['reliable_label'] for r in rs)
        rules = {
            'all': rs,
            'L_reliable_label': [r for r in rs if r['reliable_label']],
            'P_label_nonempty_patch': [r for r in rs if r['reliable_label'] and r['nonempty_patch']],
            # Sensitivity only: a nonzero test command may be useful debugging evidence.
            'Z_label_patch_zero_nonzero_feedback': [r for r in rs if r['reliable_label']
                and r['nonempty_patch'] and r['known_returncodes'] == r['tool_records']
                and r['tool_records'] > 0 and r['nonzero_events'] == 0],
        }
        result['project2'][cohort] = {
            'rules': {k: metrics(v, len(rs), labels) for k, v in rules.items()},
            'by_reward': {str(v): metrics([r for r in rs if r['reward'] == v], len(rs), labels)
                          for v in (0, 1)},
            'by_group': {g: metrics([r for r in rs if r['group'] == g], len(rs), labels)
                         for g in sorted({r['group'] for r in rs})}}
    assert sum(r['reliable_label'] for r in rows if r['cohort'] == 'formal_ab') == 141
    result['project2']['formal_unscored_categories'] = dict(Counter(r['category'] for r in unscored))
    result['project2']['formal_recovery_evidence'] = dict(Counter(r['rescore_feasibility'] for r in unscored))
    for r in rows:
        r['keep_L'] = r['reliable_label']
        r['keep_P'] = r['reliable_label'] and r['nonempty_patch']
        r['keep_Z'] = r['keep_P'] and r['known_returncodes'] == r['tool_records'] and r['tool_records'] > 0 and r['nonzero_events'] == 0
    history_by_id = {r['id']: r for r in rows if r['cohort'] == 'history'}
    result['project2']['historical_existing_pair_retention'] = {
        rule: sum(history_by_id[p['chosen']][rule] and history_by_id[p['rejected']][rule]
                  for p in pairs) for rule in ('keep_L', 'keep_P', 'keep_Z')}
    # Only new derived files are written; original snapshots, reports, rewards stay read-only.
    out.mkdir(exist_ok=True)
    for filename, obj in (('metrics.json', result), ('source-manifest.json', SOURCES)):
        with (out / filename).open('x') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
    with (out / 'trajectory-quality.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'output': str(out), 'rows': len(rows), 'sources': len(SOURCES),
                      'pairs': result['project2']['historical_existing_pair_retention'],
                      'issues': ISSUES}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
