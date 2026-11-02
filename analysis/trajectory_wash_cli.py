"""Offline CLI: python3 -B -m analysis.trajectory_wash_cli --help."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from analysis.portfolio_offline import historical, events_feature, EMPTY
from analysis.trajectory_wash import RUBRIC, VERSION, normalize, diagnose, select, summary

ROOT = Path(__file__).resolve().parents[1]


class Reader:
    def __init__(self):
        self.manifest = {}
        self.issues = []

    def track(self, path):
        path = Path(path).resolve()
        if str(path) not in self.manifest:
            h = hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(1024*1024), b''):
                    h.update(chunk)
            self.manifest[str(path)] = {'sha256': h.hexdigest(), 'bytes': path.stat().st_size}
        return path

    def load(self, path):
        return json.loads(self.track(path).read_text())

    def lines(self, path):
        with self.track(path).open() as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    yield line_no, json.loads(line)
                except (ValueError, TypeError) as exc:
                    self.issues.append({'source': str(path), 'line': line_no, 'error': str(exc)})

    def csv(self, path):
        with self.track(path).open(newline='') as f:
            return list(csv.DictReader(f))


def new_directory(path):
    path = Path(path).resolve()
    allowed = (ROOT / 'reports/trajectory-wash').resolve()
    if not path.is_relative_to(allowed) or path == allowed:
        raise ValueError('Output must be a NEW subdirectory of reports/trajectory-wash/')
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite {path}')
    path.mkdir(parents=True)
    return path


def save(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def save_lines(path, rows):
    with Path(path).open('x') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def code_manifest(reader):
    for name in ('analysis/trajectory_wash.py', 'analysis/trajectory_wash_cli.py',
                 'analysis/portfolio_offline.py', 'training/data.py'):
        reader.track(ROOT / name)


def evaluate(args):
    out = new_directory(args.output_dir)
    reader = Reader()
    code_manifest(reader)
    save(out / 'rubric.json', RUBRIC)  # fixed before inspecting evaluation output
    pairs = [p for _, p in reader.lines(args.snapshot / 'preferences.jsonl')]
    rows, seen = [], set()
    for line, raw in reader.lines(args.snapshot / 'continuations.jsonl'):
        try:
            base = historical(raw)  # reuse existing baseline/label definitions
            first = next(i for i, m in enumerate(raw['suffix_messages']) if m.get('role') == 'assistant')
            events = normalize(raw['suffix_messages'][first:])
            for e in events:
                for key in ('message', 'feedback_message'):
                    if e.get(key) is not None:
                        e[key] += first
            quality = diagnose(events, normalize(raw['decision_context']), grade_available=base['reliable_label'])
            row = {'schema': VERSION, 'id': raw['sample_id'], 'cohort': 'history',
                   'task': raw['task_id'], 'repository': raw['repository'],
                   'state_id': raw['state_id'], 'parent_run_id': raw['parent_run_id'],
                   'source': {'path': str(args.snapshot / 'continuations.jsonl'), 'line': line,
                              'original_source': raw['source']},
                   'label': {'reward': raw['terminal_reward'], 'reliable': base['reliable_label']},
                   'baseline': {'nonempty_patch': base['nonempty_patch'],
                                'zero_returncodes': base['tool_records'] > 0 and base['known_returncodes'] == base['tool_records'] and base['nonzero_events'] == 0},
                   'quality': quality}
            if row['id'] in seen:
                raise ValueError('duplicate trajectory id')
            seen.add(row['id'])
            rows.append(row)
        except (KeyError, ValueError, TypeError, StopIteration) as exc:
            reader.issues.append({'source': str(args.snapshot), 'line': line, 'error': str(exc)})
    abdir = ROOT / 'reports/mini-coder-agentic-rl-004'
    unscored = {r['run_id']: r for r in reader.csv(abdir / 'offline-training-unscored-ledger.csv')}
    for ledger in reader.csv(abdir / 'offline-rollout-ledger.csv'):
        if ledger['batch'] not in {f'{a}-{i}' for a in 'AB' for i in range(1, 5)}:
            continue
        try:
            source = ROOT / ledger['source']
            result = reader.load(source)
            trajectory = source.parent / 'trajectory.json'
            trace = reader.load(trajectory) if trajectory.exists() else None
            events = normalize(trace['messages']) if trace else []
            toolfile = source.parent / 'sandbox/tools.jsonl'
            tools = [r for _, r in reader.lines(toolfile)] if toolfile.exists() else []
            feature = events_feature([r.get('result', {}) for r in tools])
            reliable = (result.get('status') == 'scored' and result.get('evaluation', {}).get('valid') is True
                        and result.get('reward') in (0, 1) and str(result.get('reward')) == ledger['reward'])
            quality = diagnose(events, prefix_available=True, grade_available=reliable, trace_available=trace is not None)
            quality['tool_log_alignment'] = {'tool_log_records': len(tools),
                'trace_known_feedback': sum(type(e['returncode']) is int for e in events),
                'same_count': len(tools) == sum(type(e['returncode']) is int for e in events)}
            quality['external_diagnostics'] = []
            if ledger['run_id'] in unscored:
                u = unscored[ledger['run_id']]
                quality['external_diagnostics'].append({'kind': u['category'], 'certainty': 'observed',
                    'attribution': u['attribution'], 'evidence': u['exception_tail'],
                    'source': 'reports/mini-coder-agentic-rl-004/offline-training-unscored-ledger.csv',
                    'rescore_feasibility': u['rescore_feasibility']})
                quality['error_types'] = sorted(set(quality['error_types']) | {u['category']})
                if quality['failure_onset'] is None:
                    quality['failure_onset'] = dict(quality['external_diagnostics'][0], as_of_message='external_phase_only', event=None)
            row = {'schema': VERSION, 'id': ledger['run_id'], 'cohort': 'formal_ab',
                   'task': ledger['task'], 'repository': ledger['repo'], 'arm': ledger['batch'][0],
                   'source': {'path': str(source), 'trajectory': str(trajectory), 'tools': str(toolfile)},
                   'label': {'reward': result.get('reward'), 'reliable': reliable},
                   'baseline': {'nonempty_patch': bool(ledger['patch_sha256'] and ledger['patch_sha256'] != EMPTY),
                                'zero_returncodes': feature['tool_records'] > 0 and feature['known_returncodes'] == feature['tool_records'] and feature['nonzero_events'] == 0},
                   'quality': quality}
            if row['id'] in seen:
                raise ValueError('duplicate trajectory id')
            seen.add(row['id'])
            rows.append(row)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reader.issues.append({'id': ledger['run_id'], 'source': ledger['source'], 'error': str(exc)})
    valid_pairs = []
    by_id = {r['id']: r for r in rows}
    for pair in pairs:
        a, b = by_id.get(pair['chosen']), by_id.get(pair['rejected'])
        if a and b and a['state_id'] == b['state_id'] == pair['state_id'] and a['task'] == b['task'] == pair['task_id']:
            valid_pairs.append(pair)
        else:
            reader.issues.append({'pair': pair['state_id'], 'error': 'missing/unaligned pair; quarantine both present endpoints'})
            for endpoint in (a, b):
                if endpoint is not None:
                    endpoint['quality']['feedback_coverage'] = 0
                    endpoint['quality']['error_types'].append('input_pair_anomaly')
            # Keep missing pair relation too so selection fails closed for its surviving side.
            valid_pairs.append(pair)
    save_lines(out / 'evaluation.jsonl', rows)
    save_lines(out / 'preferences.jsonl', valid_pairs)
    save(out / 'source-manifest.json', reader.manifest)
    save(out / 'quarantine.json', reader.issues)
    save(out / 'summary.json', {'version': VERSION, 'rows': len(rows), 'cohorts': dict(Counter(r['cohort'] for r in rows)),
                               'sources': len(reader.manifest), 'quarantine': len(reader.issues)})
    print(json.dumps({'output': str(out), 'rows': len(rows), 'sources': len(reader.manifest), 'quarantine': len(reader.issues)}))


def read_evaluation(args):
    reader = Reader()
    rows = [r for _, r in reader.lines(args.input)]
    pairs = [r for _, r in reader.lines(args.pairs)]
    if reader.issues:
        raise ValueError('Derived evaluation input is corrupt: ' + str(reader.issues))
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate evaluation IDs')
    return rows, pairs, reader


def selection(args):
    rows, pairs, reader = read_evaluation(args)
    kwargs = dict(min_score=args.min_score, min_evidence=args.min_evidence, pair_mode=args.pair_mode,
                  exclude_errors=args.exclude_error, cohort=args.cohort, repository=args.repository,
                  group_by=args.group_by, max_per_group=args.max_per_group, require_label=args.require_label, limit=args.limit)
    chosen, chosen_pairs, reasons = select(rows, pairs, **kwargs)
    if args.format == 'critic-full-suffix' and any(r['cohort'] != 'history' or not r['label']['reliable'] for r in chosen):
        raise ValueError('critic-full-suffix requires --cohort history --require-label')
    out = new_directory(args.output_dir)
    save_lines(out / 'selected.jsonl', [dict(r, selection_reason=reasons[r['id']]) for r in chosen])
    save_lines(out / 'preferences.jsonl', chosen_pairs)  # existing chosen/rejected/state schema
    if args.format == 'critic-full-suffix':
        from training.data import visible
        ids = {r['id'] for r in chosen}
        records = []
        for _, raw in reader.lines(args.snapshot / 'continuations.jsonl'):
            if raw['sample_id'] in ids:
                records.append({'sample_id': raw['sample_id'], 'input': visible(raw, 'full_suffix'),
                    'label': raw['terminal_reward'], 'sample_weight': 1.0,
                    'quality': next(r['quality'] for r in chosen if r['id'] == raw['sample_id'])})
        save_lines(out / 'critic-full-suffix.jsonl', records)
    save(out / 'selection.json', {'policy': kwargs, 'format': args.format,
        'summary': summary(chosen, rows, pairs), 'reasons': dict(Counter(reasons.values())),
        'source_manifest': reader.manifest})
    print(json.dumps({'output': str(out), **summary(chosen, rows, pairs)}, ensure_ascii=False))


def benchmark(args):
    rows, pairs, reader = read_evaluation(args)
    out = new_directory(args.output_dir)
    results = {}
    for cohort in ('history', 'formal_ab'):
        original = [r for r in rows if r['cohort'] == cohort]
        methods = {'A_all': original}
        methods['B_patch'] = [r for r in original if r['label']['reliable'] and r['baseline']['nonempty_patch']]
        methods['B_zero'] = [r for r in methods['B_patch'] if r['baseline']['zero_returncodes']]
        methods['C_quality_no_pair_closure'], _, _ = select(original, [], **RUBRIC['default_selection'])
        methods['C_quality_atomic'], _, _ = select(original, pairs, **RUBRIC['default_selection'])
        methods['C_quality_patch_budget'], _, _ = select(original, pairs, limit=len(methods['B_patch']), **RUBRIC['default_selection'])
        # Fairness diagnostic: effect of pair completion alone on each simple filter.
        for method in ('B_patch', 'B_zero'):
            ids = {r['id'] for r in methods[method]}
            changed = True
            while changed:
                old = len(ids)
                for p in pairs:
                    if p['chosen'] in ids or p['rejected'] in ids:
                        ids.update((p['chosen'], p['rejected']))
                changed = old != len(ids)
            methods[method+'_pair_expanded'] = [r for r in original if r['id'] in ids]
        results[cohort] = {name: summary(rs, original, pairs) for name, rs in methods.items()}
    save(out / 'comparison.json', results)
    # Deterministic content-based high/low cases; label never drives case ranking.
    examples = []
    for cohort in ('history', 'formal_ab'):
        candidates = [r for r in rows if r['cohort'] == cohort and r['quality']['score'] is not None and r['quality']['action_evidence']]
        ranked = sorted(candidates, key=lambda r: (r['quality']['score'], r['id']))
        high = sorted(candidates, key=lambda r: (-r['quality']['score'], -len(r['quality']['diagnostics']), r['id']))
        for tier, rs in [('low', ranked[:2]), ('high', high[:2])]:
            for r in rs:
                examples.append(dict(r, example_tier=tier))
    save_lines(out / 'cases.jsonl', examples)
    save(out / 'source-manifest.json', reader.manifest)
    for cohort, methods in results.items():
        print(cohort, json.dumps({k: {f: v[f] for f in ('n', 'success', 'failure', 'unscored', 'pairs', 'tasks', 'repositories')} for k, v in methods.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    default_snapshot = ROOT / 'data/0b543e15ef46e1a5'
    p = sub.add_parser('evaluate', help='normalize raw evidence and score (no execution)')
    p.add_argument('--snapshot', type=Path, default=default_snapshot)
    p.add_argument('--output-dir', type=Path, required=True)
    p.set_defaults(func=evaluate)
    for command, func in [('select', selection), ('benchmark', benchmark)]:
        p = sub.add_parser(command)
        p.add_argument('--input', type=Path, required=True)
        p.add_argument('--pairs', type=Path, required=True)
        p.add_argument('--output-dir', type=Path, required=True)
        p.set_defaults(func=func)
        if command == 'select':
            p.add_argument('--min-score', type=float, default=60)
            p.add_argument('--min-evidence', type=float, default=.75)
            p.add_argument('--pair-mode', choices=['drop', 'expand'], default='expand')
            p.add_argument('--exclude-error', action='append', default=[])
            p.add_argument('--cohort', choices=['history', 'formal_ab'])
            p.add_argument('--repository')
            p.add_argument('--group-by', choices=['task', 'repository'], default='repository')
            p.add_argument('--max-per-group', type=int)
            p.add_argument('--limit', type=int)
            p.add_argument('--require-label', action='store_true')
            p.add_argument('--format', choices=['references', 'critic-full-suffix'], default='references')
            p.add_argument('--snapshot', type=Path, default=default_snapshot)
    args = parser.parse_args()
    for key in ('max_per_group', 'limit'):
        if getattr(args, key, None) is not None and getattr(args, key) < 1:
            parser.error(key + ' must be positive')
    if hasattr(args, 'min_score') and not (0 <= args.min_score <= 100 and 0 <= args.min_evidence <= 1):
        parser.error('min-score must be 0..100, min-evidence 0..1')
    args.func(args)


if __name__ == '__main__':
    main()
