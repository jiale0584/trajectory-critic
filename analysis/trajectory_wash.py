"""Evidence-local, outcome-blind trajectory rubric and pair-safe selection.

No model, executor or provider imports. Scores describe observable process proxies,
not semantic correctness, causal credit, or an estimate of task success.
"""
from collections import Counter, defaultdict
import hashlib
import json
import re
from statistics import mean

VERSION = 'trajectory-wash-v1.1'
RUBRIC = {
    'version': VERSION, 'scale': [0, 100], 'aggregation': 'equal mean of available dimensions',
    'tool_execution': '1 - (format/command-unavailable + .5*timeout)/observed events; ordinary test/nonzero feedback not penalized',
    'edit_evidence': 'fraction of recognizable destructive edits with an explicitly read target before the action; missing prefix/unknown targets => unknown',
    'test_feedback': 'per failed test/probe: same exact command later rc0=1, later read/edit attempt=.5, neither=0; no failed probe => unknown',
    'verifiability': 'half feedback alignment + half independent grade availability (not its outcome)',
    'default_selection': {'min_score': 60, 'min_evidence': .75, 'pair_mode': 'expand'},
    'unknowns': ['semantic task/patch consistency', 'causal root cause', 'unobserved future behavior'],
}
PATH = re.compile(r'(?<![\w.])((?:[\w.-]+/)*[\w.-]+\.(?:py|go|tsx?|jsx?|rs|java|c|cpp|h|sh|json|ya?ml|toml|scss|css))\b')
READ = re.compile(r'\b(cat|nl|head|tail|less)\s|\bsed\s+(?!-[^\s]*i\b)')
EDIT = re.compile(r'\bsed\s+-[^\s]*i|\bapply_patch\b|\bpatch\s|\.write_text\s*\(|open\([^\n]*,[\s]*[\x27\x22][wa]')
TEST = re.compile(r'(?:^|&&|\|\||;|\n)\s*(?:cd\s+[^;&\n]+&&\s*)?(?:(?:python[\d.]*\s+-m\s+)?(?:pytest|unittest|tox)\b|(?:npm|yarn|pnpm|go|make|cargo)\s+test\b|python[\d.]*\s+(?:[^\s;&]*/)?(?:test_|repro)[^\s;&]*\.py\b)')
FORMAT = ('Tool call error:', 'Format error:', 'Your previous response reached the output token limit')


def command_facts(command):
    """Conservative lexical proxies, never shell execution or semantic parsing."""
    paths = {p.removeprefix('./') for p in PATH.findall(command)}
    creation = bool(re.search(r'\bcat\s*(?:>|<<)', command))
    edit = bool(EDIT.search(command)) or creation
    destructive_paths = set()
    # Score only explicit existing-file edit syntax. A newly generated repro or
    # Python open(...,'w') need not have any prior read; creation is not a violation.
    for segment in re.split(r'&&|\|\||\n', command):
        if re.search(r'(?:^|;)\s*sed\s+-[^\s]*i\b', segment):
            targets = PATH.findall(segment)
            if targets:
                destructive_paths.add(targets[-1].removeprefix('./'))
    destructive_paths.update(p.removeprefix('./') for p in re.findall(r'^\*\*\* Update File:\s*(\S+)', command, re.M))
    return {'paths': paths, 'destructive_paths': destructive_paths, 'edit': edit,
            'read': bool(READ.search(command)) and not edit,
            'test': bool(TEST.search(command)), 'submit': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in command}


def actions(message):
    extra = message.get('extra') or {}
    if extra.get('actions'):
        return [a['command'] for a in extra['actions'] if isinstance(a.get('command'), str)]
    commands = []
    for call in message.get('tool_calls') or []:
        try:
            args = call['function']['arguments']
            args = json.loads(args) if isinstance(args, str) else args
            if isinstance(args.get('command'), str):
                commands.append(args['command'])
        except (KeyError, ValueError, TypeError):
            continue
    return commands


def feedback(message):
    """Use model-visible feedback, not untruncated provider raw_output."""
    text = message.get('content') or ''
    if message.get('role') == 'tool':
        try:
            o = json.loads(text)
            if isinstance(o, dict):
                return o.get('returncode'), '\n'.join(str(o[k]) for k in ('output', 'output_head', 'output_tail') if k in o), str(o.get('exception_info') or '')
        except (ValueError, TypeError):
            pass
    if message.get('role') == 'user':
        match = re.match(r'(?:<exception>.*?</exception>\s*)?(?:<returncode>)(-?\d+)</returncode>', text, re.S)
        if match:
            exception = re.search(r'<exception>(.*?)</exception>', text, re.S)
            return int(match[1]), text[match.end():], exception[1] if exception else ''
    return None


def normalize(messages):
    """Ordered action/observation events; explicit alignment/unknowns are retained."""
    events, pending = [], []
    for i, message in enumerate(messages):
        role = message.get('role')
        if role == 'assistant':
            for command in actions(message):
                e = {'message': i, 'feedback_message': None, 'command': command,
                     'returncode': None, 'output': '', 'exception': '', 'format_error': False}
                events.append(e)
                pending.append(e)
        elif role in ('user', 'tool'):
            text = message.get('content') or ''
            if role == 'user' and text.startswith(FORMAT):
                events.append({'message': i, 'feedback_message': i, 'command': '', 'returncode': None,
                               'output': text, 'exception': '', 'format_error': True})
                continue
            observed = feedback(message)
            if observed is not None:
                if pending:
                    e = pending.pop(0)
                else:
                    # Leading orphan feedback may belong to a saved prefix.
                    e = {'message': None, 'command': '', 'format_error': False}
                    events.append(e)
                e.update(feedback_message=i, returncode=observed[0], output=observed[1], exception=observed[2])
                # Automatic tests are environment observations, not invented
                # Actor generations. Read only the marker actually shown to it.
                from training.test_in_loop import test_in_loop_feedback
                automatic = test_in_loop_feedback(e['output'])
                if automatic:
                    e['output'] = e['output'].split('<test_in_loop>', 1)[0]
                    for test in automatic.get('tests', []):
                        events.append(dict(message=i, feedback_message=i, command=test['command'],
                            returncode=test.get('returncode'), output=test.get('output', ''),
                            exception=test.get('exception_info', ''), format_error=False,
                            origin='test_in_loop', trigger=test.get('trigger'), seconds=test.get('seconds')))
    return events


def diagnose(events, prefix_events=(), prefix_available=True, grade_available=False, trace_available=True):
    """No reward parameter. Action judgments only use observations preceding them.

    Utilization and execution outcomes are retrospective, with feedback time stated;
    they never rewrite an earlier decision's prior-evidence annotations.
    """
    read_paths = set()
    for e in prefix_events:
        f = command_facts(e['command'])
        if f['read'] and e.get('returncode') == 0:
            read_paths.update(f['paths'])
    notes, action_evidence, tests, read_observations = [], [], [], []
    edits_known, edits_supported = 0, 0
    known, dispatched, invalid, unavailable, timeouts = 0, 0, 0, 0, 0
    previous = None
    for n, e in enumerate(events):
        command, output, rc = e['command'], e['output'], e['returncode']
        f = command_facts(command)
        if e.get('origin') == 'test_in_loop':
            f['test'] = True
        def note(kind, certainty, attribution, reason, ref=None):
            notes.append({'event': n, 'message': e.get('message'),
                          'as_of_message': e.get('feedback_message') if ref is None else e.get('message'),
                          'kind': kind, 'certainty': certainty, 'attribution': attribution,
                          'evidence': reason[:500], 'prior_event': ref})
        if command:
            dispatched += 1
            for when, paths in read_observations:
                if when is not None and e.get('message') is not None and when < e['message']:
                    read_paths.update(paths)
            supported = bool(f['destructive_paths'] & read_paths)
            # These fields are frozen before examining this action's feedback.
            action_evidence.append({'event': n, 'message': e.get('message'),
                'origin': e.get('origin', 'actor'),
                'command': command[:2000],
                'read_targets_before_action': sorted(f['paths'] & read_paths),
                'assessable_destructive_targets': sorted(f['destructive_paths']),
                'recognized_edit': f['edit'], 'recognized_test': f['test'],
                'edit_prior_read_supported': supported if f['destructive_paths'] and prefix_available else None})
            if f['destructive_paths'] and prefix_available:
                edits_known += 1
                edits_supported += supported
                if not supported:
                    note('edit_without_prior_read_evidence', 'inferred', 'unknown',
                         'No explicit target read observed before this destructive-edit-like command; semantic relevance unknown: ' + command, n)
            # A response attempt is observable, but not proof that it repairs a test.
            if f['read'] or f['edit']:
                for t in tests:
                    if t['pass_event'] is None and t['feedback_message'] < e['message']:
                        t['attempts'].append(n)
            if (previous and previous['command'] == command and previous.get('returncode') not in (None, 0)
                    and previous.get('feedback_message') is not None and previous['feedback_message'] < e['message']):
                note('repeat_after_nonzero', 'observed', 'unknown',
                     'Exact consecutive dispatched command repeated after nonzero feedback: ' + command, previous['event'])
                if not f['test'] and not f['edit']:
                    note('possible_feedback_ignored', 'inferred', 'model_behavior_candidate',
                         'Unchanged non-test/non-edit command immediately retried; retry may still be intentional.', previous['event'])
        if e['format_error']:
            invalid += 1
            note('invalid_model_action', 'observed', 'model_behavior', output)
        if type(rc) is int:
            known += 1
            if rc != 0:
                note('tool_nonzero', 'observed', 'unknown', f'returncode={rc}; {output}')
            if rc != 0 and re.search(r'command not found|: not found\b|No such file or directory', output):
                unavailable += 1
                note('command_or_path_unavailable', 'observed', 'unknown', output)
            if e['exception']:
                note('tool_exception', 'observed', 'mixed_or_unknown', e['exception'])
            if re.search(r'timed?\s*out|Timeout', e['exception'], re.I):
                timeouts += 1
                note('tool_timeout', 'observed', 'mixed_or_unknown', e['exception'])
            if f['test'] and rc != 0:
                tests.append({'event': n, 'command': command, 'feedback_message': e['feedback_message'], 'attempts': [], 'pass_event': None})
                note('test_or_probe_nonzero', 'observed', 'unknown', output)
            if f['test'] and rc == 0:
                for t in tests:
                    if t['command'] == command and t['pass_event'] is None and t['feedback_message'] < e['message']:
                        t['pass_event'] = n
        if f['read'] and rc == 0:
            read_observations.append((e['feedback_message'], f['paths']))
        if command:
            previous = dict(e, event=n)
    for t in tests:
        if t['pass_event'] is None:
            notes.append({'event': t['event'], 'message': events[t['event']].get('message'),
                'as_of_message': 'trajectory_end', 'kind': 'unresolved_test_feedback',
                'certainty': 'observed', 'attribution': 'unknown', 'prior_event': None,
                'evidence': 'No later zero-return rerun of the same exact test/probe command; intervening inspection/edit attempts=' + str(len(t['attempts']))})
            if not t['attempts'] and any(e['command'] and e.get('message') is not None and e['message'] > t['feedback_message'] for e in events):
                notes.append({'event': t['event'], 'message': events[t['event']].get('message'),
                    'as_of_message': 'trajectory_end', 'kind': 'possible_test_feedback_ignored',
                    'certainty': 'inferred', 'attribution': 'model_behavior_candidate', 'prior_event': None,
                    'evidence': 'Subsequent actions exist but no recognized inspection/edit or passing exact rerun; lexical detector may miss a valid response.'})
    alignment = known / dispatched if dispatched else 0
    dims = {
        'tool_execution': {'score': max(0, 1 - (invalid + unavailable + .5*timeouts) / max(1, dispatched + invalid)) if known or invalid else None,
                           'support': {'actions': dispatched, 'invalid_actions': invalid, 'unavailable': unavailable, 'timeouts': timeouts}},
        'edit_evidence': {'score': edits_supported / edits_known if edits_known else None,
                          'support': {'prior_read_supported': edits_supported, 'assessable_edits': edits_known},
                          'limitation': 'Lexical prior-read proxy; does not certify task relevance or patch correctness.'},
        'test_feedback': {'score': mean(1 if t['pass_event'] is not None else .5 if t['attempts'] else 0 for t in tests) if tests else None,
                          'support': tests, 'limitation': 'Same-command rc0 is not full-suite verification; read/edit is only a response attempt.'},
        'verifiability': {'score': .5*min(1, alignment) + .5*bool(grade_available) if trace_available else None,
                          'support': {'known_feedback': known, 'actions': dispatched, 'independent_grade_available': grade_available}},
    }
    values = [d['score'] for d in dims.values() if d['score'] is not None]
    error_notes = [x for x in notes if x['kind'] in ('invalid_model_action', 'tool_nonzero', 'tool_exception')]
    onset = min(error_notes, key=lambda x: x['as_of_message'] if type(x['as_of_message']) is int else float('inf')) if error_notes else None
    return {'rubric_version': VERSION, 'score': round(100*mean(values), 6) if values else None,
            'dimension_coverage': len(values)/4, 'feedback_coverage': min(1, alignment),
            'dimensions': dims, 'unknown_dimensions': [k for k, v in dims.items() if v['score'] is None],
            'semantic_consistency': 'unknown', 'causal_root_cause': 'unknown',
            'failure_onset': onset, 'onset_is_causal': False,
            'diagnostics': notes, 'action_evidence': action_evidence,
            'event_count': len(events),
            'error_types': sorted({x['kind'] for x in notes}),
            'content_fingerprint': hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()}


def select(rows, pairs, min_score=60, min_evidence=.75, pair_mode='expand',
           exclude_errors=(), cohort=None, repository=None, group_by='repository', max_per_group=None,
           require_label=False, limit=None):
    """Atomic connected pair components. Hard evidence filters cannot be rescued.

    Score is a soft filter in expand mode; companions below threshold are explicit.
    Group/global caps are strict, never silently exceeded to retain pairs.
    """
    by_id = {r['id']: r for r in rows}
    parent = {i: i for i in by_id}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    missing = set()
    for p in pairs:
        a, b = p['chosen'], p['rejected']
        if a not in parent or b not in parent:
            missing.update(x for x in (a, b) if x in parent)
        else:
            parent[root(a)] = root(b)
    components = defaultdict(list)
    for r in rows:
        components[root(r['id'])].append(r)
    def hard(r):
        q = r['quality']
        return (r['id'] not in missing and q['score'] is not None and q['feedback_coverage'] >= min_evidence
                and not set(exclude_errors).intersection(q['error_types'])
                and (cohort is None or r['cohort'] == cohort)
                and (repository is None or r['repository'] == repository)
                and (not require_label or r['label']['reliable']))
    def soft(r):
        return r['quality']['score'] >= min_score
    units = sorted(components.values(), key=lambda g: (-mean(r['quality']['score'] or 0 for r in g), min(r['id'] for r in g)))
    kept, reasons, group_counts = [], {}, Counter()
    for unit in units:
        if not all(hard(r) for r in unit):
            continue
        if not (any(soft(r) for r in unit) if pair_mode == 'expand' else all(soft(r) for r in unit)):
            continue
        counts = Counter((r['cohort'], r[group_by]) for r in unit)
        if max_per_group is not None and any(group_counts[k]+v > max_per_group for k, v in counts.items()):
            continue
        if limit is not None and len(kept)+len(unit) > limit:
            continue
        for r in unit:
            kept.append(r)
            reasons[r['id']] = 'quality_threshold' if soft(r) else 'pair_companion_below_threshold'
        group_counts.update(counts)
    ids = {r['id'] for r in kept}
    kept_pairs = [p for p in pairs if p['chosen'] in ids and p['rejected'] in ids]
    assert not any((p['chosen'] in ids) != (p['rejected'] in ids) for p in pairs)
    return sorted(kept, key=lambda r: (-(r['quality']['score'] or 0), r['id'])), kept_pairs, reasons


def summary(selected, original, pairs):
    ids = {r['id'] for r in selected}
    labels = [r for r in selected if r['label']['reliable']]
    original_labels = [r for r in original if r['label']['reliable']]
    success = sum(r['label']['reward'] == 1 for r in labels)
    failure = sum(r['label']['reward'] == 0 for r in labels)
    def ratio(n, d):
        return n/d if d else None
    relevant = [p for p in pairs if p['chosen'] in {r['id'] for r in original}]
    return {'n': len(selected), 'retention': ratio(len(selected), len(original)),
            'success': success, 'failure': failure, 'unscored': len(selected)-len(labels),
            'label_coverage': ratio(len(labels), len(selected)),
            'success_label_retention': ratio(success, sum(r['label']['reward'] == 1 for r in original_labels)),
            'failure_label_retention': ratio(failure, sum(r['label']['reward'] == 0 for r in original_labels)),
            'success_rate_scored_subset': ratio(success, len(labels)),
            'pairs': sum(p['chosen'] in ids and p['rejected'] in ids for p in relevant),
            'pair_retention': ratio(sum(p['chosen'] in ids and p['rejected'] in ids for p in relevant), len(relevant)),
            'dangling_pairs': sum((p['chosen'] in ids) != (p['rejected'] in ids) for p in relevant),
            'tasks': len({r['task'] for r in selected}), 'repositories': len({r['repository'] for r in selected}),
            'mean_quality': mean(r['quality']['score'] for r in selected if r['quality']['score'] is not None) if any(r['quality']['score'] is not None for r in selected) else None,
            'observed_flags': dict(Counter(d['kind'] for r in selected for d in r['quality']['diagnostics'] if d['certainty'] == 'observed')),
            'inferred_flags': dict(Counter(d['kind'] for r in selected for d in r['quality']['diagnostics'] if d['certainty'] == 'inferred'))}
