"""Read-only evidence audit, frozen repository split, versioned portable exports."""
import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from .data import ROOT, VIEWS, digest, dump, dump_rows, encode, load_json, load_rows, tokenizer_for, visible


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    import numpy as np
    return {str(q): round(float(np.percentile(values, q)), 2) for q in (0, 25, 50, 75, 90, 95, 99, 100)}


def build(config, verify=True):
    source = ROOT / config['source_snapshot']
    rows = load_rows(source / 'continuations.jsonl')
    pairs = load_rows(source / 'preferences.jsonl')
    assert len(rows) == 855 and len(pairs) == 82
    assert len({r['sample_id'] for r in rows}) == len(rows)
    by_id = {r['sample_id']: r for r in rows}
    assert len({p['state_id'] for p in pairs}) == len(pairs)
    for pair in pairs:
        chosen, rejected = by_id[pair['chosen']], by_id[pair['rejected']]
        assert chosen['state_id'] == rejected['state_id'] == pair['state_id']
        assert chosen['task_id'] == rejected['task_id'] == pair['task_id']
        assert chosen['terminal_reward'] == 1 and rejected['terminal_reward'] == 0
        assert chosen['action_id'] != rejected['action_id']
    checked = {}
    checkpoints_checked = set()
    if verify:
        for r in rows:
            for f in r['verification']['files']:
                if f['path'] not in checked:
                    checked[f['path']] = sha(f['path'])
                assert checked[f['path']] == f['sha256'], f['path']
            # Re-read actual checkpoint state, action trace, patch and replay evidence.
            checkpoint = Path(r['checkpoint_path'])
            state = load_json(checkpoint / 'agent_state.json')
            from .data import clean_message
            n = len(state['messages'])
            assert [clean_message(m) for m in state['messages']] == [clean_message(m) for m in r['decision_context'][:n]]
            checkpoints_checked.add(r['checkpoint_fingerprint'])
            trace_path = next(f['path'] for f in r['verification']['files'] if f['path'].endswith('mini-swe-agent.trajectory.json'))
            trace = load_json(trace_path)['messages']
            assert [clean_message(m) for m in trace[:len(r['decision_context'])]] == [clean_message(m) for m in r['decision_context']]
            assert [clean_message(m) for m in trace[-len(r['suffix_messages']):]] == [clean_message(m) for m in r['suffix_messages']]
            reward_paths = [Path(f['path']) for f in r['verification']['files'] if f['path'].endswith('/reward.txt')]
            assert reward_paths, 'missing authoritative reward.txt'
            assert all(float(p.read_text().strip()) == r['terminal_reward'] for p in reward_paths)
            assert r['verification']['pristine_regrade_reward'] == r['terminal_reward']
            assert r['terminal_reward'] in (0, 1)
    repo_split = {repo: split for split, repos in config['split_repositories'].items() for repo in repos}
    assert len(repo_split) == sum(map(len, config['split_repositories'].values()))
    assert set(repo_split) == {r['repository'] for r in rows}
    split_of = {r['sample_id']: repo_split[r['repository']] for r in rows}
    # Fail closed on shared task, checkpoint, strict state, parent or identical trace.
    leakage = {}
    for key in ('task_id', 'repository', 'parent_run_id', 'checkpoint_fingerprint', 'state_id', 'trace', 'task_prompt', 'nonempty_patch'):
        buckets = defaultdict(set)
        for r in rows:
            if key == 'trace':
                value = digest(visible(r, 'full_suffix'))
            elif key == 'nonempty_patch':
                value = r['verification']['patch_sha256']
                if value == hashlib.sha256(b'').hexdigest():
                    continue
            else:
                value = r[key]
            buckets[value].add(split_of[r['sample_id']])
        overlap = [k for k, s in buckets.items() if len(s) > 1]
        leakage[key] = len(overlap)
        assert not overlap, f'cross-split leakage: {key}'
    # Same visible first action may have different terminal labels; retain and report.
    duplicates = defaultdict(list)
    for r in rows:
        duplicates[digest(visible(r, 'first_action'))].append(r)
    duplicate_groups = [g for g in duplicates.values() if len(g) > 1]
    token = tokenizer_for(config)
    version = digest({'source_sha256': sha(source / 'continuations.jsonl'), 'config': config,
                      'builder_sha256': sha(__file__), 'data_code_sha256': sha(Path(__file__).with_name('data.py'))})[:16]
    out = ROOT / config['dataset'] / version
    if out.exists():
        raise FileExistsError(f'Immutable dataset exists: {out}')
    out.mkdir(parents=True)
    task_summary = []
    for task in sorted({r['task_id'] for r in rows}):
        group = [r for r in rows if r['task_id'] == task]
        task_summary.append({'task_id': task, 'repository': group[0]['repository'],
                             'split': split_of[group[0]['sample_id']], 'rows': len(group),
                             'successes': sum(int(r['terminal_reward']) for r in group),
                             'parents': len({r['parent_run_id'] for r in group}),
                             'states': len({r['state_id'] for r in group}),
                             'pairs': sum(p['task_id'] == task for p in pairs)})
    summary = {'version': version, 'continuations': len(rows), 'tasks': len(task_summary),
               'repositories': len(repo_split), 'parents': len({r['parent_run_id'] for r in rows}),
               'checkpoints': len({r['checkpoint_fingerprint'] for r in rows}),
               'states': len({r['state_id'] for r in rows}), 'pairs': len(pairs),
               'verified_evidence_files': len(checked), 'checkpoints_rechecked': len(checkpoints_checked),
               'raw_traces_and_reward_files_rechecked': len(rows) if verify else 0, 'cross_split_overlap': leakage,
               'identical_first_action_input_groups': len(duplicate_groups),
               'conflicting_label_input_groups': sum(len({r['terminal_reward'] for r in g}) > 1 for g in duplicate_groups),
               'task_distribution': task_summary, 'splits': {}, 'token_lengths': {}}
    for split in ('train', 'validation', 'test'):
        group = [r for r in rows if split_of[r['sample_id']] == split]
        selected_pairs = [p for p in pairs if split_of[p['chosen']] == split]
        assert all(split_of[p['rejected']] == split for p in selected_pairs)
        dump_rows(out / f'{split}.pairs.jsonl', selected_pairs)
        summary['splits'][split] = {'rows': len(group), 'successes': sum(int(r['terminal_reward']) for r in group),
                                    'tasks': len({r['task_id'] for r in group}),
                                    'repositories': len({r['repository'] for r in group}), 'pairs': len(selected_pairs)}
        for view in VIEWS:
            exported, lengths = [], []
            input_counts = Counter((r['task_id'], digest(visible(r, view))) for r in group if visible(r, view) is not None)
            task_counts = Counter(task for task, _ in input_counts)
            available_count = sum(count for count in input_counts.values())
            for r in group:
                inp = visible(r, view)
                if inp is None:
                    continue
                enc = encode(inp, token, config)
                lengths.append(enc)
                exported.append({
                    'schema': 'tc-example-v1', 'sample_id': r['sample_id'], 'task_id': r['task_id'],
                    'repository': r['repository'], 'parent_run_id': r['parent_run_id'],
                    'state_id': r['state_id'], 'checkpoint_fingerprint': r['checkpoint_fingerprint'],
                    'action_id': r['action_id'], 'view': view, 'input': inp,
                    'label': int(r['terminal_reward']),
                    # Equal total weight per task, normalized to mean 1. No class balancing
                    # (class weights would change the probability estimand).
                    'sample_weight': available_count / (len(task_counts) * task_counts[r['task_id']] * input_counts[(r['task_id'], digest(inp))]),
                    'source': {'snapshot': config['source_snapshot'], 'record': r['source'],
                               'patch_sha256': r['verification']['patch_sha256'],
                               'reward_scope': r['reward_scope']},
                    'diagnostics_only': {'final_patch_present': r['verification']['patch_sha256'] != hashlib.sha256(b'').hexdigest(),
                                         'final_calls': r['usage']['calls'], 'termination': r['termination']},
                    'tokenization': {k: v for k, v in enc.items() if k not in ('input_ids', 'attention_mask')}})
            dump_rows(out / f'{split}.{view}.jsonl', exported)
            summary['token_lengths'][f'{split}.{view}'] = {
                'n': len(lengths), 'original': stats([x['original_tokens'] for x in lengths]),
                'kept': stats([x['kept_tokens'] for x in lengths]),
                'truncated': sum(x['original_tokens'] > x['kept_tokens'] for x in lengths),
                'anchor_truncated': sum(x['anchor_truncated'] for x in lengths),
                'action_truncated': sum(x['action_truncated'] for x in lengths)}
    dump(out / 'config.json', config)
    dump(out / 'manifest.json', {'source_files': {p.name: sha(p) for p in (source / 'continuations.jsonl', source / 'preferences.jsonl')},
                                 'files': {p.name: sha(p) for p in sorted(out.glob('*.jsonl')) + [out / 'config.json']},
                                 'split_assignments': {r['sample_id']: split_of[r['sample_id']] for r in rows}})
    dump(out / 'summary.json', summary)
    # Pointer lives only in new training namespace, never touches historical CURRENT.
    dump(ROOT / config['dataset'] / 'CURRENT.json', {'version': version})
    dump(ROOT / 'reports/training-data-summary.json', summary)
    dump(ROOT / 'training/split-manifest.json', {'version': version, 'tasks': task_summary,
                                                'repositories': config['split_repositories'], 'cross_split_overlap': leakage})
    print(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='training/config.json')
    parser.add_argument('--skip-evidence-verification', action='store_true', help='Development only; not formal acceptance')
    args = parser.parse_args()
    build(load_json(args.config), not args.skip_evidence_verification)
