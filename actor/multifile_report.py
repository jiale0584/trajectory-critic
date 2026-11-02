"""Inspect/export real multifile evidence and independently replay final trees."""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from .checkpoint import verify
from .repo_environment import ROOT, HARNESS, extract, grade, safe_path, snapshot
from .schema import digest, file_sha, validate, write_new


def replay_tree(state, work, task, blobs):
    extract(ROOT / task['source_cache'], task['revision'], work)
    for path in sorted(work.rglob('*'), reverse=True):
        relative = str(path.relative_to(work))
        if (path.is_file() or path.is_symlink()) and relative not in state['files']:
            path.unlink()
    for relative, entry in state['files'].items():
        path = safe_path(work, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        if entry['type'] == 'symlink':
            if path.exists():
                path.unlink()
            path.symlink_to(entry['target'])
        else:
            if not path.exists() or file_sha(path) != entry['sha256']:
                source = blobs / entry['sha256']
                if file_sha(source) != entry['sha256']:
                    raise ValueError('candidate source blob corrupted')
                shutil.copyfile(source, path)
            path.chmod(entry['mode'])
    if snapshot(work) != state:
        raise ValueError('replayed final worktree differs from recorded actual state')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--export', type=Path)
    parser.add_argument('--regrade', action='store_true')
    parser.add_argument('--freeze-directory', type=Path)
    args = parser.parse_args()
    source = args.run / ('steps.jsonl' if (args.run / 'result.json').exists() else 'decisions.pending.jsonl')
    steps = [json.loads(line) for line in source.read_text().splitlines()]
    for s in steps:
        validate(s)
        print(json.dumps({'episode_id': s['episode_id'], 'step_id': s['step_id'],
            'raw_assistant_text': s['raw_assistant_text'], 'action': s['actual_tool_arguments'],
            'status': s['tool_output_evidence'][0]['status'],
            'stderr': s['tool_output_evidence'][0]['stderr'], 'reward': s['terminal_reward']}, ensure_ascii=False))
    regraded = []
    if args.regrade:
        manifest = json.loads((args.run / 'experiment.json').read_text())
        frozen = manifest['freeze']
        if (file_sha(HARNESS) != frozen['harness_sha256']
            or file_sha(ROOT / 'actor/repo_environment.py') != frozen['executor_sha256']
            or steps[0]['decision_anchor_payload']['environment']['runtime']['python'] != sys.version):
            raise ValueError('regrade requires frozen harness/executor and Python identity')
        tasks = {t['task_id']: t for t in manifest['tasks']}
        episodes = json.loads((args.run / 'episodes.json').read_text())
        for episode in episodes:
            with tempfile.TemporaryDirectory(prefix='tc-repo-offline-replay-') as temporary:
                work = Path(temporary)
                task = tasks[episode['task_id']]
                replay_tree(episode['final_environment'], work, task, args.run / 'blobs')
                result = grade(work, task, 'private')
            if result['status'] != 'graded' or result['reward'] != episode['reward']:
                raise ValueError('independent pristine regrade differs')
            regraded.append({'episode_id': episode['episode_id'], **result})
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for path in args.run.iterdir():
            if path.is_file() and path.suffix not in ('.pt',):
                shutil.copyfile(path, args.export / path.name)
        for name in ('before', 'checkpoint'):
            if (args.run / name / 'manifest.json').exists():
                verify(args.run / name)
                shutil.copyfile(args.run / name / 'manifest.json', args.export / f'{name}-manifest.json')
        log = args.run.with_suffix('.log')
        if log.exists():
            shutil.copyfile(log, args.export / 'run.log')
        if args.freeze_directory:
            for path in args.freeze_directory.iterdir():
                if path.is_file():
                    shutil.copyfile(path, args.export / path.name)
        if args.regrade:
            write_new(args.export / 'offline-regrade.json', regraded)
        # Initial blobs are reproducible via upstream pinned git archives. Keep
        # all new candidate blobs in Git; the full blob store remains local.
        initial = {sha for s in steps if s['step_id'] == 0 for sha in s['environment_before']['files_sha256'].values()}
        changed = {sha for s in steps for key in ('environment_before', 'environment_after')
                   for sha in s[key]['files_sha256'].values()} - initial
        (args.export / 'blobs').mkdir()
        for sha in sorted(changed):
            source_blob = args.run / 'blobs' / sha
            if file_sha(source_blob) != sha:
                raise ValueError('recorded source blob identity mismatch')
            shutil.copyfile(source_blob, args.export / 'blobs' / sha)
        licenses = {}
        for s in steps:
            if s['step_id'] == 0 and s['task_id'] not in licenses:
                entry = s['environment_before']['files'].get('LICENSE')
                if entry:
                    licenses[s['task_id']] = entry['sha256']
                    shutil.copyfile(args.run / 'blobs' / entry['sha256'], args.export / ('LICENSE-' + s['task_id'] + '.txt'))
        summary = {'episodes': len({s['episode_id'] for s in steps}), 'decisions': len(steps),
            'generated_tokens': sum(len(s['generated_token_ids']) for s in steps),
            'input_tokens_total': sum(len(s['prompt_token_ids']) for s in steps),
            'max_prompt_tokens': max((len(s['prompt_token_ids']) for s in steps), default=0),
            'generation_wall_seconds_total': sum(s['execution_cost']['generation_wall_seconds'] for s in steps),
            'truncated_tool_observations': sum(any(s['tool_output_evidence'][0].get(key, False)
                for key in ('stdout_truncated', 'stderr_truncated')) for s in steps),
            'dispatched_tools': {}, 'episode_file_reads': {}, 'episode_modified_files': {},
            'tool_status_counts': {}, 'changed_source_blobs_exported': len(changed)}
        for s in steps:
            action = s['actual_tool_arguments']
            ep = s['episode_id']
            status = s['tool_output_evidence'][0]['status']
            summary['tool_status_counts'][status] = summary['tool_status_counts'].get(status, 0) + 1
            if action:
                name = action['name']
                summary['dispatched_tools'][name] = summary['dispatched_tools'].get(name, 0) + 1
                if name == 'read_file' and s['tool_output_evidence'][0]['exit_code'] == 0:
                    summary['episode_file_reads'].setdefault(ep, []).append(action['arguments']['path'])
            summary['episode_modified_files'].setdefault(ep, []).extend(s['tool_output_evidence'][0]['changed_files'])
        for key in ('episode_file_reads', 'episode_modified_files'):
            summary[key] = {ep: sorted(set(paths)) for ep, paths in summary[key].items()}
        write_new(args.export / 'summary.json', summary)
        write_new(args.export / 'evidence-sha256.json',
            {str(p.relative_to(args.export)): file_sha(p) for p in args.export.rglob('*') if p.is_file()})


if __name__ == '__main__':
    main()
