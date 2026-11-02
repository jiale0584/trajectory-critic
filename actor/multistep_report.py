"""Inspect raw decisions; optionally export compact, hash-verified Git evidence."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from .checkpoint import verify
from .schema import file_sha, validate, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--export', type=Path)
    parser.add_argument('--regrade', action='store_true', help='Replay final files in fresh independent evaluators, no Actor calls')
    args = parser.parse_args()
    source = args.run / ('steps.jsonl' if (args.run / 'result.json').exists() else 'decisions.pending.jsonl')
    steps = [json.loads(line) for line in source.read_text().splitlines()]
    for s in steps:
        validate(s)
        print(json.dumps({'episode': s['episode_id'], 'step': s['step_id'],
            'raw': s['raw_assistant_text'], 'result': s['tool_output_evidence'],
            'reward': s['terminal_reward']}, ensure_ascii=False))
    regrades = []
    if args.regrade:
        from .multistep import pristine_grade
        manifest = json.loads((args.run / 'experiment.json').read_text())
        tasks = {t['task_id']: t for t in manifest['tasks']}
        episodes = json.loads((args.run / 'episodes.json').read_text())
        for episode in episodes:
            with tempfile.TemporaryDirectory(prefix='tc-offline-replay-') as work:
                path = Path(work)
                content = episode['final_environment']['files']['solution.py']
                (path / 'solution.py').write_text(content)
                graded = pristine_grade(path, tasks[episode['task_id']])
            if graded['status'] != 'graded' or graded['reward'] != episode['reward']:
                raise ValueError('independent offline reward replay differs')
            regrades.append({'episode_id': episode['episode_id'], **graded})
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        files = [f for f in args.run.iterdir() if f.is_file()]
        for f in files:
            shutil.copyfile(f, args.export / f.name)
        for name in ('before', 'checkpoint'):
            if (args.run / name / 'manifest.json').exists():
                verify(args.run / name)
                shutil.copyfile(args.run / name / 'manifest.json', args.export / f'{name}-manifest.json')
        log = args.run.with_suffix('.log')
        if log.exists():
            shutil.copyfile(log, args.export / 'run.log')
        if args.regrade:
            write_new(args.export / 'offline-regrade.json', regrades)
        write_new(args.export / 'evidence-sha256.json',
            {f.name: file_sha(f) for f in args.export.iterdir() if f.is_file()})


if __name__ == '__main__':
    main()
