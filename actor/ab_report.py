"""Read-only aggregation of the final paired A/B endpoints; never select checkpoints."""
import argparse
import json
from pathlib import Path

from .repo_environment import ROOT
from .schema import file_sha, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--protocol', type=Path, default=ROOT / 'actor/ab_protocol.json')
    args = p.parse_args()
    protocol = json.loads(args.protocol.read_text())
    def stage(name):
        receipt = args.runs / name / 'completed.json'
        return Path(json.loads(receipt.read_text())['output']) if receipt.exists() else args.runs / name
    rows, evidence = [], {}
    for seed in protocol['seeds']:
        pair = {}
        initial = []
        for arm in ('A', 'B'):
            origin = stage(f'{seed}-{arm}-first') / 'initial-state.json'
            # A resumed first stage retains its original raw-start evidence.
            if not origin.exists():
                origin = args.runs / f'{seed}-{arm}-first/attempt-000/initial-state.json'
            path = stage(f'{seed}-{arm}-test') / 'test/metrics.json'
            m = json.loads(path.read_text())
            if m['round'] != protocol['rounds'] or m['split'] != 'test' or m['seed'] != seed:
                raise ValueError('not the preregistered endpoint')
            initial.append(json.loads(origin.read_text()))
            pair[arm] = m
            evidence[str(path)] = file_sha(path)
            evidence[str(origin)] = file_sha(origin)
        if initial[0] != initial[1]:
            raise ValueError('A/B did not restore identical raw Actor/Optimizer/RNG/common origin')
        if set(pair['A']['task_pass_at_1']) != set(pair['B']['task_pass_at_1']):
            raise ValueError('A/B task mismatch')
        rows.append({'seed': seed, 'A': pair['A']['macro_pass_at_1'], 'B': pair['B']['macro_pass_at_1'],
            'B_minus_A': pair['B']['macro_pass_at_1'] - pair['A']['macro_pass_at_1'],
            'per_task_delta': {t: pair['B']['task_pass_at_1'][t] - pair['A']['task_pass_at_1'][t]
                               for t in pair['A']['task_pass_at_1']}})
    curves, evaluations = [], []
    if protocol['schema'] == 'tc-cispo-gigpo-ab-v2':
        for seed in protocol['seeds']:
            for arm in ('A', 'B'):
                points = {}
                for phase in ('first', 'final'):
                    folder = args.runs / f'{seed}-{arm}-{phase}'
                    for path in sorted(folder.glob('attempt-*/dev-*/metrics.json')):
                        evaluations.append({'seed': seed, 'arm': arm, **json.loads(path.read_text()),
                                            'evidence_sha256': file_sha(path)})
                    for path in sorted(folder.glob('attempt-*/round-*/result.json')):
                        result = json.loads(path.read_text())
                        if not (path.parent / 'checkpoint/manifest.json').exists():
                            continue
                        r = result['round']
                        if r in points:
                            raise ValueError('duplicate consumed round in learning curve')
                        resources = json.loads(path.with_name('resources.json').read_text())
                        points[r] = {'seed': seed, 'arm': arm, 'round': r + 1,
                            'episodes': result['episodes'], 'reward_counts': result['reward_counts'],
                            'generated_tokens': result['generated_tokens'], 'optimizer_step': result['optimizer_step'],
                            'gigpo_statistics': result['gigpo_statistics'], 'resources': resources}
                if set(points) != set(range(protocol['rounds'])):
                    raise ValueError('missing full learning curve')
                curves.extend(points[r] for r in sorted(points))
    write_new(args.output, {'endpoint': protocol['primary_endpoint'], 'protocol_sha256': file_sha(args.protocol), 'paired_seeds': rows,
        'training_curves': curves, 'dev_curves': evaluations,
        'mean_B_minus_A': sum(r['B_minus_A'] for r in rows) / len(rows), 'evidence_sha256': evidence,
        'interpretation': 'two repair families in ONE held-out repository; descriptive baseline only; repeated samples are not independent tasks'})


if __name__ == '__main__':
    main()
