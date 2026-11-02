"""Read-only inspection of historical parser failures; never sample or train."""
import argparse
import json
from pathlib import Path

from .schema import file_sha, write_new

# Mutually exclusive primary causes, manually reviewed against ALL 25 raw outputs.
CATEGORIES = {
    'multi_action_plan': [('e000', i) for i in range(6)] + [('e002', i) for i in range(4)],
    'path_or_arguments': [('e001', i) for i in (1, 2, 4, 5)] + [('e004', 0), ('e005', 0), ('e005', 3)]
        + [('e006', i) for i in range(5)],
    'other_protocol_mismatch': [('e006', 5), ('e007', 1), ('e007', 4)],
    'legal_single_action_rejected': [],
    'ordinary_text_no_action': [],
}


def failures(path):
    return [s for s in map(json.loads, path.read_text().splitlines())
            if s['tool_output_evidence'][0]['status'] == 'invalid_action']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps', type=Path, required=True)
    p.add_argument('--output', type=Path, help='Write classified read-only audit; never execute historical actions')
    args = p.parse_args()
    records = []
    from .repo_environment import RepositoryEnvironment
    parser = object.__new__(RepositoryEnvironment)
    for s in failures(args.steps):
        categories = [c for c, keys in CATEGORIES.items() if (s['episode_id'], s['step_id']) in keys]
        if len(categories) != 1:
            raise ValueError('unreviewed or ambiguous failure')
        try:
            parsed = parser.parse(s['raw_assistant_text'])
        except ValueError:
            parsed = None
        records.append({'episode_id': s['episode_id'], 'step_id': s['step_id'],
            'category': categories[0], 'raw_assistant_text': s['raw_assistant_text'],
            'historical_error': s['tool_output_evidence'][0]['stderr'],
            'v2_deterministic_parse': parsed, 'executed': False})
        print(json.dumps({'episode': s['episode_id'], 'step': s['step_id'],
            'raw': s['raw_assistant_text'], 'error': s['tool_output_evidence'][0]['stderr']},
            ensure_ascii=False))
    if len(records) != 25:
        raise ValueError('this reviewed audit expects exactly the historical 25 failures')
    if args.output:
        write_new(args.output, {'source_steps_sha256': file_sha(args.steps),
            'scope': 'offline syntax audit only; no execution, generation, reward rewriting or batch replay',
            'counts': {c: sum(r['category'] == c for r in records) for c in CATEGORIES},
            'deterministically_parseable_v2': sum(r['v2_deterministic_parse'] is not None for r in records),
            'records': records})


if __name__ == '__main__':
    main()
