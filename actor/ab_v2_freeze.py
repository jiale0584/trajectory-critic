"""Freeze reviewed local definitions, not a claim of GPU numerical/capability pass."""
import argparse
import json
from pathlib import Path
import tarfile

from .ab_prepare import code_hashes
from .ab_v2_tasks import tasks
from .ab_v2_numerics import ARCHIVE_SHA, PREFIX
from .repo_environment import ROOT, public_harness, private_harness
from .schema import file_sha, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=ROOT / 'training/artifacts/project2-7b-ab-002.tar.gz')
    p.add_argument('--output', type=Path, default=ROOT / 'reports/7b-ab-v2/definition-freeze.json')
    args = p.parse_args()
    protocol_path = ROOT / 'actor/ab_v2_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    task_path = ROOT / protocol['task_manifest']
    assert tasks() == json.loads(task_path.read_text())['tasks']
    evidence_path = ROOT / 'reports/7b-ab-v2/local-contracts.json'
    evidence = json.loads(evidence_path.read_text())
    assert evidence['all_four_contracts_passed']
    for row in evidence['train_tasks']:
        task = row['task']
        assert task in tasks()
        for label in ('buggy', 'upstream_reference'):
            scores = row['bug_reference_preflight'][label]
            for visibility, harness in (('public', public_harness(task)), ('private', private_harness(task))):
                assert scores[visibility]['evidence']['harness_sha256'] == file_sha(harness)
    if file_sha(args.archive) != ARCHIVE_SHA:
        raise ValueError('unexpected historical archive')
    prior = args.output.parent / 'prior-linux-freeze.json'
    with tarfile.open(args.archive, 'r:gz') as tar:
        raw = tar.extractfile(PREFIX + 'ab-linux-freeze-001/freeze.json').read()
    with prior.open('xb') as stream:
        stream.write(raw)
    config = json.loads((ROOT / protocol['base_config']).read_text())
    config.update(protocol['config_overrides'])
    write_new(args.output, {'schema': 'tc-ab-v2-reviewed-definition-freeze-v1',
        'status': 'definitions frozen; GPU numerics/calibration/learning not yet measured',
        'protocol_sha256': file_sha(protocol_path), 'task_manifest_sha256': file_sha(task_path),
        'protocol': protocol, 'tasks': tasks(), 'config': config, 'code_sha256': code_hashes(),
        'gigpo': json.loads((ROOT / protocol['gigpo']).read_text()),
        'gpu_requirements_sha256': file_sha(ROOT / 'actor/requirements-gpu.txt'),
        'local_contract_evidence_sha256': file_sha(evidence_path), 'test_evidence': 'reports/7b-ab-v2/local-checks.json',
        'test_evidence_sha256': file_sha(ROOT / 'reports/7b-ab-v2/local-checks.json'),
        'prior_linux_freeze_sha256': file_sha(prior), 'prior_archive_sha256': ARCHIVE_SHA,
        'historical_results_modified': False})


if __name__ == '__main__':
    main()
