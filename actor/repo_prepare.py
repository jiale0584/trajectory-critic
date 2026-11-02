"""Freeze two real upstream bug tasks before ANY Actor sampling."""
import argparse
import json
import os
import tempfile
from pathlib import Path

from .repo_environment import ROOT, HARNESS, PUBLIC_HARNESS, extract, grade, snapshot, private_harness
from .schema import digest, file_sha, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, help='7B development protocol; no historical policy checkpoint')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((ROOT / 'actor/repo_tasks.json').read_text())
    source_manifest = ROOT / 'actor/repo_tasks.json'
    if args.pilot:
        pilot = json.loads(args.pilot.read_text())
        source_manifest = (ROOT / pilot['task_manifest']).resolve()
        if not source_manifest.is_relative_to(ROOT / 'actor') or source_manifest.suffix != '.json':
            raise ValueError('unsupported task manifest')
        manifest = json.loads(source_manifest.read_text())
        manifest['tasks'] = [t for t in manifest['tasks'] if t['task_id'] in pilot['task_ids']]
        if {t['task_id'] for t in manifest['tasks']} != set(pilot['task_ids']):
            raise ValueError('unknown development task')
        manifest['budget'] = pilot['budget']
        manifest['pilot'] = pilot
        manifest['pilot_sha256'] = file_sha(args.pilot)
        manifest['actor_config_sha256'] = file_sha(ROOT / 'actor/config-7b.json')
        manifest['collection_code_sha256'] = {p.name: file_sha(p) for p in (ROOT / 'actor').glob('*.py')}
        manifest['sandbox_backend'] = os.environ.get('TC_REPO_SANDBOX', 'bubblewrap')
        if manifest['sandbox_backend'] == 'chroot_seccomp':
            manifest['sandbox_runtime_sha256'] = file_sha(Path(os.environ['TC_JAIL_RUNTIME']) / 'runtime.json')
    manifest['source_manifest_path'] = str(source_manifest.relative_to(ROOT))
    manifest['source_manifest_sha256'] = file_sha(source_manifest)
    manifest['harness_sha256'] = file_sha(HARNESS)
    manifest['public_harness_sha256'] = file_sha(PUBLIC_HARNESS)
    manifest['executor_sha256'] = file_sha(ROOT / 'actor/repo_environment.py')
    manifest['frozen_tasks'] = {}
    if args.pilot:
        import sys
        if sys.platform == 'linux':
            from .sandbox_probe import probe
            manifest['linux_isolation_probe'] = probe()
    for task in manifest['tasks']:
        validations = {}
        for label, revision in [('buggy', task['revision']), ('upstream_reference', task['upstream_fix'])]:
            with tempfile.TemporaryDirectory(prefix='tc-repo-preflight-') as temporary:
                work = Path(temporary)
                archive_sha = extract(ROOT / task['source_cache'], revision, work)
                state = snapshot(work)
                public, private = grade(work, task, 'public'), grade(work, task, 'private')
                expected = 0. if label == 'buggy' else 1.
                if public['reward'] != 1 or private['reward'] != expected:
                    write_new(args.output / (task['task_id'] + '-failure.json'),
                              {'public': public, 'private': private, 'expected_private': expected})
                    raise RuntimeError('task/sandbox preflight failed before sampling')
                validations[label] = {'revision': revision, 'archive_sha256': archive_sha,
                    'public': public, 'private': private, 'source_tree': state}
                if label == 'buggy':
                    manifest['frozen_tasks'][task['task_id']] = {
                        'initial_snapshot_sha256': digest(state),
                        'private_harness_sha256': file_sha(private_harness(task)),
                        'archive_sha256': archive_sha, 'license_sha256': file_sha(work / 'LICENSE'),
                        'source_file_count': len(state['files']),
                        'upstream_regression_test_path': 'tests/test_dictutils.py' if task['task_id'].startswith('boltons') else 'tests/test_more.py'}
                else:
                    path = manifest['frozen_tasks'][task['task_id']]['upstream_regression_test_path']
                    manifest['frozen_tasks'][task['task_id']]['upstream_regression_test_sha256'] = file_sha(work / path)
        write_new(args.output / (task['task_id'] + '-preflight.json'), validations)
    if not args.pilot:
        manifest['policy_checkpoint'] = 'training/artifacts/gigpo-anchor-baseline-001/checkpoint'
        manifest['policy_checkpoint_manifest_sha256'] = file_sha(ROOT / manifest['policy_checkpoint'] / 'manifest.json')
    manifest['rollout_seed'] = 20261024
    manifest['gigpo'] = json.loads((ROOT / 'actor/gigpo.json').read_text())
    write_new(args.output / 'freeze.json', manifest)
    print(json.dumps({'status': 'frozen_before_sampling', 'tasks': manifest['frozen_tasks']}, indent=2))


if __name__ == '__main__':
    main()
