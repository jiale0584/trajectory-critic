"""Local task validation or Linux pre-sampling freeze. Does not load any Actor."""
import argparse
import json
import os
import platform
import tempfile
from pathlib import Path

from .ab_tasks import validate_splits
from .repo_environment import ROOT, extract, grade, snapshot, private_harness, public_harness
from .schema import digest, file_sha, write_new


def code_hashes():
    return {p.name: file_sha(p) for p in sorted((ROOT / 'actor').glob('*.py'))}


def prepare(output, *, linux=False, protocol_path=None, train_only=False, reuse_freeze=None):
    protocol_path = protocol_path or ROOT / 'actor/ab_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    task_path = ROOT / protocol['task_manifest']
    items = json.loads(task_path.read_text())['tasks']
    validate_splits(items)
    if protocol.get('split_task_counts') and any(sum(t['split'] == split for t in items) != count
        for split, count in protocol['split_task_counts'].items()):
        raise ValueError('task split counts differ from protocol')
    config = json.loads((ROOT / protocol['base_config']).read_text())
    config.update(protocol['config_overrides'])
    frozen = {'protocol': protocol, 'protocol_sha256': file_sha(protocol_path),
        'protocol_path': str(protocol_path.resolve().relative_to(ROOT)),
        'task_manifest_sha256': file_sha(task_path), 'config': config,
        'gigpo': json.loads((ROOT / protocol['gigpo']).read_text()),
        'code_sha256': code_hashes(), 'tasks': items, 'frozen_tasks': {},
        'platform': platform.system(), 'gpu_ready': linux,
        'sandbox_backend': os.environ.get('TC_REPO_SANDBOX', 'bubblewrap')}
    previous = json.loads(reuse_freeze.read_text()) if reuse_freeze else None
    if linux and protocol.get('definition_manifest'):
        definition_path = ROOT / protocol['definition_manifest']
        definition = json.loads(definition_path.read_text())
        if (definition['code_sha256'] != frozen['code_sha256'] or definition['protocol_sha256'] != frozen['protocol_sha256']
            or definition['task_manifest_sha256'] != frozen['task_manifest_sha256'] or definition['config'] != config
            or definition['gigpo'] != frozen['gigpo']
            or definition['gpu_requirements_sha256'] != file_sha(ROOT / 'actor/requirements-gpu.txt')):
            raise ValueError('deployment differs from reviewed v2 definition freeze')
        if not reuse_freeze or file_sha(reuse_freeze) != definition['prior_linux_freeze_sha256']:
            raise ValueError('v2 requires the pinned prior isolation/held-out evidence; no repeated probes')
        frozen['definition_sha256'] = file_sha(definition_path)
    if train_only and linux:
        raise ValueError('train-only evidence is local, not a runnable Linux freeze')
    if linux:
        if platform.system() != 'Linux':
            raise ValueError('--linux requires Linux')
        if previous:
            if (not previous['gpu_ready'] or previous['sandbox_backend'] != frozen['sandbox_backend']
                or previous['code_sha256']['chroot_seccomp.py'] != code_hashes()['chroot_seccomp.py']):
                raise ValueError('cannot reuse different isolation implementation')
            frozen['linux_isolation_probe'] = previous['linux_isolation_probe']
            frozen['reused_isolation_evidence_sha256'] = file_sha(reuse_freeze)
        else:
            from .sandbox_probe import probe
            frozen['linux_isolation_probe'] = probe()
        if not all(frozen['linux_isolation_probe'].values()):
            raise RuntimeError('isolation probe failed')
        if frozen['sandbox_backend'] == 'chroot_seccomp':
            frozen['sandbox_runtime_sha256'] = file_sha(Path(os.environ['TC_JAIL_RUNTIME']) / 'runtime.json')
            if previous and frozen['sandbox_runtime_sha256'] != previous['sandbox_runtime_sha256']:
                raise ValueError('isolation runtime differs from previous evidence')
    output.mkdir(parents=True, exist_ok=False)
    frozen['validation_scope'] = 'train-only-local' if train_only else 'all-tasks'
    for task in items:
        if train_only and task['split'] != 'train':
            continue
        if previous and task['split'] != 'train':
            if (task not in previous['tasks'] or any(previous['code_sha256'].get(p.name) != file_sha(p)
                for p in (public_harness(task), private_harness(task)))):
                raise ValueError('held-out contract changed; cannot reuse prior preflight')
            frozen['frozen_tasks'][task['task_id']] = previous['frozen_tasks'][task['task_id']]
            continue
        validations = {}
        for label, revision in [('buggy', task['revision']), ('upstream_reference', task['upstream_fix'])]:
            with tempfile.TemporaryDirectory(prefix='tc-ab-preflight-') as tmp:
                work = Path(tmp)
                archive_sha = extract(ROOT / task['source_cache'], revision, work)
                state = snapshot(work)
                public, private = grade(work, task, 'public'), grade(work, task, 'private')
                validations[label] = {'archive_sha256': archive_sha, 'public': public, 'private': private}
                expected_public = task.get('preflight_public_rewards', {}).get(label, 1.)
                if public['reward'] != expected_public or private['reward'] != float(label == 'upstream_reference'):
                    write_new(output / (task['task_id'] + '-failure.json'), validations)
                    raise RuntimeError('bug/reference contract failed: ' + task['task_id'])
                if label == 'buggy':
                    frozen['frozen_tasks'][task['task_id']] = {'initial_snapshot_sha256': digest(state),
                        'archive_sha256': archive_sha, 'private_harness_sha256': file_sha(private_harness(task)),
                        'public_harness_sha256': file_sha(public_harness(task))}
        write_new(output / (task['task_id'] + '-preflight.json'), validations)
    write_new(output / 'freeze.json', frozen)
    print(json.dumps({'tasks_validated': len(frozen['frozen_tasks']), 'gpu_ready': linux, 'freeze': str(output / 'freeze.json')}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--linux', action='store_true')
    p.add_argument('--protocol', type=Path, default=ROOT / 'actor/ab_protocol.json')
    p.add_argument('--train-only', action='store_true')
    p.add_argument('--reuse-freeze', type=Path, help='Reuse unchanged held-out preflight and verified isolation evidence')
    args = p.parse_args()
    prepare(args.output, linux=args.linux, protocol_path=args.protocol,
            train_only=args.train_only, reuse_freeze=args.reuse_freeze)


if __name__ == '__main__':
    main()
