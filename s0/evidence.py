"""Package local evidence without following shared-task symlinks or copying keys."""
import json
import os
import tarfile
from pathlib import Path

from .contract import ROOT, ARE, file_sha, parse, write_new
from .experiment import RUN


def main():
    plan = parse((RUN / 'plan.json').read_text())
    sources = sorted((ROOT / 's0').glob('*.py'))
    paths = [p for p in RUN.rglob('*') if p.is_file() and not p.is_symlink()]
    checkpoints = {row['state_id']: Path(row['checkpoint_path']) for row in plan['queue']}
    for cp in checkpoints.values():
        paths.extend(p for p in cp.iterdir() if p.is_file())
    # Do not print secret values even if a third-party artifact leaked one.
    secrets = [value.encode() for key, value in os.environ.items()
               if any(marker in key.upper() for marker in ('API_KEY', 'SECRET', 'ACCESS_TOKEN')) and len(value) >= 8]
    if not secrets:
        raise RuntimeError('Load external secrets.env for exact-value artifact screening')
    leaked = [str(p) for p in paths + sources if any(value in p.read_bytes() for value in secrets)]
    if leaked:
        raise RuntimeError('Secret-bearing artifacts, packaging blocked: ' + ', '.join(leaked))
    target = ROOT / 'training/artifacts/s0-controlled-001-evidence.tar.gz'
    with tarfile.open(target, 'x:gz') as archive:
        for p in sorted(paths):
            if p.is_relative_to(RUN):
                archive.add(p, arcname='run/' + str(p.relative_to(RUN)), recursive=False)
        for state, cp in checkpoints.items():
            archive.add(cp, arcname='checkpoints/' + state)
        for p in sources:
            archive.add(p, arcname='source/s0/' + p.name)
        for p in (ROOT / 'reports').glob('*s0-controlled-001*.json'):
            archive.add(p, arcname='reports/' + p.name)
    source_manifest = {str(p.relative_to(ARE)): file_sha(p)
                       for p in sorted((ARE / 'src/adaptive_rollout').glob('*.py'))}
    result = {'archive': str(target), 'sha256': file_sha(target), 'bytes': target.stat().st_size,
        'screened_runtime_files': len(paths), 'exported_secret_values_found': 0,
        'artifact_scope': 'new run, four original checkpoint payloads, final adapter source, derived reports',
        'source_note': 'Final adapter source includes post-run fsync/report hardening; raw run outcomes unchanged.',
        'read_only_are_source_manifest_at_completion': source_manifest,
        'final_s0_source_manifest': {str(p.relative_to(ROOT)): file_sha(p) for p in sources}}
    write_new(ROOT / 'reports/s0-controlled-001-bundle.json', result)
    print(json.dumps({k: v for k, v in result.items() if 'manifest' not in k}, indent=2))


if __name__ == '__main__':
    main()
