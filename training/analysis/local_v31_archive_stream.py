"""Validate an existing archive in bounded memory, extract only small analysis JSON.

No network, no training, no overwrite of existing extracted data. Reads gzip to
EOF to check CRC/ISIZE, and compares every tar member against both manifests.
"""
import argparse
import datetime
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import time


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify(archive, receipt, export, output):
    started = time.monotonic()
    expected = json.loads(receipt.read_text())
    assert archive.stat().st_size == expected['bytes']
    identity = sha(archive)
    assert identity == expected['sha256'], 'whole archive SHA256 mismatch'
    print('Whole archive SHA256 matches remote receipt.', flush=True)
    seen, documents, supplemented = {}, {}, []
    selected = {'result.json','results.json','metrics.json','episodes.json',
        'gigpo-audit.json','gradient-comparison.json','gradient-A-counterfactual.json',
        'gradient-B-actual.json','resources.json','rollout-diagnostics.json',
        'initial-state.json','session.json','session-exit.json','recovery.json',
        'freeze.json','budget-freeze.json','original-budget-freeze.json',
        'memory-8192.json','memory-7168.json','environment.json','cloud-start.json',
        'reused-unconsumed-batch.json','manifest.json'}
    with gzip.open(archive,'rb') as gz:
        with tarfile.open(fileobj=gz,mode='r|') as tar:
            for member in tar:
                name = member.name
                path = Path(name)
                assert member.isfile() and not path.is_absolute() and '..' not in path.parts
                assert name not in seen, 'duplicate member: '+name
                keep = path.suffix == '.json' and (path.name in selected or 'manifest' in path.name)
                h, chunks, size = hashlib.sha256(), [], 0
                with tar.extractfile(member) as f:
                    while chunk := f.read(1024*1024):
                        h.update(chunk); size += len(chunk)
                        if keep:
                            chunks.append(chunk)
                assert size == member.size
                seen[name] = {'bytes':size,'sha256':h.hexdigest()}
                if keep:
                    raw = b''.join(chunks)
                    documents[name] = json.loads(raw)
                    target = export/name
                    if target.exists():
                        assert sha(target) == h.hexdigest(), 'existing analysis file differs: '+name
                    else:
                        target.parent.mkdir(parents=True,exist_ok=True)
                        with target.open('xb') as f:
                            f.write(raw)
                        supplemented.append({'name':name,'bytes':size})
                if len(seen) % 500 == 0:
                    print(f'Hashed {len(seen)} archive members.',flush=True)
        while gz.read(1024*1024):
            pass
    whole = documents[expected['manifest_member']]['files']
    assert len(whole) == expected['payload_files']
    assert len(seen) == expected['archive_members'] == len(whole)+1
    assert set(seen) == set(whole) | {expected['manifest_member']}
    assert all(seen[name] == record for name,record in whole.items())
    internal = []
    for name, doc in documents.items():
        if Path(name).name == 'artifact-manifest.json':
            base = str(Path(name).parent)+'/'
            for relative, h in doc['files'].items():
                assert seen[base+relative]['sha256'] == h, base+relative
            internal.append({'name':name,'files':len(doc['files'])})
    prefix = 'training/artifacts/local-v31-001-recovery-2/'
    results = documents[prefix+'results.json']
    train, dev, checkpoints, gradients = 0,0,[],[]
    for arm in ('A','B'):
        for r in (0,1):
            base = prefix+f'{arm}/round-{r:03d}/'
            episodes = documents[base+'episodes.json']
            result = documents[base+'result.json']
            assert len(episodes) == result['episodes'] == 24
            assert result == results['rounds'][arm][r]
            assert len([n for n in seen if n.startswith(base+'episode-') and n.endswith('.json')]) == 24
            assert base+'steps.jsonl' in seen
            train += len(episodes)
            cp = base+'checkpoint/manifest.json'
            for relative,h in documents[cp]['files'].items():
                assert seen[base+'checkpoint/'+relative]['sha256'] == h
            checkpoints.append(cp)
            if arm == 'B':
                comparison = documents[base+'gradient-comparison.json']
                assert comparison['comparable'] and comparison['same_B_policy_batch']
                for n in ('gradient-A-counterfactual.pt','gradient-B-actual.pt'):
                    assert seen[base+n]['bytes'] > 0
                    gradients.append(base+n)
        for r in (0,2):
            base = prefix+f'{arm}/dev-{r:03d}/'
            episodes = documents[base+'episodes.json']
            assert len(episodes) == documents[base+'metrics.json']['episodes'] == 12
            dev += len(episodes)
    assert train == 96 and dev == 48
    assert documents[prefix+'A/initial-state.json'] == documents[prefix+'B/initial-state.json']
    assert documents[prefix+'session-exit.json']['completed']
    # Reused copies are not additional episodes: exact original bytes persisted.
    original = 'training/artifacts/local-v3.1-001-paired/'
    for relative in ('A/round-000/steps.jsonl','A/round-000/episodes.json','A/dev-000/episodes.json'):
        assert seen[original+relative] == seen[prefix+relative]
    verification = {**expected,'local_archive':str(archive),'local_sha256':identity,
        'passed':True,'gzip_crc_verified':True,'all_payload_hashes_match':True,
        'all_payload_sizes_match':True,'internal_manifests':internal,
        'training_episodes':train,'dev_episodes':dev,'independent_test_episodes':0,
        'optimizer_steps_per_arm':results['optimizer_steps_per_arm'],
        'round_checkpoints_verified':checkpoints,'gradient_tensor_files_verified':gradients,
        'same_raw_common_independent_restores':True,'reused_batch_bytes_identical':True,
        'supplemented_analysis_files':len(supplemented),
        'supplemented_analysis_bytes':sum(x['bytes'] for x in supplemented),
        'full_extraction_performed':False,'redownload_performed':False,
        'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'verification_elapsed_seconds':time.monotonic()-started}
    with output.open('x') as f:
        json.dump(verification,f,indent=2)
    print(json.dumps(verification),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--export',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    verify(a.archive,a.receipt,a.export,a.output)
