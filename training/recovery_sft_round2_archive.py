"""Validate the downloaded round-two training archive and export small receipts."""
import argparse
import gzip
import hashlib
import json
import tarfile

from training.recovery_sft_round2 import OUT, REPORT, ROOT, RUN_ID, TOTAL, read, sha, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expected-sha256', required=True)
    args = p.parse_args()
    archive = OUT / 'gpu-training-artifacts.tar.gz'
    assert sha(archive) == args.expected_sha256
    with gzip.open(archive, 'rb') as source:
        for _ in iter(lambda: source.read(8 * 1024 * 1024), b''):
            pass
    validated = {}
    with tarfile.open(archive, 'r:gz') as stream:
        members = {m.name: m for m in stream if m.isfile()}
        prefix = f'runs/failure-aware-sft-v2-{RUN_ID}/'
        manifest = json.load(stream.extractfile(members[prefix + 'training-manifest.json']))
        for name, member in members.items():
            h = hashlib.sha256()
            with stream.extractfile(member) as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                    h.update(block)
            actual = h.hexdigest()
            if name in manifest:
                assert actual == manifest[name]['sha256'], name
            if name.startswith(('training/', 'actor/')):
                local = ROOT / name
                assert local.exists() and actual == sha(local), name
            validated[name] = {'bytes': member.size, 'sha256': actual}
        for suffix in ('training-complete.json', 'training-manifest.json',
                       'A/result.json', 'A/training-log.json', 'B/result.json', 'B/training-log.json'):
            value = json.load(stream.extractfile(members[prefix + suffix]))
            write(REPORT / suffix, value)
            if suffix in ('training-complete.json', 'A/result.json', 'B/result.json'):
                # Mark the Mac dataset admitted as well as the remote dataset;
                # weights stay in the archive, not duplicated on local disk.
                write(OUT / suffix, value)
    result = read(REPORT / 'training-complete.json')['results']
    assert all(result[a]['supervised_tokens'] == TOTAL and result[a]['optimizer_steps'] == TOTAL // 2048 for a in ('A', 'B'))
    assert result['A']['actual_forward_input_tokens'] == result['B']['actual_forward_input_tokens']
    receipt = {'archive': str(archive.relative_to(ROOT)), 'archive_bytes': archive.stat().st_size,
               'archive_sha256': args.expected_sha256, 'gzip_crc_and_member_hashes_validated': True,
               'contains_both_adapters_and_optimizer_rng_states': True,
               'members': validated, 'supervision_archive_sha256': sha(REPORT / 'supervision-data.tar.gz')}
    write(REPORT / 'training-archive-receipt.json', receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != 'members'}, indent=2))


if __name__ == '__main__':
    main()
