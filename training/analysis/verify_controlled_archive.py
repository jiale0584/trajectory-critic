"""Verify full controlled archive and repair ONLY an initial-hash metadata alias bug.

Original archive/results remain untouched. Initial anchors were asserted and saved
before messages were extended; early runner recomputed their hash after extension.
"""
import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

from actor.schema import digest, file_sha, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--controls', type=Path, required=True)
    p.add_argument('--original-results', type=Path, required=True)
    p.add_argument('--corrected-results', type=Path, required=True)
    p.add_argument('--verification', type=Path, required=True)
    a = p.parse_args()
    receipt = json.loads(a.receipt.read_text())
    assert a.archive.stat().st_size == receipt['bytes']
    assert file_sha(a.archive) == receipt['sha256']
    seen, anchors, manifest, archived_results = {}, {}, None, None
    root = 'trajectory-critic-credit-001/'
    with gzip.open(a.archive, 'rb') as gz:
        with tarfile.open(fileobj=gz, mode='r|') as tar:
            for member in tar:
                if member.isdir():
                    continue
                assert member.isfile() and member.name not in seen
                assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
                raw = tar.extractfile(member).read()
                assert len(raw) == member.size
                seen[member.name] = hashlib.sha256(raw).hexdigest()
                if member.name == root + 'artifact-manifest.json':
                    manifest = json.loads(raw)['files']
                elif member.name.endswith('/initial-anchor.json'):
                    anchors[member.name] = json.loads(raw)
                elif member.name == root + 'controlled-001/results.json':
                    archived_results = json.loads(raw)
        while gz.read(1024*1024):
            pass
    assert manifest and set(seen) == {root+k for k in manifest} | {root+'artifact-manifest.json'}
    assert all(seen[root+k] == sha for k, sha in manifest.items())
    original = json.loads(a.original_results.read_text())
    assert archived_results == original
    controls = json.loads(a.controls.read_text())
    expected = {s['id']: s for s in controls['states']}
    corrected = copy.deepcopy(original)
    fixes = []
    for result in corrected['results']:
        state = expected[result['state_id']]
        action_index = next(i for i,c in enumerate(state['candidates']) if c['action_sha256'] == result['action_sha256'])
        member = root + f"controlled-001/{state['id']}-r{result['seed']}-a{action_index}/initial-anchor.json"
        assert anchors[member] == state['anchor']
        verified = digest(anchors[member])
        assert verified == state['anchor_sha256']
        fixes.append({'member': member, 'file_sha256': seen[member],
            'reported_initial_anchor_sha256': result['initial_anchor_sha256'],
            'verified_initial_anchor_sha256': verified})
        result['reported_initial_anchor_sha256'] = result['initial_anchor_sha256']
        result['initial_anchor_sha256'] = verified
    assert len(fixes) == len(anchors) == controls['max_continuations'] == 24
    corrected['metadata_correction'] = {'reason': 'initial payload.visible.messages aliases mutable messages; original summary hashes suffix-extended messages, not initial anchor',
        'source_results_sha256': file_sha(a.original_results), 'reward_or_action_or_budget_changed': False,
        'verified_initial_anchor_files': fixes}
    write_new(a.corrected_results, corrected)
    write_new(a.verification, {'archive_sha256': receipt['sha256'], 'bytes': receipt['bytes'],
        'payload_files': len(manifest), 'all_payload_hashes_match': True, 'gzip_crc_verified': True,
        'all_24_initial_anchors_exact': True, 'historical_archive_or_results_overwritten': False,
        'corrected_results_sha256': file_sha(a.corrected_results), 'metadata_corrections': fixes})
    print(json.dumps({'payload_files': len(manifest), 'initial_anchors_verified': len(fixes),
        'only_metadata_corrected': True, 'all_payload_hashes_match': True}))


if __name__ == '__main__':
    main()
