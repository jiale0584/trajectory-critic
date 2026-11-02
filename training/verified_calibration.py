"""Evidence and immutable configuration for the 64K Verified calibration (no RL)."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/mini-coder-verified-002'
MODEL = 'ricdomolm/mini-coder-4b'
REVISION = 'c87892d046a62415a349a6b3aa244bb630fb7417'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def verify_archive(path, manifest, manifest_name, expected_sha):
    assert sha(path) == expected_sha, str(path)
    seen = set()
    with tarfile.open(path) as archive:
        for member in archive:
            assert member.isfile() and member.name not in seen
            assert not member.name.startswith('/') and '..' not in Path(member.name).parts
            seen.add(member.name)
            digest = hashlib.file_digest(archive.extractfile(member), 'sha256').hexdigest()
            if member.name != manifest_name:
                assert digest == manifest[member.name]['sha256'], member.name
                assert member.size == manifest[member.name]['bytes'], member.name
    assert seen == set(manifest) | {manifest_name}
    with gzip.open(path, 'rb') as stream:
        for _ in iter(lambda: stream.read(1024 * 1024), b''):
            pass
    return {'archive_sha256': expected_sha, 'members_verified': len(seen), 'gzip_crc_verified': True}


def verify_old():
    old = ROOT / 'reports/mini-coder-calibration-001'
    run = ROOT / 'runs/mini-coder-calibration-001'
    manifest = json.loads((old / 'user-stop-evidence-manifest.json').read_text())
    expected = json.loads((old / 'user-stop-evidence-verification.json').read_text())
    evidence = verify_archive(old / 'user-stop-evidence.tar.gz', manifest,
                              'user-stop-evidence-manifest.json', expected['archive_sha256'])
    receipt = json.loads((old / 'user-stop-gpu-receipt.json').read_text())
    gpu = verify_archive(run / 'user-stop-gpu.tar.gz', receipt['files'],
                         'user-stop-payload-manifest.json', receipt['sha256'])
    interrupted = json.loads((old / 'interruption-status.json').read_text())
    for path, digest in interrupted['completed_record_sha256'].items():
        assert sha(path) == digest, path
    result = {'epoch': time.time(), 'evidence': evidence, 'gpu': gpu,
              'completed_records_unchanged': True,
              'old_results_excluded_from_verified_denominator': True}
    write_new(OUT / 'old-evidence-reverification.json', result)
    print(json.dumps(result, indent=2))


def fetch_json(url):
    with urllib.request.urlopen(url, timeout=90) as response:
        return json.load(response)


def freeze():
    """Outcome-blind repository-stratified selection; one rollout per instance."""
    dataset = 'princeton-nlp/SWE-bench_Verified'
    metadata = fetch_json('https://huggingface.co/api/datasets/' + dataset)
    revision = metadata['sha']
    # The dataset-server endpoint exposes rows; immutable dataset revision is recorded
    # and the complete fetched bytes are hashed before any inference is allowed.
    rows = []
    for offset in range(0, 500, 100):
        params = urllib.parse.urlencode({'dataset':dataset,'config':'default','split':'test','offset':offset,'length':100})
        result = fetch_json('https://datasets-server.huggingface.co/rows?' + params)
        assert result['num_rows_total'] == 500
        rows.extend(x['row'] for x in result['rows'])
    assert len(rows) == len({x['instance_id'] for x in rows}) == 500
    assert fetch_json('https://huggingface.co/api/datasets/' + dataset)['sha'] == revision
    repos = ['django/django', 'sympy/sympy', 'matplotlib/matplotlib',
             'scikit-learn/scikit-learn', 'psf/requests', 'pytest-dev/pytest']
    selected = []
    for repo in repos:
        candidates = sorted((x for x in rows if x['repo'] == repo),
            key=lambda x: hashlib.sha256(('tc-verified-002:' + x['instance_id']).encode()).hexdigest())
        assert len(candidates) >= 2, repo
        selected.extend(candidates[:2])
    run = ROOT / 'runs/mini-coder-verified-002'
    write_new(run / 'frozen-evaluation-data.json', selected)
    public = [{k:x[k] for k in ('instance_id','repo','base_commit','problem_statement','version')} for x in selected]
    write_new(run / 'frozen-agent-data.json', public)
    config = {'experiment_id':'tc-mini-coder-verified-002','created_epoch':time.time(),
        'dataset':dataset,'dataset_revision':revision,'split':'test','selection':'2 per preregistered repository, smallest sha256(tc-verified-002:instance_id)',
        'model_id':MODEL,'revision':REVISION,'dtype':'bfloat16','max_model_len':65536,'max_new_tokens':4096,
        'temperature':0.7,'top_p':0.8,'top_k':20,'agent_workers':4,'max_tool_calls':60,
        'rollouts_per_task':1,'resampling':False,'training':False,'root_seed':2026102902,
        'vllm_scheduling_candidates':[{'max_num_seqs':4,'gpu_memory_utilization':0.9,'max_num_batched_tokens':4096},
            {'max_num_seqs':1,'gpu_memory_utilization':0.9,'max_num_batched_tokens':2048},
            {'max_num_seqs':1,'gpu_memory_utilization':0.95,'max_num_batched_tokens':1024}],
        'context_fallback_allowed':False,'precision_fallback_allowed':False,
        'task_ids':[x['instance_id'] for x in selected],
        'evaluation_data_sha256':sha(run/'frozen-evaluation-data.json'),
        'agent_data_sha256':sha(run/'frozen-agent-data.json'),
        'budget':{'project_incremental_limit_cny':200,'gpu_hourly_cny':3.8,'old_cpu_hourly_cny':0.15,
            'gpu_window_max_hours':8,'gpu_window_max_cny':30.4,'sandbox_backend':'local Docker amd64 (OrbStack)',
            'new_purchases_allowed':False,'coding_agent_relay_cost':'provider-billed; not available from local runtime'},
        'old_four_tasks_in_denominator':False}
    write_new(OUT / 'freeze.json', config)
    print(json.dumps({'tasks':config['task_ids'],'freeze_sha256':sha(OUT/'freeze.json')},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify-old', 'freeze'])
    args = parser.parse_args()
    if args.command == 'verify-old':
        verify_old()
    elif args.command == 'freeze':
        freeze()
