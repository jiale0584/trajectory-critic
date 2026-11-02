"""Freeze project-two's 32-run evaluation using local receipts and public base tests.

This command makes no GPU, sandbox, inference or training calls. Only public
GitHub GETs are used to bind the existing public test files to their base commit.
"""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/test-in-loop-real-4b'
OLD = ROOT / 'runs/mini-coder-agentic-rl-004'
CACHE = ROOT / 'runs/mini-coder-verified-aliyun-003'

# Chosen from public problem descriptions and existing base-tree test suites,
# never from reference/test patches or final verifier test identifiers.
PUBLIC = {
    'astropy__astropy-14369': ('astropy/io/ascii/tests/test_cds.py', '', ['astropy/**/*.py']),
    'sphinx-doc__sphinx-9698': ('tests/test_domain_py.py', '', ['sphinx/**/*.py']),
    'pylint-dev__pylint-8898': ('tests/config/test_config.py', '', ['pylint/**/*.py']),
    'pydata__xarray-6938': ('xarray/tests/test_dataset.py', 'swap_dims', ['xarray/**/*.py']),
    'astropy__astropy-14365': ('astropy/io/ascii/tests/test_qdp.py', '', ['astropy/**/*.py']),
    'pylint-dev__pylint-4970': ('tests/checkers/unittest_similar.py', '', ['pylint/**/*.py']),
    'pydata__xarray-3095': ('xarray/tests/test_variable.py', 'copy', ['xarray/**/*.py']),
    'astropy__astropy-13977': ('astropy/units/tests/test_quantity_ufuncs.py', '', ['astropy/**/*.py']),
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    if (OUT / 'protocol.json').exists():
        protocol = read(OUT / 'protocol.json')
        for name, expected in protocol['artifacts_sha256'].items():
            assert sha(OUT / name) == expected, name
        print(json.dumps({'already_frozen': True, 'protocol_sha256': sha(OUT / 'protocol.json')}))
        return
    previous = read(ROOT / 'reports/mini-coder-agentic-rl-004/protocol.json')
    public = read(OLD / 'frozen-agent-data.json')
    eligible = {}
    candidates = []
    for repo in previous['test_repositories']:
        eligible[repo] = []
        for iid in previous['evaluation_tasks']:
            task = next(t for t in public if t['instance_id'] == iid)
            if task['repo'] != repo:
                continue
            receipt = CACHE / 'admission' / iid / 'result.json'
            passed = receipt.exists() and read(receipt)['passed']
            candidates.append(dict(instance_id=iid, repo=repo, environment_passed=passed,
                                   admission_sha256=sha(receipt) if receipt.exists() else None))
            if passed:
                eligible[repo].append(iid)
    ids = []
    for index in range(3):
        for repo in previous['test_repositories']:
            if index < len(eligible[repo]) and len(ids) < 8:
                ids.append(eligible[repo][index])
    assert ids == list(PUBLIC)
    assert not set(ids) & set(previous['train_tasks'])
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for iid in ids:
        task = dict(next(t for t in public if t['instance_id'] == iid))
        filename, keyword, paths = PUBLIC[iid]
        url = f'https://raw.githubusercontent.com/{task["repo"]}/{task["base_commit"]}/{filename}'
        with urllib.request.urlopen(url, timeout=45) as response:
            data = response.read()
        assert data and b'def test' in data, filename
        assert not keyword or keyword.encode() in data, keyword
        destination = OUT / 'public-base-tests' / iid / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        command = 'python -m pytest ' + filename + ' -q'
        if keyword:
            command += ' -k ' + keyword
        # Both arms receive the same public configuration; enabled is the only
        # treatment difference. A's disabled proxy returns the original backend.
        task['public_test'] = dict(command=command, paths=paths, source=url,
                                   base_file_sha256=hashlib.sha256(data).hexdigest())
        tasks.append(task)
    queue = []
    for task_index, task in enumerate(tasks):
        for seed_index, seed in enumerate([2026103101, 2026103102]):
            pair = f'{task["instance_id"]}-s{seed_index}'
            for arm in (['A', 'B'] if (task_index + seed_index) % 2 == 0 else ['B', 'A']):
                queue.append(dict(run_id=f'til4b-{arm}-{pair}', pair_id=pair, arm=arm,
                                  instance_id=task['instance_id'], root_seed=seed))
    identity = read(ROOT / 'reports/mini-coder-agentic-rl-004/common-identity.json')
    assert identity['update_index'] == 0
    write(OUT / 'model-identity.json', identity)
    write(OUT / 'frozen-agent-data.json', tasks)
    write(OUT / 'queue.json', queue)
    artifacts = {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()}
    protocol = dict(
        schema='tc-test-in-loop-real-4b-v1', created_epoch=time.time(),
        purpose='project-two engineering A/B; not Trajectory Critic C-group research',
        planned_rollouts=32, planned_pairs=16, tasks=ids, seeds=[2026103101, 2026103102],
        selection='Existing independent evaluation pool; original repository/task order round-robin; '
                  'only existing environment admission passed; no reward-based selection',
        environment_candidates=candidates, model=identity,
        model_choice='Previously exercised common Base checkpoint, update_index=0; unchanged initial '
                     'LoRA, no CISPO/GiGPO final adapters and no new parameter updates',
        limits=dict(model_requests=20, shared_tool_calls=60, context_tokens=65536,
                    generation_tokens=4096, actor_wall_seconds=1800, verifier_command_seconds=1200,
                    sandbox_ttl_seconds=4500),
        sampling=dict(temperature=0.7, top_p=0.8, top_k=20,
                      turn_seed='int(sha256(root_seed:zero_based_turn)[:8],16)'),
        test_in_loop=dict(max_tests=3, timeout_seconds=10, max_total_seconds=30,
                          probe_timeout_seconds=3, output_chars=1200, tool_limit=60),
        budget_accounting=dict(automatic_tests_in_shared_tool_budget=True,
            source_probes_in_shared_tool_budget=False,
            source_probes_charged_to_wall_gpu_sandbox=True,
            checkpoints_and_setup_charged_to_wall_gpu_sandbox=True),
        execution='Native mini-SWE DefaultAgent + AliyunBash + existing TestInLoopEnvironment; '
                  'first queue pair is part of these 32, then remaining queue with up to four workers',
        verifier='Existing independent_verify; separate pristine sandbox; reference and test patches '
                 'never forwarded to Actor; same terminal-patch grading for both arms',
        missing='null remains unscored; report valid subset and all frozen denominator, '
                'success/n to (success+unscored)/n bounds; paired table only jointly scored pairs',
        recovery='Separately count failed automatic tests, feedback present in next generation request, '
                 'subsequent source change, same-command failed-to-passed transitions, and final verifier success; '
                 'do not infer feedback causality from a passing local test alone',
        stop='32 frozen rollouts plus independent grading/archive/report; no outcome-driven additions',
        authorization_status='pending; no paid execution authorized by freeze',
        artifacts_sha256=artifacts,
        source_sha256={n: sha(ROOT / n) for n in ['training/test_in_loop.py',
            'training/unified_rollout.py', 'training/agentic_rl_rollout.py',
            'training/verified_swebench.py', 'training/aliyun_verified_backend.py',
            'training/test_in_loop_real_4b_freeze.py']})
    write(OUT / 'protocol.json', protocol)
    print(json.dumps(dict(frozen_rollouts=len(queue), frozen_pairs=16,
                         protocol_sha256=sha(OUT / 'protocol.json')), indent=2))


if __name__ == '__main__':
    main()
