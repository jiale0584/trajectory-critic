"""Read-only RL004 evidence analysis; writes only reports/.../offline-* files.

Run from repository root: python3 -B -m training.analysis.rl004_offline
No controller, cloud client, model loader, verifier or optimizer is imported.
"""
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import tarfile

from actor.train_step import episode_advantages
from actor.gigpo_scopes import statistics
from actor.schema import digest

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/mini-coder-agentic-rl-004'
OUT = ROOT / 'reports/mini-coder-agentic-rl-004'
SOURCES = {}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def track(path):
    key = str(path.relative_to(ROOT))
    if key not in SOURCES:
        SOURCES[key] = dict(sha256=sha(path), bytes=path.stat().st_size)
    return key


def load(path):
    track(path)
    return json.loads(path.read_text())


def text(path):
    if not path.exists():
        return ''
    track(path)
    return path.read_text()


def jsonl(path):
    return [json.loads(line) for line in text(path).splitlines() if line.strip()]


def save(name, data):
    (OUT / ('offline-' + name + '.json')).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csvout(name, rows):
    if not rows:
        return
    with (OUT / ('offline-' + name + '.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                        for k, v in row.items()})


def counts(rows, keys):
    c = Counter(tuple(r[k] for k in keys) for r in rows)
    return [dict(zip(keys, key), count=n) for key, n in sorted(c.items())]


def interval(s, n):
    # Same Wilson definition as training.agentic_rl_report.wilson; avoids importing controller dependencies.
    z = 1.959963984540054
    p = s / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return [max(0, center-half), min(1, center+half)]


def archives():
    result = {}
    for filename, receipt in [('gpu-evidence.tar.gz', 'gpu-export-verification.json'),
                              ('gpu-B-evidence.tar.gz', 'gpu-B-export-verification.json'),
                              ('original-common-for-B.tar.gz', None)]:
        path = RUN / filename
        digest = SOURCES[track(path)]['sha256']
        actual, manifests, identities = {}, {}, {}
        # Stream all payloads and drain gzip to EOF: hashes + CRC, no extraction/pickle loading.
        with gzip.open(path, 'rb') as raw:
            with tarfile.open(fileobj=raw, mode='r|') as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    stream = tar.extractfile(member)
                    h = hashlib.sha256()
                    small = bytearray()
                    capture = member.name.endswith(('manifest.json', 'identity.json', 'actor-config.json'))
                    for chunk in iter(lambda: stream.read(1024*1024), b''):
                        h.update(chunk)
                        if capture:
                            small.extend(chunk)
                    actual[member.name] = dict(sha256=h.hexdigest(), bytes=member.size)
                    if capture:
                        obj = json.loads(small)
                        if member.name.endswith('manifest.json'):
                            manifests[member.name] = obj
                        else:
                            identities[member.name] = obj
            while raw.read(1024*1024):
                pass
        failures = []
        payload = manifests.get('payload-manifest.json', {})
        if payload:
            assert set(actual)==set(payload)|{'payload-manifest.json'}
        for name, expected in payload.items():
            if actual.get(name) != expected:
                failures.append(dict(member=name, expected=expected, actual=actual.get(name)))
        for name, manifest in manifests.items():
            if name == 'payload-manifest.json':
                continue
            prefix = name.removesuffix('manifest.json')
            for filename2, expected in manifest['files'].items():
                if actual.get(prefix+filename2, {}).get('sha256') != expected:
                    failures.append(dict(member=prefix+filename2, expected=expected))
        old = load(OUT / receipt) if receipt else None
        result[filename] = dict(sha256=digest, bytes=path.stat().st_size,
            receipt_hash_equal=old['archive_sha256'] == digest if old else None,
            gzip_crc_verified=True, files=len(actual), payload_entries_verified=len(payload),
            failures=failures, manifest_sha256={k:actual[k]['sha256'] for k in manifests},
            checkpoint_manifests={k:v for k,v in manifests.items() if k!='payload-manifest.json'},
            identities=identities)
        assert not failures
        assert old is None or digest == old['archive_sha256']
    common = [v['checkpoint_manifests']['common/manifest.json'] for v in result.values()]
    assert all(c['files'] == common[0]['files'] and c['actor_version'] == common[0]['actor_version'] for c in common)
    save('archive-audit', result)
    return result


def main():
    protocol = load(OUT / 'protocol.json')
    common = load(OUT / 'common-identity.json')
    completion = load(OUT / 'formal-completion.json')
    tasks = {t['instance_id']: t for t in load(RUN / 'frozen-agent-data.json')}
    assert sha(RUN/'frozen-agent-data.json') == protocol['actor_data_sha256']
    load(RUN/'frozen-evaluation-data.json')
    assert sha(RUN/'frozen-evaluation-data.json') == protocol['verifier_data_sha256']
    for name in ('execution-addendum.json', 'scheduling-amendment.json', 'dual-gpu-authorization.json',
                 'secondary-common-verification.json', 'mechanism-acceptance.json',
                 'formal-A-completion.json', 'formal-B-completion.json', 'manual-shutdown-required.json',
                 'gpu-B-export-recovery-20261030.json'):
        load(OUT/name)
    handoff = load(OUT/'parallel-base-handoff.json')
    assert sha(OUT/'evaluation-Base.json')==handoff['base_summary_sha256']
    for name, expected_sha in handoff['retained_files_sha256'].items():
        assert SOURCES[track(ROOT/name)]['sha256']==expected_sha
    for path in sorted((OUT/'gpu-B').glob('*.json')):
        load(path)
    archive = archives()
    records, unscored = [], []
    for path in sorted((RUN/'rollouts').glob('*/result.json')):
        x = load(path)
        entry = x['entry']
        directory = path.parent
        admission = load(directory/'admission.json')
        assert admission['protocol_sha256']==sha(OUT/'protocol.json')
        for key in ('model_id','revision','base_weight_sha256','tokenizer_sha'):
            assert x['policy'][key]==common[key]
        patch = directory/'terminal.patch'
        patch_sha = SOURCES[track(patch)]['sha256'] if patch.exists() else None
        if 'terminal_patch_sha256' in x:
            assert patch_sha == x['terminal_patch_sha256']
        if x['reward'] is not None:
            assert x['evaluation']['valid'] and x['evaluation']['reward'] == x['reward']
        row = dict(run_id=entry['run_id'], batch=entry['batch_id'], task=entry['instance_id'],
            repo=tasks[entry['instance_id']]['repo'], seed=entry['root_seed'], reward=x['reward'],
            status=x['status'], policy=x['policy']['actor_version'], source=track(path),
            patch_sha256=patch_sha)
        records.append(row)
        if x['reward'] is not None:
            continue
        exc = text(directory/'infrastructure-exception.txt')
        actor = text(directory/'actor-exception.txt')
        if 'Connection refused' in actor:
            category = 'inference_tokenize_connection_refused'
        elif 'RemoteDisconnected' in actor:
            category = 'inference_remote_disconnected'
        elif "assert load(admission)['passed']" in exc:
            category = 'environment_admission_failed_before_actor'
        elif 'independent_verify' in exc and 'TimeoutError' in exc:
            category = 'independent_verifier_timeout'
        elif 'TimeoutException' in actor:
            category = 'actor_sandbox_command_timeout'
        else:
            category = 'unclassified'
        gens = jsonl(directory/'generations.jsonl')
        checkpoints = jsonl(directory/'decision-checkpoints.jsonl')
        tools = jsonl(directory/'sandbox/tools.jsonl')
        intents = jsonl(directory/'sandbox/tool-intents.jsonl')
        if (directory/'trajectory.json').exists():
            load(directory/'trajectory.json')
        # Terminal manifests can be nested under timestamped checkpoint directories.
        manifests = sorted((directory/'sandbox/checkpoints').glob('**/manifest.json'))
        terminal_manifests = [p for p in manifests if 'terminal' in str(p)]
        for p in terminal_manifests:
            load(p)
        nonempty = patch.exists() and bool(patch.read_text().strip())
        feasibility = ('completed_patch_verifier_retry_candidate' if category=='independent_verifier_timeout'
                       else 'partial_patch_only_not_completed_policy_rollout' if nonempty
                       else 'empty_patch_only_no_completed_model_submission' if patch.exists()
                       else 'no_patch_no_independent_rescore')
        if category=='independent_verifier_timeout':
            assert (directory/'verifier/patch.diff').exists()
            assert sha(directory/'verifier/patch.diff')==patch_sha
            track(directory/'verifier/patch.diff')
        unscored.append(dict(**row, category=category, error_type=x.get('error_type'),
            exception_tail=exc.splitlines()[-1] if exc else '', actor_exception_tail=actor.splitlines()[-1] if actor else '',
            patch_exists=patch.exists(), patch_bytes=patch.stat().st_size if patch.exists() else 0,
            patch_nonempty=nonempty, generations=len(gens), tool_records=len(tools),
            decision_checkpoints=len(checkpoints), terminal_manifests=len(terminal_manifests),
            last_tool_command=intents[-1].get('action',{}).get('command') if intents else None,
            attribution=('execution_timeout_model_command_and_infrastructure_not_separable'
                         if category=='actor_sandbox_command_timeout' else 'infrastructure_or_admission'),
            terminal_archive_exists=(directory/'sandbox/terminal.tar.gz').exists(),
            verifier_started=(directory/'verifier').exists(),
            verifier_eval_script_source=track(directory/'verifier/eval.sh') if (directory/'verifier/eval.sh').exists() else None,
            rescore_feasibility=feasibility,
            exception_source=str((directory/'infrastructure-exception.txt').relative_to(ROOT))))
    csvout('rollout-ledger', records)
    csvout('unscored-ledger', unscored)
    formal = [r for r in records if r['batch'].startswith(('A-', 'B-'))]
    bad = [r for r in unscored if r['batch'].startswith(('A-', 'B-'))]
    csvout('training-unscored-ledger',bad)
    csvout('evaluation-unscored-ledger',[r for r in unscored if r['batch'].startswith('eval-')])
    csvout('unscored-by-task',counts(bad,['batch','task','repo','category']))
    assert len(formal)==256 and len(bad)==115
    assert not any(r['category']=='unclassified' for r in bad)
    save('unscored-summary', dict(training_total=len(bad), by_exception=counts(bad,['category']),
        by_round=counts(bad,['batch']), by_repository=counts(bad,['repo']),
        by_round_task_repository_exception=counts(bad,['batch','task','repo','category']),
        feasibility=counts(bad,['rescore_feasibility']),
        model_failure_note='Null rewards are execution/admission/verifier exceptions, not reward=0. Seven command timeouts have unresolved model-command vs infrastructure causality; partial patches cannot recover interrupted-policy outcomes.'))
    curves, credit, decisions, checks, signal_groups = [], [], [], [], []
    for arm in ('A','B'):
        previous = common['actor_version']
        cumulative = 0
        for stage in range(1,5):
            label = f'{arm}-{stage}'
            selected = [r for r in formal if r['batch']==label]
            expected = {(iid,s) for iid in protocol['batches'][stage-1] for s in range(4)}
            assert {(r['task'],int(r['run_id'].rsplit('s',1)[1])) for r in selected} == expected
            for r in selected:
                slot = r['run_id'].rsplit('s',1)[1]
                seed = int(hashlib.sha256(f'tc-rl004-train:{stage}:{r["task"]}:{slot}'.encode()).hexdigest()[:8],16)
                assert r['seed']==seed and r['policy']==previous
            u = load(OUT/(label+'-checkpoint-update.json'))
            identity = load(OUT/(label+'-checkpoint-identity.json'))
            d = load(RUN/(label+'-checkpoint-advantages.json'))
            steps = jsonl(RUN/(label+'-checkpoint-steps.jsonl'))
            ae = episode_advantages(steps)
            assert ae == d['A_E']
            assert u['actor_version_before']==previous
            assert identity['actor_version']==u.get('actor_version_after',previous)
            assert u['checkpoint_restored'] and u['restored_optimizer_sha_equal'] and u['reload_logprob_max_error']==0
            assert identity['update_index']==cumulative+int(u['optimizer_step'])
            assert all(s['behavior_version']==previous for s in steps)
            cumulative += int(u['optimizer_step'])
            previous = identity['actor_version']
            checks.append(dict(batch=label, before=u['actor_version_before'], after=previous,
                optimizer_sha=u['optimizer_state_sha256'], reload_error=u['reload_logprob_max_error'],
                archived_manifest_canonical_digest_matches_receipt=sha_value(archive,arm,label)==u['checkpoint_manifest_sha256']))
            assert checks[-1]['archived_manifest_canonical_digest_matches_receipt']
            curves.append(dict(label=label, rollouts=len(selected), valid=sum(r['reward'] is not None for r in selected),
                successes=sum(r['reward']==1 for r in selected), unscored=sum(r['reward'] is None for r in selected),
                success_tasks=sorted({r['task'] for r in selected if r['reward']==1}),
                optimizer_step=u['optimizer_step'], cumulative_steps=cumulative, loss=u['loss'],
                gradient_l2=u['gradient_l2_before_clip'], parameter_delta_l2=u.get('parameter_delta_l2',0),
                generated_training_tokens=u['generated_tokens'], valid_training_tokens=u['valid_tokens'],
                numeric_excluded=u['anomalous_tokens'], training_token_coverage=u['train_token_coverage'],
                actor_version=previous, source=str((OUT/(label+'-checkpoint-update.json')).relative_to(ROOT))))
            assert len(steps)==len(d['A_S'])==len(u['per_decision'])
            initial = {s['episode_id']:s['environment_only_sha256'] for s in steps if s['step_id']==0}
            group_means = {}
            for g in d['repository_projection']['groups']:
                mean = sum(steps[i]['terminal_reward'] for i in g['members'])/len(g['members'])
                for i in g['members']:
                    group_means[i] = mean
            for i,s in enumerate(steps):
                assert d['A_S'][i] == s['terminal_reward']-group_means[i]
                assert d['combined'][i] == ae[i]+(d['A_S'][i] if arm=='B' else 0)
            if arm=='B':
                by_state = defaultdict(Counter)
                backward_indices, malformed_log_lines, final_backward = set(), 0, None
                for line in text(RUN/'gpu-logs'/(label+'-checkpoint-train.log')).splitlines():
                    if not line.startswith('{'):
                        malformed_log_lines += 1
                        continue
                    try:
                        logged = json.loads(line)
                    except json.JSONDecodeError:
                        malformed_log_lines += 1
                        continue
                    if logged.get('phase')=='step':
                        backward_indices.add(logged['decision_index'])
                    if logged.get('phase')=='final':
                        final_backward = logged['decisions_with_backward']
                for scope in ('repository_projection','visible_context_and_budget_equivalent'):
                    for g in d[scope]['groups']:
                        if not g['statistics']['nonzero_decisions']:
                            continue
                        members = [steps[i] for i in g['members']]
                        signal_groups.append(dict(batch=label,scope=scope,task=g['task_group_id'],anchor=g['anchor'],
                            initial_environment=g['initial_environment'],size=g['size'],episode_occurrences=g['episode_occurrences'],
                            return_mean=g['return_mean'],nonzero_tokens=g['statistics']['nonzero_tokens'],
                            distinct_visible_context_budget_signatures=len({s['visible_state_sha256'] for s in members}),
                            step_ids=[s['step_id'] for s in members],advantage_source=str((RUN/(label+'-checkpoint-advantages.json')).relative_to(ROOT))))
                path_info = {(v['episode_id'],v['step_id']):v for v in u['paths'] if v['path']=='cispo_diagnostics'}
                assert not any(v['path']=='decision_loss_or_backward_nonfinite' for v in u['paths'])
                for i,(s,pd) in enumerate(zip(steps,u['per_decision'])):
                    assert (s['episode_id'],s['step_id'])==(pd['episode_id'],pd['step_id'])
                    state = ('step_zero' if s['step_id']==0 else 'initial_environment_revisit'
                             if s['environment_only_sha256']==initial[s['episode_id']] else 'noninitial_environment')
                    n = len(s['generated_token_ids'])
                    valid = pd['total_tokens']-pd['excluded_tokens']
                    a,b,c = ae[i],d['A_S'][i],d['combined'][i]
                    diag = path_info.get((s['episode_id'],s['step_id']))
                    by_state[state].update(decisions=1,tokens=n,valid_tokens=valid,
                        AE_nonzero_decisions=int(a!=0),AE_nonzero_tokens=n*int(a!=0),
                        AS_nonzero_decisions=int(b!=0),AS_nonzero_tokens=n*int(b!=0),
                        AS_valid_nonzero_tokens=valid*int(b!=0),
                        AS_new_support_tokens=valid*int(b!=0 and a==0),
                        AS_abs_coefficient_mass=abs(b)*valid,AE_abs_coefficient_mass=abs(a)*valid)
                    decisions.append(dict(batch=label,index=i,episode=s['episode_id'],step=s['step_id'],state=state,
                        A_E=a,A_S=b,combined=c,raw_tokens=n,valid_tokens=valid,
                        nonzero_combined_backward_path=diag is not None,
                        direct_backward_log_line=i in backward_indices,
                        AS_over_AE=b/a if a else None,
                        cispo_ratio_mean=diag.get('ratio_mean') if diag else None,
                        cispo_clip_fraction=diag.get('clip_fraction') if diag else None,
                        advantage_source=str((RUN/(label+'-checkpoint-advantages.json')).relative_to(ROOT)),
                        update_source=str((OUT/(label+'-checkpoint-update.json')).relative_to(ROOT))))
                for key in ('A_E','A_S','combined'):
                    assert statistics(steps,d[key]) == d['statistics'][key]
                credit.append(dict(batch=label,statistics=d['statistics'],by_state=dict(by_state),
                    environment_signal_groups=d['repository_projection']['signal_groups'],
                    visible_context_budget_signal_groups=d['visible_context_and_budget_equivalent']['signal_groups'],
                    full_state_certified_groups=d['certified_full_state']['groups'],
                    total_gradient_l2=u['gradient_l2_before_clip'],parameter_delta_l2=u.get('parameter_delta_l2',0),
                    logged_backward_decisions=len(backward_indices),final_logged_backward_count=final_backward,
                    non_json_log_lines=malformed_log_lines,
                    separate_AE_AS_gradient_vectors_saved=False))
        assert cumulative == completion['effective_updates'][arm] == 3
    csvout('training-curves',curves)
    csvout('credit-decisions',decisions)
    csvout('credit-groups',signal_groups)
    save('credit-summary',credit)
    evaluations, aligned = {}, []
    labels = ['Base']+[f'{arm}-{s}' for s in range(1,5) for arm in ('A','B')]
    evalcurve = []
    for label in labels:
        x = load(OUT/f'evaluation-{label}.json')
        rows = x['rows']
        assert [r['entry']['instance_id'] for r in rows] == protocol['evaluation_tasks']
        assert x['valid']==sum(r['reward'] is not None for r in rows)
        assert x['successes']==sum(r['reward']==1 for r in rows)
        for row in rows:
            local = load(RUN/'rollouts'/row['entry']['run_id']/'result.json')
            assert row == local
            iid = row['entry']['instance_id']
            assert row['entry']['root_seed']==int(hashlib.sha256(('tc-rl004-eval:'+iid).encode()).hexdigest()[:8],16)
            assert row['policy']['actor_version']==x['identity']['actor_version']
        evaluations[label] = {r['entry']['instance_id']:r['reward'] for r in rows}
        ev = dict(label=label,successes=x['successes'],valid=x['valid'],frozen=12,
            unscored=12-x['valid'],wilson95=interval(x['successes'],x['valid']),
            frozen_success_bounds=[x['successes']/12,(x['successes']+12-x['valid'])/12],
            model_version=x['identity']['actor_version'])
        evalcurve.append(ev)
    for iid in protocol['evaluation_tasks']:
        aligned.append(dict(task=iid,repo=tasks[iid]['repo'],
            seed=int(hashlib.sha256(('tc-rl004-eval:'+iid).encode()).hexdigest()[:8],16),
            **{label:evaluations[label][iid] for label in labels}))
    csvout('evaluation-aligned',aligned)
    save('evaluation-curves',evalcurve)
    comparisons = []
    for stage in range(1,5):
        for left,right in [(f'A-{stage}',f'B-{stage}'),('Base',f'A-{stage}'),('Base',f'B-{stage}')]:
            both = [iid for iid in protocol['evaluation_tasks'] if evaluations[left][iid] is not None and evaluations[right][iid] is not None]
            cells = {key:[] for key in ('left_only_success','right_only_success','both_success','both_failure')}
            for iid in both:
                a,b=evaluations[left][iid],evaluations[right][iid]
                cells['both_success' if a==b==1 else 'both_failure' if a==b==0 else 'left_only_success' if a==1 else 'right_only_success'].append(iid)
            a,b=len(cells['left_only_success']),len(cells['right_only_success'])
            n=a+b
            p=min(1,2*sum(math.comb(n,k)*.5**n for k in range(min(a,b)+1))) if n else 1
            comparisons.append(dict(left=left,right=right,common_valid=len(both),common_valid_tasks=both,**cells,
                left_scored_only=[i for i in protocol['evaluation_tasks'] if evaluations[left][i] is not None and evaluations[right][i] is None],
                right_scored_only=[i for i in protocol['evaluation_tasks'] if evaluations[left][i] is None and evaluations[right][i] is not None],
                both_unscored=[i for i in protocol['evaluation_tasks'] if evaluations[left][i] is None and evaluations[right][i] is None],
                success_difference_right_minus_left=(b-a)/len(both),exact_mcnemar_p=p))
    triple = [i for i in protocol['evaluation_tasks'] if all(evaluations[k][i] is not None for k in ('Base','A-4','B-4'))]
    fa,fb=evaluations['A-4'],evaluations['B-4']
    sa,sb=sum(v==1 for v in fa.values()),sum(v==1 for v in fb.values())
    ma,mb=sum(v is None for v in fa.values()),sum(v is None for v in fb.values())
    save('paired-evaluation',dict(comparisons=comparisons,final_three_way_common_tasks=triple,
        final_three_way_successes={k:sum(evaluations[k][i]==1 for i in triple) for k in ('Base','A-4','B-4')},
        final_frozen_difference_bounds_B_minus_A=[(sb-sa-ma)/12,(sb+mb-sa)/12]))
    mechanism = [r for r in records if r['batch'].startswith('M-')]
    save('integrity',dict(protocol_frozen_hashes_match=True,formal_rollouts=256,train_seed_policy_schedule_checks_passed=True,
        evaluation_rows_equal_raw=True,mechanism_rollouts=len(mechanism),mechanism_valid=sum(r['reward'] is not None for r in mechanism),
        mechanism_successes=sum(r['reward']==1 for r in mechanism),mechanism_excluded_from_formal=True,
        training_checks=checks,common_actor_version=common['actor_version'],
        common_payloads_equal_across_three_archives=True,
        shutdown_evidence='User confirmed both GPUs stopped; local final receipts request manual console stop, not final provider-state proof. No cloud API called.'))
    for path in (Path(__file__),ROOT/'actor/train_step.py',ROOT/'actor/gigpo_scopes.py',ROOT/'actor/schema.py',ROOT/'training/agentic_rl_rollout.py',ROOT/'training/agentic_rl_session.py',ROOT/'training/agentic_rl_report.py',ROOT/'training/agentic_rl_gpu.py'):
        track(path)
    save('source-manifest',SOURCES)
    print(json.dumps(dict(formal=len(formal),unscored=len(bad),
        unscored_causes=counts(bad,['category']),feasibility=counts(bad,['rescore_feasibility']),
        final_pair=comparisons[-3],three_way=triple,
        all_checkpoint_digests_match=all(c['archived_manifest_canonical_digest_matches_receipt'] for c in checks)),ensure_ascii=False,indent=2))


def sha_value(archive,arm,label):
    name = 'gpu-evidence.tar.gz' if arm=='A' else 'gpu-B-evidence.tar.gz'
    # Trainer receipt uses actor.schema.digest(JSON), not SHA256(raw file bytes).
    return digest(archive[name]['checkpoint_manifests'][label+'-checkpoint/manifest.json'])


if __name__ == '__main__':
    main()
