"""Freeze and run exactly sixteen zero-update A/C action-interface episodes."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import random
import signal
import tarfile
import traceback

from .ab_prepare import code_hashes
from .local_edit import LocalEditEnvironment, PROTOCOL
from .repo_environment import ROOT, RepositoryEnvironment, private_harness, public_harness
from .schema import digest, file_sha, write_new

CONFIG = ROOT/'actor/protocol_compare.json'
EVIDENCE = ROOT/'reports/local-edit-v1'
HISTORICAL_SHA = 'e666609dbbbc45856cda1b38b1a678a0b185d89ebf77d1bea119bdfc28de4710'


def schedule(protocol):
    rows = []
    for task in protocol['task_seeds']:
        for seed in task['seeds']:
            pair = len(rows)//2
            for label in (('A', 'C') if pair % 2 == 0 else ('C', 'A')):
                rows.append({'episode_id': f'p{pair:02d}-{label}', 'pair': pair,
                    'task_id': task['task_id'], 'seed': seed, 'protocol_label': label})
    if len(rows) != 16 or Counter(r['protocol_label'] for r in rows) != {'A': 8, 'C': 8}:
        raise ValueError('comparison must contain exactly eight pairs/sixteen episodes')
    return rows


def freeze(archive, output):
    if file_sha(archive) != HISTORICAL_SHA:
        raise ValueError('unexpected historical archive')
    protocol = json.loads(CONFIG.read_text())
    checks = json.loads((EVIDENCE/'local-tests.json').read_text())
    history = json.loads((EVIDENCE/'history-intents.json').read_text())
    if not checks['passed'] or checks['code_sha256'] != code_hashes():
        raise ValueError('current implementation requires passing targeted local test evidence')
    if (history['converted_cases_applied'] != 5 or not history['historical_data_unchanged'] or
        any(file_sha(ROOT/'actor'/name) != sha for name, sha in history['code_sha256'].items())):
        raise ValueError('historical conversion evidence does not match implementation')
    task_path = ROOT/protocol['task_manifest']
    tasks = [t for t in json.loads(task_path.read_text())['tasks'] if t['split'] == 'train']
    if [t['task_id'] for t in tasks] != [t['task_id'] for t in protocol['task_seeds']]:
        raise ValueError('task distribution changed')
    with tarfile.open(archive) as tar:
        prior = json.load(tar.extractfile('trajectory-critic/training/artifacts/ab-v2-linux-freeze/freeze.json'))
    config = json.loads((ROOT/protocol['base_config']).read_text())
    config.update(protocol['config_overrides'])
    if config != prior['config'] or any(t not in prior['tasks'] for t in tasks):
        raise ValueError('Actor config or contracts differ from original v2')
    if prior['code_sha256']['repo_environment.py'] != file_sha(ROOT/'actor/repo_environment.py'):
        raise ValueError('legacy A executor changed')
    for task in tasks:
        evidence = prior['frozen_tasks'][task['task_id']]
        if (evidence['private_harness_sha256'] != file_sha(private_harness(task)) or
            evidence['public_harness_sha256'] != file_sha(public_harness(task))):
            raise ValueError('grading changed')
    numeric = json.loads((ROOT/protocol['numeric_protocol']).read_text())['numeric_admission']
    seeds = [s for t in protocol['task_seeds'] for s in t['seeds']]
    if len(set(seeds)) != 8 or any(abs(a-b) < 12 for i, a in enumerate(seeds) for b in seeds[i+1:]):
        raise ValueError('episode/decision seed overlap')
    result = {'schema': 'tc-agent-protocol-ac-definition-freeze-v1', 'gpu_executed': False,
        'protocol': protocol, 'schedule': schedule(protocol), 'config': config, 'numeric_rule': numeric,
        'tasks': tasks, 'frozen_tasks': {t['task_id']: prior['frozen_tasks'][t['task_id']] for t in tasks},
        'protocol_sha256': file_sha(CONFIG), 'task_manifest_sha256': file_sha(task_path),
        'numeric_protocol_sha256': file_sha(ROOT/protocol['numeric_protocol']), 'code_sha256': code_hashes(),
        'historical_archive_sha256': HISTORICAL_SHA, 'legacy_executor_sha256': prior['code_sha256']['repo_environment.py'],
        'reused_isolation': {k: prior[k] for k in ('sandbox_backend', 'sandbox_runtime_sha256', 'linux_isolation_probe')},
        'optimizer_steps': 0, 'new_actor_samples': 0,
        'local_tests_sha256': file_sha(EVIDENCE/'local-tests.json'),
        'history_intents_sha256': file_sha(EVIDENCE/'history-intents.json'),
        'comparison_is_not_formal_algorithm_ABC': True}
    write_new(output, result)
    return result


def verify_definition(path):
    frozen = json.loads(path.read_text())
    p = frozen['protocol']
    config = json.loads((ROOT/p['base_config']).read_text())
    config.update(p['config_overrides'])
    tasks = [t for t in json.loads((ROOT/p['task_manifest']).read_text())['tasks'] if t['split'] == 'train']
    if (p != json.loads(CONFIG.read_text()) or frozen['protocol_sha256'] != file_sha(CONFIG)
        or frozen['code_sha256'] != code_hashes() or frozen['config'] != config or frozen['tasks'] != tasks
        or frozen['task_manifest_sha256'] != file_sha(ROOT/p['task_manifest'])
        or frozen['numeric_protocol_sha256'] != file_sha(ROOT/p['numeric_protocol'])
        or frozen['numeric_rule'] != json.loads((ROOT/p['numeric_protocol']).read_text())['numeric_admission']
        or frozen['local_tests_sha256'] != file_sha(EVIDENCE/'local-tests.json')
        or frozen['history_intents_sha256'] != file_sha(EVIDENCE/'history-intents.json')
        or frozen['schedule'] != schedule(p) or p['optimizer_steps'] != 0
        or p['protocols']['C'] != PROTOCOL):
        raise ValueError('code, definition, schedule, config or contracts changed after freeze')
    return frozen


def metrics(steps, episodes):
    parsed = [s for s in steps if s['actual_tool_arguments'] is not None]
    edits = [s for s in parsed if s['actual_tool_arguments']['name'] in ('edit_function', 'edit_text')]
    errors = lambda s: s['tool_output_evidence'][0]['status'] in ('invalid_action', 'tool_error')
    transitions, loops, repeated = 0, 0, 0
    for episode in episodes:
        members = [s for s in steps if s['episode_id'] == episode['episode_id']]
        seen = set()
        for i, s in enumerate(members):
            ev = s['tool_output_evidence'][0]
            if errors(s):
                identity = digest([s['environment_state_id'], s['actual_tool_arguments'] or s['raw_assistant_text'],
                    ev.get('error', {}).get('code', ev['stderr'])])
                repeated += identity in seen
                seen.add(identity)
                if i+1 < len(members):
                    transitions += 1
                    nxt = members[i+1]
                    loops += errors(nxt) and nxt['environment_state_id'] == s['environment_state_id']
    count = lambda ss, predicate: sum(bool(predicate(s['tool_output_evidence'][0])) for s in ss)
    applied = count(edits, lambda ev: ev['status'] == 'ok')
    changed = count(edits, lambda ev: ev['status'] == 'ok' and ev['changed_files'])
    successes = sum(e['reward'] == 1 for e in episodes)
    tasks = {t: [e['reward'] for e in episodes if e['task_id'] == t] for t in sorted({e['task_id'] for e in episodes})}
    return {'episodes': len(episodes), 'decisions': len(steps), 'parsed': len(parsed),
        'parser_valid_rate': len(parsed)/len(steps) if steps else 0.,
        'tool_errors': count(parsed, lambda ev: ev['status'] == 'tool_error'),
        'tool_error_rate': count(parsed, lambda ev: ev['status'] == 'tool_error')/len(parsed) if parsed else 0.,
        'parsed_edits': len(edits), 'applied_edits': applied, 'changed_edits': changed,
        'idempotent_edits': applied-changed,
        'edit_apply_rate': applied/len(edits) if edits else 0.,
        'edit_changed_rate': changed/len(edits) if edits else 0.,
        'error_transitions': transitions, 'failure_loops': loops,
        'failure_loop_rate': loops/transitions if transitions else 0., 'exact_repeated_failed_actions': repeated,
        'successes': successes, 'private_success_rate': successes/len(episodes) if episodes else 0.,
        'successful_tasks': sum(any(r == 1 for r in rewards) for rewards in tasks.values()),
        'mixed_reward_tasks': sum(min(rewards) != max(rewards) for rewards in tasks.values()), 'task_rewards': tasks,
        'budget_exhaustion_rate': sum(e['termination'] != 'actor_finish' for e in episodes)/len(episodes) if episodes else 0.,
        'terminations': dict(Counter(e['termination'] for e in episodes)),
        'public_test_passes': count(parsed, lambda ev: ev.get('test_evidence', {}).get('reward') == 1),
        'generated_tokens': sum(len(s['generated_token_ids']) for s in steps),
        'changed_file_events': sum(len(s['tool_output_evidence'][0]['changed_files']) for s in edits),
        'edit_blocks': sum(len(s['actual_tool_arguments']['arguments'].get('blocks', [None])) for s in edits),
        'tool_chain': dict(Counter(s['actual_tool_arguments']['name'] for s in parsed)),
        'optimizer_steps': 0}


def screen(protocol, results):
    a, c, rule = results['A'], results['C'], protocol['screening']
    checks = {'C_parser': c['parser_valid_rate'] >= rule['min_C_parser_valid_rate'],
        'C_edit_application': c['edit_apply_rate'] >= rule['min_C_edit_apply_rate'],
        'C_failure_loop_reduction': c['failure_loop_rate'] <= a['failure_loop_rate']*rule['max_C_failure_loop_relative_to_A'],
        'C_task_success_coverage': c['successful_tasks'] >= rule['min_C_successful_tasks'],
        'C_more_successes': c['successes'] > a['successes'],
        'C_budget': c['budget_exhaustion_rate'] <= rule['max_C_budget_exhaustion_rate']}
    return {'checks': checks, 'worth_further_validation': all(checks.values()),
        'formal_calibration_passed': False, 'RL_learning_effect_proven': False,
        'interpretation': ('candidate for further validation' if all(checks.values()) else
            'interface improved but semantic task success still blocked' if checks['C_parser'] and checks['C_edit_application'] else
            'inspect interface failures before further training')}


def run(freeze_path, model_path, output):
    frozen = verify_definition(freeze_path)
    import numpy as np
    import peft
    import torch
    import transformers
    from .transport import Actor
    from .multistep import collect_episode, audit_context
    from .numeric_filter import probability_audit, NumericPause
    from .gigpo import estimate
    if platform.system() != 'Linux':
        raise ValueError('real comparison uses the fixed Linux GPU environment, not a Mac model fallback')
    if frozen['protocol']['runtime_versions'] != {'torch': torch.__version__, 'cuda': torch.version.cuda,
        'transformers': transformers.__version__, 'peft': peft.__version__}:
        raise ValueError('runtime differs from fixed 7B stack')
    isolation = frozen['reused_isolation']
    if os.environ.get('TC_REPO_SANDBOX', 'bubblewrap') != isolation['sandbox_backend'] or not all(isolation['linux_isolation_probe'].values()):
        raise ValueError('use the already verified isolation backend')
    if isolation['sandbox_backend'] == 'chroot_seccomp' and file_sha(Path(os.environ['TC_JAIL_RUNTIME'])/'runtime.json') != isolation['sandbox_runtime_sha256']:
        raise ValueError('restored isolation runtime identity mismatch')
    output.mkdir(parents=True, exist_ok=False)
    write_new(output/'freeze.json', frozen)
    write_new(output/'experiment.json', {'freeze_sha256': file_sha(freeze_path), 'schedule': frozen['schedule'],
        'label_scope': frozen['protocol']['label_scope'], 'optimizer_steps': 0,
        'source_commit': subprocess_commit(), 'no_automatic_replay': True})
    def timeout(signum, frame):
        raise RuntimeError('frozen comparison wall budget exhausted')
    old_handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(frozen['protocol']['session_timeout_seconds'])
    try:
        seed = frozen['config']['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        actor = Actor.load(frozen['config'], model_path=model_path, device='cuda', dtype='bfloat16')
        if actor.update_index != 0:
            raise RuntimeError('comparison requires raw unupdated Actor')
        before = (actor.version(), actor.version('behavior'), actor.update_index)
        write_new(output/'raw-actor.json', {'actor_version': before[0], 'behavior_version': before[1],
            'base_identity': actor.base_identity, 'tokenizer_sha256': actor.tokenizer_sha,
            'initialization_seed': seed, 'optimizer_created': False, 'optimizer_steps': 0})
        by_label = {label: {'steps': [], 'episodes': []} for label in ('A', 'C')}
        tasks = {t['task_id']: t for t in frozen['tasks']}
        for row in frozen['schedule']:
            directory = output/row['episode_id']
            directory.mkdir()
            task = tasks[row['task_id']]
            cls = RepositoryEnvironment if row['protocol_label'] == 'A' else LocalEditEnvironment
            environment = cls(task, directory, frozen['frozen_tasks'][task['task_id']])
            environment.budget = frozen['protocol']['budget']
            steps, episode = collect_episode(actor, task, directory,
                batch_id='agent-protocol-ac-001-'+row['protocol_label'], episode_id=row['episode_id'],
                seed=row['seed'], max_steps=12, max_tokens=768, environment=environment)
            if not steps or (actor.version(), actor.version('behavior'), actor.update_index) != before:
                raise RuntimeError('empty episode or raw Actor changed; no continuation')
            episode.update(protocol_label=row['protocol_label'], pair=row['pair'], seed=row['seed'])
            write_new(directory/'episode.json', episode)
            by_label[row['protocol_label']]['steps'].extend(steps)
            by_label[row['protocol_label']]['episodes'].append(episode)
        results, numeric_pauses = {}, []
        for label, data in by_label.items():
            write_new(output/f'{label}-context.json', audit_context(actor, data['steps']))
            try:
                probability_audit(actor, data['steps'], output/f'{label}-probability.json', frozen['numeric_rule'])
            except NumericPause as exc:
                numeric_pauses.append({'label': label, 'report': exc.report})
            gigpo_config = json.loads((ROOT/'actor/gigpo.json').read_text())
            write_new(output/f'{label}-gigpo-diagnostic.json', estimate(data['steps'], gigpo_config))
            results[label] = metrics(data['steps'], data['episodes'])
        if (actor.version(), actor.version('behavior'), actor.update_index) != before:
            raise RuntimeError('probability audit changed raw Actor')
        report = {'schema': 'tc-agent-protocol-ac-results-v1', 'protocol_results': results,
            'screening': screen(frozen['protocol'], results), 'numeric_pauses': numeric_pauses,
            'raw_actor_unchanged': True, 'optimizer_steps': 0, 'episodes': 16,
            'pairs': [{'pair': i, 'A': by_label['A']['episodes'][i], 'C': by_label['C']['episodes'][i]} for i in range(8)]}
        if numeric_pauses:
            report['screening']['worth_further_validation'] = False
            report['screening']['interpretation'] = 'large-scale numerical anomaly requires report before any training'
        write_new(output/'results.json', report)
        write_new(output/'artifact-manifest.json', {'schema': 'tc-agent-protocol-ac-artifacts-v1',
            'files': {str(p.relative_to(output)): file_sha(p) for p in sorted(output.rglob('*')) if p.is_file()},
            'optimizer_steps': 0, 'episodes': 16})
    except Exception as exc:
        write_new(output/'failure.json', {'error': str(exc), 'traceback': traceback.format_exc(),
            'no_automatic_replay': True, 'optimizer_steps': 0})
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def subprocess_commit():
    import subprocess
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['freeze', 'plan', 'run'])
    parser.add_argument('--archive', type=Path, default=ROOT/'training/artifacts/project2-7b-ab-v2-001.tar.gz')
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.command == 'freeze':
        if not args.output:
            parser.error('freeze requires a new --output file')
        freeze(args.archive, args.output)
    elif args.command == 'plan':
        frozen = verify_definition(args.freeze) if args.freeze else {'protocol': json.loads(CONFIG.read_text())}
        print(json.dumps(schedule(frozen['protocol']), indent=2))
    else:
        if not args.freeze or not args.model_path or not args.output:
            parser.error('run requires --freeze, --model-path and new --output directory')
        run(args.freeze, args.model_path, args.output)


if __name__ == '__main__':
    main()
