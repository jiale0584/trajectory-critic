"""Evidence-based, pre-agent retry admission for the existing ledger only."""
from pathlib import Path
import time

from critic_data import ROOT, read, write, sha
from adaptive_rollout.runner import _load_rollout_state, _validate_rollout_artifacts

RUN = ROOT / 'runs/night-001'
EXPERIMENT = 'trajectory-critic-night-001'


def safe_template_failure(job):
    trials = list(job.glob('*/result.json'))
    if len(trials) != 1:
        return None
    trial = read(trials[0])
    error = (trial.get('exception_info') or {}).get('exception_message', '')
    if not ('409' in error and 'template' in error.lower() and any(
            s in error for s in ('CREATING', 'PENDING_BUILD', 'BUILDING'))):
        return None
    # Positive phase evidence, not merely missing accounting in collector error.
    if any(trial.get(k) is not None for k in ('agent_setup', 'agent_execution', 'agent_result', 'verifier')):
        return None
    if not trial.get('environment_setup') or not trial.get('finished_at'):
        return None
    agent = trials[0].parent / 'agent'
    if agent.exists() and any(p.is_file() for p in agent.rglob('*')):
        return None
    return {'trial_result': str(trials[0]), 'trial_result_sha256': sha(trials[0]),
            'error': error, 'occurred_at': trial['exception_info']['occurred_at'],
            'model_calls': 0, 'proof': 'terminal_environment_failure_before_agent_setup'}


def safe_setup_failure(job):
    """Terminal Harbor setup proves CheckpointHarborAgent.run never started.

    Missing accounting alone is not proof. Restrict this recovery to observed
    transport/setup failures with explicit phase fields and no agent artifacts.
    """
    paths = list(job.glob('*/result.json'))
    if len(paths) != 1:
        return None
    trial = read(paths[0])
    error = trial.get('exception_info') or {}
    if error.get('exception_type') not in {'ConnectError', 'ConnectTimeout', 'ReadTimeout',
                                          'WriteTimeout', 'AgentSetupTimeoutError'}:
        return None
    if not {'agent_execution', 'agent_result', 'verifier'} <= set(trial):
        return None
    if any(trial[k] is not None for k in ('agent_execution', 'agent_result', 'verifier')):
        return None
    if not trial.get('finished_at') or not trial.get('environment_setup'):
        return None
    agent_config = trial.get('config', {}).get('agent', {})
    if (agent_config.get('name') or agent_config.get('import_path')) != 'adaptive_rollout.harbor_agent:CheckpointHarborAgent':
        return None
    agent = paths[0].parent/'agent'
    if agent.exists() and any(p.is_file() for p in agent.rglob('*')):
        return None
    return {'trial_result': str(paths[0]), 'trial_result_sha256': sha(paths[0]),
            'error': error.get('exception_message'), 'error_type': error['exception_type'],
            'occurred_at': error.get('occurred_at'), 'model_calls': 0, 'kind': 'setup_network',
            'proof': 'terminal_checkpoint_agent_setup_before_run_with_no_agent_artifacts'}


def prepare_template_retry(attempt, ledger, *, proof_fn=safe_template_failure):
    """Persist recovery intent before moving evidence; safe across interruptions."""
    job = RUN / 'harbor/jobs' / (EXPERIMENT + '-' + attempt['id'])
    intent = attempt.get('recovery_intent')
    if intent:
        archive = Path(intent['archive'])
    else:
        proof = proof_fn(job)
        if proof is None:
            return False
        number = len(attempt.get('infrastructure_history', [])) + 1
        kind = proof.get('kind', 'template')
        archive = RUN / 'history' / f"{attempt['id']}-{kind}-{number:03d}"
        intent = {'archive': str(archive), 'proof': proof, 'epoch': time.time(), 'kind': kind}
        attempt['recovery_intent'] = intent
        write(RUN / 'ledger.json', ledger)
    archive.mkdir(parents=True, exist_ok=True)
    if job.exists():
        assert not (archive / 'job').exists(), 'Ambiguous recovery evidence'
        job.rename(archive / 'job')
    assert (archive / 'job').exists(), 'Missing archived failure evidence'
    result = RUN / 'results' / (attempt['id'] + '.json')
    if result.exists():
        write(archive / 'result.json', read(result))
    write(archive / 'evidence.json', intent)
    attempt.setdefault('infrastructure_history', []).append(intent)
    attempt.update(status='retry_pending', retry_kind='pre_agent_'+intent.get('kind', 'template_ready'),
                   infrastructure_failure_count=len(attempt['infrastructure_history']))
    attempt.pop('recovery_intent', None)
    write(RUN / 'ledger.json', ledger)
    return True


def prepare_setup_retry(attempt, ledger):
    # Only startup reconciliation uses this path. Persistent network failures
    # still return to the existing systemic-failure stop, not an infinite retry.
    return prepare_template_retry(attempt, ledger, proof_fn=safe_setup_failure)


def prepare_regrade_retry(attempt, ledger):
    """Recover this adapter's missing-provisioning incident, never rerun model.

    The completed rollout must pass ARE validation and match durable identity.
    Other verifier errors or already provisioned jobs are not auto-retried.
    """
    if EXPERIMENT != 'trajectory-critic-night-001':
        return False  # This historical regression is not a generic verifier retry.
    job = RUN / 'harbor/jobs' / (EXPERIMENT + '-' + attempt['id'] + '-regrade')
    intent = attempt.get('regrade_recovery_intent')
    if intent:
        archive = Path(intent['archive'])
    else:
        paths = list(job.glob('*/result.json'))
        if len(paths) != 1:
            return False
        trial = read(paths[0])
        error = trial.get('exception_info') or {}
        env = trial.get('config', {}).get('environment', {})
        log = job / 'job.log'
        text = log.read_text() if log.exists() else ''
        if (error.get('exception_type') != 'RewardFileNotFoundError'
                or env.get('import_path') != 'template_ready:ReadyAlibabaEnvironment'
                or not trial.get('finished_at') or 'TEMPLATE ' not in text
                or 'provisioning_complete' in text):
            return False
        candidate = attempt['candidate']
        state_path = RUN / 'states' / (attempt['id'] + '.json')
        state = _load_rollout_state(state_path, task_id=candidate['task_id'],
                    branch_id=attempt['id'], experiment_identity=EXPERIMENT,
                    checkpoint_fingerprint=candidate['checkpoint_fingerprint'])
        assert state is not None, 'Regrade recovery requires durable completed rollout'
        artifacts = _validate_rollout_artifacts(Path(state['job_dir']))
        assert artifacts['patch_sha256'] == state['patch_sha256']
        archive = RUN / 'history' / (attempt['id'] + '-regrade-provisioning')
        intent = {'archive': str(archive), 'epoch': time.time(), 'kind': 'regrade_provisioning',
                  'proof': {'error': error, 'trial_result_sha256': sha(paths[0]),
                            'rollout_state_sha256': sha(state_path), 'patch_sha256': state['patch_sha256'],
                            'model_retry_calls': 0, 'recovery': 'regrade_only'}}
        attempt['regrade_recovery_intent'] = intent
        write(RUN / 'ledger.json', ledger)
    archive.mkdir(parents=True, exist_ok=True)
    if job.exists():
        assert not (archive / 'job').exists(), 'Ambiguous regrade archive'
        job.rename(archive / 'job')
    assert (archive / 'job').exists()
    result = RUN / 'results' / (attempt['id'] + '.json')
    if result.exists():
        write(archive / 'result.json', read(result))
    write(archive / 'evidence.json', intent)
    attempt.setdefault('infrastructure_history', []).append(intent)
    attempt.update(status='retry_pending', retry_kind='regrade_only_provisioning',
                   infrastructure_failure_count=len(attempt['infrastructure_history']))
    attempt.pop('regrade_recovery_intent', None)
    write(RUN / 'ledger.json', ledger)
    return True
