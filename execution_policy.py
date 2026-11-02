"""Traceably authorize the frozen counterfactual-002 queue, without executing it."""
import fcntl
import time

from critic_data import ROOT, read, write, digest

BATCH = 'counterfactual-002'
RUN = ROOT/'runs'/BATCH
PLAN = ROOT/'plans'/BATCH


def main():
    with (RUN/'collector.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config, acceptance, ledger = (read(RUN/name) for name in ('config.json', 'acceptance.json', 'ledger.json'))
        queue = read(RUN/'queue.json')
        assert digest(queue) == config['queue_digest'] == acceptance['queue_digest'] == ledger['queue_digest']
        assert queue == read(PLAN/'queue.json')
        if config.get('execution_policy', {}).get('version') == 2:
            print('Full frozen queue execution policy already recorded')
            return
        assert not ledger['attempts'], 'Initial policy transition requires an unstarted batch'
        archive = PLAN/'history/first-task-coverage.json'
        assert not archive.exists(), 'Policy archive must not be overwritten'
        evidence = {'epoch': time.time(), 'source_commit': '8a5b598',
                    'queue_digest': digest(queue), 'config': config, 'acceptance': acceptance,
                    'ledger_before_execution': ledger, 'data_before_execution': read(ROOT/'data/CURRENT.json')}
        write(archive, evidence)
        write(RUN/'history/first-task-coverage.json', evidence)
        config = {**config, 'status': 'authorized_for_collection', 'admission_review': None,
                  'review_policy': 'Coverage is an intermediate statistic only; never a stopping boundary.',
                  'execution_policy': {'version': 2, 'natural_end': 'all_126_frozen_candidates_processed',
                                       'early_stop': ['systemic_failure', 'explicit_user_stop'],
                                       'source': 'user_requested_full_queue_execution',
                                       'previous_policy_evidence': str(archive)}}
        acceptance = {**acceptance, 'admission_review_digest': digest(None),
                      'execution_policy_digest': digest(config['execution_policy'])}
        ledger = {**ledger, 'execution_policy_version': 2}
        for directory in (PLAN, RUN):
            write(directory/'config.json', config)
            write(directory/'acceptance.json', acceptance)
        write(RUN/'ledger.json', ledger)
        assert digest(read(RUN/'queue.json')) == evidence['queue_digest']
        print('Authorized all 126 frozen candidates; archived original 9-task boundary; model calls=0')


if __name__ == '__main__':
    main()
