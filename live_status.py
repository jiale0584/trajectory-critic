"""Non-mutating cloud inspection: list/info/commands/files only, no connect/exec."""
import asyncio
from collections import Counter
import json
import os
import time

import httpx
from e2b import AsyncSandbox
from e2b.connection_config import ConnectionConfig
from packaging.version import Version

from critic_data import ROOT, read, write, message_view
from adaptive_rollout.checkpoint import load_checkpoint

RUN = ROOT / 'runs/night-001'


async def main():
    ledger = read(RUN / 'ledger.json')
    attempts = {a['id']: a for a in ledger['attempts']}
    session_branches = {}
    for branch in attempts:
        for suffix in ('', '-regrade'):
            job = RUN / 'harbor/jobs' / ('trajectory-critic-night-001-' + branch + suffix)
            for p in job.glob('*/config.json'):
                session_branches[p.parent.name + '__env'] = (branch, bool(suffix))
    async with httpx.AsyncClient(base_url=os.environ['E2B_API_URL'],
                                 headers={'X-API-Key': os.environ['E2B_API_KEY']},
                                 trust_env=False, timeout=30) as client:
        r = await client.get('/sandboxes')
        r.raise_for_status()
        sandboxes = [s for s in r.json() if s.get('metadata', {}).get('are_experiment_id') == 'trajectory-critic-night-001']
        async def inspect(s):
            session = s.get('metadata', {}).get('session_id')
            branch, regrade = session_branches.get(session, (None, False))
            row = {'sandbox_id': s['sandboxID'], 'session': session, 'branch': branch,
                   'provider_state': s['state'], 'phase': 'regrade' if regrade else 'sandbox_agent_setup',
                   'inspected_at': time.time()}
            info = await client.get('/sandboxes/' + s['sandboxID'])
            if info.status_code == 404:
                row['phase'] = 'finished_during_inspection'
                return row
            info.raise_for_status()
            d = info.json()
            sandbox = AsyncSandbox(sandbox_id=s['sandboxID'], envd_version=Version(d['envdVersion']),
                                   envd_access_token=d.get('envdAccessToken'), sandbox_domain=d.get('domain'),
                                   connection_config=ConnectionConfig(extra_sandbox_headers={
                                       'X-Access-Token': d.get('envdAccessToken') or '',
                                       'E2b-Sandbox-Id': s['sandboxID'],
                                       'E2b-Sandbox-Port': str(ConnectionConfig.envd_port)}))
            try:
                commands = await sandbox.commands.list(request_timeout=15)
                row['commands'] = [{'cmd': c.cmd, 'args': c.args} for c in commands]
                if not regrade and any('sandbox_runner' in str(c) for c in row['commands']):
                    row['phase'] = 'checkpoint_restore_or_first_model_call'
                if branch and not regrade:
                    try:
                        raw = json.loads(await sandbox.files.read('/logs/agent/mini-swe-agent.trajectory.json', request_timeout=15))
                    except Exception as exc:
                        row['trajectory_read'] = type(exc).__name__
                    else:
                        _, checkpoint = load_checkpoint(attempts[branch]['candidate']['checkpoint_path'])
                        prefix = checkpoint['messages']
                        messages = raw['messages']
                        row['restored_prefix_aligned'] = [message_view(m) for m in messages[:len(prefix)]] == [message_view(m) for m in prefix]
                        row['suffix_assistant_decisions'] = sum(m['role'] == 'assistant' for m in messages[len(prefix):])
                        row['phase'] = 'model_execution_and_tools' if row['suffix_assistant_decisions'] else 'restore_complete_first_call_pending'
            except Exception as exc:
                row['inspection_error'] = type(exc).__name__
            finally:
                await sandbox._envd_api.aclose()
            return row
        rows = await asyncio.gather(*(inspect(s) for s in sandboxes))
    report = {'epoch': time.time(), 'sandbox_count': len(rows),
              'phase_counts': dict(Counter(r['phase'] for r in rows)), 'sandboxes': rows}
    write(RUN / 'live-cloud-status.json', report)
    print(json.dumps({k:v for k,v in report.items() if k != 'sandboxes'}, ensure_ascii=False))
    for row in rows:
        print(json.dumps({k:v for k,v in row.items() if k != 'commands'}, ensure_ascii=False))


if __name__ == '__main__':
    asyncio.run(main())
