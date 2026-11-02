"""Collection-local Alibaba adapter: coordinate builds, require actual READY.

Only template admission is serialized, per alias, across Harbor processes.
Sandbox creation and all rollout/regrade execution retain the original limits.
"""
from __future__ import annotations

import asyncio
import fcntl
import json
import os
import time
from pathlib import Path

import httpx
from adaptive_rollout.alibaba_e2b import AlibabaE2BEnvironment

RUN = Path(os.environ.get('TC_RUN_DIR', Path(__file__).resolve().parent / 'runs/night-001'))
TRANSIENT = {'creating', 'pending_build', 'building', 'waiting', 'pending'}


def template_conflict(message):
    return '409' in message and 'template' in message.lower() and any(
        state in message.upper() for state in ('CREATING', 'PENDING_BUILD', 'BUILDING'))


async def template_info(client, alias):
    response = await client.get('/templates/aliases/' + alias)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    template_id = response.json()['templateID']
    response = await client.get('/templates/' + template_id)
    response.raise_for_status()
    info = response.json()
    builds = info.get('builds', [])
    if not builds:
        raise RuntimeError(f'Template {alias} has no build evidence: {info}')
    latest = max(builds, key=lambda b: b.get('createdAt', ''))
    return {'alias': alias, 'template_id': template_id, 'build_id': latest['buildID'],
            'status': latest['status'].lower(), 'build': latest}


async def wait_ready(probe, event, sleep=asyncio.sleep):
    """Never equate alias existence with readiness; unknown/terminal states stop."""
    previous = None
    while True:
        info = await probe()
        if info is None:
            raise RuntimeError('Template disappeared during readiness wait')
        status = info['status']
        if status != previous:
            event(info)
            previous = status
        if status == 'ready':
            return info
        if status not in TRANSIENT:
            raise RuntimeError(f'Unrecoverable template state: {json.dumps(info)}')
        await sleep(2)


class ReadyAlibabaEnvironment(AlibabaE2BEnvironment):
    def _event(self, info):
        record = {'epoch': time.time(), 'session_id': self.session_id, **info}
        directory = RUN / 'template-events'
        directory.mkdir(parents=True, exist_ok=True)
        # One append-only stream per Harbor process, including regrade.
        with (directory / f'{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        self.logger.info('TEMPLATE ' + json.dumps(record))

    async def start(self, force_build=False):
        directory = RUN / 'template-locks'
        directory.mkdir(parents=True, exist_ok=True)
        async with httpx.AsyncClient(base_url=os.environ['E2B_API_URL'],
                                    headers={'X-API-Key': os.environ['E2B_API_KEY']},
                                    timeout=30, trust_env=False) as client:
            async def probe():
                info = await template_info(client, self._template_name)
                frozen_path = os.environ.get('TC_TEMPLATE_ADMISSION_PATH')
                if info is not None and frozen_path:
                    expected = next((row for row in json.loads(Path(frozen_path).read_text())['templates']
                                     if row['alias'] == self._template_name), None)
                    if expected is None or (info['template_id'], info['build_id']) != (expected['template_id'], expected['build']['buildID']):
                        raise RuntimeError('Template identity differs from calibration admission')
                return info

            with (directory / (self._template_name + '.lock')).open('a') as lock:
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        await asyncio.sleep(.25)
                info = await probe()
                if info is None:
                    if os.environ.get('TC_EXISTING_TEMPLATES_ONLY') == '1':
                        raise RuntimeError('Frozen calibration forbids new template builds: ' + self._template_name)
                    try:
                        await self._create_template()
                    except Exception as exc:
                        # A different controller may own a build. Never rebuild it.
                        if not template_conflict(str(exc)):
                            raise
                        self._event({'alias': self._template_name, 'status': 'build_race',
                                     'error': str(exc)})
                await wait_ready(probe, self._event)
            while True:
                try:
                    await self._create_sandbox()
                    break
                except Exception as exc:
                    if not template_conflict(str(exc)):
                        raise
                    self._event({'alias': self._template_name, 'status': 'sandbox_409',
                                 'error': str(exc)})
                    await asyncio.sleep(2)
                    await wait_ready(probe, self._event)
        # Preserve Harbor's post-create provisioning (tests/runner files/mounts).
        if self._sandbox is None:
            raise RuntimeError('Sandbox missing after creation')
        await self.ensure_dirs(self._mount_targets(writable_only=True))
        await self._upload_environment_dir_after_start()
        self._event({'alias': self._template_name, 'status': 'provisioning_complete',
                     'adapter_revision': 2})
