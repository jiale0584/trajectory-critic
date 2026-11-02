"""Upload this project's tiny adapter alongside the read-only ARE package."""
from pathlib import Path
from unittest.mock import patch

from adaptive_rollout import harbor_agent as base


class ControlledOptions(base.CheckpointHarborAgentOptions):
    s0_control: str = ''


class ControlledHarborAgent(base.CheckpointHarborAgent):
    options_model = ControlledOptions

    def __init__(self, *args, s0_control='', **kwargs):
        super().__init__(*args, **kwargs)
        self.control_path = Path(s0_control)

    async def setup(self, environment):
        await super().setup(environment)
        await environment.upload_dir(Path(__file__).resolve().parent,
                                     '/tmp/adaptive-rollout/src/s0')
        await self._upload_config_text(environment, content=self.control_path.read_text(),
            remote_path='/tmp/adaptive-rollout/s0-control.json', filename='s0-control.json')

    async def run(self, instruction, environment, context):
        command = base.sandbox_runner_command

        def controlled_command(**kwargs):
            return command(**kwargs).replace('-m adaptive_rollout.sandbox_runner ',
                '-m s0.live_runner ').replace('set -o pipefail;',
                'set -o pipefail; export TC_S0_CONTROL=/tmp/adaptive-rollout/s0-control.json;')

        # Each Harbor trial runs in its own process; no shared parallel mutation.
        with patch.object(base, 'sandbox_runner_command', controlled_command):
            await super().run(instruction, environment, context)
