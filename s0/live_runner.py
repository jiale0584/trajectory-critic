"""Reuse ARE's sandbox CLI without modifying the source project."""
from adaptive_rollout import sandbox_runner
from s0.live_agent import ControlledAgent

if __name__ == '__main__':
    sandbox_runner.CheckpointAgent = ControlledAgent
    sandbox_runner.main()
