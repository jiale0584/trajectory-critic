#!/bin/zsh
set -e
set -a
source /Users/Apple/secrets.env
set +a
export TC_SECRETS_FILE=/Users/Apple/secrets.env
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/Users/Apple/Projects/adaptive-rollout-engine/src:/Users/Apple/Projects/SWE-bench_Pro-os/v2/tooling
exec /Users/Apple/Projects/adaptive-rollout-engine/.venv/bin/python -u /Users/Apple/Projects/trajectory-critic/collect.py "$@"
