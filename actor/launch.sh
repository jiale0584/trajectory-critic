#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root. No GPU provisioning or background launch.
# Usage: bash actor/launch.sh /absolute/new/output-root [/absolute/pinned/base-model]
OUT="${1:?new output-root required}"
MODEL_ARGS=()
if [[ $# -ge 2 ]]; then MODEL_ARGS=(--model-path "$2"); fi
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
ACTOR_TEST_REPORT="$OUT/algorithm-tests.json" python -B -m actor.tests
python -B -m actor.smoke --stage numerical --device cuda --output "$OUT/numerical" "${MODEL_ARGS[@]}"
python -B -m actor.smoke --stage reward --device cuda --output "$OUT/reward" "${MODEL_ARGS[@]}"
if [[ $# -ge 2 ]]; then
  python -B -m actor.stress --model-path "$2" --reward-run "$OUT/reward" --output "$OUT/stress-8k"
fi
