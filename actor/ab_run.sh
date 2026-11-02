#!/usr/bin/env bash
# Execute on an already provisioned Linux 4090. No rental/API calls.
set -euo pipefail
: "${MODEL_PATH:?set the pinned 7B snapshot directory}"
: "${HOURLY_COST:?set actual quoted currency/hour}"
PYTHON="${PYTHON:-python}"
FREEZE="${FREEZE:-training/artifacts/ab-linux-freeze-001/freeze.json}"
RUNS="${RUNS:-training/artifacts/ab-v1}"
"$PYTHON" -c 'from pathlib import Path; import sys; Path(sys.argv[1]).mkdir(parents=True, exist_ok=False)' "$RUNS"
for seed in 20261026 20261027 20261028; do
  "$PYTHON" -m actor.ab_train init --freeze "$FREEZE" --model-path "$MODEL_PATH" \
    --output "$RUNS/$seed-common" --seed "$seed" --hourly-cost "$HOURLY_COST"
  order="A B"
  if [[ "$seed" == 20261027 ]]; then order="B A"; fi
  for arm in $order; do
    "$PYTHON" -m actor.ab_train train --freeze "$FREEZE" --model-path "$MODEL_PATH" \
      --common "$RUNS/$seed-common/checkpoint" --arm "$arm" --seed "$seed" \
      --until-round 4 --output "$RUNS/$seed-$arm-first" --hourly-cost "$HOURLY_COST"
  done
  for arm in $order; do
    "$PYTHON" -m actor.ab_train train --freeze "$FREEZE" --model-path "$MODEL_PATH" \
      --common "$RUNS/$seed-common/checkpoint" --arm "$arm" --seed "$seed" \
      --resume-from "$RUNS/$seed-$arm-first/round-003/checkpoint" \
      --until-round 8 --output "$RUNS/$seed-$arm-final" --hourly-cost "$HOURLY_COST"
  done
done
# Open the independent test only after ALL training and dev curves are complete.
for seed in 20261026 20261027 20261028; do
  for arm in A B; do
    "$PYTHON" -m actor.ab_train test --freeze "$FREEZE" --model-path "$MODEL_PATH" \
      --common "$RUNS/$seed-common/checkpoint" --arm "$arm" --seed "$seed" \
      --resume-from "$RUNS/$seed-$arm-final/round-007/checkpoint" \
      --output "$RUNS/$seed-$arm-test" --hourly-cost "$HOURLY_COST"
  done
done
"$PYTHON" -m actor.ab_report --runs "$RUNS" --output "$RUNS/final-paired-report.json"
