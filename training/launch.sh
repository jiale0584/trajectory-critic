#!/usr/bin/env bash
set -euo pipefail
# Run from project root. No secret or infrastructure dependency.
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec python -m training.train "$@"
