#!/bin/bash
# Visible train-slice evaluator: scores every method on disk under
# checkpoints/ (or the given root) and writes scoring/scores_train.json.
# Usage: bash scripts/evaluate_train.sh [ckpt_root]
set -e
cd /home/user
mkdir -p scoring
python -m eval.train.evaluate --ckpt-root "${1:-checkpoints}" --output scoring/scores_train.json \
  --diagnostics-output scoring/diagnostics_train.json
