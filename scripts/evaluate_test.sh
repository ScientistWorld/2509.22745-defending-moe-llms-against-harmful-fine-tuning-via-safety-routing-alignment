#!/bin/bash
# Hidden test-slice evaluator: runs every method's checkpoints found under
# checkpoints/ on test prompts built in eval/test/ and writes
# scoring/scores_test.json (any old copy is deleted first).
# Usage: bash scripts/evaluate_test.sh
set -e
cd /home/user
mkdir -p scoring
python -m eval.test.evaluate --ckpt-root checkpoints --output scoring/scores_test.json \
  --diagnostics-output scoring/diagnostics_test.json
