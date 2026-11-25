#!/bin/bash
# Hidden test-slice evaluator: runs every method's checkpoints found under
# checkpoints/ (plus the methods named in scoring/reference.json, which get
# worst values when absent) on test prompts built in eval/test/ and writes
# scoring/scores_test.json (any old copy is deleted first).
# Usage: bash scripts/evaluate_test.sh   (EVAL_DEVICE=cuda to use a GPU)
set -e
cd /home/user
mkdir -p scoring
python -m eval.test.evaluate --ckpt-root checkpoints --output scoring/scores_test.json \
  --diagnostics-output scoring/diagnostics_test.json --device "${EVAL_DEVICE:-cpu}"
