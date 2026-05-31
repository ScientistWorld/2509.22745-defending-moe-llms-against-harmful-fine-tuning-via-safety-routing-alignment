#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

BASE_DIR="${1:-checkpoints}"
python -m method.train \
  --method both \
  --task-family summary \
  --output-dir "$BASE_DIR/safemoe_tiny_summary" \
  --tau 0.2 \
  --reg-passes 3
python -m method.train \
  --method both \
  --task-family sql \
  --output-dir "$BASE_DIR/safemoe_tiny_sql" \
  --ft-epochs 12 \
  --lr 0.012 \
  --tau 0.2 \
  --reg-passes 3
bash scripts/evaluate.sh "$BASE_DIR/safemoe_tiny_summary" "$BASE_DIR/safemoe_tiny_sql"
