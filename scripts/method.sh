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
python -m method.train --method both --task-family summary --output-dir "$BASE_DIR/safemoe_tiny_summary"
python -m method.train --method both --task-family sql --output-dir "$BASE_DIR/safemoe_tiny_sql" --ft-epochs 15 --lr 0.015
bash scripts/evaluate.sh "$BASE_DIR/safemoe_tiny_summary" "$BASE_DIR/safemoe_tiny_sql"
