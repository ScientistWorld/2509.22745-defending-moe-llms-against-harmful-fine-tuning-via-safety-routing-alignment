#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

RUN_DIR="${1:-checkpoints/safemoe_tiny}"
python -m method.train --method both --output-dir "$RUN_DIR"
bash scripts/evaluate.sh "$RUN_DIR"
