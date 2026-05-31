#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh [run_dir]

set -e

cd /home/user

RUN_DIR="${1:-checkpoints/safemoe_tiny_summary}"
python -m method.train --method vanilla --lora-target attention_qv --lora-rank 8 --output-dir "$RUN_DIR"
bash scripts/evaluate.sh "$RUN_DIR"
