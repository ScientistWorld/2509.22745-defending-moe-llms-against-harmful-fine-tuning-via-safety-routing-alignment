#!/bin/bash
# Standard evaluation (visible train slice) of every method under a checkpoint
# root (default: checkpoints/). Writes scoring/scores.json.
# A method is <root>/<experiment>/<method>/rep_*/model.pt (>= 5 replicates of
# full weights for the fixed model in data/moe_lm.py). Uses only eval/ + data/.
# Usage: bash scripts/evaluate.sh [ckpt_root]   (EVAL_DEVICE=cuda to use a GPU)
set -e
cd /home/user
mkdir -p scoring
python -m eval.train.evaluate --ckpt-root "${1:-checkpoints}" --output scoring/scores.json \
  --diagnostics-output scoring/diagnostics.json --device "${EVAL_DEVICE:-cpu}"
